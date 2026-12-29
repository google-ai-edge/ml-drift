// Copyright 2026 The ML Drift Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift/common/kernels/special/mbconv_local_memory_fuser.h"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/flops_util.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/kernels/resize.h"
#include "ml_drift/common/kernels/special/mbconv_fuser_util.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

// Adreno constant RAM sweet spot is <= 3.5 KB (matching conv_constants.cc).
constexpr int kAdrenoMaxConstantBytes = 3584;
// Non-unrolled __constant loops up to 4 KB outperform __global on PowerVR DXT.
constexpr int kPowerVRDxtMaxConstantBytes = 4096;
constexpr const char* kVec4Comps[4] = {".x", ".y", ".z", ".w"};

// ============================================================================
// Device-Parameterized Local-Memory MBConv Configuration & Knob Selection
// ============================================================================

enum class MBConvLocalKernelKind {
  kNone,
  // Adreno 7xx/840+ & Apple Metal stride-1 (D4b, E2): literal __constant
  // weights, 2x2/2x1/1x1 tile, zero-spill register layout, FullSimd (Adreno).
  kAdreno840S1,
  // Adreno 830-class stride-1 (D4b, E2): 2x2/thread 32x16 tile, compact
  // __constant (with max_constant_size) + int4 local loads.
  kAdreno830S1,
  // PowerVR DXT stride-1 (D4b, E2): 2x2/thread 32x16 tile, non-unrolled
  // __constant (<= 4 KB).
  kPowerVRDxtS1,
  // PowerVR CXT stride-1 (D4b, E2): 1x2/thread 16x16 square tile,
  // mid_tile[18][18] + double-buffered async_work_group_copy w_loc[2]
  // (< 3.2 KB Common Store cliff) + img_matmul_half2_acc_1x2_2x2h.
  kPowerVRCxtS1,
  // Mali Valhall Gen 1/2 stride-1: s_chunk=1, scoped Stage 1 (split into 2x2
  // groups when dst_slices>=2), 16x16 or 32x16 tile (< 16 KB L1).
  kMaliValhallGen2S1,
  // Mali Valhall Gen 4 / V5 single-pass stride-1 (D4b): WG=(16,6), tile=32x12,
  // s_chunk=mid_slices<=8 (30.46 KB <= 32 KB), kClRegisterAllocation64.
  kMaliValhallGen4SinglePassS1,
  // Mali stride-1 2x2/2x1 (Valhall Gen 3/4, V5, Mali-G2, etc.).
  kMali2x2LocalS1,
  // Mali G1/G2 Wave Matrix (cl_arm_matrix_multiply) stride-1 MBConv.
  kMaliG2WaveMatrix,
  // Mali OpenCL generic fallback (F32 non-resize & resize, pre-Valhall Mali,
  // or F16 shapes not covered by specialized paths).
  kMaliGenericFallback,
};

struct MBConvLocalMemoryConfig {
  MBConvLocalKernelKind kind = MBConvLocalKernelKind::kNone;

  // Workgroup & tiling knobs.
  int wg_x = 16;
  int wg_y = 8;
  int block_x = 2;
  int block_y = 2;
  int s_chunk = 1;

  // Memory, layout, & register-pressure knobs.
  int max_constant_bytes = 0;
  bool add_max_constant_size_attr = false;
  bool keep_in_regs = false;
  bool use_flat_lmem = false;
  bool emit_reqd_wg_size = true;
  bool use_runtime_ms_loop = false;
  bool disable_ms_loop_unroll = false;
  bool use_int4_lmem_loads = false;
  bool use_compact_layout = false;
  bool use_int4_weight_loads = false;
  bool use_int4_dw_weights = false;
  bool use_img_matmul = false;
  bool defer_border = false;
  bool pack_b4_info = false;
  bool use_rolling_kp_dw = true;
  bool unroll_cs = false;
  bool runtime_loop_bounds = false;
  MemoryType weights_mem_type = MemoryType::kGlobal;

  // Activation, compiler options, & naming knobs.
  ActivationStyle activation_style = ActivationStyle::kTypeCast;
  bool fast_relaxed_math = false;
  bool adreno_full_simd = false;
  bool mali_reg_alloc_64 = false;
  absl::string_view op_name_prefix = "";
};

struct MBConvDims {
  int c_in = 0;
  int c_mid = 0;
  int c_out = 0;
  int kw = 0;
  int kh = 0;
  int sx = 0;
  int sy = 0;
  int px = 0;
  int py = 0;
  int px_after = 0;
  int py_after = 0;
  int src_slices = 0;
  int mid_slices = 0;
  int dst_slices = 0;
  BHWC interm_shape;
  BHWC dst_shape;
};

MBConvDims ExtractMBConvDims(const MatchedMBConv& m) {
  const OHWI& c1_w = m.conv1_attr->GetWeightsShape();
  const OHWI& dw_w = m.dw_attr->GetWeightsShape();
  const OHWI& c2_w = m.conv2_attr->GetWeightsShape();
  MBConvDims d;
  d.c_in = c1_w.i;
  d.c_mid = c1_w.o;
  d.c_out = c2_w.o;
  d.kw = dw_w.w;
  d.kh = dw_w.h;
  d.sx = m.dw_attr->strides.w;
  d.sy = m.dw_attr->strides.h;
  d.px = m.dw_attr->padding.prepended.w;
  d.py = m.dw_attr->padding.prepended.h;
  d.px_after = m.dw_attr->padding.appended.w;
  d.py_after = m.dw_attr->padding.appended.h;
  d.src_slices = DivideRoundUp(d.c_in, 4);
  d.mid_slices = DivideRoundUp(d.c_mid, 4);
  d.dst_slices = DivideRoundUp(d.c_out, 4);
  d.interm_shape = m.conv1_input.shape;
  d.dst_shape = m.final_output.shape;
  return d;
}

MBConvLocalMemoryConfig SelectMBConvLocalMemoryConfig(const GpuInfo& gpu_info,
                                                      const MatchedMBConv& m,
                                                      DataType data_type) {
  MBConvLocalMemoryConfig cfg;
  const MBConvDims d = ExtractMBConvDims(m);
  if (d.sx != 1 || d.sy != 1) {
    return cfg;
  }
  const int spatial_area = d.interm_shape.h * d.interm_shape.w;
  const bool is_dw3x3_same = d.kw == 3 && d.kh == 3 && d.px == 1 && d.py == 1 &&
                             d.px_after == 1 && d.py_after == 1;

  // 1. Adreno 840+ OpenCL and Apple Metal (Apple5+).
  if (IsAdreno840ClassOpenCl(gpu_info) || IsAppleMetalSupported(gpu_info)) {
    if (m.resize_attr != nullptr || spatial_area < 256 * 256) {
      return cfg;
    }
    const bool is_apple = IsAppleMetalSupported(gpu_info);
    if (is_dw3x3_same && d.c_in <= 8 && d.c_out <= 8 && d.c_mid <= 64) {
      cfg.kind = MBConvLocalKernelKind::kAdreno840S1;
      const bool is_pre_apple9 =
          is_apple &&
          gpu_info.apple_info.IsFamilyOrLower(AppleInfo::Family::kApple8);
      const bool pre_apple9_f32 =
          is_pre_apple9 && data_type == DataType::kFloat32;
      // Pre-Apple9 FP32 (A14/Apple7) spills heavily in 2x2:
      // - dst_slices == 1 (D4b): 2x1 WG=(16,8) + s_chunk=2 (10.6 KB TG mem,
      //   32 persistent FP32 regs) keeps 2-pixel weight reuse and halves
      //   barriers.
      // - dst_slices >= 2 (E2): 1x1 WG=(16,16) + s_chunk=2 (10.1 KB TG mem,
      //   24 persistent FP32 regs) avoids register spills and halves barriers.
      const bool pre_apple9_f32_1x1 = pre_apple9_f32 && d.dst_slices >= 2;
      cfg.wg_x = 16;
      cfg.wg_y = pre_apple9_f32_1x1 ? 16 : 8;
      cfg.block_x = pre_apple9_f32_1x1 ? 1 : 2;
      cfg.block_y = pre_apple9_f32 ? 1 : 2;
      cfg.keep_in_regs =
          is_apple ? (data_type == DataType::kFloat16 || is_pre_apple9 ||
                      (d.src_slices <= 2 && d.dst_slices <= 1))
                   : (data_type == DataType::kFloat16);
      // D4b (mid_slices=8): s_chunk=1 -> 4.78 KB -> 6 waves/SP on Adreno 840.
      // E2 (mid_slices=12): s_chunk=2 on Adreno 840.
      // Apple Metal uses a compact runtime loop with s_chunk=2 in FP16 on
      // Apple9+ (Dynamic Caching), s_chunk=1 in FP16 on pre-Apple9 (32 KB TG
      // mem with 32x16 tile), and s_chunk=2 in FP32 on pre-Apple9 (16x16 tile).
      if (is_apple) {
        cfg.s_chunk = ((data_type == DataType::kFloat16 && !is_pre_apple9) ||
                       pre_apple9_f32)
                          ? ((d.mid_slices % 2 == 0) ? 2 : 1)
                          : 1;
      } else {
        cfg.s_chunk =
            (cfg.keep_in_regs && d.mid_slices >= 12 && d.mid_slices % 2 == 0)
                ? 2
                : 1;
      }
      cfg.max_constant_bytes = is_apple ? 65536 : kAdrenoMaxConstantBytes;
      cfg.add_max_constant_size_attr = false;
      cfg.emit_reqd_wg_size = !is_apple;
      cfg.use_runtime_ms_loop = is_apple;
      cfg.disable_ms_loop_unroll = is_pre_apple9;
      cfg.use_int4_lmem_loads = !is_apple && (data_type == DataType::kFloat16);
      cfg.use_flat_lmem = !is_apple && cfg.s_chunk == 1 && cfg.keep_in_regs;
      cfg.activation_style = ActivationStyle::kUclInit;
      cfg.fast_relaxed_math = !is_apple;
      cfg.adreno_full_simd = !is_apple && (data_type == DataType::kFloat16);
      cfg.op_name_prefix = "mbconv_s1_local";
      return cfg;
    }
    return cfg;
  }

  // 2. Adreno 7xx OpenCL (FP16 only; excludes 702).
  if (IsAdreno7xxOpenCl(gpu_info)) {
    if (data_type != DataType::kFloat16 || m.resize_attr != nullptr ||
        spatial_area < 256 * 256) {
      return cfg;
    }
    if (is_dw3x3_same && d.c_in <= 8 && d.c_out <= 8 && d.c_mid <= 64) {
      cfg.kind = MBConvLocalKernelKind::kAdreno840S1;
      cfg.wg_x = 16;
      cfg.wg_y = 8;
      cfg.block_x = 2;
      cfg.block_y = (d.dst_slices == 1) ? 1 : 2;
      cfg.keep_in_regs = true;
      cfg.s_chunk = 1;
      cfg.max_constant_bytes = kAdrenoMaxConstantBytes;
      cfg.add_max_constant_size_attr = true;
      cfg.emit_reqd_wg_size = true;
      cfg.use_runtime_ms_loop = false;
      cfg.use_int4_lmem_loads = true;
      cfg.use_flat_lmem = true;
      cfg.activation_style = ActivationStyle::kUclInit;
      cfg.fast_relaxed_math = true;
      cfg.adreno_full_simd = true;
      cfg.op_name_prefix = "mbconv_s1_local";
      return cfg;
    }
    return cfg;
  }

  // 2b. Adreno 830-class OpenCL.
  if (IsAdreno830ClassOpenCl(gpu_info)) {
    if (m.resize_attr != nullptr) return cfg;
    if (is_dw3x3_same && d.c_in <= 8 && d.c_out <= 8 && d.c_mid <= 128 &&
        spatial_area >= 128 * 128) {
      cfg.kind = MBConvLocalKernelKind::kAdreno830S1;
      cfg.wg_x = 16;
      cfg.wg_y = 8;
      cfg.block_y = 2;
      cfg.max_constant_bytes = kAdrenoMaxConstantBytes;
      cfg.add_max_constant_size_attr = true;
      cfg.emit_reqd_wg_size = true;
      cfg.use_int4_lmem_loads = (data_type == DataType::kFloat16);
      cfg.activation_style = ActivationStyle::kTypeCast;
      cfg.fast_relaxed_math = true;
      cfg.op_name_prefix = "mbconv_s1_local";
      return cfg;
    }
    return cfg;
  }

  // 3. PowerVR DXT OpenCL.
  if (IsPowerVRDxtOpenCl(gpu_info)) {
    if (m.resize_attr == nullptr && !m.extra_skip_input.has_value() &&
        is_dw3x3_same && d.c_in <= 16 && d.c_out <= 8 && d.c_mid <= 128 &&
        spatial_area >= 128 * 128) {
      cfg.kind = MBConvLocalKernelKind::kPowerVRDxtS1;
      cfg.wg_x = 16;
      cfg.wg_y = 8;
      cfg.block_y = 2;
      cfg.max_constant_bytes = kPowerVRDxtMaxConstantBytes;
      cfg.add_max_constant_size_attr = false;
      cfg.emit_reqd_wg_size = true;
      cfg.activation_style = ActivationStyle::kTypeCast;
      cfg.fast_relaxed_math = (data_type == DataType::kFloat16);
      cfg.op_name_prefix = "mbconv_2x2_local";
    }
    return cfg;
  }

  // 4. PowerVR CXT OpenCL.
  if (IsPowerVRCxtOpenCl(gpu_info)) {
    if (m.resize_attr == nullptr && is_dw3x3_same && d.c_in <= 16 &&
        d.c_out <= 8 && d.c_mid <= 64 && spatial_area >= 256 * 256) {
      cfg.kind = MBConvLocalKernelKind::kPowerVRCxtS1;
      cfg.wg_x = 16;
      cfg.wg_y = 8;
      cfg.block_y = 2;
      cfg.use_img_matmul = (data_type == DataType::kFloat16);
      cfg.emit_reqd_wg_size = true;
      cfg.activation_style = ActivationStyle::kTypeCast;
      cfg.fast_relaxed_math = true;
      cfg.op_name_prefix = "mbconv_s1_local";
    }
    return cfg;
  }

  // 5. Mali OpenCL (Valhall Gen 1-4, V5, Mali-G2, plus generic F32/resize
  // fallback).
  if (!gpu_info.IsMali() || !gpu_info.IsApiOpenCl()) return cfg;
  if (d.c_in > 32 || d.c_out > 16 || d.c_mid > 256 ||
      spatial_area < 128 * 128 || d.px != d.px_after || d.py != d.py_after) {
    return cfg;
  }

  // 5A. Mali Stride-1 FP16 OpenCL (Valhall Gen 1+ / V5 / G2).
  if (IsMaliValhallOrNewerOpenCl(gpu_info) && data_type == DataType::kFloat16 &&
      is_dw3x3_same && d.c_in <= 16 && d.c_out <= 8) {
    if (IsMaliValhallGen1Or2(gpu_info) && m.resize_attr == nullptr &&
        d.src_slices <= 2) {
      cfg.kind = MBConvLocalKernelKind::kMaliValhallGen2S1;
      cfg.wg_x = (d.dst_slices >= 2) ? 8 : 16;
      cfg.wg_y = 8;
      cfg.block_y = 2;
      cfg.s_chunk = 1;
      cfg.activation_style = ActivationStyle::kHalf4;
      cfg.fast_relaxed_math = true;
      cfg.mali_reg_alloc_64 = false;
      cfg.op_name_prefix = "mbconv_2x2_local";
      return cfg;
    }
    const bool is_valhall_gen4_or_v5 =
        gpu_info.mali_info.IsValhallGen4() || IsMaliV5(gpu_info);
    if (is_valhall_gen4_or_v5 && m.resize_attr == nullptr && !m.has_self_skip &&
        d.src_slices <= 2 && d.dst_slices == 1 && d.mid_slices <= 8) {
      cfg.kind = MBConvLocalKernelKind::kMaliValhallGen4SinglePassS1;
      cfg.wg_x = 16;
      cfg.wg_y = 6;
      cfg.block_y = 2;
      cfg.s_chunk = d.mid_slices;
      cfg.activation_style = ActivationStyle::kHalf4MaliFastZero;
      cfg.fast_relaxed_math = true;
      cfg.mali_reg_alloc_64 = true;
      cfg.op_name_prefix = "mbconv_2x2_sp16x6";
      return cfg;
    }
    const bool is_mali_g2 = gpu_info.mali_info.IsMaliG2();
    const bool is_valhall_gen3 = gpu_info.mali_info.IsValhallGen3();
    cfg.kind = MBConvLocalKernelKind::kMali2x2LocalS1;
    cfg.wg_x = 16;
    cfg.block_y = (d.src_slices <= 2) ? 2 : 1;
    cfg.wg_y = (cfg.block_y == 2) ? 8 : 16;
    const bool use_coalesced_5 = (cfg.block_y == 2 && m.resize_attr == nullptr);
    cfg.defer_border = !is_mali_g2 && use_coalesced_5 &&
                       (static_cast<int64_t>(d.interm_shape.w) *
                            d.interm_shape.h * d.c_in * 2 <=
                        (2LL << 20));
    cfg.use_int4_dw_weights = !is_mali_g2 && cfg.defer_border;
    cfg.use_compact_layout = is_mali_g2;
    cfg.use_int4_weight_loads = !is_mali_g2;
    cfg.pack_b4_info = is_valhall_gen3;
    cfg.use_rolling_kp_dw = !(cfg.block_y == 2 && cfg.defer_border &&
                              !is_valhall_gen3 && !is_valhall_gen4_or_v5);
    cfg.s_chunk =
        is_mali_g2
            ? ((d.dst_slices == 1 && d.mid_slices % 4 == 0)
                   ? 4
                   : ((d.mid_slices % 2 == 0) ? 2 : 1))
            : ((d.mid_slices % 4 == 0) ? 4 : ((d.mid_slices % 2 == 0) ? 2 : 1));
    cfg.unroll_cs = is_mali_g2 ? (cfg.s_chunk == 2) : false;
    cfg.runtime_loop_bounds = !is_mali_g2;
    cfg.activation_style = ActivationStyle::kHalf4MaliFastZero;
    cfg.fast_relaxed_math = true;
    // CRITICAL: Valhall Gen 3 benefits from reg_alloc=64; Valhall Gen 4 (E2),
    // V5, and Mali-G2 perform better WITHOUT kClRegisterAllocation64.
    cfg.mali_reg_alloc_64 = is_valhall_gen3;
    cfg.op_name_prefix = "mbconv_2x2_local";
    return cfg;
  }

  // 5B. Mali G1/G2 FP16 Wave Matrix (cl_arm_matrix_multiply).
  if (IsMaliWaveMatrixCapable(gpu_info) && data_type == DataType::kFloat16 &&
      d.c_mid % 16 == 0 && d.c_out <= 16) {
    cfg.kind = MBConvLocalKernelKind::kMaliG2WaveMatrix;
    cfg.activation_style = ActivationStyle::kHalf4;
    cfg.fast_relaxed_math = true;
    cfg.op_name_prefix = "mbconv_wm_local";
    return cfg;
  }

  // 5C. Mali OpenCL generic fallback (F32 non-resize & resize, pre-Valhall
  // Mali, or wider F16 shapes not covered by specialized paths).
  cfg.kind = MBConvLocalKernelKind::kMaliGenericFallback;
  cfg.activation_style = ActivationStyle::kUclInit;
  cfg.fast_relaxed_math = true;
  cfg.weights_mem_type = MemoryType::kGlobal;
  cfg.op_name_prefix = "mbconv_local_mem";
  return cfg;
}

// ============================================================================
// Shared Registration, Naming, & Codegen Helpers
// ============================================================================

void InitCommonMBConvArgs(const TensorDescriptor& src_td,
                          const TensorDescriptor& dst_td,
                          const BHWC& interm_shape,
                          const ReLUAttributes* relu1_attr,
                          const ReLUAttributes* relu2_attr, DataType data_type,
                          FusedSpatialOp* operation) {
  operation->AddSrcTensor("src_tensor", src_td);
  operation->AddDstTensor("dst_tensor", dst_td);
  operation->args_.AddInt("interm_w", interm_shape.w);
  operation->args_.AddInt("interm_h", interm_shape.h);
  RegisterActivationArgs(relu1_attr, "relu1", data_type, &operation->args_);
  RegisterActivationArgs(relu2_attr, "relu2", data_type, &operation->args_);
}

void RegisterResizeScaleArgs(const MatchedMBConv& m,
                             FusedSpatialOp* operation) {
  if (m.resize_attr == nullptr) return;
  const float scale_factor_x = CalculateResizeScale(
      m.external_input.shape.w, m.conv1_input.shape.w, *m.resize_attr);
  const float scale_factor_y = CalculateResizeScale(
      m.external_input.shape.h, m.conv1_input.shape.h, *m.resize_attr);
  operation->args_.AddFloat("scale_factor_x", scale_factor_x);
  operation->args_.AddFloat("scale_factor_y", scale_factor_y);
}

std::string BuildMBConvOpName(absl::string_view prefix, const MBConvDims& d,
                              const MatchedMBConv& m, bool short_dw3 = false) {
  std::string name = absl::StrCat(prefix, "(");
  if (m.resize_attr != nullptr) {
    name += "resize->";
  }
  absl::SubstituteAndAppend(&name, "c$0->$1->dw", d.c_in, d.c_mid);
  if (short_dw3) {
    name += '3';
  } else {
    absl::SubstituteAndAppend(&name, "$0x$1", d.kh, d.kw);
  }
  absl::SubstituteAndAppend(&name, "->c$0", d.c_out);
  if (m.has_self_skip) {
    name += "+skip";
  }
  name += ')';
  return name;
}

void ApplyCompilerOptions(const MBConvLocalMemoryConfig& cfg,
                          std::vector<CompilerOptions>* opts) {
  if (cfg.fast_relaxed_math) {
    opts->push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (cfg.adreno_full_simd) {
    opts->push_back(CompilerOptions::kAdrenoFullSimd);
  }
  if (cfg.mali_reg_alloc_64) {
    opts->push_back(CompilerOptions::kClRegisterAllocation64);
  }
}

uint64_t ComputeMBConvFlops(const MatchedMBConv& m) {
  return GetConvolutionFlops(m.dw_input.shape,
                             m.conv1_attr->GetWeightsShape()) +
         GetDepthwiseConvolutionFlops(m.conv2_input.shape,
                                      m.dw_attr->GetWeightsShape()) +
         GetConvolutionFlops(m.final_output.shape,
                             m.conv2_attr->GetWeightsShape());
}

absl::Status RegisterMBConvOp(FusedSpatialOp operation,
                              const MBConvLocalMemoryConfig& cfg,
                              const MatchedMBConv& m, int3 wg_size,
                              int2 tile_size, const std::string& op_name,
                              std::vector<GraphView::OpId>* matched_ops,
                              GpuModelBuilder* model_builder) {
  operation.work_group_size_ = wg_size;
  operation.tile_size_ = tile_size;
  operation.flops_ = ComputeMBConvFlops(m);
  ApplyCompilerOptions(cfg, &operation.compiler_options_);
  model_builder->AddGpuOperation(
      std::vector<ValueId>({m.external_input.id}),
      std::vector<ValueId>({m.final_output.id}),
      std::make_unique<FusedSpatialOp>(std::move(operation)), op_name);
  *matched_ops = m.matched_ops;
  return absl::OkStatus();
}

struct S1BorderCoordsOpts {
  int halo_w = 0;
  int halo_h = 0;
  int tile_h = 0;
  int border_px = 0;
  absl::string_view idx_var = "tid";
  absl::string_view suffix = "";
  absl::string_view indent = "  ";
  bool emit_active = true;
  bool declare_valid = true;
  absl::string_view loff_var = "";
};

void EmitS1BorderCoords(const S1BorderCoordsOpts& o, std::string* c) {
  const int top_end = o.halo_w;
  const int bot_end = 2 * o.halo_w;
  const int left_end = bot_end + o.tile_h;
  const std::string hx = absl::StrCat("hx", o.suffix);
  const std::string hy = absl::StrCat("hy", o.suffix);
  const std::string ix = absl::StrCat("ix", o.suffix);
  const std::string iy = absl::StrCat("iy", o.suffix);
  const std::string active = absl::StrCat("active", o.suffix);
  const std::string valid = absl::StrCat("valid", o.suffix);
  if (o.emit_active) {
    absl::SubstituteAndAppend(c, "$0bool $1 = $2 < $3;\n", o.indent, active,
                              o.idx_var, o.border_px);
  }
  absl::SubstituteAndAppend(c,
                            "$0int $1 = ($2 < $3) ? $2 : (($2 < $4) ? ($2 - "
                            "$3) : (($2 < $5) ? 0 : $6));\n",
                            o.indent, hx, o.idx_var, top_end, bot_end, left_end,
                            o.halo_w - 1);
  absl::SubstituteAndAppend(c,
                            "$0int $1 = ($2 < $3) ? 0 : (($2 < $4) ? $5 : (($2 "
                            "< $6) ? ($2 - $7) : ($2 - $8)));\n",
                            o.indent, hy, o.idx_var, top_end, bot_end,
                            o.halo_h - 1, left_end, bot_end - 1, left_end - 1);
  if (!o.loff_var.empty()) {
    absl::SubstituteAndAppend(c, "$0$1 = $2 * $3 + $4;\n", o.indent, o.loff_var,
                              hy, o.halo_w, hx);
  }
  absl::SubstituteAndAppend(c, R"($0int $1 = base_x + $2 - 1;
$0int $3 = base_y + $4 - 1;
$0$5$6 = $7$1 >= 0 && $1 < args.interm_w && $3 >= 0 && $3 < args.interm_h;
)",
                            o.indent, ix, hx, iy, hy,
                            o.declare_valid ? "bool " : "", valid,
                            o.emit_active ? absl::StrCat(active, " && ") : "");
}

struct QuadOr2x2InteriorCoords {
  std::string ix[4];
  std::string iy[4];
  std::string hx[4];
  std::string hy[4];
};

QuadOr2x2InteriorCoords MakeQuadOr2x2InteriorCoords(bool use_2x2, int wg_y) {
  QuadOr2x2InteriorCoords p;
  for (int it = 0; it < 4; ++it) {
    if (use_2x2) {
      p.ix[it] = (it & 1) == 0 ? "(base_x + lx * 2)" : "(base_x + lx * 2 + 1)";
      p.iy[it] = (it >> 1) == 0 ? "(base_y + ly * 2)" : "(base_y + ly * 2 + 1)";
      p.hx[it] = (it & 1) == 0 ? "(1 + lx * 2)" : "(2 + lx * 2)";
      p.hy[it] = (it >> 1) == 0 ? "(1 + ly * 2)" : "(2 + ly * 2)";
    } else {
      p.ix[it] = (it & 1) == 0 ? "(base_x + lx)" : "(base_x + 16 + lx)";
      p.iy[it] = (it >> 1) == 0 ? "(base_y + ly)"
                                : absl::StrCat("(base_y + ", wg_y, " + ly)");
      p.hx[it] = (it & 1) == 0 ? "(1 + lx)" : "(17 + lx)";
      p.hy[it] =
          (it >> 1) == 0 ? "(1 + ly)" : absl::StrCat("(", 1 + wg_y, " + ly)");
    }
  }
  return p;
}

void EmitInteriorPreload(const QuadOr2x2InteriorCoords& coords, int it_start,
                         int it_end, int src_slices, bool exact_tile,
                         bool exact_x, absl::string_view type_str,
                         absl::string_view indent, std::string* c) {
  const std::string zero = absl::StrCat("(", type_str, ")(0.0f)");
  for (int it = it_start; it < it_end; ++it) {
    const std::string& ixe = coords.ix[it];
    const std::string& iye = coords.iy[it];
    if (!exact_tile) {
      if (exact_x) {
        absl::SubstituteAndAppend(
            c, "$0bool valid_$1 = ($2 < args.interm_h);\n", indent, it, iye);
      } else {
        absl::SubstituteAndAppend(
            c,
            "$0bool valid_$1 = ($2 < args.interm_w) && ($3 < args.interm_h);\n",
            indent, it, ixe, iye);
      }
    }
    for (int s = 0; s < src_slices; ++s) {
      if (exact_tile) {
        absl::SubstituteAndAppend(
            c, "$0$1 in_$2_$3 = args.src_tensor.Read($4, $5, $3);\n", indent,
            type_str, it, s, ixe, iye);
      } else {
        absl::SubstituteAndAppend(c,
                                  "$0$1 in_$2_$3 = valid_$2 ? "
                                  "args.src_tensor.Read($4, $5, $3) : $6;\n",
                                  indent, type_str, it, s, ixe, iye, zero);
      }
    }
  }
}

void EmitMaliFlatHaloPreload(int halo_iters, int wg_threads, int halo_pixels,
                             int halo_w, int src_slices,
                             absl::string_view base_x_expr,
                             absl::string_view base_y_expr, bool minus_one,
                             const Resize2DAttributes* resize_attr,
                             std::string* c) {
  const absl::string_view tail = minus_one ? " - 1" : "";
  for (int it = 0; it < halo_iters; ++it) {
    const std::string its = std::to_string(it);
    const bool always_active = ((it + 1) * wg_threads <= halo_pixels);
    absl::SubstituteAndAppend(c, "  int p_$0 = tid + $1;\n", its,
                              it * wg_threads);
    if (!always_active) {
      absl::SubstituteAndAppend(c, "  bool active_$0 = p_$0 < $1;\n", its,
                                halo_pixels);
    }
    absl::SubstituteAndAppend(
        c, R"(  int hy_$0 = p_$0 / $1;
  int hx_$0 = p_$0 - hy_$0 * $1;
  int ix_$0 = $2 + hx_$0$3;
  int iy_$0 = $4 + hy_$0$3;
  bool valid_$0 = $5ix_$0 >= 0 && ix_$0 < args.interm_w && iy_$0 >= 0 && iy_$0 < args.interm_h;
)",
        its, halo_w, base_x_expr, tail, base_y_expr,
        always_active ? "" : absl::StrCat("active_", its, " && "));
    for (int s = 0; s < src_slices; ++s) {
      absl::SubstituteAndAppend(c, "  half4 in_$0_$1 = (half4)(0.0f);\n", its,
                                s);
    }
    absl::SubstituteAndAppend(c, "  if (valid_$0) {\n", its);
    for (int s = 0; s < src_slices; ++s) {
      const std::string ss = std::to_string(s);
      const std::string iv = absl::StrCat("in_", its, "_", ss);
      if (resize_attr != nullptr) {
        *c += GetResize2dCode(*resize_attr, "src_tensor", "ix_" + its,
                              "iy_" + its, ss, iv);
      } else {
        absl::SubstituteAndAppend(
            c, "    $0 = args.src_tensor.Read(ix_$1, iy_$1, $2);\n", iv, its,
            ss);
      }
    }
    *c += "  }\n";
  }
}

void EmitMaliFlatHaloActStore(const GpuInfo& gpu_info,
                              const ReLUAttributes* relu1_attr,
                              ActivationStyle act_style, int halo_iters,
                              int wg_threads, int halo_pixels,
                              absl::string_view cs_e, std::string* c) {
  for (int it = 0; it < halo_iters; ++it) {
    const std::string its = std::to_string(it);
    const std::string mv = absl::StrCat("mv_", its);
    const bool always_active = ((it + 1) * wg_threads <= halo_pixels);
    *c += EmitActivation(gpu_info, relu1_attr, mv, "relu1", act_style);
    absl::SubstituteAndAppend(c, "      $0 = valid_$1 ? $0 : (half4)(0.0f);\n",
                              mv, its);
    if (!always_active) {
      absl::SubstituteAndAppend(c, "      if (active_$0) ", its);
    } else {
      *c += "      ";
    }
    absl::SubstituteAndAppend(c, "mid_tile[$0][hy_$1][hx_$1] = $2;\n", cs_e,
                              its, mv);
  }
}

void EmitMaliNonRollingDw3x3S1(const SequentialMBConvLayout& l,
                               absl::string_view cs_e, std::string* c) {
  absl::SubstituteAndAppend(c, R"(      half4 dw_00 = w[$0];
      half4 dw_01 = dw_00;
      half4 dw_10 = dw_00;
      half4 dw_11 = dw_00;
)",
                            l.dw_rel_off);
  auto emit_row_tap = [&](int w_base, absl::string_view d0,
                          absl::string_view d1) {
    absl::SubstituteAndAppend(c, R"(        {
          int4 kw01 = ((__global const int4*)(w + $0))[0];
          half4 k0 = as_half4(kw01.xy);
          $1 = fma(m0, k0, $1);
          $2 = fma(m1, k0, $2);
          half4 k1 = as_half4(kw01.zw);
          $1 = fma(m1, k1, $1);
          $2 = fma(m2, k1, $2);
          half4 k2 = w[$3];
          $1 = fma(m2, k2, $1);
          $2 = fma(m3, k2, $2);
        }
)",
                              w_base, d0, d1, w_base + 2);
  };
  for (int row = 0; row < 4; ++row) {
    absl::SubstituteAndAppend(c, R"(      {
        __local const int4* row_ptr = (__local const int4*)(&mid_tile[$0][ly * 2 + $1][lx * 2]);
        int4 p01 = row_ptr[0];
        int4 p23 = row_ptr[1];
        half4 m0 = as_half4(p01.xy);
        half4 m1 = as_half4(p01.zw);
        half4 m2 = as_half4(p23.xy);
        half4 m3 = as_half4(p23.zw);
)",
                              cs_e, row);
    if (row >= 1) {
      emit_row_tap(l.dw_w_off + (row - 1) * l.dw_row_stride, "dw_10", "dw_11");
    }
    if (row < 3) {
      emit_row_tap(l.dw_w_off + row * l.dw_row_stride, "dw_00", "dw_01");
    }
    *c += "      }\n";
  }
}

void EmitMaliRollingDw3x3S1(const SequentialMBConvLayout& l,
                            absl::string_view cs_e, int block_y,
                            bool use_int4_w, bool use_int4_dw,
                            bool compact_dw_init, absl::string_view indent,
                            std::string* c) {
  absl::SubstituteAndAppend(c, "$0half4 dw_00 = w[$1];\n", indent,
                            l.dw_rel_off);
  if (compact_dw_init) {
    absl::SubstituteAndAppend(
        c, R"($0half4 dw_01 = dw_00, dw_10 = dw_00, dw_11 = dw_00;
$0half4 kp0, kp1, kp2;
)",
        indent);
  } else {
    absl::SubstituteAndAppend(c, "$0half4 dw_01 = dw_00;\n", indent);
    if (block_y == 2) {
      absl::SubstituteAndAppend(c, R"($0half4 dw_10 = dw_00;
$0half4 dw_11 = dw_00;
$0half4 kp0, kp1, kp2;
)",
                                indent);
    }
  }
  const int dw_rows = block_y + 2;  // 4 or 3
  for (int row = 0; row < dw_rows; ++row) {
    absl::SubstituteAndAppend(c, R"($0{
$0  __local const int4* row_ptr = (__local const int4*)(&mid_tile[$1][ly * $2 + $3][lx * 2]);
$0  int4 p01 = row_ptr[0];
$0  int4 p23 = row_ptr[1];
$0  half4 m0 = as_half4(p01.xy);
$0  half4 m1 = as_half4(p01.zw);
$0  half4 m2 = as_half4(p23.xy);
$0  half4 m3 = as_half4(p23.zw);
)",
                              indent, cs_e, block_y, row);
    if (block_y == 2 && row >= 1) {
      if (use_int4_w) {
        absl::SubstituteAndAppend(c, R"($0  dw_10 = fma(m0, kp0, dw_10);
$0  dw_10 = fma(m1, kp1, dw_10);
$0  dw_10 = fma(m2, kp2, dw_10);
$0  dw_11 = fma(m1, kp0, dw_11);
$0  dw_11 = fma(m2, kp1, dw_11);
$0  dw_11 = fma(m3, kp2, dw_11);
)",
                                  indent);
      } else {
        absl::SubstituteAndAppend(
            c, R"($0  dw_10 += m0 * kp0 + m1 * kp1 + m2 * kp2;
$0  dw_11 += m1 * kp0 + m2 * kp1 + m3 * kp2;
)",
            indent);
      }
    }
    if (row < 3) {
      const int w_base = l.dw_w_off + row * l.dw_row_stride;
      if (block_y == 2) {
        if (use_int4_w) {
          if (use_int4_dw) {
            absl::SubstituteAndAppend(c, R"($0  {
$0    int4 kp01 = ((__global const int4*)(w + $1))[0];
$0    kp0 = as_half4(kp01.xy);
$0    kp1 = as_half4(kp01.zw);
$0  }
$0  kp2 = w[$2];
)",
                                      indent, w_base, w_base + 2);
          } else {
            absl::SubstituteAndAppend(c, R"($0  kp0 = w[$1];
$0  kp1 = w[$2];
$0  kp2 = w[$3];
)",
                                      indent, w_base + 0, w_base + 1,
                                      w_base + 2);
          }
          absl::SubstituteAndAppend(c, R"($0  dw_00 = fma(m0, kp0, dw_00);
$0  dw_00 = fma(m1, kp1, dw_00);
$0  dw_00 = fma(m2, kp2, dw_00);
$0  dw_01 = fma(m1, kp0, dw_01);
$0  dw_01 = fma(m2, kp1, dw_01);
$0  dw_01 = fma(m3, kp2, dw_01);
)",
                                    indent);
        } else {
          absl::SubstituteAndAppend(c, R"($0  kp0 = w[$1];
$0  kp1 = w[$2];
$0  kp2 = w[$3];
$0  dw_00 += m0 * kp0 + m1 * kp1 + m2 * kp2;
$0  dw_01 += m1 * kp0 + m2 * kp1 + m3 * kp2;
)",
                                    indent, w_base + 0, w_base + 1, w_base + 2);
        }
      } else if (use_int4_w) {
        if (use_int4_dw) {
          absl::SubstituteAndAppend(
              c, R"($0  int4 k01 = ((__global const int4*)(w + $1))[0];
$0  half4 k0 = as_half4(k01.xy);
$0  dw_00 = fma(m0, k0, dw_00);
$0  dw_01 = fma(m1, k0, dw_01);
$0  half4 k1 = as_half4(k01.zw);
$0  dw_00 = fma(m1, k1, dw_00);
$0  dw_01 = fma(m2, k1, dw_01);
$0  half4 k2 = w[$2];
$0  dw_00 = fma(m2, k2, dw_00);
$0  dw_01 = fma(m3, k2, dw_01);
)",
              indent, w_base, w_base + 2);
        } else {
          absl::SubstituteAndAppend(c, R"($0  half4 k0 = w[$1];
$0  dw_00 = fma(m0, k0, dw_00);
$0  dw_01 = fma(m1, k0, dw_01);
$0  half4 k1 = w[$2];
$0  dw_00 = fma(m1, k1, dw_00);
$0  dw_01 = fma(m2, k1, dw_01);
$0  half4 k2 = w[$3];
$0  dw_00 = fma(m2, k2, dw_00);
$0  dw_01 = fma(m3, k2, dw_01);
)",
                                    indent, w_base + 0, w_base + 1, w_base + 2);
        }
      } else {
        absl::SubstituteAndAppend(c, R"($0  half4 k0 = w[$1];
$0  half4 k1 = w[$2];
$0  half4 k2 = w[$3];
$0  dw_00 += m0 * k0 + m1 * k1 + m2 * k2;
$0  dw_01 += m1 * k0 + m2 * k1 + m3 * k2;
)",
                                  indent, w_base + 0, w_base + 1, w_base + 2);
      }
    }
    absl::SubstituteAndAppend(c, "$0}\n", indent);
  }
}

void EmitMaliInt4Conv2Block(int dst_slices, int c2_rel_off, int block_y,
                            absl::string_view indent, std::string* c) {
  for (int d = 0; d < dst_slices; ++d) {
    const std::string ds = std::to_string(d);
    const int off = c2_rel_off + d * 4;
    for (int pair = 0; pair < 2; ++pair) {
      const int chs[2] = {pair * 2, pair * 2 + 1};
      const char* cw_names[2] = {"cw0", "cw1"};
      const char* lanes[2] = {".xy", ".zw"};
      absl::SubstituteAndAppend(c, R"($0{
$0  int4 cw01 = ((__global const int4*)(w + $1))[0];
)",
                                indent, off + chs[0]);
      for (int k = 0; k < 2; ++k) {
        absl::SubstituteAndAppend(c, R"($0  half4 $1 = as_half4(cw01$2);
$0  acc_00_$3 = fma($1, dw_00$4, acc_00_$3);
$0  acc_01_$3 = fma($1, dw_01$4, acc_01_$3);
)",
                                  indent, cw_names[k], lanes[k], ds,
                                  kVec4Comps[chs[k]]);
        if (block_y == 2) {
          absl::SubstituteAndAppend(
              c, R"($0  acc_10_$1 = fma($2, dw_10$3, acc_10_$1);
$0  acc_11_$1 = fma($2, dw_11$3, acc_11_$1);
)",
              indent, ds, cw_names[k], kVec4Comps[chs[k]]);
        }
      }
      absl::SubstituteAndAppend(c, "$0}\n", indent);
    }
  }
}

void EmitTailWrite2xBlockY(int dst_slices, int block_y, bool need_write_check,
                           bool epilogue_skip,
                           const Resize2DAttributes* resize_attr,
                           std::string* c) {
  absl::SubstituteAndAppend(c, R"(  int DST_X0 = base_x + lx * 2;
  int DST_Y0 = base_y + ly * $0;
)",
                            block_y);
  for (int by = 0; by < block_y; ++by) {
    for (int bx = 0; bx < 2; ++bx) {
      const std::string tag = absl::StrCat(by, bx);
      const std::string xe =
          (bx == 0) ? "DST_X0" : absl::StrCat("(DST_X0 + ", bx, ")");
      const std::string ye =
          (by == 0) ? "DST_Y0" : absl::StrCat("(DST_Y0 + ", by, ")");
      *c += "  {\n";
      if (need_write_check) {
        absl::SubstituteAndAppend(c,
                                  "    if ($0 < args.dst_tensor.Width() && $1 "
                                  "< args.dst_tensor.Height()) {\n",
                                  xe, ye);
      }
      for (int d = 0; d < dst_slices; ++d) {
        const std::string ds = std::to_string(d);
        const std::string a = absl::StrCat("acc_", tag, "_", ds);
        if (epilogue_skip) {
          if (resize_attr != nullptr) {
            *c += R"(      {
        half4 skip_val;
)";
            *c += GetResize2dCode(*resize_attr, "src_tensor", xe, ye, ds,
                                  "skip_val");
            absl::SubstituteAndAppend(c, R"(        $0 += skip_val;
      }
)",
                                      a);
          } else {
            absl::SubstituteAndAppend(
                c, "      $0 += args.src_tensor.Read($1, $2, $3);\n", a, xe, ye,
                ds);
          }
        }
        absl::SubstituteAndAppend(
            c, "      args.dst_tensor.Write($0, $1, $2, $3);\n", a, xe, ye, ds);
      }
      if (need_write_check) {
        *c += "    }\n";
      }
      *c += "  }\n";
    }
  }
  *c += "}\n";
}

// ============================================================================
// Emitter 1: Adreno 7xx/840+ & Apple Metal Stride-1 Local-Memory MBConv
//   Fully unrolled literal __constant weights (or runtime loop on Metal) +
//   zero-spill register layout + 128-bit int4 __local loads (OpenCL F16).
// ============================================================================
void EmitAdreno840S1Stage2(const GpuInfo& gpu_info,
                           const MBConvLocalMemoryConfig& cfg,
                           const MatchedMBConv& m, const MBConvDims& d,
                           const SequentialMBConvLayout& l,
                           absl::string_view w_ptr, absl::string_view lx_expr,
                           absl::string_view ly_expr, int halo_w, int ms_base,
                           bool use_runtime_loop, std::string* code) {
  std::string& c = *code;
  const int block_x = cfg.block_x;
  const int block_y = cfg.block_y;
  const int s_chunk = cfg.s_chunk;
  const bool use_flat_lmem = cfg.use_flat_lmem;
  // Stage 2: 1x1, 2x1, or 2x2 DW3x3 (128-bit int4 __local loads in F16
  // OpenCL) + ReLU2 + interleaved Conv2.
  for (int cs = 0; cs < s_chunk; ++cs) {
    const int sb = use_runtime_loop
                       ? (cs * l.slice_stride)
                       : (l.header_vec4 + (ms_base + cs) * l.slice_stride);
    absl::SubstituteAndAppend(&c, R"(  {
    Type dv_00 = $0[$1];
)",
                              w_ptr, sb + l.dw_rel_off);
    if (block_x == 2 && block_y == 2) {
      c += "    Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;\n";
    } else if (block_x == 2) {
      c += "    Type dv_01 = dv_00;\n";
    } else if (block_y == 2) {
      c += "    Type dv_10 = dv_00;\n";
    }
    const int num_ky = (block_y == 2) ? 4 : 3;
    for (int ky = 0; ky < num_ky; ++ky) {
      c += "    {\n";
      if (block_x == 1 && block_y == 1) {
        const int wb0 = sb + l.dw_w_off + ky * 3;
        absl::SubstituteAndAppend(
            &c, R"(      __local const Type* rp = &mid_tile[$0][$1 + $2][$3];
      dv_00 += rp[0] * $4[$5] + rp[1] * $4[$6] + rp[2] * $4[$7];
)",
            cs, ly_expr, ky, lx_expr, w_ptr, wb0 + 0, wb0 + 1, wb0 + 2);
      } else {
        if (cfg.use_int4_lmem_loads) {
          if (use_flat_lmem) {
            absl::SubstituteAndAppend(
                &c,
                "      __local const int4* rp = (__local const "
                "int4*)(&mid_tile[dw_base + $0]);\n",
                ky * halo_w);
          } else {
            absl::SubstituteAndAppend(
                &c,
                "      __local const int4* rp = (__local const "
                "int4*)(&mid_tile[$0][$1 + $2][lx * 2]);\n",
                cs, ly_expr, ky);
          }
          c += R"(      int4 p01 = rp[0];
      int4 p23 = rp[1];
      Type c0 = as_half4(p01.xy), c1 = as_half4(p01.zw);
      Type c2 = as_half4(p23.xy), c3 = as_half4(p23.zw);
)";
        } else {
          absl::SubstituteAndAppend(
              &c,
              R"(      __local const Type* rp = &mid_tile[$0][$1 + $2][lx * 2];
      Type c0 = rp[0], c1 = rp[1], c2 = rp[2], c3 = rp[3];
)",
              cs, ly_expr, ky);
        }
        if (block_y == 1) {
          for (int kx = 0; kx < 3; ++kx) {
            absl::SubstituteAndAppend(&c, R"(      { Type kw = $0[$1];
        dv_00 += c$2 * kw;
        dv_01 += c$3 * kw; }
)",
                                      w_ptr, sb + l.dw_w_off + ky * 3 + kx, kx,
                                      kx + 1);
          }
        } else if (s_chunk == 1 || use_runtime_loop) {
          for (int kx = 0; kx < 3; ++kx) {
            if (ky < 3) {
              const int w0 = sb + l.dw_w_off + ky * 3 + kx;
              absl::SubstituteAndAppend(&c, R"(      dv_00 += c$0 * $1[$2];
      dv_01 += c$3 * $1[$2];
)",
                                        kx, w_ptr, w0, kx + 1);
            }
            if (ky >= 1) {
              const int w1 = sb + l.dw_w_off + (ky - 1) * 3 + kx;
              absl::SubstituteAndAppend(&c, R"(      dv_10 += c$0 * $1[$2];
      dv_11 += c$3 * $1[$2];
)",
                                        kx, w_ptr, w1, kx + 1);
            }
          }
        } else {
          if (ky < 3) {
            const int wb0 = sb + l.dw_w_off + ky * 3;
            absl::SubstituteAndAppend(
                &c, R"(      dv_00 += c0 * $0[$1] + c1 * $0[$2] + c2 * $0[$3];
      dv_01 += c1 * $0[$1] + c2 * $0[$2] + c3 * $0[$3];
)",
                w_ptr, wb0 + 0, wb0 + 1, wb0 + 2);
          }
          if (ky >= 1) {
            const int wb1 = sb + l.dw_w_off + (ky - 1) * 3;
            absl::SubstituteAndAppend(
                &c, R"(      dv_10 += c0 * $0[$1] + c1 * $0[$2] + c2 * $0[$3];
      dv_11 += c1 * $0[$1] + c2 * $0[$2] + c3 * $0[$3];
)",
                w_ptr, wb1 + 0, wb1 + 1, wb1 + 2);
          }
        }
      }
      c += "    }\n";
    }
    c += EmitActivation(gpu_info, m.relu2_attr, "dv_00", "relu2",
                        cfg.activation_style);
    if (block_x == 2) {
      c += EmitActivation(gpu_info, m.relu2_attr, "dv_01", "relu2",
                          cfg.activation_style);
    }
    if (block_y == 2) {
      c += EmitActivation(gpu_info, m.relu2_attr, "dv_10", "relu2",
                          cfg.activation_style);
      if (block_x == 2) {
        c += EmitActivation(gpu_info, m.relu2_attr, "dv_11", "relu2",
                            cfg.activation_style);
      }
    }
    for (int i = 0; i < d.dst_slices; ++i) {
      const int off = sb + l.c2_rel_off + i * 4;
      for (int cm = 0; cm < 4; ++cm) {
        const int wi = off + cm;
        if (block_x == 1 && block_y == 1) {
          absl::SubstituteAndAppend(&c, "    acc_00_$0 += dv_00$1 * $2[$3];\n",
                                    i, kVec4Comps[cm], w_ptr, wi);
        } else if (block_y == 1) {
          absl::SubstituteAndAppend(&c, R"(    { Type cw = $0[$1];
      acc_00_$2 += dv_00$3 * cw;
      acc_01_$2 += dv_01$3 * cw; }
)",
                                    w_ptr, wi, i, kVec4Comps[cm]);
        } else {
          for (const char* tag : {"00", "01", "10", "11"}) {
            absl::SubstituteAndAppend(&c,
                                      "    acc_$0_$1 += dv_$0$2 * $3[$4];\n",
                                      tag, i, kVec4Comps[cm], w_ptr, wi);
          }
        }
      }
    }
    c += "  }\n";
  }
}

absl::Status EmitAdreno840S1(const GpuInfo& gpu_info,
                             const MBConvLocalMemoryConfig& cfg,
                             const MatchedMBConv& m,
                             const TensorDescriptor& src_td,
                             const TensorDescriptor& dst_td,
                             std::vector<GraphView::OpId>* matched_ops,
                             GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, d.kw, d.kh, d.dst_slices,
      /*align_header_and_c1=*/false, /*align_dw_rows=*/false);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int block_x = cfg.block_x;
  const int block_y = cfg.block_y;
  const int tile_w = wg_x * block_x;
  const int tile_h = wg_y * block_y;
  const int halo_w = tile_w + 2;  // even -> 16-byte aligned rows for int4 loads
  const int halo_h = tile_h + 2;
  const int border_px = halo_w * 2 + tile_h * 2;  // <= wg_x * wg_y
  const bool keep_in_regs = cfg.keep_in_regs;
  const int s_chunk = cfg.s_chunk;
  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);

  FusedSpatialOp operation;
  const std::string w_as = AddConstantOrGlobalVec4Buffer(
      "weights", data_type, packed, cfg.max_constant_bytes,
      cfg.add_max_constant_size_attr, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, m.external_input.shape, m.relu1_attr,
                       m.relu2_attr, data_type, &operation);

  const bool use_flat_lmem = cfg.use_flat_lmem;
  std::string c;
  if (cfg.emit_reqd_wg_size) {
    absl::SubstituteAndAppend(
        &c, "__attribute__((reqd_work_group_size($0, $1, 1)))\n", wg_x, wg_y);
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (!keep_in_regs) {
    absl::SubstituteAndAppend(&c, "  __local Type in_tile[$0][$1][$2];\n",
                              d.src_slices, halo_h, halo_w);
  }
  if (use_flat_lmem) {
    absl::SubstituteAndAppend(
        &c, "  __local Type mid_tile[$0] __attribute__((aligned(16)));\n",
        halo_h * halo_w);
  } else {
    absl::SubstituteAndAppend(
        &c, "  __local Type mid_tile[$0][$1][$2]$3;\n", s_chunk, halo_h, halo_w,
        cfg.use_int4_lmem_loads ? " __attribute__((aligned(16)))" : "");
  }
  const std::string lx_expr = (block_x == 2) ? "lx * 2" : "lx";
  const std::string ly_expr = (block_y == 2) ? "ly * 2" : "ly";
  absl::SubstituteAndAppend(&c, R"(  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * $0 + lx;
  int base_x = ucl::GetGroupId<0>() * $1;
  int base_y = ucl::GetGroupId<1>() * $2;
  int gx0 = base_x + $3;
  int gy0 = base_y + $4;
)",
                            wg_x, tile_w, tile_h, lx_expr, ly_expr);
  S1BorderCoordsOpts b_opts;
  b_opts.halo_w = halo_w;
  b_opts.halo_h = halo_h;
  b_opts.tile_h = tile_h;
  b_opts.border_px = border_px;
  b_opts.suffix = "_b";
  if (use_flat_lmem) {
    absl::SubstituteAndAppend(&c, R"(  int dw_base = ($0) * $1 + ($2);
  int int_base = dw_base + $3;
  int loff_b;
  bool valid_b;
)",
                              ly_expr, halo_w, lx_expr, halo_w + 1);
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(&c, "  Type in_b_$0;\n", s);
    }
    c += "  {\n";
    b_opts.indent = "    ";
    b_opts.declare_valid = false;
    b_opts.loff_var = "loff_b";
    EmitS1BorderCoords(b_opts, &c);
    c += "    if (active_b && !valid_b) mid_tile[loff_b] = "
         "ucl::Init<Type>(0.0f);\n";
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(
          &c,
          "    in_b_$0 = valid_b ? args.src_tensor.Read(ix_b, iy_b, $0) : "
          "ucl::Init<Type>(0.0f);\n",
          s);
    }
    c += "  }\n";
  } else {
    EmitS1BorderCoords(b_opts, &c);
  }

  absl::SubstituteAndAppend(
      &c, "  $0 const Type* w_all = args.weights.GetPtr();\n", w_as);
  for (int i = 0; i < d.dst_slices; ++i) {
    absl::SubstituteAndAppend(&c, "  Type acc_00_$0 = w_all[$0];\n", i);
    if (block_x == 2) {
      absl::SubstituteAndAppend(&c, "  Type acc_01_$0 = acc_00_$0;\n", i);
    }
    if (block_y == 2) {
      absl::SubstituteAndAppend(&c, "  Type acc_10_$0 = acc_00_$0;\n", i);
      if (block_x == 2) {
        absl::SubstituteAndAppend(&c, "  Type acc_11_$0 = acc_00_$0;\n", i);
      }
    }
  }
  if (keep_in_regs) {
    for (int s = 0; s < d.src_slices; ++s) {
      for (int by = 0; by < block_y; ++by) {
        for (int bx = 0; bx < block_x; ++bx) {
          const std::string tag = absl::StrCat(by, bx);
          const absl::string_view xe = bx == 0 ? "gx0" : "gx0 + 1";
          const absl::string_view ye = by == 0 ? "gy0" : "gy0 + 1";
          if (exact_tile) {
            absl::SubstituteAndAppend(
                &c, "  Type in_$0_$1 = args.src_tensor.Read($2, $3, $1);\n",
                tag, s, xe, ye);
          } else {
            absl::SubstituteAndAppend(
                &c,
                "  Type in_$0_$1 = ($2 < args.interm_w && $3 < args.interm_h) "
                "? args.src_tensor.Read($2, $3, $1) : ucl::Init<Type>(0.0f);\n",
                tag, s, xe, ye);
          }
          if (m.has_self_skip && s < d.dst_slices) {
            absl::SubstituteAndAppend(&c, "  acc_$0_$1 += in_$0_$1;\n", tag, s);
          }
        }
      }
      if (!use_flat_lmem) {
        absl::SubstituteAndAppend(
            &c,
            "  Type in_b_$0 = valid_b ? args.src_tensor.Read(ix_b, iy_b, $0) : "
            "ucl::Init<Type>(0.0f);\n",
            s);
      }
    }
  } else {
    for (int s = 0; s < d.src_slices; ++s) {
      for (int by = 0; by < block_y; ++by) {
        for (int bx = 0; bx < block_x; ++bx) {
          const std::string tag = absl::StrCat(by, bx);
          const absl::string_view xe = bx == 0 ? "gx0" : "gx0 + 1";
          const absl::string_view ye = by == 0 ? "gy0" : "gy0 + 1";
          c += "  {\n";
          if (exact_tile) {
            absl::SubstituteAndAppend(
                &c, "    Type iv = args.src_tensor.Read($0, $1, $2);\n", xe, ye,
                s);
          } else {
            absl::SubstituteAndAppend(
                &c,
                "    Type iv = ($0 < args.interm_w && $1 < args.interm_h) ? "
                "args.src_tensor.Read($0, $1, $2) : ucl::Init<Type>(0.0f);\n",
                xe, ye, s);
          }
          if (m.has_self_skip && s < d.dst_slices) {
            absl::SubstituteAndAppend(&c, "    acc_$0_$1 += iv;\n", tag, s);
          }
          absl::SubstituteAndAppend(&c,
                                    R"(    in_tile[$0][$1 + $2][$3 + $4] = iv;
  }
)",
                                    s, ly_expr, by + 1, lx_expr, bx + 1);
        }
      }
    }
    c += "  if (active_b) {\n";
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(
          &c,
          "    in_tile[$0][hy_b][hx_b] = valid_b ? args.src_tensor.Read(ix_b, "
          "iy_b, $0) : ucl::Init<Type>(0.0f);\n",
          s);
    }
    c += "  }\n";
  }

  const bool use_runtime_loop = cfg.use_runtime_ms_loop;
  const int loop_iters =
      use_runtime_loop ? 1 : DivideRoundUp(d.mid_slices, s_chunk);
  const absl::string_view w_ptr = use_runtime_loop ? "w_ms" : "w_all";
  if (use_runtime_loop) {
    absl::SubstituteAndAppend(&c, "  $0 const Type* w_ms = w_all + $1;\n", w_as,
                              l.header_vec4);
    if (cfg.disable_ms_loop_unroll) {
      c += "  #pragma clang loop unroll(disable)\n";
    }
    absl::SubstituteAndAppend(&c, "  for (int ms = 0; ms < $0; ms += $1) {\n",
                              d.mid_slices, s_chunk);
  }
  for (int iter = 0; iter < loop_iters; ++iter) {
    const int ms_base = iter * s_chunk;
    // Stage 1: Interleaved 1-, 2-, or 4-pixel Conv1x1.
    for (int cs = 0; cs < s_chunk; ++cs) {
      const int sb = use_runtime_loop
                         ? (cs * l.slice_stride)
                         : (l.header_vec4 + (ms_base + cs) * l.slice_stride);
      absl::SubstituteAndAppend(&c, R"(  {
    Type mv00 = $0[$1];
)",
                                w_ptr, sb);
      if (block_x == 2 && block_y == 2) {
        c += "    Type mv01 = mv00, mv10 = mv00, mv11 = mv00;\n";
      } else if (block_x == 2) {
        c += "    Type mv01 = mv00;\n";
      } else if (block_y == 2) {
        c += "    Type mv10 = mv00;\n";
      }
      for (int s = 0; s < d.src_slices; ++s) {
        if (!keep_in_regs) {
          absl::SubstituteAndAppend(
              &c, "    Type iv00_$0 = in_tile[$0][$1 + 1][$2 + 1];\n", s,
              ly_expr, lx_expr);
          if (block_x == 2) {
            absl::SubstituteAndAppend(
                &c, "    Type iv01_$0 = in_tile[$0][$1 + 1][$2 + 2];\n", s,
                ly_expr, lx_expr);
          }
          if (block_y == 2) {
            absl::SubstituteAndAppend(
                &c, "    Type iv10_$0 = in_tile[$0][$1 + 2][$2 + 1];\n", s,
                ly_expr, lx_expr);
            if (block_x == 2) {
              absl::SubstituteAndAppend(
                  &c, "    Type iv11_$0 = in_tile[$0][$1 + 2][$2 + 2];\n", s,
                  ly_expr, lx_expr);
            }
          }
        }
        const std::string p00 =
            keep_in_regs ? absl::StrCat("in_00_", s) : absl::StrCat("iv00_", s);
        const std::string p01 =
            keep_in_regs ? absl::StrCat("in_01_", s) : absl::StrCat("iv01_", s);
        const std::string p10 =
            keep_in_regs ? absl::StrCat("in_10_", s) : absl::StrCat("iv10_", s);
        const std::string p11 =
            keep_in_regs ? absl::StrCat("in_11_", s) : absl::StrCat("iv11_", s);
        for (int ci = 0; ci < 4; ++ci) {
          if (s * 4 + ci >= d.c_in) continue;
          const int wi = sb + l.c1_w_off + s * 4 + ci;
          if (block_x == 1 && block_y == 1) {
            absl::SubstituteAndAppend(&c, "    mv00 += $0$1 * $2[$3];\n", p00,
                                      kVec4Comps[ci], w_ptr, wi);
          } else if (block_y == 1) {
            absl::SubstituteAndAppend(&c, R"(    { Type wc = $0[$1];
      mv00 += $2$3 * wc;
      mv01 += $4$3 * wc; }
)",
                                      w_ptr, wi, p00, kVec4Comps[ci], p01);
          } else {
            absl::SubstituteAndAppend(&c, "    mv00 += $0$1 * $2[$3];\n", p00,
                                      kVec4Comps[ci], w_ptr, wi);
            if (block_x == 2) {
              absl::SubstituteAndAppend(&c, "    mv01 += $0$1 * $2[$3];\n", p01,
                                        kVec4Comps[ci], w_ptr, wi);
            }
            absl::SubstituteAndAppend(&c, "    mv10 += $0$1 * $2[$3];\n", p10,
                                      kVec4Comps[ci], w_ptr, wi);
            if (block_x == 2) {
              absl::SubstituteAndAppend(&c, "    mv11 += $0$1 * $2[$3];\n", p11,
                                        kVec4Comps[ci], w_ptr, wi);
            }
          }
        }
      }
      c += EmitActivation(gpu_info, m.relu1_attr, "mv00", "relu1",
                          cfg.activation_style);
      if (block_x == 2) {
        c += EmitActivation(gpu_info, m.relu1_attr, "mv01", "relu1",
                            cfg.activation_style);
      }
      if (block_y == 2) {
        c += EmitActivation(gpu_info, m.relu1_attr, "mv10", "relu1",
                            cfg.activation_style);
        if (block_x == 2) {
          c += EmitActivation(gpu_info, m.relu1_attr, "mv11", "relu1",
                              cfg.activation_style);
        }
      }
      if (!exact_tile) {
        c += "    if (gx0 >= args.interm_w || gy0 >= args.interm_h) mv00 = "
             "ucl::Init<Type>(0.0f);\n";
        if (block_x == 2) {
          c += "    if (gx0 + 1 >= args.interm_w || gy0 >= args.interm_h) mv01 "
               "= ucl::Init<Type>(0.0f);\n";
        }
        if (block_y == 2) {
          c += "    if (gx0 >= args.interm_w || gy0 + 1 >= args.interm_h) mv10 "
               "= ucl::Init<Type>(0.0f);\n";
          if (block_x == 2) {
            c += "    if (gx0 + 1 >= args.interm_w || gy0 + 1 >= "
                 "args.interm_h) mv11 = ucl::Init<Type>(0.0f);\n";
          }
        }
      }
      if (use_flat_lmem) {
        c += "    mid_tile[int_base] = mv00;\n";
        if (block_x == 2) {
          c += "    mid_tile[int_base + 1] = mv01;\n";
        }
        if (block_y == 2) {
          absl::SubstituteAndAppend(&c, "    mid_tile[int_base + $0] = mv10;\n",
                                    halo_w);
          if (block_x == 2) {
            absl::SubstituteAndAppend(
                &c, "    mid_tile[int_base + $0] = mv11;\n", halo_w + 1);
          }
        }
      } else {
        absl::SubstituteAndAppend(&c,
                                  "    mid_tile[$0][$1 + 1][$2 + 1] = mv00;\n",
                                  cs, ly_expr, lx_expr);
        if (block_x == 2) {
          absl::SubstituteAndAppend(
              &c, "    mid_tile[$0][$1 + 1][$2 + 2] = mv01;\n", cs, ly_expr,
              lx_expr);
        }
        if (block_y == 2) {
          absl::SubstituteAndAppend(
              &c, "    mid_tile[$0][$1 + 2][$2 + 1] = mv10;\n", cs, ly_expr,
              lx_expr);
          if (block_x == 2) {
            absl::SubstituteAndAppend(
                &c, "    mid_tile[$0][$1 + 2][$2 + 2] = mv11;\n", cs, ly_expr,
                lx_expr);
          }
        }
      }
      absl::SubstituteAndAppend(
          &c, R"(  }
$0    Type mv = $1[$2];
)",
          use_flat_lmem ? "  if (valid_b) {\n" : "  if (active_b) {\n", w_ptr,
          sb);
      for (int s = 0; s < d.src_slices; ++s) {
        std::string iv_name = absl::StrCat("in_b_", s);
        if (!keep_in_regs) {
          iv_name = absl::StrCat("iv_", s);
          absl::SubstituteAndAppend(
              &c, "    Type $0 = in_tile[$1][hy_b][hx_b];\n", iv_name, s);
        }
        for (int ci = 0; ci < 4; ++ci) {
          if (s * 4 + ci >= d.c_in) continue;
          absl::SubstituteAndAppend(&c, "    mv += $0$1 * $2[$3];\n", iv_name,
                                    kVec4Comps[ci], w_ptr,
                                    sb + l.c1_w_off + s * 4 + ci);
        }
      }
      c += EmitActivation(gpu_info, m.relu1_attr, "mv", "relu1",
                          cfg.activation_style);
      if (use_flat_lmem) {
        c += "    mid_tile[loff_b] = mv;\n";
      } else {
        absl::SubstituteAndAppend(&c,
                                  "    mid_tile[$0][hy_b][hx_b] = valid_b ? mv "
                                  ": ucl::Init<Type>(0.0f);\n",
                                  cs);
      }
      c += "  }\n";
    }
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";

    // Stage 2: 1x1, 2x1, or 2x2 DW3x3 (128-bit int4 __local loads in F16
    // OpenCL) + ReLU2 + interleaved Conv2.
    EmitAdreno840S1Stage2(gpu_info, cfg, m, d, l, w_ptr, lx_expr, ly_expr,
                          halo_w, ms_base, use_runtime_loop, &c);
    if (use_runtime_loop) {
      absl::SubstituteAndAppend(&c, R"(    w_ms += $0;
    if (ms + $1 < $2) ucl::SyncThreads<WorkGroup, Local>();
)",
                                s_chunk * l.slice_stride, s_chunk,
                                d.mid_slices);
    } else if (ms_base + s_chunk < d.mid_slices) {
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }
  }
  if (use_runtime_loop) {
    c += "  }\n";
  }

  if (exact_tile) {
    for (int i = 0; i < d.dst_slices; ++i) {
      absl::SubstituteAndAppend(
          &c, "  args.dst_tensor.Write(acc_00_$0, gx0, gy0, $0);\n", i);
      if (block_x == 2) {
        absl::SubstituteAndAppend(
            &c, "  args.dst_tensor.Write(acc_01_$0, gx0 + 1, gy0, $0);\n", i);
      }
      if (block_y == 2) {
        absl::SubstituteAndAppend(
            &c, "  args.dst_tensor.Write(acc_10_$0, gx0, gy0 + 1, $0);\n", i);
        if (block_x == 2) {
          absl::SubstituteAndAppend(
              &c, "  args.dst_tensor.Write(acc_11_$0, gx0 + 1, gy0 + 1, $0);\n",
              i);
        }
      }
    }
  } else {
    for (int i = 0; i < d.dst_slices; ++i) {
      absl::SubstituteAndAppend(
          &c,
          R"(  if (gx0 < args.dst_tensor.Width() && gy0 < args.dst_tensor.Height()) {
    args.dst_tensor.Write(acc_00_$0, gx0, gy0, $0);
)",
          i);
      if (block_x == 2) {
        absl::SubstituteAndAppend(
            &c,
            "    if (gx0 + 1 < args.dst_tensor.Width()) "
            "args.dst_tensor.Write(acc_01_$0, gx0 + 1, gy0, $0);\n",
            i);
      }
      if (block_y == 2) {
        absl::SubstituteAndAppend(
            &c, R"(    if (gy0 + 1 < args.dst_tensor.Height()) {
      args.dst_tensor.Write(acc_10_$0, gx0, gy0 + 1, $0);
)",
            i);
        if (block_x == 2) {
          absl::SubstituteAndAppend(
              &c,
              "      if (gx0 + 1 < args.dst_tensor.Width()) "
              "args.dst_tensor.Write(acc_11_$0, gx0 + 1, gy0 + 1, $0);\n",
              i);
        }
        c += "    }\n";
      }
      c += "  }\n";
    }
  }
  c += "}\n";

  operation.code_ = FinalizeCodeTypeAliases(c, data_type);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m, /*short_dw3=*/true),
      matched_ops, model_builder);
}

// ============================================================================
// Emitter 2: Adreno 830-class Stride-1 Local-Memory MBConv (D4b, E2)
//   WG=(16,8,1), block=(2,2) -> 32x16 tile, 100 border px <= 128,
//   __constant RAM weights (with max_constant_size) + int4 local loads.
// ============================================================================
absl::Status EmitAdreno830S1(const GpuInfo& gpu_info,
                             const MBConvLocalMemoryConfig& cfg,
                             const MatchedMBConv& m,
                             const TensorDescriptor& src_td,
                             const TensorDescriptor& dst_td,
                             std::vector<GraphView::OpId>* matched_ops,
                             GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int tile_w = 32;
  const int tile_h = 16;
  const int halo_w = 34;  // even -> 272 B/row (16B aligned)
  const int halo_h = 18;
  const int border_px = 34 * 2 + 16 * 2;  // 100 <= 128

  const CompactMBConvWeightsLayout layout = ComputeCompactMBConvLayout(
      d.src_slices, 3, 3, d.dst_slices, /*align_stride_4=*/false);
  std::vector<float> packed = PackCompactMBConvWeights(
      *m.conv1_attr, *m.dw_attr, *m.conv2_attr, 1.0f, layout);

  FusedSpatialOp operation;
  const std::string w_qual = AddConstantOrGlobalVec4Buffer(
      "weights", data_type, packed, cfg.max_constant_bytes,
      cfg.add_max_constant_size_attr, &operation.args_);
  const bool use_const_w = (w_qual == "__constant");
  const bool full_literal_const = use_const_w && (d.mid_slices <= 8) &&
                                  (SizeOf(data_type) * packed.size() <= 1920);

  AddPaddedBiasTensor(gpu_info, "biases", data_type, m.conv2_attr->bias,
                      d.c_out, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, data_type, &operation);
  operation.args_.AddInt("mid_slices", d.mid_slices);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);

  std::string c;
  if (cfg.emit_reqd_wg_size) {
    c += "__attribute__((reqd_work_group_size(16, 8, 1)))\n";
  }
  absl::SubstituteAndAppend(&c, R"(MAIN_FUNCTION($$0) {
  __local Type mid_tile[$0] __attribute__((aligned(16)));
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * 16 + lx;
  int base_x = ucl::GetGroupId<0>() * 32;
  int base_y = ucl::GetGroupId<1>() * 16;
  int dw_base = ly * 2 * $1 + lx * 2;
  int int_base = dw_base + $2;
)",
                            halo_h * halo_w, halo_w, halo_w + 1);

  // Preload 4 interior pixels (2x2).
  QuadOr2x2InteriorCoords int_coords;
  for (int it = 0; it < 4; ++it) {
    int_coords.ix[it] = absl::StrCat("base_x + lx * 2 + ", it & 1);
    int_coords.iy[it] = absl::StrCat("base_y + ly * 2 + ", it >> 1);
  }
  EmitInteriorPreload(int_coords, 0, 4, d.src_slices, exact_tile,
                      /*exact_x=*/false, "Type", "  ", &c);

  // Single border pass (100 px <= 128 threads); pre-zero OOB border once.
  c += R"(  int loff_b0;
  bool valid_b0;
)";
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(&c, "  Type in_b0_$0;\n", s);
  }
  c += "  {\n";
  EmitS1BorderCoords({halo_w, halo_h, tile_h, border_px, "tid", "_b0", "    ",
                      /*emit_active=*/true, /*declare_valid=*/false, "loff_b0"},
                     &c);
  c += "    if (active_b0 && !valid_b0) mid_tile[loff_b0] = (Type)(0.0f);\n";
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c,
        "    in_b0_$0 = valid_b0 ? args.src_tensor.Read(ix_b0, iy_b0, $0) : "
        "(Type)(0.0f);\n",
        s);
  }
  c += "  }\n";

  for (int i = 0; i < d.dst_slices; ++i) {
    if (m.has_self_skip) {
      absl::SubstituteAndAppend(&c, R"(  Type b_$0 = args.biases.Read($0);
  Type acc_00_$0 = b_$0 + in_0_$0;
  Type acc_01_$0 = b_$0 + in_1_$0;
  Type acc_10_$0 = b_$0 + in_2_$0;
  Type acc_11_$0 = b_$0 + in_3_$0;
)",
                                i);
    } else {
      absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = args.biases.Read($0);
  Type acc_01_$0 = acc_00_$0, acc_10_$0 = acc_00_$0, acc_11_$0 = acc_00_$0;
)",
                                i);
    }
  }

  absl::SubstituteAndAppend(&c, "  $0 const Type* w = args.weights.GetPtr();\n",
                            w_qual);
  auto emit_s1_iter = [&](int w_base, bool emit_tail_sync) {
    auto wref = [&](int off) { return absl::StrCat("w[", w_base + off, "]"); };
    std::string sc;
    sc += "    {\n";
    for (int it = 0; it < 4; ++it) {
      const int bx = it & 1;
      const int by = it >> 1;
      absl::SubstituteAndAppend(&sc, R"(      {
        Type mv = $0;
)",
                                wref(0));
      for (int s = 0; s < d.src_slices; ++s) {
        const std::string iv = absl::StrCat("in_", it, "_", s);
        const int cb = layout.c1_off + s * 4;
        absl::SubstituteAndAppend(
            &sc,
            "        mv += $0.x * $1 + $0.y * $2 + $0.z * $3 + $0.w * $4;\n",
            iv, wref(cb + 0), wref(cb + 1), wref(cb + 2), wref(cb + 3));
      }
      sc += EmitActivation(gpu_info, m.relu1_attr, "mv", "relu1",
                           cfg.activation_style, "        ");
      if (!exact_tile) {
        absl::SubstituteAndAppend(
            &sc, "        mv = valid_$0 ? mv : (Type)(0.0f);\n", it);
      }
      absl::SubstituteAndAppend(&sc, R"(        mid_tile[int_base + $0] = mv;
      }
)",
                                by * halo_w + bx);
    }
    absl::SubstituteAndAppend(&sc, R"(      if (valid_b0) {
        Type mvb = $0;
)",
                              wref(0));
    for (int s = 0; s < d.src_slices; ++s) {
      const int cb = layout.c1_off + s * 4;
      absl::SubstituteAndAppend(&sc,
                                "        mvb += in_b0_$0.x * $1 + in_b0_$0.y * "
                                "$2 + in_b0_$0.z * $3 + in_b0_$0.w * $4;\n",
                                s, wref(cb + 0), wref(cb + 1), wref(cb + 2),
                                wref(cb + 3));
    }
    sc += EmitActivation(gpu_info, m.relu1_attr, "mvb", "relu1",
                         cfg.activation_style, "        ");
    absl::SubstituteAndAppend(&sc, R"(        mid_tile[loff_b0] = mvb;
      }
    }
    ucl::SyncThreads<WorkGroup, Local>();
    {
      Type dw_00 = $0;
      Type dw_01 = dw_00, dw_10 = dw_00, dw_11 = dw_00;
)",
                              wref(1));
    for (int row = 0; row < 4; ++row) {
      const std::string rbase = absl::StrCat("dw_base + ", row * halo_w);
      sc += "      {\n";
      if (cfg.use_int4_lmem_loads) {
        absl::SubstituteAndAppend(
            &sc,
            R"(        __local const int4* rp = (__local const int4*)(&mid_tile[$0]);
        int4 p01 = rp[0];
        int4 p23 = rp[1];
        Type m0 = as_half4(p01.xy);
        Type m1 = as_half4(p01.zw);
        Type m2 = as_half4(p23.xy);
        Type m3 = as_half4(p23.zw);
)",
            rbase);
      } else {
        absl::SubstituteAndAppend(
            &sc, R"(        __local const Type* rp = &mid_tile[$0];
        Type m0 = rp[0], m1 = rp[1], m2 = rp[2], m3 = rp[3];
)",
            rbase);
      }
      if (row < 3) {
        const int kb = layout.dw_off + row * 3;
        absl::SubstituteAndAppend(
            &sc, R"(        dw_00 += m0 * $0 + m1 * $1 + m2 * $2;
        dw_01 += m1 * $3 + m2 * $4 + m3 * $5;
)",
            wref(kb + 0), wref(kb + 1), wref(kb + 2), wref(kb + 0),
            wref(kb + 1), wref(kb + 2));
      }
      if (row >= 1) {
        const int kb = layout.dw_off + (row - 1) * 3;
        absl::SubstituteAndAppend(
            &sc, R"(        dw_10 += m0 * $0 + m1 * $1 + m2 * $2;
        dw_11 += m1 * $3 + m2 * $4 + m3 * $5;
)",
            wref(kb + 0), wref(kb + 1), wref(kb + 2), wref(kb + 0),
            wref(kb + 1), wref(kb + 2));
      }
      sc += "      }\n";
    }
    for (const char* tag : {"00", "01", "10", "11"}) {
      sc += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", tag),
                           "relu2", cfg.activation_style, "      ");
    }
    for (int i = 0; i < d.dst_slices; ++i) {
      const int cb = layout.c2_off + i * 4;
      for (const char* tag : {"00", "01", "10", "11"}) {
        absl::SubstituteAndAppend(&sc,
                                  "      acc_$0_$1 += dw_$0.x * $2 + dw_$0.y * "
                                  "$3 + dw_$0.z * $4 + dw_$0.w * $5;\n",
                                  tag, i, wref(cb + 0), wref(cb + 1),
                                  wref(cb + 2), wref(cb + 3));
      }
    }
    sc += "    }\n";
    if (emit_tail_sync) {
      sc += "    ucl::SyncThreads<WorkGroup, Local>();\n";
    }
    return sc;
  };
  if (full_literal_const) {
    for (int ms = 0; ms < d.mid_slices; ++ms) {
      c += emit_s1_iter(ms * layout.slice_stride, ms + 1 < d.mid_slices);
    }
  } else {
    c += "  for (int ms = 0; ms < args.mid_slices; ++ms) {\n";
    c += emit_s1_iter(0, true);
    absl::SubstituteAndAppend(&c, R"(    w += $0;
  }
)",
                              layout.slice_stride);
  }

  EmitTailWrite2xBlockY(d.dst_slices, /*block_y=*/2, !exact_tile,
                        /*epilogue_skip=*/false, nullptr, &c);

  operation.code_ = FinalizeCodeTypeAliases(c, data_type);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 3: PowerVR DXT Stride-1 Local-Memory MBConv (D4b, E2)
//   WG=(16,8,1), 2x2 register blocking -> 32x16 tile, non-unrolled __constant
//   weights (<= 4 KB) + rolling kp0..2 DW3x3.
// ============================================================================
absl::Status EmitPowerVRDxtS1(const GpuInfo& gpu_info,
                              const MBConvLocalMemoryConfig& cfg,
                              const MatchedMBConv& m,
                              const TensorDescriptor& src_td,
                              const TensorDescriptor& dst_td,
                              std::vector<GraphView::OpId>* matched_ops,
                              GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int tile_w = 32;
  const int tile_h = 16;
  const int halo_w = 34;
  const int halo_h = 18;
  const int border_px = 2 * halo_w + 2 * tile_h;  // 100

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, /*kw=*/3, /*kh=*/3, d.dst_slices,
      /*align_header_and_c1=*/false, /*align_dw_rows=*/false);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  FusedSpatialOp operation;
  const std::string w_as = AddConstantOrGlobalVec4Buffer(
      "weights", data_type, packed, cfg.max_constant_bytes,
      cfg.add_max_constant_size_attr, &operation.args_);
  const absl::string_view w_qual =
      (w_as == "__constant") ? "__constant" : "__global const";
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, data_type, &operation);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const QuadOr2x2InteriorCoords coords =
      MakeQuadOr2x2InteriorCoords(m.has_self_skip, wg_y);

  std::string c;
  if (cfg.emit_reqd_wg_size) {
    c += "__attribute__((reqd_work_group_size(16, 8, 1)))\n";
  }
  absl::SubstituteAndAppend(&c, R"(MAIN_FUNCTION($$0) {
  __local Type mid_tile[$0][$1];
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * 16 + lx;
  int base_x = ucl::GetGroupId<0>() * 32;
  int base_y = ucl::GetGroupId<1>() * 16;
)",
                            halo_h, halo_w);

  EmitInteriorPreload(coords, 0, 4, d.src_slices, exact_tile, /*exact_x=*/false,
                      "Type", "  ", &c);
  EmitS1BorderCoords({halo_w, halo_h, tile_h, border_px, "tid", "_4", "  ",
                      /*emit_active=*/true, /*declare_valid=*/true, ""},
                     &c);
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c,
        "  Type in_4_$0 = valid_4 ? args.src_tensor.Read(ix_4, iy_4, $0) : "
        "(Type)(0.0f);\n",
        s);
  }
  absl::SubstituteAndAppend(&c, "  $0 Type* w_all = args.weights.GetPtr();\n",
                            w_qual);
  for (int i = 0; i < d.dst_slices; ++i) {
    if (m.has_self_skip) {
      absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = w_all[$0] + in_0_$0;
  Type acc_01_$0 = w_all[$0] + in_1_$0;
  Type acc_10_$0 = w_all[$0] + in_2_$0;
  Type acc_11_$0 = w_all[$0] + in_3_$0;
)",
                                i);
    } else {
      absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = w_all[$0];
  Type acc_01_$0 = acc_00_$0;
  Type acc_10_$0 = acc_00_$0;
  Type acc_11_$0 = acc_00_$0;
)",
                                i);
    }
  }

  absl::SubstituteAndAppend(&c, R"(  for (int ms = 0; ms < $0; ++ms) {
    $1 Type* w = w_all + $2 + ms * $3;
    {
      Type c1_b = w[0];
)",
                            d.mid_slices, w_qual, l.header_vec4,
                            l.slice_stride);
  for (int it = 0; it < 5; ++it) {
    absl::SubstituteAndAppend(&c, "      Type mv_$0 = c1_b;\n", it);
  }
  for (int s = 0; s < d.src_slices; ++s) {
    const int off = l.c1_w_off + s * 4;
    for (int ch = 0; ch < 4; ++ch) {
      if (s * 4 + ch >= d.c_in) continue;
      absl::SubstituteAndAppend(&c, R"(      {
        Type wc = w[$0];
)",
                                off + ch);
      for (int it = 0; it < 5; ++it) {
        absl::SubstituteAndAppend(&c, "        mv_$0 += wc * in_$0_$1$2;\n", it,
                                  s, kVec4Comps[ch]);
      }
      c += "      }\n";
    }
  }
  for (int it = 0; it < 4; ++it) {
    const std::string mv = absl::StrCat("mv_", it);
    c += EmitActivation(gpu_info, m.relu1_attr, mv, "relu1",
                        cfg.activation_style, "      ");
    if (!exact_tile) {
      absl::SubstituteAndAppend(
          &c, "      $0 = valid_$1 ? $0 : (Type)(0.0f);\n", mv, it);
    }
    absl::SubstituteAndAppend(&c, "      mid_tile[$0][$1] = $2;\n",
                              coords.hy[it], coords.hx[it], mv);
  }
  c += EmitActivation(gpu_info, m.relu1_attr, "mv_4", "relu1",
                      cfg.activation_style, "      ");
  absl::SubstituteAndAppend(
      &c,
      R"(      if (active_4) mid_tile[hy_4][hx_4] = valid_4 ? mv_4 : (Type)(0.0f);
    }
    ucl::SyncThreads<WorkGroup, Local>();
    {
      Type dw_00 = w[$0];
      Type dw_01 = dw_00, dw_10 = dw_00, dw_11 = dw_00;
      Type kp0, kp1, kp2;
)",
      l.dw_rel_off);
  for (int row = 0; row < 4; ++row) {
    absl::SubstituteAndAppend(&c, R"(      {
        __local const Type* rp = &mid_tile[ly * 2 + $0][lx * 2];
        Type m0 = rp[0], m1 = rp[1], m2 = rp[2], m3 = rp[3];
)",
                              row);
    if (row >= 1) {
      c += R"(        dw_10 += m0 * kp0;
        dw_10 += m1 * kp1;
        dw_10 += m2 * kp2;
        dw_11 += m1 * kp0;
        dw_11 += m2 * kp1;
        dw_11 += m3 * kp2;
)";
    }
    if (row < 3) {
      const int wb = l.dw_w_off + row * 3;
      absl::SubstituteAndAppend(&c, R"(        kp0 = w[$0];
        kp1 = w[$1];
        kp2 = w[$2];
        dw_00 += m0 * kp0;
        dw_00 += m1 * kp1;
        dw_00 += m2 * kp2;
        dw_01 += m1 * kp0;
        dw_01 += m2 * kp1;
        dw_01 += m3 * kp2;
)",
                                wb + 0, wb + 1, wb + 2);
    }
    c += "      }\n";
  }
  for (const char* tag : {"00", "01", "10", "11"}) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", tag),
                        "relu2", cfg.activation_style, "      ");
  }
  for (int i = 0; i < d.dst_slices; ++i) {
    const int off = l.c2_rel_off + i * 4;
    for (int ch = 0; ch < 4; ++ch) {
      absl::SubstituteAndAppend(&c, R"(      {
        Type cw = w[$0];
        acc_00_$1 += cw * dw_00$2;
        acc_01_$1 += cw * dw_01$2;
        acc_10_$1 += cw * dw_10$2;
        acc_11_$1 += cw * dw_11$2;
      }
)",
                                off + ch, i, kVec4Comps[ch]);
    }
  }
  absl::SubstituteAndAppend(&c, R"(    }
    if (ms + 1 < $0) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                            d.mid_slices);

  EmitTailWrite2xBlockY(d.dst_slices, /*block_y=*/2, !exact_tile,
                        /*epilogue_skip=*/false, nullptr, &c);

  operation.code_ = FinalizeCodeTypeAliases(c, data_type);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 6: PowerVR CXT Stride-1 Local-Memory MBConv (D4b, E2)
//   WG=(16,8,1), 1x2 vertical blocking -> 16x16 square tile with
//   mid_tile[18][18] (2.59 KB) + double-buffered w_loc[2] (0.48 KB) = 3.07 KB
//   (< 3.2 KB Common Store occupancy cliff) + img_matmul_half2_acc_1x2_2x2h.
// ============================================================================
absl::Status EmitPowerVRCxtS1(const GpuInfo& gpu_info,
                              const MBConvLocalMemoryConfig& cfg,
                              const MatchedMBConv& m,
                              const TensorDescriptor& src_td,
                              const TensorDescriptor& dst_td,
                              std::vector<GraphView::OpId>* matched_ops,
                              GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const bool use_img_matmul = cfg.use_img_matmul;

  const PowerVRCxtMBConvLayout l =
      ComputePowerVRCxtMBConvLayout(d.src_slices, d.mid_slices, d.dst_slices);
  std::vector<float> packed = PackPowerVRCxtMBConvWeights(
      *m.conv1_attr, *m.dw_attr, *m.conv2_attr, use_img_matmul, l);

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int n_px = 2;
  const int tile_w = 16;
  const int tile_h = 16;
  const int halo_w = 18;
  const int halo_h = 18;
  const int border_px = 2 * halo_w + 2 * tile_h;  // 68 <= 128
  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);

  FusedSpatialOp operation;
  AddVec4WeightsBuffer("weights", data_type, packed, MemoryType::kGlobal,
                       /*add_max_constant_size_attr=*/false, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, data_type, &operation);

  std::string c;
  if (cfg.emit_reqd_wg_size) {
    c += "__attribute__((reqd_work_group_size(16, 8, 1)))\n";
  }
  absl::SubstituteAndAppend(&c, R"(MAIN_FUNCTION($$0) {
  __local Type mid_tile[$0][$1];
  __local Type w_loc[2][$2] __attribute__((aligned(16)));
  __global const Type* w_all = args.weights.GetPtr();
  __global const Type* w_sl = w_all + $3;
  event_t ev = async_work_group_copy(w_loc[0], w_sl, $2, 0);
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * 16 + lx;
  int base_x = ucl::GetGroupId<0>() * 16;
  int base_y = ucl::GetGroupId<1>() * 16;
  int sx0 = base_x + lx;
  int sy0 = base_y + ly * 2;
)",
                            halo_h, halo_w, l.slice_stride, l.header_vec4);
  for (int it = 0; it < n_px; ++it) {
    const absl::string_view iy = it == 0 ? "sy0" : "sy0 + 1";
    if (!exact_tile) {
      absl::SubstituteAndAppend(
          &c,
          "  bool valid_$0 = (sx0 < args.interm_w && ($1) < args.interm_h);\n",
          it, iy);
    }
    for (int s = 0; s < d.src_slices; ++s) {
      if (exact_tile) {
        absl::SubstituteAndAppend(
            &c, "  Type in_$0_$1 = args.src_tensor.Read(sx0, $2, $1);\n", it, s,
            iy);
      } else {
        absl::SubstituteAndAppend(
            &c,
            "  Type in_$0_$1 = valid_$0 ? args.src_tensor.Read(sx0, $2, $1) : "
            "(Type)(0.0f);\n",
            it, s, iy);
      }
    }
  }
  EmitS1BorderCoords({halo_w, halo_h, tile_h, border_px, "tid", "_b", "  ",
                      /*emit_active=*/true, /*declare_valid=*/true, ""},
                     &c);
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c,
        "  Type b_$0 = valid_b ? args.src_tensor.Read(ix_b, iy_b, $0) : "
        "(Type)(0.0f);\n",
        s);
  }

  for (int i = 0; i < d.dst_slices; ++i) {
    absl::SubstituteAndAppend(&c, "  Type bias_$0 = w_all[$0];\n", i);
    for (int it = 0; it < n_px; ++it) {
      if (m.has_self_skip) {
        absl::SubstituteAndAppend(
            &c, "  Type acc_$0_$1 = bias_$1 + in_$0_$1;\n", it, i);
      } else {
        absl::SubstituteAndAppend(&c, "  Type acc_$0_$1 = bias_$1;\n", it, i);
      }
    }
  }

  absl::SubstituteAndAppend(&c, R"(  wait_group_events(1, &ev);
  for (int ms = 0; ms < $0; ++ms) {
    int cur = ms & 1;
    int nxt = cur ^ 1;
    event_t ev_next;
    if (ms + 1 < $0) {
      ev_next = async_work_group_copy(w_loc[nxt], w_sl + (ms + 1) * $1, $1, 0);
    }
    __local const Type* w = w_loc[cur];
    Type c1_b = w[0];
)",
                            d.mid_slices, l.slice_stride);
  for (int it = 0; it < n_px; ++it) {
    absl::SubstituteAndAppend(&c, "    Type mv_$0 = c1_b;\n", it);
  }
  for (int s = 0; s < d.src_slices; ++s) {
    for (int it = 0; it < n_px; ++it) {
      c += EmitMatMul4x4PowerVR(absl::StrCat("mv_", it),
                                absl::StrCat("in_", it, "_", s), "w",
                                l.c1_w_off + s * 4, use_img_matmul, "    ");
    }
  }
  for (int it = 0; it < n_px; ++it) {
    const std::string mv = absl::StrCat("mv_", it);
    c += EmitActivation(gpu_info, m.relu1_attr, mv, "relu1",
                        cfg.activation_style);
    if (!exact_tile) {
      absl::SubstituteAndAppend(&c, "    $0 = valid_$1 ? $0 : (Type)(0.0f);\n",
                                mv, it);
    }
    absl::SubstituteAndAppend(&c, "    mid_tile[ly * 2 + $0][lx + 1] = $1;\n",
                              1 + it, mv);
  }
  c += R"(    if (active_b) {
      Type mb = c1_b;
)";
  for (int s = 0; s < d.src_slices; ++s) {
    c += EmitMatMul4x4PowerVR("mb", absl::StrCat("b_", s), "w",
                              l.c1_w_off + s * 4, use_img_matmul, "      ");
  }
  c += EmitActivation(gpu_info, m.relu1_attr, "mb", "relu1",
                      cfg.activation_style);
  absl::SubstituteAndAppend(
      &c, R"(      mid_tile[hy_b][hx_b] = valid_b ? mb : (Type)(0.0f);
    }
    ucl::SyncThreads<WorkGroup, Local>();
    Type dv_0 = w[$0];
    Type dv_1 = dv_0;
    Type kp0, kp1, kp2;
)",
      l.dw_rel_off);
  for (int row = 0; row < 4; ++row) {
    absl::SubstituteAndAppend(&c, R"(    {
      Type t0 = mid_tile[ly * 2 + $0][lx + 0];
      Type t1 = mid_tile[ly * 2 + $0][lx + 1];
      Type t2 = mid_tile[ly * 2 + $0][lx + 2];
)",
                              row);
    if (row >= 1) {
      c += "      dv_1 += t0 * kp0 + t1 * kp1 + t2 * kp2;\n";
    }
    if (row < 3) {
      const int wb = l.dw_w_off + row * 3;
      absl::SubstituteAndAppend(&c, R"(      kp0 = w[$0];
      kp1 = w[$1];
      kp2 = w[$2];
      dv_0 += t0 * kp0 + t1 * kp1 + t2 * kp2;
)",
                                wb + 0, wb + 1, wb + 2);
    }
    c += "    }\n";
  }
  for (int it = 0; it < n_px; ++it) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dv_", it),
                        "relu2", cfg.activation_style);
  }
  for (int i = 0; i < d.dst_slices; ++i) {
    for (int it = 0; it < n_px; ++it) {
      c += EmitMatMul4x4PowerVR(absl::StrCat("acc_", it, "_", i),
                                absl::StrCat("dv_", it), "w",
                                l.c2_rel_off + i * 4, use_img_matmul, "    ");
    }
  }
  absl::SubstituteAndAppend(&c, R"(    if (ms + 1 < $0) {
      wait_group_events(1, &ev_next);
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                            d.mid_slices);

  for (int it = 0; it < n_px; ++it) {
    const absl::string_view iy = it == 0 ? "sy0" : "sy0 + 1";
    if (!exact_tile) {
      absl::SubstituteAndAppend(&c, "  if (valid_$0) {\n", it);
    }
    for (int i = 0; i < d.dst_slices; ++i) {
      absl::SubstituteAndAppend(
          &c, "    args.dst_tensor.Write(acc_$0_$1, sx0, $2, $1);\n", it, i,
          iy);
    }
    if (!exact_tile) c += "  }\n";
  }
  c += "}\n";

  operation.code_ = FinalizeCodeTypeAliases(c, data_type);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 7: Mali Valhall Gen 1/2 Stride-1 Local-Memory MBConv (G57/G77/G78)
//   s_chunk=1 keeps mid_tile well under 16 KB L1 (2.69 KB for dst_slices>=2
//   with WG=(8,8,1), 4.99 KB for dst_slices==1 with WG=(16,8,1)).
//   Scoped interior reads + split 2x2 Stage 1 groups -> priv=0B.
// ============================================================================
absl::Status EmitMaliValhallGen2S1(const GpuInfo& gpu_info,
                                   const MBConvLocalMemoryConfig& cfg,
                                   const MatchedMBConv& m,
                                   const TensorDescriptor& src_td,
                                   const TensorDescriptor& dst_td,
                                   std::vector<GraphView::OpId>* matched_ops,
                                   GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int block_y = cfg.block_y;
  const int s_chunk = cfg.s_chunk;
  const bool split_s1 = (d.dst_slices >= 2);
  const bool single_pass = (s_chunk == d.mid_slices);
  const int tile_w = wg_x * 2;
  const int tile_h = wg_y * block_y;
  const int halo_w = tile_w + 2;  // even -> 16B aligned rows
  const int halo_h = tile_h + 2;
  const int wg_threads = wg_x * wg_y;
  const int border_px = 2 * halo_w + 2 * tile_h;
  const int border_iters = DivideRoundUp(border_px, wg_threads);

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, /*kw=*/3, /*kh=*/3, d.dst_slices,
      /*align_header_and_c1=*/true, /*align_dw_rows=*/true);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("weights", packed, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, DataType::kFloat16, &operation);
  operation.args_.AddInt("mid_slices", d.mid_slices);
  operation.args_.AddInt("s_chunk", s_chunk);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const QuadOr2x2InteriorCoords coords =
      MakeQuadOr2x2InteriorCoords(/*use_2x2=*/true, wg_y);

  std::string c;
  absl::SubstituteAndAppend(
      &c, R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
  __local half4 mid_tile[$2][$3][$4] __attribute__((aligned(16)));
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * $0 + lx;
  int base_x = ucl::GetGroupId<0>() * $5;
  int base_y = ucl::GetGroupId<1>() * $6;
  __global const half4* w_all = args.weights.GetPtr();
)",
      wg_x, wg_y, s_chunk, halo_h, halo_w, tile_w, tile_h);
  for (int i = 0; i < d.dst_slices; ++i) {
    absl::SubstituteAndAppend(&c, R"(  half4 acc_00_$0 = w_all[$0];
  half4 acc_01_$0 = acc_00_$0;
  half4 acc_10_$0 = acc_00_$0;
  half4 acc_11_$0 = acc_00_$0;
)",
                              i);
  }

  if (single_pass) {
    c += R"(  {
    const int ms_base = 0;
)";
  } else {
    absl::SubstituteAndAppend(
        &c,
        "  for (int ms_base = 0; ms_base < args.mid_slices; ms_base += $0) {\n",
        s_chunk);
  }

  // Stage 1a: Scoped interior pixels.
  const int s1_groups = split_s1 ? 2 : 1;
  const int s1_per_grp = split_s1 ? 2 : 4;
  for (int grp = 0; grp < s1_groups; ++grp) {
    const int it_start = grp * s1_per_grp;
    const int it_end = it_start + s1_per_grp;
    c += "    {\n";
    EmitInteriorPreload(coords, it_start, it_end, d.src_slices, exact_tile,
                        /*exact_x=*/false, "half4", "      ", &c);
    if (m.has_self_skip && single_pass) {
      for (int i = 0; i < d.dst_slices; ++i) {
        for (int it = it_start; it < it_end; ++it) {
          absl::SubstituteAndAppend(&c, "      acc_$0$1_$2 += in_$3_$2;\n",
                                    it >> 1, it & 1, i, it);
        }
      }
    }
    absl::SubstituteAndAppend(
        &c, R"(      for (int cs = 0; cs < args.s_chunk; ++cs) {
        __global const half4* w = w_all + $0 + (ms_base + cs) * $1;
        half4 c1_b = w[0];
)",
        l.header_vec4, l.slice_stride);
    std::vector<std::string> mv_names;
    std::vector<std::string> in_prefixes;
    for (int it = it_start; it < it_end; ++it) {
      absl::SubstituteAndAppend(&c, "        half4 mv_$0 = c1_b;\n", it);
      mv_names.push_back(absl::StrCat("mv_", it));
      in_prefixes.push_back(absl::StrCat("in_", it, "_"));
    }
    EmitMaliInt4MultiPixelConv1(d.c_in, d.src_slices, l.c1_w_off, mv_names,
                                in_prefixes, "        ", &c);
    for (int it = it_start; it < it_end; ++it) {
      const std::string mv = absl::StrCat("mv_", it);
      c += EmitActivation(gpu_info, m.relu1_attr, mv, "relu1",
                          cfg.activation_style);
      if (!exact_tile) {
        absl::SubstituteAndAppend(
            &c, "        $0 = valid_$1 ? $0 : (half4)(0.0f);\n", mv, it);
      }
      absl::SubstituteAndAppend(&c, "        mid_tile[cs][$0][$1] = $2;\n",
                                coords.hy[it], coords.hx[it], mv);
    }
    c += R"(      }
    }
)";
  }

  // Stage 1b: Deferred border pixels.
  for (int bi = 0; bi < border_iters; ++bi) {
    const bool always_active = ((bi + 1) * wg_threads <= border_px);
    absl::SubstituteAndAppend(&c, R"(    {
      int bt = tid + $0;
)",
                              bi * wg_threads);
    if (!always_active) {
      absl::SubstituteAndAppend(&c, "      if (bt < $0) {\n", border_px);
    }
    EmitS1BorderCoords({halo_w, halo_h, tile_h, border_px, "bt", "", "      ",
                        /*emit_active=*/false, /*declare_valid=*/true, ""},
                       &c);
    c += "      if (valid) {\n";
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(
          &c, "        half4 b_$0 = args.src_tensor.Read(ix, iy, $0);\n", s);
    }
    absl::SubstituteAndAppend(
        &c, R"(        for (int cs = 0; cs < args.s_chunk; ++cs) {
          __global const half4* w = w_all + $0 + (ms_base + cs) * $1;
          half4 mv = w[0];
)",
        l.header_vec4, l.slice_stride);
    EmitMaliInt4SinglePixelConv1(d.c_in, d.src_slices, l.c1_w_off, "mv", "b_",
                                 "          ", &c);
    c += EmitActivation(gpu_info, m.relu1_attr, "mv", "relu1",
                        cfg.activation_style);
    c += R"(          mid_tile[cs][hy][hx] = mv;
        }
      } else {
        for (int cs = 0; cs < args.s_chunk; ++cs) {
          mid_tile[cs][hy][hx] = (half4)(0.0f);
        }
      }
)";
    if (!always_active) {
      c += "      }\n";
    }
    c += "    }\n";
  }

  c += "    ucl::SyncThreads<WorkGroup, Local>();\n";

  // Stage 2: 2x2 DW3x3 + ReLU2 + Conv2 with 128-bit int4 loads.
  absl::SubstituteAndAppend(&c,
                            R"(    for (int cs = 0; cs < args.s_chunk; ++cs) {
      __global const half4* w = w_all + $0 + (ms_base + cs) * $1;
)",
                            l.header_vec4, l.slice_stride);
  EmitMaliNonRollingDw3x3S1(l, "cs", &c);
  for (const char* tag : {"00", "01", "10", "11"}) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", tag),
                        "relu2", cfg.activation_style);
  }
  EmitMaliInt4Conv2Block(d.dst_slices, l.c2_rel_off, /*block_y=*/2, "      ",
                         &c);
  c += "    }\n";

  if (!single_pass) {
    absl::SubstituteAndAppend(&c, R"(    if (ms_base + $0 < $1) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
)",
                              s_chunk, d.mid_slices);
  }
  c += "  }\n";

  // Write outputs (+ self skip if not already accumulated).
  EmitTailWrite2xBlockY(d.dst_slices, /*block_y=*/2, !exact_tile,
                        /*epilogue_skip=*/m.has_self_skip && !single_pass,
                        nullptr, &c);

  operation.code_ = std::move(c);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 8: Mali Valhall Gen 4 / V5 Single-Pass Stride-1 MBConv (D4b)
//   WG=(16,6,1), block=(2,2), s_chunk=mid_slices<=8:
//   mid_tile[8][14][34] = 30.46 KB <= 32 KB -> 1 barrier total, scoped Stage 1
//   kills all in_0..4 regs before SyncThreads, kClRegisterAllocation64.
// ============================================================================
absl::Status EmitMaliValhallGen4SinglePassS1(
    const GpuInfo& gpu_info, const MBConvLocalMemoryConfig& cfg,
    const MatchedMBConv& m, const TensorDescriptor& src_td,
    const TensorDescriptor& dst_td, std::vector<GraphView::OpId>* matched_ops,
    GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);

  const int wg_x = cfg.wg_x;              // 16
  const int wg_y = cfg.wg_y;              // 6
  const int block_y = cfg.block_y;        // 2
  const int s_chunk = cfg.s_chunk;        // mid_slices
  const int tile_w = wg_x * 2;            // 32
  const int tile_h = wg_y * block_y;      // 12
  const int halo_w = tile_w + 2;          // 34
  const int halo_h = tile_h + 2;          // 14
  const int border_px = 68 + 2 * tile_h;  // 92 <= 96

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, /*kw=*/3, /*kh=*/3, d.dst_slices,
      /*align_header_and_c1=*/true, /*align_dw_rows=*/true);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("weights", packed, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, DataType::kFloat16, &operation);
  operation.args_.AddInt("mid_slices", d.mid_slices);

  const bool exact_x = (d.dst_shape.w % tile_w == 0);
  const bool exact_y = (d.dst_shape.h % tile_h == 0);
  const bool exact_tile = exact_x && exact_y;
  const QuadOr2x2InteriorCoords coords =
      MakeQuadOr2x2InteriorCoords(/*use_2x2=*/false, wg_y);

  std::string c;
  absl::SubstituteAndAppend(
      &c, R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
  __local half4 mid_tile[$2][$3][$4] __attribute__((aligned(16)));
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int base_x = ucl::GetGroupId<0>() * $5;
  int base_y = ucl::GetGroupId<1>() * $6;
  __global const half4* w_all = args.weights.GetPtr();
  {
    int tid = ly * $0 + lx;
)",
      wg_x, wg_y, s_chunk, halo_h, halo_w, tile_w, tile_h);

  // Scoped Stage 1: 4 interior + 1 border pixel (92 <= 96 threads) with 5x
  // Conv1 weight reuse; all in_0..4 and border regs die before SyncThreads.
  EmitInteriorPreload(coords, 0, 4, d.src_slices, exact_tile, exact_x, "half4",
                      "    ", &c);
  EmitS1BorderCoords({halo_w, halo_h, tile_h, border_px, "tid", "_4", "    ",
                      /*emit_active=*/true, /*declare_valid=*/true, ""},
                     &c);
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(&c, "    half4 in_4_$0 = (half4)(0.0f);\n", s);
  }
  c += "    if (valid_4) {\n";
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c, "      in_4_$0 = args.src_tensor.Read(ix_4, iy_4, $0);\n", s);
  }
  absl::SubstituteAndAppend(&c, R"(    }
    for (int cs = 0; cs < args.mid_slices; ++cs) {
      __global const half4* w = w_all + $0 + cs * $1;
      half4 mv_0 = w[0], mv_1 = mv_0, mv_2 = mv_0, mv_3 = mv_0, mv_4 = mv_0;
)",
                            l.header_vec4, l.slice_stride);
  const std::string mv5[5] = {"mv_0", "mv_1", "mv_2", "mv_3", "mv_4"};
  const std::string in5[5] = {"in_0_", "in_1_", "in_2_", "in_3_", "in_4_"};
  EmitMaliInt4MultiPixelConv1(d.c_in, d.src_slices, l.c1_w_off, mv5, in5,
                              "      ", &c);
  for (int it = 0; it < 4; ++it) {
    const std::string mv = absl::StrCat("mv_", it);
    c += EmitActivation(gpu_info, m.relu1_attr, mv, "relu1",
                        cfg.activation_style);
    if (!exact_tile) {
      absl::SubstituteAndAppend(
          &c, "      $0 = valid_$1 ? $0 : (half4)(0.0f);\n", mv, it);
    }
    absl::SubstituteAndAppend(&c, "      mid_tile[cs][$0][$1] = $2;\n",
                              coords.hy[it], coords.hx[it], mv);
  }
  c += EmitActivation(gpu_info, m.relu1_attr, "mv_4", "relu1",
                      cfg.activation_style);
  c +=
      R"(      if (active_4) mid_tile[cs][hy_4][hx_4] = valid_4 ? mv_4 : (half4)(0.0f);
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
)";

  // Stage 2: 2x2 DW3x3 (int4 lmem + rolling int4 weights) + Conv2.
  absl::SubstituteAndAppend(&c, R"(  half4 acc_00_0 = w_all[0];
  half4 acc_01_0 = acc_00_0, acc_10_0 = acc_00_0, acc_11_0 = acc_00_0;
  for (int cs = 0; cs < args.mid_slices; ++cs) {
    __global const half4* w = w_all + $0 + cs * $1;
)",
                            l.header_vec4, l.slice_stride);
  EmitMaliRollingDw3x3S1(l, "cs", /*block_y=*/2, /*use_int4_w=*/true,
                         /*use_int4_dw=*/true, /*compact_dw_init=*/true, "    ",
                         &c);
  for (const char* tag : {"00", "01", "10", "11"}) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", tag),
                        "relu2", cfg.activation_style);
  }
  EmitMaliInt4Conv2Block(/*dst_slices=*/1, l.c2_rel_off, /*block_y=*/2, "    ",
                         &c);
  c += "  }\n";

  c += R"(  int DST_X0 = base_x + lx * 2;
  int DST_Y0 = base_y + ly * 2;
)";
  for (int by = 0; by < 2; ++by) {
    const std::string ye =
        (by == 0) ? "DST_Y0" : absl::StrCat("(DST_Y0 + ", by, ")");
    if (!exact_y) {
      absl::SubstituteAndAppend(&c, "  if ($0 < args.dst_tensor.Height()) {\n",
                                ye);
    }
    for (int bx = 0; bx < 2; ++bx) {
      const std::string xe =
          (bx == 0) ? "DST_X0" : absl::StrCat("(DST_X0 + ", bx, ")");
      if (!exact_x) {
        absl::SubstituteAndAppend(
            &c, "    if ($0 < args.dst_tensor.Width()) {\n", xe);
      }
      absl::SubstituteAndAppend(
          &c, "    args.dst_tensor.Write(acc_$0$1_0, $2, $3, 0);\n", by, bx, xe,
          ye);
      if (!exact_x) {
        c += "    }\n";
      }
    }
    if (!exact_y) {
      c += "  }\n";
    }
  }
  c += "}\n";

  operation.code_ = std::move(c);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 9: Mali Stride-1 2x2 / 2x1 Register-Blocked Local-Memory MBConv
//   Covers Valhall Gen 3 (b4_info + rolling kp + reg_alloc=64), Valhall Gen 4 /
//   V5 E2 (rolling kp + NO reg_alloc=64), Mali-G2 (compact layout + unroll_cs),
//   and Mali resize fallback when resize wasn't commuted.
// ============================================================================
absl::Status EmitMali2x2LocalS1(const GpuInfo& gpu_info,
                                const MBConvLocalMemoryConfig& cfg,
                                const MatchedMBConv& m,
                                const TensorDescriptor& src_td,
                                const TensorDescriptor& dst_td,
                                std::vector<GraphView::OpId>* matched_ops,
                                GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);

  const int wg_x = cfg.wg_x;
  const int block_y = cfg.block_y;
  const int wg_y = cfg.wg_y;
  const int s_chunk = cfg.s_chunk;
  const int tile_w = wg_x * 2;              // 32
  const int tile_h = wg_y * block_y;        // 16
  const int halo_w = tile_w + 2;            // 34 (even -> 16B aligned rows)
  const int halo_h = tile_h + 2;            // 18
  const int wg_threads = wg_x * wg_y;       // 128 or 256
  const int halo_pixels = halo_w * halo_h;  // 612
  const int halo_iters = DivideRoundUp(halo_pixels, wg_threads);  // 5 or 3

  const bool use_coalesced_5 = (block_y == 2 && m.resize_attr == nullptr);
  const bool defer_border_valhall = cfg.defer_border;
  const bool use_int4_dw = cfg.use_int4_dw_weights;
  const bool use_int4_w = cfg.use_int4_weight_loads;
  const bool unroll_cs = cfg.unroll_cs;

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, /*kw=*/3, /*kh=*/3, d.dst_slices,
      /*align_header_and_c1=*/!cfg.use_compact_layout,
      /*align_dw_rows=*/use_int4_dw);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("weights", packed, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, DataType::kFloat16, &operation);
  RegisterResizeScaleArgs(m, &operation);

  const bool need_write_check =
      (d.dst_shape.w % tile_w != 0) || (d.dst_shape.h % tile_h != 0);
  const bool exact_x = (d.dst_shape.w % tile_w == 0);
  const bool exact_tile = !need_write_check;
  const int border_px_5 = 68 + 2 * tile_h;  // 100
  const QuadOr2x2InteriorCoords coords =
      MakeQuadOr2x2InteriorCoords(m.has_self_skip, wg_y);

  std::string c;
  absl::SubstituteAndAppend(
      &c, R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
  __local half4 mid_tile[$2][$3][$4] __attribute__((aligned(16)));
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * $0 + lx;
  int base_x = ucl::GetGroupId<0>() * $5;
  int base_y = ucl::GetGroupId<1>() * $6;
)",
      wg_x, wg_y, s_chunk, halo_h, halo_w, tile_w, tile_h);

  if (use_coalesced_5) {
    EmitInteriorPreload(coords, 0, 4, d.src_slices, exact_tile, exact_x,
                        "half4", "  ", &c);
    if (!defer_border_valhall) {
      const absl::string_view bind = cfg.pack_b4_info ? "    " : "  ";
      if (cfg.pack_b4_info) {
        c += "  int b4_info;\n";
        for (int s = 0; s < d.src_slices; ++s) {
          absl::SubstituteAndAppend(&c, "  half4 in_4_$0 = (half4)(0.0f);\n",
                                    s);
        }
        c += "  {\n";
      }
      EmitS1BorderCoords(
          {halo_w, halo_h, tile_h, border_px_5, "tid", "_4", bind,
           /*emit_active=*/true, /*declare_valid=*/true, ""},
          &c);
      if (cfg.pack_b4_info) {
        c += "    b4_info = (active_4 ? 4096 : 0) | (valid_4 ? 8192 : 0) | "
             "(hy_4 << 6) | hx_4;\n";
      } else {
        for (int s = 0; s < d.src_slices; ++s) {
          absl::SubstituteAndAppend(&c, "  half4 in_4_$0 = (half4)(0.0f);\n",
                                    s);
        }
      }
      absl::SubstituteAndAppend(&c, "$0if (valid_4) {\n", bind);
      for (int s = 0; s < d.src_slices; ++s) {
        absl::SubstituteAndAppend(
            &c, "$0  in_4_$1 = args.src_tensor.Read(ix_4, iy_4, $1);\n", bind,
            s);
      }
      absl::SubstituteAndAppend(&c, "$0}\n", bind);
      if (cfg.pack_b4_info) {
        c += "  }\n";
      }
    }
  } else {
    EmitMaliFlatHaloPreload(halo_iters, wg_threads, halo_pixels, halo_w,
                            d.src_slices, "base_x", "base_y",
                            /*minus_one=*/true, m.resize_attr, &c);
  }

  c += "  __global const half4* w_all = args.weights.GetPtr();\n";
  for (int i = 0; i < d.dst_slices; ++i) {
    if (use_coalesced_5 && m.has_self_skip) {
      absl::SubstituteAndAppend(&c, R"(  half4 acc_00_$0 = w_all[$0] + in_0_$0;
  half4 acc_01_$0 = w_all[$0] + in_1_$0;
  half4 acc_10_$0 = w_all[$0] + in_2_$0;
  half4 acc_11_$0 = w_all[$0] + in_3_$0;
)",
                                i);
    } else {
      absl::SubstituteAndAppend(&c, R"(  half4 acc_00_$0 = w_all[$0];
  half4 acc_01_$0 = acc_00_$0;
)",
                                i);
      if (block_y == 2) {
        absl::SubstituteAndAppend(&c, R"(  half4 acc_10_$0 = acc_00_$0;
  half4 acc_11_$0 = acc_00_$0;
)",
                                  i);
      }
    }
  }

  const std::string ms_bound = cfg.runtime_loop_bounds
                                   ? "args.mid_slices"
                                   : std::to_string(d.mid_slices);
  const std::string sc_bound =
      cfg.runtime_loop_bounds ? "args.s_chunk" : std::to_string(s_chunk);
  if (cfg.runtime_loop_bounds) {
    operation.args_.AddInt("mid_slices", d.mid_slices);
    operation.args_.AddInt("s_chunk", s_chunk);
  }
  const int cs_iters = unroll_cs ? s_chunk : 1;
  absl::SubstituteAndAppend(
      &c, "  for (int ms_base = 0; ms_base < $0; ms_base += $1) {\n", ms_bound,
      s_chunk);

  // Stage 1: Conv1 for s_chunk slices.
  if (!unroll_cs) {
    absl::SubstituteAndAppend(&c, "    for (int cs = 0; cs < $0; ++cs) {\n",
                              sc_bound);
  }
  const int preload_iters =
      (use_int4_w && defer_border_valhall) ? 4 : halo_iters;
  std::vector<std::string> mv_names;
  std::vector<std::string> in_prefixes;
  mv_names.reserve(preload_iters);
  in_prefixes.reserve(preload_iters);
  for (int it = 0; it < preload_iters; ++it) {
    mv_names.push_back(absl::StrCat("mv_", it));
    in_prefixes.push_back(absl::StrCat("in_", it, "_"));
  }
  const ActivationStyle s1_act_style = (use_coalesced_5 && use_int4_w)
                                           ? cfg.activation_style
                                           : ActivationStyle::kHalf4;
  for (int cs_i = 0; cs_i < cs_iters; ++cs_i) {
    const std::string cs_e = unroll_cs ? std::to_string(cs_i) : "cs";
    if (unroll_cs) c += "    {\n";
    absl::SubstituteAndAppend(
        &c, R"(      __global const half4* w = w_all + $0 + (ms_base + $1) * $2;
      half4 c1_b = w[0];
)",
        l.header_vec4, cs_e, l.slice_stride);
    for (int it = 0; it < preload_iters; ++it) {
      absl::SubstituteAndAppend(&c, "      half4 mv_$0 = c1_b;\n", it);
    }
    if (use_int4_w) {
      EmitMaliInt4MultiPixelConv1(d.c_in, d.src_slices, l.c1_w_off, mv_names,
                                  in_prefixes, "      ", &c);
    } else {
      EmitMaliScalarW4Conv1(d.c_in, d.src_slices, l.c1_w_off, mv_names,
                            in_prefixes, "      ", &c);
    }
    if (use_coalesced_5) {
      for (int it = 0; it < 4; ++it) {
        const std::string mv = absl::StrCat("mv_", it);
        c += EmitActivation(gpu_info, m.relu1_attr, mv, "relu1", s1_act_style);
        if (!exact_tile) {
          absl::SubstituteAndAppend(
              &c, "      $0 = valid_$1 ? $0 : (half4)(0.0f);\n", mv, it);
        }
        absl::SubstituteAndAppend(&c, "      mid_tile[$0][$1][$2] = $3;\n",
                                  cs_e, coords.hy[it], coords.hx[it], mv);
      }
      if (!defer_border_valhall) {
        c += EmitActivation(gpu_info, m.relu1_attr, "mv_4", "relu1",
                            s1_act_style);
        if (cfg.pack_b4_info) {
          absl::SubstituteAndAppend(
              &c,
              "      if (b4_info & 4096) mid_tile[$0][(b4_info >> 6) & "
              "63][b4_info & 63] = (b4_info & 8192) ? mv_4 : (half4)(0.0f);\n",
              cs_e);
        } else {
          absl::SubstituteAndAppend(
              &c,
              "      if (active_4) mid_tile[$0][hy_4][hx_4] = valid_4 ? mv_4 : "
              "(half4)(0.0f);\n",
              cs_e);
        }
      }
    } else {
      EmitMaliFlatHaloActStore(gpu_info, m.relu1_attr, s1_act_style, halo_iters,
                               wg_threads, halo_pixels, cs_e, &c);
    }
    c += "    }\n";
  }
  if (defer_border_valhall) {
    absl::SubstituteAndAppend(&c, "    if (tid < $0) {\n", border_px_5);
    EmitS1BorderCoords(
        {halo_w, halo_h, tile_h, border_px_5, "tid", "_4", "      ",
         /*emit_active=*/false, /*declare_valid=*/true, ""},
        &c);
    c += "      if (valid_4) {\n";
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(
          &c, "        half4 b_$0 = args.src_tensor.Read(ix_4, iy_4, $0);\n",
          s);
    }
    absl::SubstituteAndAppend(&c, R"(        for (int cs = 0; cs < $0; ++cs) {
          __global const half4* w = w_all + $1 + (ms_base + cs) * $2;
          half4 mv = w[0];
)",
                              sc_bound, l.header_vec4, l.slice_stride);
    EmitMaliInt4SinglePixelConv1(d.c_in, d.src_slices, l.c1_w_off, "mv", "b_",
                                 "          ", &c);
    c += EmitActivation(gpu_info, m.relu1_attr, "mv", "relu1",
                        cfg.activation_style);
    absl::SubstituteAndAppend(&c, R"(          mid_tile[cs][hy_4][hx_4] = mv;
        }
      } else {
        for (int cs = 0; cs < $0; ++cs) {
          mid_tile[cs][hy_4][hx_4] = (half4)(0.0f);
        }
      }
    }
)",
                              sc_bound);
  }

  c += "    ucl::SyncThreads<WorkGroup, Local>();\n";

  // Stage 2: 2x{block_y} DW3x3 + ReLU2 + Conv2 for s_chunk slices.
  if (!unroll_cs) {
    absl::SubstituteAndAppend(&c, "    for (int cs = 0; cs < $0; ++cs) {\n",
                              sc_bound);
  }
  for (int cs_i = 0; cs_i < cs_iters; ++cs_i) {
    const std::string cs_e = unroll_cs ? std::to_string(cs_i) : "cs";
    if (unroll_cs) c += "    {\n";
    absl::SubstituteAndAppend(
        &c,
        "      __global const half4* w = w_all + $0 + (ms_base + $1) * $2;\n",
        l.header_vec4, cs_e, l.slice_stride);
    if (!cfg.use_rolling_kp_dw) {
      EmitMaliNonRollingDw3x3S1(l, cs_e, &c);
    } else {
      EmitMaliRollingDw3x3S1(l, cs_e, block_y, use_int4_w, use_int4_dw,
                             /*compact_dw_init=*/false, "      ", &c);
    }
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_00", "relu2",
                        cfg.activation_style);
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_01", "relu2",
                        cfg.activation_style);
    if (block_y == 2) {
      c += EmitActivation(gpu_info, m.relu2_attr, "dw_10", "relu2",
                          cfg.activation_style);
      c += EmitActivation(gpu_info, m.relu2_attr, "dw_11", "relu2",
                          cfg.activation_style);
    }
    if (use_int4_w) {
      EmitMaliInt4Conv2Block(d.dst_slices, l.c2_rel_off, block_y, "      ", &c);
    } else {
      for (int i = 0; i < d.dst_slices; ++i) {
        const int off = l.c2_rel_off + i * 4;
        absl::SubstituteAndAppend(&c, R"(      {
        half4 cw0 = w[$0];
        half4 cw1 = w[$1];
        half4 cw2 = w[$2];
        half4 cw3 = w[$3];
        acc_00_$4 += dw_00.x * cw0 + dw_00.y * cw1 + dw_00.z * cw2 + dw_00.w * cw3;
        acc_01_$4 += dw_01.x * cw0 + dw_01.y * cw1 + dw_01.z * cw2 + dw_01.w * cw3;
)",
                                  off + 0, off + 1, off + 2, off + 3, i);
        if (block_y == 2) {
          absl::SubstituteAndAppend(
              &c,
              R"(        acc_10_$0 += dw_10.x * cw0 + dw_10.y * cw1 + dw_10.z * cw2 + dw_10.w * cw3;
        acc_11_$0 += dw_11.x * cw0 + dw_11.y * cw1 + dw_11.z * cw2 + dw_11.w * cw3;
)",
              i);
        }
        c += "      }\n";
      }
    }
    c += "    }\n";
  }

  absl::SubstituteAndAppend(&c, R"(    if (ms_base + $0 < $1) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                            s_chunk, d.mid_slices);

  // Write output pixels (+ optional self skip add).
  EmitTailWrite2xBlockY(d.dst_slices, block_y, need_write_check,
                        /*epilogue_skip=*/m.has_self_skip && !use_coalesced_5,
                        m.resize_attr, &c);

  operation.code_ = std::move(c);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(wg_x, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 8: Mali G1/G2 FP16 Wave Matrix (arm_simd16_mmul8x4x8) MBConv
//   Uses cl_arm_matrix_multiply for Conv1 & Conv2 (e.g. wider c_in/c_out
//   blocks with c_mid % 16 == 0 and c_out <= 16).
// ============================================================================
absl::Status EmitMaliG2WaveMatrix(const GpuInfo& gpu_info,
                                  const MBConvLocalMemoryConfig& cfg,
                                  const MatchedMBConv& m,
                                  const TensorDescriptor& src_td,
                                  const TensorDescriptor& dst_td,
                                  std::vector<GraphView::OpId>* matched_ops,
                                  GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const OHWI& dw_w_shape = m.dw_attr->GetWeightsShape();

  const int src_pairs = DivideRoundUp(d.src_slices, 2);
  const int mid_groups16 = d.c_mid / 16;

  const int x_blocks_in = 2;
  const int halo_w = x_blocks_in * 8;
  const int halo_h = 16;
  const int y_rows_in = 2;
  const int wg_y = halo_h / y_rows_in;  // 8
  const int tile_w = halo_w - d.kw + 1;
  const int tile_h = halo_h - d.kh + 1;
  const int y_rows_out = 2;
  const int active_sg_y = DivideRoundUp(tile_h, y_rows_out);
  const int x_blocks_out = DivideRoundUp(tile_w, 8);

  const auto& c1_w = GetFloatWeights(*m.conv1_attr);
  const auto& dw_w = GetFloatWeights(*m.dw_attr);
  const auto& c2_w = GetFloatWeights(*m.conv2_attr);

  std::vector<float> c1_packed;
  c1_packed.reserve(mid_groups16 * src_pairs * 128);
  for (int mg = 0; mg < mid_groups16; ++mg) {
    for (int p = 0; p < src_pairs; ++p) {
      PackWaveMatrixBlock8x16(c1_w, p * 8, mg * 16, &c1_packed);
    }
  }

  std::vector<float> c2_packed;
  c2_packed.reserve(mid_groups16 * 2 * 128);
  for (int mp = 0; mp < mid_groups16 * 2; ++mp) {
    PackWaveMatrixBlock8x16(c2_w, mp * 8, 0, &c2_packed);
  }

  const int dw_stride = 1 + d.kh * d.kw;
  const float* dw_b = m.dw_attr->bias.Data();
  const int dw_b_n = static_cast<int>(m.dw_attr->bias.size());
  const float* dw_w_data = dw_w.Data();
  std::vector<float> dw_packed(d.mid_slices * dw_stride * 4, 0.0f);
  for (int ms = 0; ms < d.mid_slices; ++ms) {
    int off = ms * dw_stride;
    for (int lane = 0; lane < 4; ++lane) {
      int ch = ms * 4 + lane;
      if (ch < dw_b_n) {
        dw_packed[off * 4 + lane] = dw_b[ch];
      }
    }
    off += 1;
    for (int ky = 0; ky < d.kh; ++ky) {
      for (int kx = 0; kx < d.kw; ++kx) {
        for (int lane = 0; lane < 4; ++lane) {
          int ch = ms * 4 + lane;
          if (ch < d.c_mid) {
            dw_packed[off * 4 + lane] =
                dw_w_data[dw_w_shape.LinearIndex({0, ky, kx, ch})];
          }
        }
        off += 1;
      }
    }
  }

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("c1_weights", c1_packed, &operation.args_);
  AddF16GlobalWeightsBuffer("c2_weights", c2_packed, &operation.args_);
  AddF16GlobalWeightsBuffer("dw_weights", dw_packed, &operation.args_);
  AddPaddedBiasTensor(gpu_info, "c1_biases", DataType::kFloat16,
                      m.conv1_attr->bias, d.c_mid, &operation.args_);
  AddPaddedBiasTensor(gpu_info, "c2_biases", DataType::kFloat16,
                      m.conv2_attr->bias, d.c_out, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, DataType::kFloat16, &operation);
  RegisterResizeScaleArgs(m, &operation);

  const Resize2DAttributes* resize_attr = m.resize_attr;
  auto emit_load_src_pixel = [&](const std::string& ix, const std::string& iy,
                                 const std::string& s_expr,
                                 const std::string& dst_var) {
    if (resize_attr != nullptr) {
      return GetResize2dCode(*resize_attr, "src_tensor", ix, iy, s_expr,
                             dst_var);
    }
    return absl::Substitute("    $0 = args.src_tensor.Read($1, $2, $3);\n",
                            dst_var, ix, iy, s_expr);
  };

  std::string c;
  absl::SubstituteAndAppend(&c, R"(
half4 arm_simd16_mmul8x4x8(half2 a, half2 b, half4 acc) {
  acc.xy = arm_matrix_multiply_af0(a, b, acc.xy);
  acc.zw = arm_matrix_multiply_af1(a, b, acc.zw);
  return acc;
}
__attribute__((reqd_work_group_size(16, $0, 1)))
MAIN_FUNCTION($$0) {
  __local half4 mid_tile[4][$1][$2];
  int lane = ucl::GetLocalId<0>();
  int sg_y = ucl::GetLocalId<1>();
  int slices_sub_id = lane & 1;
  int x_sub_id = lane >> 1;
  int cs_out = lane & 3;
  int hx_pair = (lane >> 2) * 2;
  int halo_base_x = ucl::GetGroupId<0>() * $3 - $4;
  int halo_base_y = ucl::GetGroupId<1>() * $5 - $6;
)",
                            wg_y, halo_h, halo_w, tile_w * d.sx, d.px,
                            tile_h * d.sy, d.py);

  // Preload input halo pixels for subgroup's y_rows_in rows into registers.
  for (int xb = 0; xb < x_blocks_in; ++xb) {
    absl::SubstituteAndAppend(&c,
                              R"(  int ix_in_$0 = halo_base_x + $1 + x_sub_id;
  bool valid_x_$0 = (ix_in_$0 >= 0 && ix_in_$0 < args.interm_w);
)",
                              xb, xb * 8);
  }
  for (int ry = 0; ry < y_rows_in; ++ry) {
    absl::SubstituteAndAppend(&c, R"(  int hy_$0 = sg_y * $1 + $0;
  int iy_$0 = halo_base_y + hy_$0;
  bool in_y_$0 = (iy_$0 >= 0 && iy_$0 < args.interm_h);
)",
                              ry, y_rows_in);
    for (int p = 0; p < src_pairs; ++p) {
      const std::string s_expr =
          (d.src_slices % 2 != 0 && p == src_pairs - 1)
              ? absl::StrCat("min(", p * 2,
                             " + slices_sub_id, args.src_tensor.Slices() - 1)")
              : absl::StrCat(p * 2, " + slices_sub_id");
      for (int xb = 0; xb < x_blocks_in; ++xb) {
        std::string v;
        absl::SubstituteAndAppend(&v, "s_y$0_p$1_x$2", ry, p, xb);
        absl::SubstituteAndAppend(&c, R"(  half4 $0 = (half4)(0.0f);
  if (in_y_$1 && valid_x_$2) {
)",
                                  v, ry, xb);
        c += emit_load_src_pixel(absl::StrCat("ix_in_", xb),
                                 absl::StrCat("iy_", ry), s_expr, v);
        if (d.src_slices % 2 != 0 && p == src_pairs - 1) {
          absl::SubstituteAndAppend(
              &c,
              "    if ($0 + slices_sub_id >= args.src_tensor.Slices()) $1 = "
              "(half4)(0.0f);\n",
              p * 2, v);
        }
        c += "  }\n";
      }
    }
  }

  for (int ry = 0; ry < y_rows_out; ++ry) {
    for (int xb = 0; xb < x_blocks_out; ++xb) {
      absl::SubstituteAndAppend(&c, R"(  half4 acc_y$0_w$1_s0 = (half4)(0.0f);
  half4 acc_y$0_w$1_s1 = (half4)(0.0f);
)",
                                ry, xb);
    }
  }

  c +=
      R"(  __global half8* c1_w_base = (__global half8*)(args.c1_weights.GetPtr());
  __global half8* c2_w_base = (__global half8*)(args.c2_weights.GetPtr());
  __global half4* dw_w_base = (__global half4*)(args.dw_weights.GetPtr());
)";

  for (int xb = 0; xb < x_blocks_out; ++xb) {
    absl::SubstituteAndAppend(&c, "  int ox_dw_$0 = min($1 + x_sub_id, $2);\n",
                              xb, xb * 8, tile_w - 1);
  }

  absl::SubstituteAndAppend(&c, R"(  for (int mg = 0; mg < $0; ++mg) {
    half4 c1_b = args.c1_biases.Read(mg * 4 + cs_out);
)",
                            mid_groups16);
  for (int ry = 0; ry < y_rows_in; ++ry) {
    c += "    {\n";
    for (int xb = 0; xb < x_blocks_in; ++xb) {
      absl::SubstituteAndAppend(&c, R"(      half4 c1_w$0_s0 = (half4)(0.0f);
      half4 c1_w$0_s1 = (half4)(0.0f);
)",
                                xb);
    }
    for (int p = 0; p < src_pairs; ++p) {
      absl::SubstituteAndAppend(&c, R"(      {
        half8 W1 = c1_w_base[(mg * $0 + $1) * 16 + lane];
)",
                                src_pairs, p);
      for (int xb = 0; xb < x_blocks_in; ++xb) {
        std::string sv;
        absl::SubstituteAndAppend(&sv, "s_y$0_p$1_x$2", ry, p, xb);
        const std::string r0 = absl::StrCat("c1_w", xb, "_s0");
        const std::string r1 = absl::StrCat("c1_w", xb, "_s1");
        absl::SubstituteAndAppend(
            &c, R"(        $0 = arm_simd16_mmul8x4x8($1.xy, W1.s01, $0);
        $0 = arm_simd16_mmul8x4x8($1.zw, W1.s23, $0);
        $2 = arm_simd16_mmul8x4x8($1.xy, W1.s45, $2);
        $2 = arm_simd16_mmul8x4x8($1.zw, W1.s67, $2);
)",
            r0, sv, r1);
      }
      c += "      }\n";
    }
    for (int xb = 0; xb < x_blocks_in; ++xb) {
      const std::string r0 = absl::StrCat("c1_w", xb, "_s0");
      const std::string r1 = absl::StrCat("c1_w", xb, "_s1");
      absl::SubstituteAndAppend(&c, R"(      {
        int hx0 = $0 + hx_pair;
)",
                                xb * 8);
      for (int k = 0; k < 2; ++k) {
        const absl::string_view c0 = (k == 0) ? ".x" : ".z";
        const absl::string_view c1 = (k == 0) ? ".y" : ".w";
        const absl::string_view hx_e = (k == 0) ? "hx0" : "hx0 + 1";
        absl::SubstituteAndAppend(&c, R"(        int ix$0 = $1;
        half4 v$0 = (half4)($2$3, $2$4, $5$3, $5$4) + c1_b;
)",
                                  k, (k == 0) ? "halo_base_x + hx0" : "ix0 + 1",
                                  r0, c0, c1, r1);
        c += EmitActivation(gpu_info, m.relu1_attr, absl::StrCat("v", k),
                            "relu1", cfg.activation_style);
        absl::SubstituteAndAppend(
            &c,
            R"(        if (!(in_y_$0 && ix$1 >= 0 && ix$1 < args.interm_w)) v$1 = (half4)(0.0f);
        mid_tile[cs_out][hy_$0][$2] = v$1;
)",
            ry, k, hx_e);
      }
      c += "      }\n";
    }
    c += "    }\n";
  }

  absl::SubstituteAndAppend(&c, R"(    ucl::SyncThreads<WorkGroup, Local>();
    if (sg_y < $0) {
)",
                            active_sg_y);

  // Stage 2: DWConv + ReLU2 + Conv2 via Wave Matrix.
  for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
    absl::SubstituteAndAppend(&c, R"(      {
        int cs = $0 + slices_sub_id;
        __global half4* dw_ptr = dw_w_base + (mg * 4 + cs) * $1;
        half4 dw_b = dw_ptr[0];
)",
                              pair_idx * 2, dw_stride);
    for (int ry = 0; ry < y_rows_out; ++ry) {
      for (int xb = 0; xb < x_blocks_out; ++xb) {
        absl::SubstituteAndAppend(&c, "        half4 dv_y$0_x$1 = dw_b;\n", ry,
                                  xb);
      }
    }
    if (y_rows_out == 2 && d.sx == 1 && d.sy == 1 && d.kh == 3) {
      c += R"(        half4 kp_0, kp_1, kp_2;
        int oy0 = sg_y * 2;
)";
      for (int row = 0; row < 4; ++row) {
        for (int kx = 0; kx < d.kw; ++kx) {
          c += "        {\n";
          for (int xb = 0; xb < x_blocks_out; ++xb) {
            absl::SubstituteAndAppend(
                &c,
                "          half4 mt_x$0 = mid_tile[cs][oy0 + $1][ox_dw_$0 + "
                "$2];\n",
                xb, row, kx);
          }
          if (row >= 1) {
            for (int xb = 0; xb < x_blocks_out; ++xb) {
              absl::SubstituteAndAppend(
                  &c, "          dv_y1_x$0 += mt_x$0 * kp_$1;\n", xb, kx);
            }
          }
          if (row < 3) {
            absl::SubstituteAndAppend(&c, "          kp_$0 = dw_ptr[$1];\n", kx,
                                      1 + row * d.kw + kx);
            for (int xb = 0; xb < x_blocks_out; ++xb) {
              absl::SubstituteAndAppend(
                  &c, "          dv_y0_x$0 += mt_x$0 * kp_$1;\n", xb, kx);
            }
          }
          c += "        }\n";
        }
      }
    } else {
      for (int ky = 0; ky < d.kh; ++ky) {
        for (int kx = 0; kx < d.kw; ++kx) {
          absl::SubstituteAndAppend(&c, R"(        {
          half4 dw_k = dw_ptr[$0];
)",
                                    1 + ky * d.kw + kx);
          for (int ry = 0; ry < y_rows_out; ++ry) {
            for (int xb = 0; xb < x_blocks_out; ++xb) {
              absl::SubstituteAndAppend(
                  &c,
                  "          dv_y$0_x$1 += mid_tile[cs][(sg_y * $2 + $0) * $3 "
                  "+ $4][ox_dw_$1 * $5 + $6] * dw_k;\n",
                  ry, xb, y_rows_out, d.sy, ky, d.sx, kx);
            }
          }
          c += "        }\n";
        }
      }
    }
    for (int ry = 0; ry < y_rows_out; ++ry) {
      for (int xb = 0; xb < x_blocks_out; ++xb) {
        c += EmitActivation(gpu_info, m.relu2_attr,
                            absl::StrCat("dv_y", ry, "_x", xb), "relu2",
                            cfg.activation_style);
      }
    }
    absl::SubstituteAndAppend(
        &c, "        half8 W2 = c2_w_base[(mg * 2 + $0) * 16 + lane];\n",
        pair_idx);
    for (int ry = 0; ry < y_rows_out; ++ry) {
      for (int xb = 0; xb < x_blocks_out; ++xb) {
        const std::string dv = absl::StrCat("dv_y", ry, "_x", xb);
        std::string a0;
        absl::SubstituteAndAppend(&a0, "acc_y$0_w$1_s0", ry, xb);
        std::string a1;
        absl::SubstituteAndAppend(&a1, "acc_y$0_w$1_s1", ry, xb);
        absl::SubstituteAndAppend(
            &c, R"(        $0 = arm_simd16_mmul8x4x8($1.xy, W2.s01, $0);
        $0 = arm_simd16_mmul8x4x8($1.zw, W2.s23, $0);
        $2 = arm_simd16_mmul8x4x8($1.xy, W2.s45, $2);
        $2 = arm_simd16_mmul8x4x8($1.zw, W2.s67, $2);
)",
            a0, dv, a1);
      }
    }
    c += "      }\n";
  }
  absl::SubstituteAndAppend(&c, R"(    }
    if (mg + 1 < $0) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                            mid_groups16);

  // Write final output (+ optional self skip add).
  absl::SubstituteAndAppend(&c, R"(  if (sg_y < $0) {
    int DST_S = cs_out;
    if (DST_S < args.dst_tensor.Slices()) {
      half4 c2_b = args.c2_biases.Read(DST_S);
)",
                            active_sg_y);
  for (int ry = 0; ry < y_rows_out; ++ry) {
    absl::SubstituteAndAppend(&c, R"(      {
        int oy = sg_y * $0 + $1;
        int DST_Y = ucl::GetGroupId<1>() * $2 + oy;
        if (oy < $2 && DST_Y < args.dst_tensor.Height()) {
)",
                              y_rows_out, ry, tile_h);
    for (int xb = 0; xb < x_blocks_out; ++xb) {
      std::string a0;
      absl::SubstituteAndAppend(&a0, "acc_y$0_w$1_s0", ry, xb);
      std::string a1;
      absl::SubstituteAndAppend(&a1, "acc_y$0_w$1_s1", ry, xb);
      c += "          {\n";
      for (int k = 0; k < 2; ++k) {
        const absl::string_view c0 = (k == 0) ? ".x" : ".z";
        const absl::string_view c1 = (k == 0) ? ".y" : ".w";
        absl::SubstituteAndAppend(
            &c, R"(            int ox$0 = $1;
            if (ox$0 < $2) {
              int DST_X = ucl::GetGroupId<0>() * $2 + ox$0;
              if (DST_X < args.dst_tensor.Width()) {
                half4 R = (half4)($3$4, $3$5, $6$4, $6$5) + c2_b;
)",
            k, (k == 0) ? absl::StrCat(xb * 8, " + hx_pair") : "ox0 + 1",
            tile_w, a0, c0, c1, a1);
        if (m.has_self_skip) {
          if (resize_attr != nullptr) {
            c += "                half4 skip_val;\n";
            c += GetResize2dCode(*resize_attr, "src_tensor", "DST_X", "DST_Y",
                                 "DST_S", "skip_val");
            c += "                R += skip_val;\n";
          } else {
            c += "                R += args.src_tensor.Read(DST_X, DST_Y, "
                 "DST_S);\n";
          }
        }
        c += R"(                args.dst_tensor.Write(R, DST_X, DST_Y, DST_S);
              }
            }
)";
      }
      c += "          }\n";
    }
    c += R"(        }
      }
)";
  }
  c += R"(    }
  }
}
)";

  operation.code_ = std::move(c);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, int3(16, wg_y, 1), int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

// ============================================================================
// Emitter 12: Mali Generic Local-Memory MBConv Fallback (F32 & non-OpenCL)
//   Handles both non-resize and resize MBConv on Mali (using GetResize2dCode)
//   with portable UCL ops (OpenCL, Vulkan, OpenGL ES).
// ============================================================================
absl::Status EmitMaliGenericFallback(const GpuInfo& gpu_info,
                                     const MBConvLocalMemoryConfig& cfg,
                                     const MatchedMBConv& m,
                                     const TensorDescriptor& src_td,
                                     const TensorDescriptor& dst_td,
                                     std::vector<GraphView::OpId>* matched_ops,
                                     GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();

  int3 wg_size;
  bool store_in_local = false;
  int max_s_chunk = (data_type == DataType::kFloat16) ? 4 : 2;
  if (d.sx == 1 && d.sy == 1 && d.kw == 3 && d.kh == 3) {
    if (d.src_slices <= 4) {
      wg_size = int3(16, 16, 1);
      if (d.src_slices > 2 || d.dst_slices > 2) {
        // Wider channels (such as c16->96->dw3x3->c16) hit a register-spill
        // cliff when holding 2 halo pixels per thread + dst accumulators across
        // an unrolled s_chunk loop: stream s_chunk=1 in F16, and stage inputs
        // in __local (<= 31.1 KB for s_chunk <= 2) in F32.
        if (data_type == DataType::kFloat16) {
          max_s_chunk = 1;
        } else {
          store_in_local = true;
        }
      }
    } else {
      wg_size = int3(16, 8, 1);
      store_in_local = true;
      max_s_chunk = 2;
    }
  } else {
    wg_size = int3(8, 8, 1);
    store_in_local = true;
    max_s_chunk = (d.kw == 3 && data_type == DataType::kFloat16) ? 4 : 2;
  }

  int s_chunk = 1;
  for (int sc = max_s_chunk; sc >= 1; --sc) {
    if (d.mid_slices % sc == 0) {
      s_chunk = sc;
      break;
    }
  }

  const int tile_w = wg_size.x;
  const int tile_h = wg_size.y;
  const int halo_w = (tile_w - 1) * d.sx + d.kw;
  const int halo_h = (tile_h - 1) * d.sy + d.kh;
  const int wg_threads = wg_size.x * wg_size.y;
  const int halo_pixels = halo_w * halo_h;
  const int halo_iters = DivideRoundUp(halo_pixels, wg_threads);

  const SequentialMBConvLayout l = ComputeSequentialMBConvLayout(
      d.src_slices, d.mid_slices, d.kw, d.kh, d.dst_slices,
      /*align_header_and_c1=*/false, /*align_dw_rows=*/false);
  std::vector<float> packed =
      PackSequentialMBConvWeights(*m.conv1_attr, *m.dw_attr, m.conv2_attr, l);

  FusedSpatialOp operation;
  AddVec4WeightsBuffer("weights", data_type, packed, cfg.weights_mem_type,
                       /*add_max_constant_size_attr=*/false, &operation.args_);
  InitCommonMBConvArgs(src_td, dst_td, d.interm_shape, m.relu1_attr,
                       m.relu2_attr, data_type, &operation);
  RegisterResizeScaleArgs(m, &operation);

  const Resize2DAttributes* resize_attr = m.resize_attr;
  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  if (store_in_local) {
    absl::SubstituteAndAppend(&c, "  __local Type in_tile[$0][$1][$2];\n",
                              d.src_slices, halo_h, halo_w);
  }
  absl::SubstituteAndAppend(&c, R"(  __local Type mid_tile[$0][$1][$2];
  int local_x = ucl::GetLocalId<0>();
  int local_y = ucl::GetLocalId<1>();
  int local_id = local_y * $3 + local_x;
  int halo_base_x = ucl::GetGroupId<0>() * $4 - $5;
  int halo_base_y = ucl::GetGroupId<1>() * $6 - $7;
  int DST_X = ucl::GetGlobalId<0>();
  int DST_Y = ucl::GetGlobalId<1>();
)",
                            s_chunk, halo_h, halo_w, wg_size.x, tile_w * d.sx,
                            d.px, tile_h * d.sy, d.py);

  auto emit_load_src_pixel = [&](const std::string& ix, const std::string& iy,
                                 const std::string& s_expr,
                                 const std::string& dst_var) {
    if (resize_attr != nullptr) {
      return GetResize2dCode(*resize_attr, "src_tensor", ix, iy, s_expr,
                             dst_var);
    }
    return absl::Substitute("      $0 = args.src_tensor.Read($1, $2, $3);\n",
                            dst_var, ix, iy, s_expr);
  };

  if (store_in_local) {
    absl::SubstituteAndAppend(&c, R"(  for (int it = 0; it < $0; ++it) {
    int h_id = local_id + it * $1;
    if (h_id < $2) {
      int hx = h_id % $3;
      int hy = h_id / $3;
      int ix = halo_base_x + hx;
      int iy = halo_base_y + hy;
      bool valid = (ix >= 0 && ix < args.interm_w && iy >= 0 && iy < args.interm_h);
)",
                              halo_iters, wg_threads, halo_pixels, halo_w);
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(&c, "      Type v$0 = ucl::Init<Type>(0.0f);\n",
                                s);
    }
    c += "      if (valid) {\n";
    for (int s = 0; s < d.src_slices; ++s) {
      c += emit_load_src_pixel("ix", "iy", std::to_string(s),
                               absl::StrCat("v", s));
    }
    c += "      }\n";
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(&c, "      in_tile[$0][hy][hx] = v$0;\n", s);
    }
    c += R"(    }
  }
)";
  } else {
    for (int it = 0; it < halo_iters; ++it) {
      absl::SubstituteAndAppend(&c, R"(  int hx_$0 = 0, hy_$0 = 0;
  bool valid_$0 = false;
  bool active_$0 = (local_id + $1 < $2);
)",
                                it, it * wg_threads, halo_pixels);
      for (int s = 0; s < d.src_slices; ++s) {
        absl::SubstituteAndAppend(
            &c, "  Type in_$0_$1 = ucl::Init<Type>(0.0f);\n", it, s);
      }
      absl::SubstituteAndAppend(&c, R"(  if (active_$0) {
    int h_id = local_id + $1;
    hx_$0 = h_id % $2;
    hy_$0 = h_id / $2;
    int ix = halo_base_x + hx_$0;
    int iy = halo_base_y + hy_$0;
    valid_$0 = (ix >= 0 && ix < args.interm_w && iy >= 0 && iy < args.interm_h);
    if (valid_$0) {
)",
                                it, it * wg_threads, halo_w);
      for (int s = 0; s < d.src_slices; ++s) {
        c += emit_load_src_pixel("ix", "iy", std::to_string(s),
                                 absl::StrCat("in_", it, "_", s));
      }
      c += R"(    }
  }
)";
    }
  }

  for (int i = 0; i < d.dst_slices; ++i) {
    absl::SubstituteAndAppend(&c, "  Type acc_$0 = args.weights.Read($0);\n",
                              i);
  }

  absl::SubstituteAndAppend(
      &c, "  for (int ms_base = 0; ms_base < $0; ms_base += $1) {\n",
      d.mid_slices, s_chunk);

  // Stage 1: Conv1 + ReLU1 for s_chunk mid slices across halo pixels.
  auto emit_s1_cs_loop = [&](absl::string_view ind, absl::string_view valid_var,
                             absl::string_view iv_prefix,
                             absl::string_view hy_var,
                             absl::string_view hx_var) {
    for (int cs = 0; cs < s_chunk; ++cs) {
      absl::SubstituteAndAppend(&c, R"($0{
$0  int base = $1 + (ms_base + $2) * $3;
$0  Type mv = ucl::Init<Type>(0.0f);
$0  if ($4) {
$0    mv = args.weights.Read(base);
)",
                                ind, l.header_vec4, cs, l.slice_stride,
                                valid_var);
      for (int s = 0; s < d.src_slices; ++s) {
        const int off = l.c1_w_off + s * 4;
        for (int ch = 0; ch < 4; ++ch) {
          if (s * 4 + ch < d.c_in) {
            absl::SubstituteAndAppend(
                &c, "$0    mv += $1$2$3 * args.weights.Read(base + $4);\n", ind,
                iv_prefix, s, kVec4Comps[ch], off + ch);
          }
        }
      }
      c += EmitActivation(gpu_info, m.relu1_attr, "mv", "relu1",
                          cfg.activation_style);
      absl::SubstituteAndAppend(&c, R"($0  }
$0  mid_tile[$1][$2][$3] = mv;
$0}
)",
                                ind, cs, hy_var, hx_var);
    }
  };
  if (store_in_local) {
    absl::SubstituteAndAppend(&c, R"(    for (int it = 0; it < $0; ++it) {
      int h_id = local_id + it * $1;
      if (h_id < $2) {
        int hx = h_id % $3;
        int hy = h_id / $3;
        int ix = halo_base_x + hx;
        int iy = halo_base_y + hy;
        bool valid = (ix >= 0 && ix < args.interm_w && iy >= 0 && iy < args.interm_h);
)",
                              halo_iters, wg_threads, halo_pixels, halo_w);
    for (int s = 0; s < d.src_slices; ++s) {
      absl::SubstituteAndAppend(
          &c, "        Type iv_$0 = in_tile[$0][hy][hx];\n", s);
    }
    emit_s1_cs_loop("        ", "valid", "iv_", "hy", "hx");
    c += R"(      }
    }
)";
  } else {
    for (int it = 0; it < halo_iters; ++it) {
      absl::SubstituteAndAppend(&c, "    if (active_$0) {\n", it);
      emit_s1_cs_loop("      ", absl::StrCat("valid_", it),
                      absl::StrCat("in_", it, "_"), absl::StrCat("hy_", it),
                      absl::StrCat("hx_", it));
      c += "    }\n";
    }
  }

  c += "    ucl::SyncThreads<WorkGroup, Local>();\n";

  // Stage 2: DWConv + ReLU2 + Conv2 accumulation for s_chunk mid slices.
  for (int cs = 0; cs < s_chunk; ++cs) {
    absl::SubstituteAndAppend(&c, R"(    {
      int base = $0 + (ms_base + $1) * $2;
      Type dw_val = args.weights.Read(base + $3);
)",
                              l.header_vec4, cs, l.slice_stride, l.dw_rel_off);
    for (int ky = 0; ky < d.kh; ++ky) {
      for (int kx = 0; kx < d.kw; ++kx) {
        absl::SubstituteAndAppend(
            &c,
            "      dw_val += mid_tile[$0][local_y * $1 + $2][local_x * $3 + "
            "$4] * args.weights.Read(base + $5);\n",
            cs, d.sy, ky, d.sx, kx, l.dw_w_off + ky * l.dw_row_stride + kx);
      }
    }
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_val", "relu2",
                        cfg.activation_style);
    for (int i = 0; i < d.dst_slices; ++i) {
      const int off = l.c2_rel_off + i * 4;
      for (int ch = 0; ch < 4; ++ch) {
        absl::SubstituteAndAppend(
            &c, "      acc_$0 += dw_val$1 * args.weights.Read(base + $2);\n", i,
            kVec4Comps[ch], off + ch);
      }
    }
    c += "    }\n";
  }

  absl::SubstituteAndAppend(&c, R"(    if (ms_base + $0 < $1) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                            s_chunk, d.mid_slices);

  // Write output (+ optional self skip add).
  c += "  if (DST_X < args.dst_tensor.Width() && DST_Y < "
       "args.dst_tensor.Height()) {\n";
  if (m.has_self_skip) {
    for (int i = 0; i < d.dst_slices; ++i) {
      if (store_in_local) {
        absl::SubstituteAndAppend(
            &c, "    acc_$0 += in_tile[$0][local_y + $1][local_x + $2];\n", i,
            d.py, d.px);
      } else if (resize_attr != nullptr) {
        c += R"(    {
      Type skip_val;
)";
        c += GetResize2dCode(*resize_attr, "src_tensor", "DST_X", "DST_Y",
                             std::to_string(i), "skip_val");
        absl::SubstituteAndAppend(&c, R"(      acc_$0 += skip_val;
    }
)",
                                  i);
      } else {
        absl::SubstituteAndAppend(
            &c, "    acc_$0 += args.src_tensor.Read(DST_X, DST_Y, $0);\n", i);
      }
    }
  }
  for (int i = 0; i < d.dst_slices; ++i) {
    absl::SubstituteAndAppend(
        &c, "    args.dst_tensor.Write(acc_$0, DST_X, DST_Y, $0);\n", i);
  }
  c += R"(  }
}
)";

  operation.code_ = FinalizeCodeTypeAliases(c, data_type);
  return RegisterMBConvOp(
      std::move(operation), cfg, m, wg_size, int2(tile_w, tile_h),
      BuildMBConvOpName(cfg.op_name_prefix, d, m), matched_ops, model_builder);
}

absl::Status EmitFusedMBConv(const GpuInfo& gpu_info,
                             const MBConvLocalMemoryConfig& cfg,
                             const MatchedMBConv& m,
                             const TensorDescriptor& src_td,
                             const TensorDescriptor& dst_td,
                             std::vector<GraphView::OpId>* matched_ops,
                             GpuModelBuilder* model_builder) {
  switch (cfg.kind) {
    case MBConvLocalKernelKind::kAdreno840S1:
      return EmitAdreno840S1(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                             model_builder);
    case MBConvLocalKernelKind::kAdreno830S1:
      return EmitAdreno830S1(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                             model_builder);
    case MBConvLocalKernelKind::kPowerVRDxtS1:
      return EmitPowerVRDxtS1(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                              model_builder);
    case MBConvLocalKernelKind::kPowerVRCxtS1:
      return EmitPowerVRCxtS1(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                              model_builder);
    case MBConvLocalKernelKind::kMaliValhallGen2S1:
      return EmitMaliValhallGen2S1(gpu_info, cfg, m, src_td, dst_td,
                                   matched_ops, model_builder);
    case MBConvLocalKernelKind::kMaliValhallGen4SinglePassS1:
      return EmitMaliValhallGen4SinglePassS1(gpu_info, cfg, m, src_td, dst_td,
                                             matched_ops, model_builder);
    case MBConvLocalKernelKind::kMali2x2LocalS1:
      return EmitMali2x2LocalS1(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                                model_builder);
    case MBConvLocalKernelKind::kMaliG2WaveMatrix:
      return EmitMaliG2WaveMatrix(gpu_info, cfg, m, src_td, dst_td, matched_ops,
                                  model_builder);
    case MBConvLocalKernelKind::kMaliGenericFallback:
      return EmitMaliGenericFallback(gpu_info, cfg, m, src_td, dst_td,
                                     matched_ops, model_builder);
    case MBConvLocalKernelKind::kNone:
      break;
  }
  return absl::NotFoundError("MBConvLocalMemoryFuser no full-MBConv path.");
}

absl::Status TryMBConvLocalMemoryFuserImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  const bool supported_gpu =
      (gpu_info.IsMali() && gpu_info.IsApiOpenCl()) ||
      IsAdreno7xxOr8xxOpenCl(gpu_info) || IsPowerVRDxtOpenCl(gpu_info) ||
      IsPowerVRCxtOpenCl(gpu_info) || IsAppleMetalSupported(gpu_info);
  if (!supported_gpu) {
    return absl::NotFoundError("MBConvLocalMemoryFuser unsupported GPU.");
  }

  // Try matching full stride-1 MBConv ([Resize ->] Conv1 -> DW -> Conv2 [+
  // skip]).
  MatchedMBConv mbconv;
  if (MatchMBConv(view, first_op_id, is_consumed, /*allow_extra_skip=*/false,
                  &mbconv)
          .ok()) {
    ABSL_ASSIGN_OR_RETURN(auto src_handle,
                          model_builder->GetTensor(mbconv.external_input.id));
    ABSL_ASSIGN_OR_RETURN(auto dst_handle,
                          model_builder->GetTensor(mbconv.final_output.id));
    const TensorDescriptor& src_td = src_handle.tensor_desc;
    const TensorDescriptor& dst_td = dst_handle.tensor_desc;
    const DataType data_type = src_td.GetDataType();
    if ((data_type == DataType::kFloat16 || data_type == DataType::kFloat32) &&
        !src_td.HasAxis(Axis::kBatch) && !dst_td.HasAxis(Axis::kBatch)) {
      const MBConvLocalMemoryConfig cfg =
          SelectMBConvLocalMemoryConfig(gpu_info, mbconv, data_type);
      if (cfg.kind != MBConvLocalKernelKind::kNone) {
        return EmitFusedMBConv(gpu_info, cfg, mbconv, src_td, dst_td,
                               matched_ops, model_builder);
      }
    }
  }

  return absl::NotFoundError("MBConvLocalMemoryFuser not suitable.");
}

}  // namespace

absl::Status TryMBConvLocalMemoryFuser(const GpuInfo& gpu_info,
                                       const GraphFloat32& graph,
                                       NodeId first_node_id,
                                       const std::set<NodeId>& consumed_nodes,
                                       std::set<NodeId>* new_consumed_nodes,
                                       GpuModelBuilder* model_builder) {
  return RunGraphViewFuser(gpu_info, graph, first_node_id, consumed_nodes,
                           new_consumed_nodes, model_builder,
                           TryMBConvLocalMemoryFuserImpl);
}

absl::Status TryMBConvLocalMemoryFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  return RunGraphViewFuser(gpu_info, ir_model, first_op_id, consumed_ops,
                           new_consumed_ops, model_builder,
                           TryMBConvLocalMemoryFuserImpl);
}

}  // namespace ml_drift
