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

#include "ml_drift/common/kernels/special/resize_commuted_mbconv_fuser.h"

#include <algorithm>
#include <cstddef>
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
#include "ml_drift/common/kernels/special/mbconv_fuser_util.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

constexpr int kAdreno830MaxConstBytes = 3584;
constexpr int kAdreno830FullLiteralConstBytes = 1920;
constexpr int kPowerVRDxtMaxConstBytes = 4096;

constexpr const char* kComps[4] = {".x", ".y", ".z", ".w"};
constexpr const char* kTags2x2[4] = {"00", "01", "10", "11"};

// ============================================================================
// Device-Parameterized Configuration & Regime Selection
// ============================================================================

bool IsResizeCommutedGpuSupported(const GpuInfo& gpu_info) {
  return IsAppleMetalSupported(gpu_info) ||
         IsMaliValhallOrNewerOpenCl(gpu_info) ||
         IsAdreno7xxOr8xxOpenCl(gpu_info) || IsPowerVRDxtOpenCl(gpu_info) ||
         IsPowerVRCxtOpenCl(gpu_info);
}

bool AllowsExtraSkip(const GpuInfo& gpu_info) {
  return IsAppleMetalSupported(gpu_info) || IsAdreno7xxOr8xxOpenCl(gpu_info) ||
         IsPowerVRDxtOpenCl(gpu_info);
}

enum class ResizeCommutedRegime {
  kNone,
  kSingleKernelLocalMem,  // Regime 3A: 1 kernel with half-res small_tile
  kTwoStageZeroLmem,      // Regime 3B: half-res Conv1 + zero-lmem DW+Conv2
  kThreeStageRes2xDW,  // Regime 3C: half-res Conv1 + res2x_dw3x3 (+ native C2)
};

enum class SingleKernelBackend { kMaliSingleKernel, kLocalMem2x2 };

enum class TwoStageBackend {
  kMaliValhall,          // Unified Mali Valhall Gen 1-4 / V5 two-stage
  kMaliG2WaveMatrix,     // Mali G1/G2 cl_arm_matrix_multiply 8x4x8
  kAdrenoWave,           // Unified Adreno 7xx / 8xx ucl_wave_memory
  kAppleNaxReg,          // Apple10+ MPP NAX register-mode 32x16x16
  kAppleSimd8x8,         // Pre-Apple9 FP32 simdgroup_matrix 8x8x8
  kZeroLmemScalar,       // PowerVR DXT TPU-cached & Apple Metal scalar 2x2
  kPowerVRCxtImgMatMul,  // PowerVR CXT async_work_group_copy + img_matmul 4x4
};

enum class Res2xDW3x3ArithMode { kFmaHalf, kMadUclInit, kMulAdd };

struct Res2xDW3x3Config {
  int wg_x = 16;
  int wg_y = 8;
  Res2xDW3x3ArithMode arith_mode = Res2xDW3x3ArithMode::kMulAdd;
  bool is_opencl = true;
  bool use_ucl_init_zero = false;
  bool use_constant_weights = false;
  int max_const_bytes = 0;
  bool add_max_const_attr = false;
  bool use_async_local_weights = false;
  bool use_wave_weights = false;
  bool overlap_row_fetches = false;
  bool hoist_row0_weights = false;
  ActivationStyle act_style = ActivationStyle::kTypeCast;
  std::vector<CompilerOptions> compiler_options;
};

enum class MaliSingleKernelMode { kGen2VertStream2x1, kGen3_4x1, kGen4OrG2 };

struct MaliSingleKernelConfig {
  MaliSingleKernelMode mode = MaliSingleKernelMode::kGen4OrG2;
  bool is_mali_g2 = false;
  bool use_reg_alloc_64 = false;  // Strictly Valhall Gen 3 / Gen 4
};

struct LocalMemSingleKernelConfig {
  bool is_apple = false;
  bool is_opencl = true;
  bool is_pre_apple9 = false;
  bool use_mid_tile = false;
  bool use_wave_weights = false;
  bool use_vert_stream = false;  // Adreno 7xx FP16
  bool double_buf_tile = false;
  int max_const_bytes = kAdreno830MaxConstBytes;
  bool add_max_const_attr = true;
  ActivationStyle act_style = ActivationStyle::kTypeCast;
};

enum class MaliTwoStageMode { kGen2VertStream2x1, kGen34_4x1, kFma };

struct MaliTwoStageConfig {
  MaliTwoStageMode mode = MaliTwoStageMode::kFma;
  ActivationStyle act_style = ActivationStyle::kHalf4MaliFastZero;
  bool use_reg_alloc_64 = false;  // Strictly Valhall Gen 3 / Gen 4
  bool use_int4_dw = false;       // Gen 3 / Gen 4 / V5
};

enum class AdrenoWaveProfile { kAdreno7xx, kAdreno830, kAdreno840 };

struct AdrenoWaveTwoStageConfig {
  AdrenoWaveProfile profile = AdrenoWaveProfile::kAdreno830;
  bool use_fix_binary = false;  // Adreno 8xx FP16 only
};

struct ZeroLmemTwoStageConfig {
  bool is_apple = false;
  bool is_opencl = true;
  bool is_pre_apple9 = false;
  int max_s_block = 2;
  int wg_x = 16;
  int wg_y = 8;
  int max_const_bytes = kPowerVRDxtMaxConstBytes;
  ActivationStyle act_style = ActivationStyle::kTypeCast;
  std::vector<CompilerOptions> compiler_options;
};

struct ResizeCommutedMBConvConfig {
  ResizeCommutedRegime regime = ResizeCommutedRegime::kNone;
  SingleKernelBackend single_kernel_backend =
      SingleKernelBackend::kMaliSingleKernel;
  TwoStageBackend two_stage_backend = TwoStageBackend::kMaliValhall;
  Res2xDW3x3Config res2x_dw3x3;
  MaliSingleKernelConfig mali_single;
  LocalMemSingleKernelConfig local_mem_single;
  MaliTwoStageConfig mali_two_stage;
  AdrenoWaveTwoStageConfig adreno_wave;
  ZeroLmemTwoStageConfig zero_lmem;
};

ResizeCommutedMBConvConfig SelectResizeCommutedMBConvConfig(
    const GpuInfo& gpu_info, const MatchedMBConv& m, DataType data_type) {
  ResizeCommutedMBConvConfig cfg;
  const OHWI& c1_w = m.conv1_attr->GetWeightsShape();
  const OHWI& c2_w = m.conv2_attr->GetWeightsShape();
  const int c_in = c1_w.i;
  const int c_mid = c1_w.o;
  const int c_out = c2_w.o;
  const int src_slices = DivideRoundUp(c_in, 4);
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int dst_slices = DivideRoundUp(c_out, 4);
  const BHWC src_shape = m.external_input.shape;
  const BHWC interm_shape = m.conv1_input.shape;
  const bool can_prescale_16 = CanPreScaleConv1Weights(gpu_info, *m.conv1_attr);

  // Apple Metal (Apple5+, A12..A20 & M1..M6 — F16 & F32).
  if (IsAppleMetalSupported(gpu_info)) {
    const bool is_pre_apple9 =
        gpu_info.apple_info.IsFamilyOrLower(AppleInfo::Family::kApple8);
    if (c_in <= 8 && c_out <= 8 && c_mid <= 64) {
      cfg.regime = ResizeCommutedRegime::kSingleKernelLocalMem;
      cfg.single_kernel_backend = SingleKernelBackend::kLocalMem2x2;
      cfg.local_mem_single = {
          /*is_apple=*/true,
          /*is_opencl=*/false,
          is_pre_apple9,
          /*use_mid_tile=*/!(is_pre_apple9 && data_type == DataType::kFloat16),
          /*use_wave_weights=*/false,
          /*use_vert_stream=*/false,
          /*double_buf_tile=*/is_pre_apple9 && data_type == DataType::kFloat16,
          /*max_const_bytes=*/65536,
          /*add_max_const_attr=*/false,
          ActivationStyle::kUclInit};
      return cfg;
    }
    if (c_mid > 256 && dst_slices > 4 && !m.has_self_skip) {
      const bool low_reg_d1 =
          (data_type == DataType::kFloat32) || is_pre_apple9;
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3 = {16,
                         low_reg_d1 ? 2 : 8,
                         Res2xDW3x3ArithMode::kMulAdd,
                         /*is_opencl=*/false,
                         /*use_ucl_init_zero=*/true,
                         /*use_constant_weights=*/true,
                         /*max_const_bytes=*/65536,
                         /*add_max_const_attr=*/false,
                         /*use_async_local_weights=*/false,
                         /*use_wave_weights=*/false,
                         /*overlap_row_fetches=*/!low_reg_d1,
                         /*hoist_row0_weights=*/low_reg_d1,
                         ActivationStyle::kUclInit,
                         {}};
      return cfg;
    }
    if (c_mid >= 32) {
      cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
      if (data_type == DataType::kFloat16 &&
          gpu_info.SupportsAppleWaveMatrix16x16x16() &&
          !gpu_info.metal_info.has_bugs_with_mpp && (mid_slices % 4 == 0) &&
          (dst_slices <= 4)) {
        cfg.two_stage_backend = TwoStageBackend::kAppleNaxReg;
      } else if (is_pre_apple9 && data_type == DataType::kFloat32 &&
                 gpu_info.SupportsWaveMatMulOp(WaveMatMulOpDescriptor{
                     8, 8, 8, data_type, data_type, data_type}) &&
                 (mid_slices % 2 == 0) && (dst_slices <= 4)) {
        cfg.two_stage_backend = TwoStageBackend::kAppleSimd8x8;
      } else {
        cfg.two_stage_backend = TwoStageBackend::kZeroLmemScalar;
        const int wg_x = is_pre_apple9 ? 8 : 16;
        cfg.zero_lmem = {
            /*is_apple=*/true,
            /*is_opencl=*/false,
            is_pre_apple9,
            (is_pre_apple9 && data_type == DataType::kFloat32) ? 2 : 4,
            wg_x,
            (wg_x == 8) ? 4 : 2,
            65536,
            ActivationStyle::kUclInit,
            {}};
      }
      return cfg;
    }
    return cfg;
  }

  // Mali OpenCL (Valhall Gen 1-4 / V5 / G2) — FP16 only!
  if (IsMaliValhallOrNewerOpenCl(gpu_info)) {
    if (data_type != DataType::kFloat16 || m.extra_skip_input.has_value()) {
      return cfg;
    }
    const bool use_wave_matrix = IsMaliWaveMatrixCapable(gpu_info);
    const bool is_gen12 = IsMaliValhallGen1Or2(gpu_info);
    const bool is_gen34 = gpu_info.mali_info.IsValhallGen3() ||
                          gpu_info.mali_info.IsValhallGen4();
    const bool is_gen34_or_v5 = is_gen34 || IsMaliV5(gpu_info);

    if (c_in >= 16 && c_mid >= 64 && c_mid % 8 == 0 && c_out >= 8 &&
        !(gpu_info.mali_info.IsMaliG2() && !use_wave_matrix)) {
      if (use_wave_matrix) {
        cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
        cfg.two_stage_backend = TwoStageBackend::kMaliG2WaveMatrix;
        return cfg;
      }
      if (dst_slices > 4 && !m.has_self_skip) {
        cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
        cfg.res2x_dw3x3.arith_mode = Res2xDW3x3ArithMode::kFmaHalf;
        cfg.res2x_dw3x3.compiler_options = {
            CompilerOptions::kClFastRelaxedMath};
        if (is_gen12) {
          cfg.res2x_dw3x3.wg_x = 16;
          cfg.res2x_dw3x3.wg_y = 8;
          cfg.res2x_dw3x3.act_style = ActivationStyle::kHalf4;
        } else {
          cfg.res2x_dw3x3.wg_x =
              (gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV4) ? 16
                                                                           : 8;
          cfg.res2x_dw3x3.wg_y = 4;
          cfg.res2x_dw3x3.act_style = ActivationStyle::kHalf4MaliFastZero;
        }
        return cfg;
      }
      cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
      cfg.two_stage_backend = TwoStageBackend::kMaliValhall;
      if (is_gen12) {
        cfg.mali_two_stage = {MaliTwoStageMode::kGen2VertStream2x1,
                              ActivationStyle::kHalf4, false, false};
      } else if (is_gen34_or_v5 && dst_slices <= 2 && can_prescale_16) {
        cfg.mali_two_stage = {MaliTwoStageMode::kGen34_4x1,
                              ActivationStyle::kHalf4MaliFastZero, is_gen34,
                              true};
      } else {
        cfg.mali_two_stage = {MaliTwoStageMode::kFma,
                              ActivationStyle::kHalf4MaliFastZero, is_gen34,
                              is_gen34_or_v5 && (dst_slices > 2)};
      }
      return cfg;
    }

    if (c_in <= 32 && c_out <= 16 && c_mid % 4 == 0 && c_mid <= 256 &&
        interm_shape.h * interm_shape.w >= 128 * 128) {
      cfg.regime = ResizeCommutedRegime::kSingleKernelLocalMem;
      cfg.single_kernel_backend = SingleKernelBackend::kMaliSingleKernel;
      if (is_gen12) {
        cfg.mali_single = {MaliSingleKernelMode::kGen2VertStream2x1, false,
                           false};
      } else if (gpu_info.mali_info.IsValhallGen3() && src_slices <= 4 &&
                 dst_slices <= 2) {
        cfg.mali_single = {MaliSingleKernelMode::kGen3_4x1, false, true};
      } else {
        cfg.mali_single = {MaliSingleKernelMode::kGen4OrG2,
                           gpu_info.mali_info.IsMaliG2(), is_gen34};
      }
      return cfg;
    }
    return cfg;
  }

  // Adreno 7xx OpenCL (710..750, excl. 702 — FP16 only).
  if (IsAdreno7xxOpenCl(gpu_info)) {
    if (data_type != DataType::kFloat16) return cfg;
    const bool has_wave_mem = gpu_info.SupportsExtension("ucl_wave_memory");
    if (c_in <= 8 && c_out <= 8 && c_mid <= 64) {
      cfg.regime = ResizeCommutedRegime::kSingleKernelLocalMem;
      cfg.single_kernel_backend = SingleKernelBackend::kLocalMem2x2;
      cfg.local_mem_single.use_wave_weights = has_wave_mem;
      cfg.local_mem_single.use_vert_stream = true;
      cfg.local_mem_single.double_buf_tile = true;
      return cfg;
    }
    if (c_mid > 256 && dst_slices > 4 && !m.has_self_skip) {
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3 = {32,
                         4,
                         Res2xDW3x3ArithMode::kMadUclInit,
                         true,
                         true,
                         false,
                         0,
                         false,
                         false,
                         has_wave_mem,
                         true,
                         false,
                         ActivationStyle::kUclInit,
                         {CompilerOptions::kClFastRelaxedMath}};
      return cfg;
    }
    if (c_mid >= 32 && has_wave_mem) {
      cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
      cfg.two_stage_backend = TwoStageBackend::kAdrenoWave;
      cfg.adreno_wave = {AdrenoWaveProfile::kAdreno7xx, false};
      return cfg;
    }
    return cfg;
  }

  // Adreno 830-class OpenCL (810..831 — F16 & F32).
  if (IsAdreno830ClassOpenCl(gpu_info)) {
    if (c_in <= 8 && c_out <= 8 && c_mid <= 64) {
      cfg.regime = ResizeCommutedRegime::kSingleKernelLocalMem;
      cfg.single_kernel_backend = SingleKernelBackend::kLocalMem2x2;
      cfg.local_mem_single.double_buf_tile = (data_type == DataType::kFloat16);
      return cfg;
    }
    if (!m.has_self_skip && c_in >= 64 && c_mid >= 256) {
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3.compiler_options = {CompilerOptions::kClFastRelaxedMath};
      return cfg;
    }
    if (gpu_info.SupportsExtension("ucl_wave_memory")) {
      cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
      cfg.two_stage_backend = TwoStageBackend::kAdrenoWave;
      cfg.adreno_wave = {AdrenoWaveProfile::kAdreno830,
                         data_type == DataType::kFloat16};
      return cfg;
    }
    return cfg;
  }

  // Adreno 840+ OpenCL (840, 850 — F16 & F32).
  if (IsAdreno840ClassOpenCl(gpu_info)) {
    if (c_mid < 32 || !gpu_info.SupportsExtension("ucl_wave_memory")) {
      return cfg;
    }
    if (data_type == DataType::kFloat16 && c_in <= 8 && c_out <= 8 &&
        c_mid <= 64) {
      cfg.regime = ResizeCommutedRegime::kSingleKernelLocalMem;
      cfg.single_kernel_backend = SingleKernelBackend::kLocalMem2x2;
      cfg.local_mem_single.double_buf_tile = true;
      return cfg;
    }
    if (c_mid > 256 && dst_slices > 4 && !m.has_self_skip) {
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3 = {32,
                         4,
                         Res2xDW3x3ArithMode::kMadUclInit,
                         true,
                         true,
                         false,
                         0,
                         false,
                         false,
                         false,
                         true,
                         false,
                         ActivationStyle::kUclInit,
                         {CompilerOptions::kClFastRelaxedMath}};
      return cfg;
    }
    cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
    cfg.two_stage_backend = TwoStageBackend::kAdrenoWave;
    cfg.adreno_wave = {AdrenoWaveProfile::kAdreno840,
                       data_type == DataType::kFloat16};
    return cfg;
  }

  // PowerVR D-Series OpenCL (F16 & F32).
  if (IsPowerVRDxtOpenCl(gpu_info)) {
    if (c_in < 8 || c_mid < 48 || c_mid % 4 != 0 || c_out < 8) return cfg;
    std::vector<CompilerOptions> opts;
    if (data_type == DataType::kFloat16) {
      opts.push_back(CompilerOptions::kClFastRelaxedMath);
    }
    if (dst_slices >= 4 && !m.has_self_skip) {
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3.wg_x = (src_shape.w >= 16) ? 16 : 8;
      cfg.res2x_dw3x3.wg_y = (src_shape.h >= 8) ? 8 : 4;
      cfg.res2x_dw3x3.hoist_row0_weights = true;
      cfg.res2x_dw3x3.compiler_options = std::move(opts);
      return cfg;
    }
    cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
    cfg.two_stage_backend = TwoStageBackend::kZeroLmemScalar;
    cfg.zero_lmem.compiler_options = std::move(opts);
    return cfg;
  }

  // PowerVR C-Series OpenCL (F16 & F32).
  if (IsPowerVRCxtOpenCl(gpu_info)) {
    if (c_out >= 16 && !m.has_self_skip) {
      cfg.regime = ResizeCommutedRegime::kThreeStageRes2xDW;
      cfg.res2x_dw3x3.use_async_local_weights = true;
      cfg.res2x_dw3x3.compiler_options = {CompilerOptions::kClFastRelaxedMath};
      return cfg;
    }
    cfg.regime = ResizeCommutedRegime::kTwoStageZeroLmem;
    cfg.two_stage_backend = TwoStageBackend::kPowerVRCxtImgMatMul;
    return cfg;
  }

  return cfg;
}

// ============================================================================
// Shared Dimension Extraction, Op Finalization & Weight Packing
// ============================================================================

struct MBConvDims {
  OHWI c1_w_shape;
  OHWI dw_w_shape;
  OHWI c2_w_shape;
  int c_in = 0;
  int c_mid = 0;
  int c_out = 0;
  int src_slices = 0;
  int mid_slices = 0;
  int dst_slices = 0;
  BHWC interm_shape;
  BHWC dst_shape;
};

MBConvDims ExtractMBConvDims(const MatchedMBConv& m) {
  MBConvDims d;
  d.c1_w_shape = m.conv1_attr->GetWeightsShape();
  d.dw_w_shape = m.dw_attr->GetWeightsShape();
  d.c2_w_shape = m.conv2_attr->GetWeightsShape();
  d.c_in = d.c1_w_shape.i;
  d.c_mid = d.c1_w_shape.o;
  d.c_out = d.c2_w_shape.o;
  d.src_slices = DivideRoundUp(d.c_in, 4);
  d.mid_slices = DivideRoundUp(d.c_mid, 4);
  d.dst_slices = DivideRoundUp(d.c_out, 4);
  d.interm_shape = m.conv1_input.shape;
  d.dst_shape = m.final_output.shape;
  return d;
}

absl::Status FinalizeFusedSpatialOp(
    const MatchedMBConv& m, FusedSpatialOp* operation, std::string code,
    DataType data_type, bool finalize_type_aliases, int3 wg_size,
    int2 tile_size, int tile_z, uint64_t flops,
    std::vector<CompilerOptions> compiler_options, std::vector<ValueId> src_ids,
    ValueId dst_id, const std::string& op_name,
    std::vector<GraphView::OpId>* matched_ops, GpuModelBuilder* model_builder,
    bool match_conv2_only_prefix = false) {
  RegisterActivationArgs(m.relu1_attr, "relu1", data_type, &operation->args_);
  RegisterActivationArgs(m.relu2_attr, "relu2", data_type, &operation->args_);
  operation->code_ = finalize_type_aliases
                         ? FinalizeCodeTypeAliases(code, data_type)
                         : std::move(code);
  operation->work_group_size_ = wg_size;
  operation->tile_size_ = tile_size;
  operation->tile_z_ = tile_z;
  operation->flops_ = flops;
  operation->compiler_options_ = std::move(compiler_options);
  model_builder->AddGpuOperation(
      src_ids, std::vector<ValueId>({dst_id}),
      std::make_unique<FusedSpatialOp>(std::move(*operation)), op_name);
  if (match_conv2_only_prefix) {
    for (size_t i = 0; i < m.conv2_match_index; ++i) {
      matched_ops->push_back(m.matched_ops[i]);
    }
  } else {
    *matched_ops = m.matched_ops;
  }
  return absl::OkStatus();
}

void CopyBiasSlice(const Tensor<Linear, DataType::kFloat32>& bias, int slice,
                   float scale, float* dst4) {
  for (int lane = 0; lane < 4; ++lane) {
    const int ch = slice * 4 + lane;
    if (ch < bias.shape.v) dst4[lane] = bias.data[ch] * scale;
  }
}

void CopyDW3x3Slice(const Tensor<OHWI, DataType::kFloat32>& dw_w, int slice,
                    int row_stride, float* dst) {
  const int c_mid = dw_w.shape.i;
  for (int ky = 0; ky < 3; ++ky) {
    float* row_dst = dst + ky * row_stride * 4;
    for (int kx = 0; kx < 3; ++kx) {
      for (int lane = 0; lane < 4; ++lane) {
        const int ch = slice * 4 + lane;
        if (ch < c_mid) {
          row_dst[kx * 4 + lane] =
              dw_w.data[dw_w.shape.LinearIndex({0, ky, kx, ch})];
        }
      }
    }
  }
}

// Packs optional Conv2 bias header + `slice_stride` vec4s per mid_slice:
// [0]=dw_bias, [1..9]=dw_weights (3x3), [10..slice_stride-1]=0.
std::vector<float> PackRes2xDW3x3Weights(
    const DepthwiseConvolution2DAttributes& dw_attr, int slice_stride = 10,
    const Convolution2DAttributes* c2_bias_header = nullptr) {
  const int mid_slices = DivideRoundUp(dw_attr.GetWeightsShape().i, 4);
  const int header_vec4 =
      c2_bias_header != nullptr
          ? DivideRoundUp(c2_bias_header->GetWeightsShape().o, 4)
          : 0;
  std::vector<float> packed;
  packed.reserve((header_vec4 + mid_slices * slice_stride) * 4);
  if (c2_bias_header != nullptr) {
    AppendLinearFloats(c2_bias_header->bias,
                       c2_bias_header->GetWeightsShape().o, &packed);
    packed.resize(header_vec4 * 4, 0.0f);
  }
  for (int ms = 0; ms < mid_slices; ++ms) {
    AppendDWSlice(dw_attr, ms, &packed);
    if (slice_stride > 10) {
      packed.insert(packed.end(), (slice_stride - 10) * 4, 0.0f);
    }
  }
  return packed;
}

struct MaliCommutedLayout {
  int header_vec4 = 0;
  int c1_w_off = 0;
  int dw_rel_off = 0;
  int dw_w_off = 0;
  int dw_row_stride = 0;
  int c2_rel_off = 0;
  int slice_stride = 0;
};

MaliCommutedLayout ComputeMaliCommutedLayout(int src_slices, int dst_slices,
                                             bool align_even) {
  MaliCommutedLayout l;
  l.header_vec4 = align_even ? AlignByN(dst_slices, 2) : dst_slices;
  l.c1_w_off = align_even ? 2 : 1;
  l.dw_rel_off = l.c1_w_off + 4 * src_slices;
  l.dw_w_off = align_even ? (l.dw_rel_off + 2) : (l.dw_rel_off + 1);
  l.dw_row_stride = align_even ? 4 : 3;
  l.c2_rel_off = l.dw_w_off + 3 * l.dw_row_stride;
  l.slice_stride = l.c2_rel_off + 4 * dst_slices;
  return l;
}

std::vector<float> PackMaliCommutedMBConvWeights(
    const Convolution2DAttributes& conv1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& conv2_attr, const MaliCommutedLayout& l) {
  const int c_in = conv1_attr.GetWeightsShape().i;
  const int c_mid = conv1_attr.GetWeightsShape().o;
  const int c_out = conv2_attr.GetWeightsShape().o;
  const int src_slices = DivideRoundUp(c_in, 4);
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int dst_slices = DivideRoundUp(c_out, 4);
  const int total_vec4 = l.header_vec4 + mid_slices * l.slice_stride;

  std::vector<float> packed;
  packed.reserve(total_vec4 * 4);
  AppendLinearFloats(conv2_attr.bias, c_out, &packed);
  packed.resize(total_vec4 * 4, 0.0f);

  const auto& c1_w = GetFloatWeights(conv1_attr);
  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto& c2_w = GetFloatWeights(conv2_attr);
  for (int ms = 0; ms < mid_slices; ++ms) {
    const int sb = l.header_vec4 + ms * l.slice_stride;
    CopyBiasSlice(conv1_attr.bias, ms, 0.0625f, &packed[sb * 4]);
    for (int s = 0; s < src_slices; ++s) {
      Pack4x4WeightBlock(c1_w, c_in, c_mid, s, ms, 0.0625f, false,
                         &packed[(sb + l.c1_w_off + s * 4) * 4]);
    }
    CopyBiasSlice(dw_attr.bias, ms, 1.0f, &packed[(sb + l.dw_rel_off) * 4]);
    CopyDW3x3Slice(dw_w, ms, l.dw_row_stride, &packed[(sb + l.dw_w_off) * 4]);
    for (int d = 0; d < dst_slices; ++d) {
      Pack4x4WeightBlock(c2_w, c_mid, c_out, ms, d, 1.0f, false,
                         &packed[(sb + l.c2_rel_off + d * 4) * 4]);
    }
  }
  return packed;
}

struct TwoStageDWConv2Layout {
  int header_vec4 = 0;
  int dw_w_off = 0;
  int dw_row_stride = 0;
  int dw_stride = 0;
  int slice_stride = 0;
};

TwoStageDWConv2Layout ComputeTwoStageDWConv2Layout(int s_block,
                                                   int out_z_groups,
                                                   bool align_header_even,
                                                   bool align_dw_even) {
  TwoStageDWConv2Layout l;
  l.header_vec4 = align_header_even ? AlignByN(out_z_groups * s_block, 2)
                                    : (out_z_groups * s_block);
  l.dw_w_off = align_dw_even ? 2 : 1;
  l.dw_row_stride = align_dw_even ? 4 : 3;
  l.dw_stride = l.dw_w_off + 3 * l.dw_row_stride;  // 14 or 10
  l.slice_stride = l.dw_stride + 4 * s_block;
  return l;
}

std::vector<float> PackTwoStageDWConv2Weights(
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& conv2_attr, int s_block, int out_z_groups,
    const TwoStageDWConv2Layout& l, bool use_img_matmul = false) {
  const int c_mid = dw_attr.GetWeightsShape().i;
  const int c_out = conv2_attr.GetWeightsShape().o;
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int total_vec4 =
      l.header_vec4 + out_z_groups * mid_slices * l.slice_stride;

  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto& c2_w = GetFloatWeights(conv2_attr);
  std::vector<float> packed;
  packed.reserve(total_vec4 * 4);
  AppendLinearFloats(conv2_attr.bias,
                     std::min(c_out, out_z_groups * s_block * 4), &packed);
  packed.resize(total_vec4 * 4, 0.0f);

  for (int gz = 0; gz < out_z_groups; ++gz) {
    for (int ms = 0; ms < mid_slices; ++ms) {
      const int sb = l.header_vec4 + (gz * mid_slices + ms) * l.slice_stride;
      CopyBiasSlice(dw_attr.bias, ms, 1.0f, &packed[sb * 4]);
      CopyDW3x3Slice(dw_w, ms, l.dw_row_stride, &packed[(sb + l.dw_w_off) * 4]);
      for (int s = 0; s < s_block; ++s) {
        Pack4x4WeightBlock(c2_w, c_mid, c_out, ms, gz * s_block + s, 1.0f,
                           use_img_matmul,
                           &packed[(sb + l.dw_stride + s * 4) * 4]);
      }
    }
  }
  return packed;
}

// ============================================================================
// Shared Bilinear / DW3x3 / Conv2 Codegen Sub-Helpers
// ============================================================================

enum class HaloCoordMode { kMaxMinMin, kClampMinMin, kAllClamp };

std::string EmitSrcHaloCoords(HaloCoordMode mode,
                              absl::string_view indent = "  ",
                              absl::string_view u_pfx = "u",
                              absl::string_view v_pfx = "v",
                              absl::string_view u_expr = "u",
                              absl::string_view v_expr = "v") {
  std::string c;
  auto emit_axis = [&](absl::string_view pfx, absl::string_view expr,
                       absl::string_view dim) {
    if (mode == HaloCoordMode::kMaxMinMin) {
      absl::SubstituteAndAppend(&c, "$0int $1_m = max($2 - 1, 0);\n", indent,
                                pfx, expr);
    } else {
      absl::SubstituteAndAppend(
          &c, "$0int $1_m = clamp($2 - 1, 0, args.src_tensor.$3() - 1);\n",
          indent, pfx, expr, dim);
    }
    const absl::string_view fn =
        (mode == HaloCoordMode::kAllClamp) ? "clamp(" : "min(";
    const absl::string_view lo =
        (mode == HaloCoordMode::kAllClamp) ? ", 0, " : ", ";
    absl::SubstituteAndAppend(&c,
                              R"($0int $1_0 = $2$3$4args.src_tensor.$5() - 1);
$0int $1_p = $2$3 + 1$4args.src_tensor.$5() - 1);
)",
                              indent, pfx, fn, expr, lo, dim);
  };
  emit_axis(u_pfx, u_expr, "Width");
  emit_axis(v_pfx, v_expr, "Height");
  return c;
}

std::string EmitAxisBounds(absl::string_view axis, absl::string_view coord_var,
                           absl::string_view dim_expr, int block_size,
                           bool exact) {
  std::string c;
  absl::SubstituteAndAppend(&c, R"(  bool $00_ok = ($1 - 1 >= 0 && $1 - 1 < $2);
  bool $0$3$1$4$2);
)",
                            axis, coord_var, dim_expr,
                            block_size == 2 ? "3_ok = (" : "2_ok = (",
                            block_size == 2 ? " + 2 < " : " + 1 < ");
  if (!exact) {
    absl::SubstituteAndAppend(&c, "  bool $01_ok = ($1 < $2);\n", axis,
                              coord_var, dim_expr);
    if (block_size == 2) {
      absl::SubstituteAndAppend(&c, "  bool $02_ok = ($1 + 1 < $2);\n", axis,
                                coord_var, dim_expr);
    }
  }
  return c;
}

std::string EmitDstBounds(
    int block_y, bool exact_tile, absl::string_view x_var = "ox0",
    absl::string_view y_var = "oy0",
    absl::string_view w_expr = "args.dst_tensor.Width()",
    absl::string_view h_expr = "args.dst_tensor.Height()") {
  std::string c;
  absl::SubstituteAndAppend(&c, R"(  bool x0_ok = ($0 - 1 >= 0 && $0 - 1 < $1);
  bool x3_ok = ($0 + 2 < $1);
  bool y0_ok = ($2 - 1 >= 0 && $2 - 1 < $3);
  bool $4$2$5$3);
)",
                            x_var, w_expr, y_var, h_expr,
                            block_y == 2 ? "y3_ok = (" : "y2_ok = (",
                            block_y == 2 ? " + 2 < " : " + 1 < ");
  if (!exact_tile) {
    absl::SubstituteAndAppend(&c, R"(  bool x1_ok = ($0 < $1);
  bool x2_ok = ($0 + 1 < $1);
  bool y1_ok = ($2 < $3);
)",
                              x_var, w_expr, y_var, h_expr);
    if (block_y == 2) {
      absl::SubstituteAndAppend(&c, "  bool y2_ok = ($0 + 1 < $1);\n", y_var,
                                h_expr);
    }
  }
  return c;
}

std::string EmitRelu2x2(const GpuInfo& gpu_info,
                        const ReLUAttributes* relu_attr,
                        absl::string_view var_prefix, ActivationStyle act_style,
                        absl::string_view indent) {
  std::string c;
  for (const char* tag : kTags2x2) {
    c += EmitActivation(gpu_info, relu_attr, absl::StrCat(var_prefix, "_", tag),
                        "relu2", act_style, indent);
  }
  return c;
}

std::string EmitLoadSrcRow3(absl::string_view v_expr, absl::string_view ms_expr,
                            absl::string_view a, absl::string_view b,
                            absl::string_view cv, absl::string_view decl_type,
                            absl::string_view indent,
                            absl::string_view tensor = "src_tensor") {
  const std::string pfx = decl_type.empty() ? "" : absl::StrCat(decl_type, " ");
  return absl::Substitute(R"($0$1$2 = args.$3.Read(u_m, $4, $5);
$0$1$6 = args.$3.Read(u_0, $4, $5);
$0$1$7 = args.$3.Read(u_p, $4, $5);
)",
                          indent, pfx, a, tensor, v_expr, ms_expr, b, cv);
}

enum class BilinearOp { kFma, kMad, kMulAdd };

struct BilinearFormat {
  BilinearOp op = BilinearOp::kMulAdd;
  BilinearOp unscaled_horiz_op = BilinearOp::kMulAdd;
  absl::string_view vec_type = "Type";
  absl::string_view c_prefix = "(SType)(";
  absl::string_view b_prefix = "";
  absl::string_view unscaled_c_prefix = "";
  bool comma_b75_b25 = false;
};

std::string FormatBilinearStep(BilinearOp op, absl::string_view c_prefix,
                               absl::string_view c_val, absl::string_view hi,
                               absl::string_view lo) {
  if (op == BilinearOp::kFma) {
    return absl::Substitute("fma($0$1), $2, $3)", c_prefix, c_val, hi, lo);
  }
  if (op == BilinearOp::kMad) {
    return absl::Substitute("mad($0$1), $2, $3)", c_prefix, c_val, hi, lo);
  }
  return absl::Substitute("$0$1) * $2 + $3", c_prefix, c_val, hi, lo);
}

std::string EmitBilinearHoriz4(const BilinearFormat& fmt, bool pre_scaled_16,
                               absl::string_view out_pre,
                               absl::string_view indent,
                               bool declare_out = false) {
  std::string h;
  const std::string pfx = declare_out ? absl::StrCat(fmt.vec_type, " ") : "";
  if (pre_scaled_16) {
    static constexpr const char* kPairs[4][2] = {
        {"a", "b"}, {"b", "a"}, {"b", "cv"}, {"cv", "b"}};
    for (int i = 0; i < 4; ++i) {
      absl::SubstituteAndAppend(&h, "$0$1$2$3 = $4;\n", indent, pfx, out_pre, i,
                                FormatBilinearStep(fmt.op, fmt.c_prefix, "3.0f",
                                                   kPairs[i][0], kPairs[i][1]));
    }
    return h;
  }
  const absl::string_view bp =
      fmt.b_prefix.empty() ? fmt.c_prefix : fmt.b_prefix;
  const absl::string_view cp =
      fmt.unscaled_c_prefix.empty() ? fmt.c_prefix : fmt.unscaled_c_prefix;
  if (fmt.comma_b75_b25) {
    absl::SubstituteAndAppend(&h,
                              "$0$1 b75 = $20.75f) * b, b25 = $20.25f) * b;\n",
                              indent, fmt.vec_type, bp);
  } else {
    absl::SubstituteAndAppend(&h, R"($0$1 b75 = $20.75f) * b;
$0$1 b25 = $20.25f) * b;
)",
                              indent, fmt.vec_type, bp);
  }
  static constexpr const char* kUnscaled[4][3] = {{"0.75f", "a", "b25"},
                                                  {"0.25f", "a", "b75"},
                                                  {"0.25f", "cv", "b75"},
                                                  {"0.75f", "cv", "b25"}};
  for (int i = 0; i < 4; ++i) {
    absl::SubstituteAndAppend(
        &h, "$0$1$2$3 = $4;\n", indent, pfx, out_pre, i,
        FormatBilinearStep(fmt.unscaled_horiz_op, cp, kUnscaled[i][0],
                           kUnscaled[i][1], kUnscaled[i][2]));
  }
  return h;
}

enum class YCondMode { kZeroMaskAfter, kInnerBranch, kOuterBranch };
enum class DWWeightLoadMode {
  kRollingScalar,
  kRollingInt4,
  kLocalInt4Fma,
  kLocalScalarAdd2,
  kDirect,
};
enum class DWAccumMode {
  kFma6,
  kAdd6Grouped,
  kAdd6Interleaved,
  kAdd2Combined,
  kDirectAdd2,
  kDirectAppleScoped,
};

struct Row2x2DW3x3Spec {
  BilinearFormat bil;
  bool pre_scaled_16 = true;
  ActivationStyle act_style = ActivationStyle::kTypeCast;
  absl::string_view zero_vec = "(Type)(0.0f)";
  bool exact_x = false;
  YCondMode y_cond_mode = YCondMode::kZeroMaskAfter;
  DWWeightLoadMode load_mode = DWWeightLoadMode::kRollingScalar;
  DWAccumMode accum_mode = DWAccumMode::kAdd2Combined;
  absl::string_view dv_prefix = "dv";
  absl::string_view w_ptr = "w";
  int skip_kp_load_base = -1;
  bool fold_w_offset = true;
  absl::string_view indent = "    ";
};

std::string EmitRow2x2DW3x3(const GpuInfo& gpu_info,
                            const ReLUAttributes* relu1_attr,
                            const Row2x2DW3x3Spec& spec,
                            absl::string_view p_pre, absl::string_view c_pre,
                            bool p_is_3, absl::string_view y_cond, bool for_dw0,
                            bool for_dw1, int w0_base, int w1_base = -1) {
  std::string s;
  const std::string inner = absl::StrCat(spec.indent, "  ");
  if (spec.y_cond_mode == YCondMode::kOuterBranch && !y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0if ($1) {\n", spec.indent, y_cond);
  } else {
    absl::SubstituteAndAppend(&s, "$0{\n", spec.indent);
    if (spec.y_cond_mode == YCondMode::kInnerBranch && !y_cond.empty()) {
      absl::SubstituteAndAppend(&s, "$0if ($1) {\n", inner, y_cond);
    }
  }

  for (int k = 0; k < 4; ++k) {
    if (spec.pre_scaled_16) {
      const absl::string_view hi = p_is_3 ? p_pre : c_pre;
      const absl::string_view lo = p_is_3 ? c_pre : p_pre;
      absl::SubstituteAndAppend(
          &s, "$0$1 m$2 = $3;\n", inner, spec.bil.vec_type, k,
          FormatBilinearStep(spec.bil.op, spec.bil.c_prefix, "3.0f",
                             absl::StrCat(hi, k), absl::StrCat(lo, k)));
    } else {
      const absl::string_view cp = spec.bil.unscaled_c_prefix.empty()
                                       ? spec.bil.c_prefix
                                       : spec.bil.unscaled_c_prefix;
      absl::SubstituteAndAppend(&s, "$0$1 m$2 = $3$4) * $5$2 + $3$6) * $7$2;\n",
                                inner, spec.bil.vec_type, k, cp,
                                p_is_3 ? "0.75f" : "0.25f", p_pre,
                                p_is_3 ? "0.25f" : "0.75f", c_pre);
    }
  }
  for (int k = 0; k < 4; ++k) {
    s += EmitActivation(gpu_info, relu1_attr, absl::StrCat("m", k), "relu1",
                        spec.act_style, inner);
  }
  absl::SubstituteAndAppend(&s, R"($0m0 = x0_ok ? m0 : $1;
$0m3 = x3_ok ? m3 : $1;
)",
                            inner, spec.zero_vec);
  if (!spec.exact_x) {
    absl::SubstituteAndAppend(&s, R"($0m1 = x1_ok ? m1 : $1;
$0m2 = x2_ok ? m2 : $1;
)",
                              inner, spec.zero_vec);
  }
  if (spec.y_cond_mode == YCondMode::kZeroMaskAfter && !y_cond.empty()) {
    absl::SubstituteAndAppend(
        &s, "$0if (!($1)) { m0 = $2; m1 = $2; m2 = $2; m3 = $2; }\n", inner,
        y_cond, spec.zero_vec);
  }

  const std::string dv00 = absl::StrCat(spec.dv_prefix, "_00");
  const std::string dv01 = absl::StrCat(spec.dv_prefix, "_01");
  const std::string dv10 = absl::StrCat(spec.dv_prefix, "_10");
  const std::string dv11 = absl::StrCat(spec.dv_prefix, "_11");
  auto w_idx = [&](int base, int k) {
    return spec.fold_w_offset ? std::to_string(base + k)
                              : absl::StrCat(base, " + ", k);
  };
  auto emit_kp_accum = [&](absl::string_view dl, absl::string_view dr) {
    if (spec.accum_mode == DWAccumMode::kFma6) {
      for (int k = 0; k < 3; ++k) {
        absl::SubstituteAndAppend(&s, "$0$1 = fma(m$2, kp$2, $1);\n", inner, dl,
                                  k);
      }
      for (int k = 0; k < 3; ++k) {
        absl::SubstituteAndAppend(&s, "$0$1 = fma(m$2, kp$3, $1);\n", inner, dr,
                                  k + 1, k);
      }
    } else if (spec.accum_mode == DWAccumMode::kAdd6Grouped) {
      for (int k = 0; k < 3; ++k) {
        absl::SubstituteAndAppend(&s, "$0$1 += m$2 * kp$2;\n", inner, dl, k);
      }
      for (int k = 0; k < 3; ++k) {
        absl::SubstituteAndAppend(&s, "$0$1 += m$2 * kp$3;\n", inner, dr, k + 1,
                                  k);
      }
    } else if (spec.accum_mode == DWAccumMode::kAdd6Interleaved) {
      for (int k = 0; k < 3; ++k) {
        absl::SubstituteAndAppend(&s, R"($0$1 += m$2 * kp$2;
$0$3 += m$4 * kp$2;
)",
                                  inner, dl, k, dr, k + 1);
      }
    } else if (spec.accum_mode == DWAccumMode::kAdd2Combined) {
      absl::SubstituteAndAppend(&s, R"($0$1 += m0 * kp0 + m1 * kp1 + m2 * kp2;
$0$2 += m1 * kp0 + m2 * kp1 + m3 * kp2;
)",
                                inner, dl, dr);
    }
  };

  if (spec.load_mode == DWWeightLoadMode::kRollingScalar ||
      spec.load_mode == DWWeightLoadMode::kRollingInt4) {
    if (for_dw1) emit_kp_accum(dv10, dv11);
    if (for_dw0) {
      if (w0_base != spec.skip_kp_load_base) {
        if (spec.load_mode == DWWeightLoadMode::kRollingInt4) {
          absl::SubstituteAndAppend(&s, R"($0{
$0  int4 kp01 = ((__global const int4*)($1 + $2))[0];
$0  kp0 = as_half4(kp01.xy);
$0  kp1 = as_half4(kp01.zw);
$0}
$0kp2 = $1[$3];
)",
                                    inner, spec.w_ptr, w0_base,
                                    w_idx(w0_base, 2));
        } else {
          for (int k = 0; k < 3; ++k) {
            absl::SubstituteAndAppend(&s, "$0kp$1 = $2[$3];\n", inner, k,
                                      spec.w_ptr, w_idx(w0_base, k));
          }
        }
      }
      emit_kp_accum(dv00, dv01);
    }
  } else if (spec.load_mode == DWWeightLoadMode::kLocalInt4Fma) {
    absl::SubstituteAndAppend(
        &s, R"($0int4 k01 = ((__global const int4*)($1 + $2))[0];
$0half4 k0 = as_half4(k01.xy);
$0$3 = fma(m0, k0, $3);
$0$4 = fma(m1, k0, $4);
$0half4 k1 = as_half4(k01.zw);
$0$3 = fma(m1, k1, $3);
$0$4 = fma(m2, k1, $4);
$0half4 k2 = $1[$5];
$0$3 = fma(m2, k2, $3);
$0$4 = fma(m3, k2, $4);
)",
        inner, spec.w_ptr, w0_base, dv00, dv01, w_idx(w0_base, 2));
  } else if (spec.load_mode == DWWeightLoadMode::kLocalScalarAdd2) {
    for (int k = 0; k < 3; ++k) {
      absl::SubstituteAndAppend(&s, "$0half4 k$1 = $2[$3];\n", inner, k,
                                spec.w_ptr, w_idx(w0_base, k));
    }
    absl::SubstituteAndAppend(&s, R"($0$1 += m0 * k0 + m1 * k1 + m2 * k2;
$0$2 += m1 * k0 + m2 * k1 + m3 * k2;
)",
                              inner, dv00, dv01);
  } else if (spec.accum_mode == DWAccumMode::kDirectAppleScoped) {
    for (int k = 0; k < 3; ++k) {
      auto emit_pair = [&](absl::string_view dl, absl::string_view dr, int wb) {
        absl::SubstituteAndAppend(&s, R"($0{
$0  Type kw = $1[$2];
$0  $3 += m$4 * kw;
$0  $5 += m$6 * kw;
$0}
)",
                                  inner, spec.w_ptr, wb + k, dl, k, dr, k + 1);
      };
      if (for_dw0) emit_pair(dv00, dv01, w0_base);
      if (for_dw1) emit_pair(dv10, dv11, w1_base);
    }
  } else {
    auto emit_direct = [&](absl::string_view dl, absl::string_view dr, int wb) {
      absl::SubstituteAndAppend(
          &s, R"($0$1 += m0 * $2[$3] + m1 * $2[$4] + m2 * $2[$5];
$0$6 += m1 * $2[$3] + m2 * $2[$4] + m3 * $2[$5];
)",
          inner, dl, spec.w_ptr, wb + 0, wb + 1, wb + 2, dr);
    };
    if (for_dw0) emit_direct(dv00, dv01, w0_base);
    if (for_dw1) emit_direct(dv10, dv11, w1_base);
  }

  if (spec.y_cond_mode == YCondMode::kInnerBranch && !y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0}\n", inner);
  }
  absl::SubstituteAndAppend(&s, "$0}\n", spec.indent);
  return s;
}

std::string EmitBilinearRows12DW2x2(
    const GpuInfo& gpu_info, const ReLUAttributes* relu1_attr,
    const Row2x2DW3x3Spec& rspec, absl::string_view outer_indent,
    absl::string_view horiz_indent, absl::string_view load_row1,
    absl::string_view load_row2, bool declare_ch_inline,
    bool declare_ch_before_load, bool exact_y, int w_row0, int w_row1,
    int w_row2) {
  const std::string inner = absl::StrCat(outer_indent, "  ");
  const bool is_direct = (rspec.load_mode == DWWeightLoadMode::kDirect);
  auto emit_r = [&](bool p3, absl::string_view yc, bool d0, bool d1, int wb0,
                    int wb1) {
    return EmitRow2x2DW3x3(gpu_info, relu1_attr, rspec, "ph", "ch", p3, yc, d0,
                           d1, wb0, wb1);
  };
  auto emit_blk = [&](absl::string_view load_row, bool is_row1) {
    std::string b = absl::StrCat(outer_indent, "{\n");
    if (!declare_ch_inline && declare_ch_before_load) {
      absl::SubstituteAndAppend(&b, "$0$1 ch0, ch1, ch2, ch3;\n", inner,
                                rspec.bil.vec_type);
    }
    b += load_row;
    if (!declare_ch_inline && !declare_ch_before_load) {
      absl::SubstituteAndAppend(&b, "$0$1 ch0, ch1, ch2, ch3;\n", inner,
                                rspec.bil.vec_type);
    }
    b += EmitBilinearHoriz4(rspec.bil, rspec.pre_scaled_16, "ch", horiz_indent,
                            declare_ch_inline);
    if (is_row1) {
      b += emit_r(true, "y0_ok", true, false, w_row0, -1);
      b += emit_r(false, exact_y ? "" : "y1_ok", true, true, w_row1,
                  is_direct ? w_row0 : -1);
      absl::SubstituteAndAppend(
          &b, "$0ph0 = ch0; ph1 = ch1; ph2 = ch2; ph3 = ch3;\n", inner);
    } else {
      b += emit_r(true, exact_y ? "" : "y2_ok", true, true, w_row2,
                  is_direct ? w_row1 : -1);
      b += emit_r(false, "y3_ok", false, true, is_direct ? -1 : 0,
                  is_direct ? w_row2 : -1);
    }
    absl::SubstituteAndAppend(&b, "$0}\n", outer_indent);
    return b;
  };
  return absl::StrCat(emit_blk(load_row1, true), emit_blk(load_row2, false));
}

struct AdrenoVertStreamSpec {
  bool pre_scaled_16 = true;
  bool reuse_m = true;
  bool inner_y_branch = false;
  absl::string_view mad_const = "(Type)(3.0f)";
  absl::string_view unscaled_prefix = "(SType)(";
  absl::string_view zero_vec = "(Type)(0.0f)";
  ActivationStyle act_style = ActivationStyle::kTypeCast;
  absl::string_view dv_prefix = "dv";
  absl::string_view w_name = "weights_cache";
  bool exact_tile = false;
  absl::string_view indent = "      ";
};

std::string EmitAdrenoVertStream2x2(const GpuInfo& gpu_info,
                                    const ReLUAttributes* relu1_attr,
                                    const AdrenoVertStreamSpec& spec,
                                    bool p_is_3, absl::string_view y_cond,
                                    int w0_idx, int w1_idx) {
  const std::string inner = absl::StrCat(spec.indent, "  ");
  auto emit_v = [&](absl::string_view dst_v, absl::string_view pv,
                    absl::string_view cv_n) {
    if (spec.pre_scaled_16) {
      return absl::Substitute("$0Type $1 = mad($2, $3, $4);\n", inner, dst_v,
                              spec.mad_const, p_is_3 ? pv : cv_n,
                              p_is_3 ? cv_n : pv);
    }
    return absl::Substitute("$0Type $1 = $2$3) * $4 + $2$5) * $6;\n", inner,
                            dst_v, spec.unscaled_prefix,
                            p_is_3 ? "0.75f" : "0.25f", pv,
                            p_is_3 ? "0.25f" : "0.75f", cv_n);
  };
  auto emit_h = [&](absl::string_view mn, absl::string_view hi,
                    absl::string_view lo, absl::string_view x_cond) {
    std::string r =
        spec.pre_scaled_16
            ? absl::Substitute("$0$1$2 = mad($3, $4, $5);\n", inner,
                               spec.reuse_m ? "" : "Type ", mn, spec.mad_const,
                               hi, lo)
            : absl::Substitute("$0$1$2 = $30.75f) * $4 + $30.25f) * $5;\n",
                               inner, spec.reuse_m ? "" : "Type ", mn,
                               spec.unscaled_prefix, hi, lo);
    r += EmitActivation(gpu_info, relu1_attr, mn, "relu1", spec.act_style,
                        inner);
    // Keep weights_cache accesses out of divergent `if (y_cond)` branches when
    // !inner_y_branch (Adreno 7xx LLVM fails with CL_OUT_OF_HOST_MEMORY when
    // dynamic-offset __constant wave-memory reads sit inside nested branches).
    const bool mask_y_inline = !spec.inner_y_branch && !y_cond.empty();
    if (!x_cond.empty() && mask_y_inline) {
      absl::SubstituteAndAppend(&r, "$0$1 = ($2 && $3) ? $1 : $4;\n", inner, mn,
                                x_cond, y_cond, spec.zero_vec);
    } else if (!x_cond.empty()) {
      absl::SubstituteAndAppend(&r, "$0$1 = $2 ? $1 : $3;\n", inner, mn, x_cond,
                                spec.zero_vec);
    } else if (mask_y_inline) {
      absl::SubstituteAndAppend(&r, "$0$1 = $2 ? $1 : $3;\n", inner, mn, y_cond,
                                spec.zero_vec);
    }
    return r;
  };
  auto emit_mac = [&](absl::string_view dv_sub, absl::string_view mv, int wi) {
    return absl::Substitute("$0$1_$2 += $3 * $4[$5];\n", inner, spec.dv_prefix,
                            dv_sub, mv, spec.w_name, wi);
  };

  std::string s;
  absl::SubstituteAndAppend(&s, "$0{\n", spec.indent);
  if (spec.inner_y_branch && !y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0if ($1) {\n", inner, y_cond);
  }

  s += emit_v("ya", "pa", "ca");
  s += emit_v("yb", "pb", "cb");
  if (spec.reuse_m) {
    absl::SubstituteAndAppend(&s, "$0Type m;\n", inner);
    s += emit_h("m", "ya", "yb", "x0_ok");
    if (w0_idx >= 0) s += emit_mac("00", "m", w0_idx + 0);
    if (w1_idx >= 0) s += emit_mac("10", "m", w1_idx + 0);
    s += emit_h("m", "yb", "ya", spec.exact_tile ? "" : "x1_ok");
    if (w0_idx >= 0) {
      s += emit_mac("00", "m", w0_idx + 1);
      s += emit_mac("01", "m", w0_idx + 0);
    }
    if (w1_idx >= 0) {
      s += emit_mac("10", "m", w1_idx + 1);
      s += emit_mac("11", "m", w1_idx + 0);
    }
    s += emit_v("yc", "pc", "cc");
    s += emit_h("m", "yb", "yc", spec.exact_tile ? "" : "x2_ok");
    if (w0_idx >= 0) {
      s += emit_mac("00", "m", w0_idx + 2);
      s += emit_mac("01", "m", w0_idx + 1);
    }
    if (w1_idx >= 0) {
      s += emit_mac("10", "m", w1_idx + 2);
      s += emit_mac("11", "m", w1_idx + 1);
    }
    s += emit_h("m", "yc", "yb", "x3_ok");
    if (w0_idx >= 0) s += emit_mac("01", "m", w0_idx + 2);
    if (w1_idx >= 0) s += emit_mac("11", "m", w1_idx + 2);
  } else {
    auto emit_pair = [&](absl::string_view ml, absl::string_view mr, int col) {
      if (w0_idx >= 0) {
        s += emit_mac("00", ml, w0_idx + col);
        s += emit_mac("01", mr, w0_idx + col);
      }
      if (w1_idx >= 0) {
        s += emit_mac("10", ml, w1_idx + col);
        s += emit_mac("11", mr, w1_idx + col);
      }
    };
    s += emit_h("ma", "ya", "yb", "x0_ok");
    s += emit_h("mb", "yb", "ya", spec.exact_tile ? "" : "x1_ok");
    emit_pair("ma", "mb", 0);
    s += emit_v("yc", "pc", "cc");
    s += emit_h("mc", "yb", "yc", spec.exact_tile ? "" : "x2_ok");
    emit_pair("mb", "mc", 1);
    s += emit_h("md", "yc", "yb", "x3_ok");
    emit_pair("mc", "md", 2);
  }

  if (spec.inner_y_branch && !y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0}\n", inner);
  }
  absl::SubstituteAndAppend(&s, "$0}\n", spec.indent);
  return s;
}

struct MaliVertStreamSpec {
  bool pre_scaled_16 = true;
  bool unscaled_v_uses_mul_add = false;
  ActivationStyle act_style = ActivationStyle::kHalf4;
  absl::string_view dv_prefix = "dv";
  bool exact_x = false;
  bool compact_col_fma = false;
  absl::string_view indent = "      ";
};

std::string EmitMaliVertStream(
    const GpuInfo& gpu_info, const ReLUAttributes* relu1_attr,
    const MaliVertStreamSpec& spec, absl::string_view p_a,
    absl::string_view p_b, absl::string_view p_c, absl::string_view c_a,
    absl::string_view c_b, absl::string_view c_c, bool p_is_3,
    absl::string_view ow_a, absl::string_view ow_b, absl::string_view ow_c,
    absl::string_view y_cond, absl::string_view w0_base_expr, int w0_base,
    int w1_base) {
  const std::string inner = absl::StrCat(spec.indent, "  ");
  const bool decl_y = ow_a.empty();
  const absl::string_view ya = decl_y ? "ya" : ow_a;
  const absl::string_view yb = decl_y ? "yb" : ow_b;
  const absl::string_view yc = decl_y ? "yc" : ow_c;
  const absl::string_view pfx = decl_y ? "half4 " : "";

  auto emit_v = [&](absl::string_view dst_v, absl::string_view pv,
                    absl::string_view cv_n) {
    if (spec.pre_scaled_16) {
      return absl::Substitute("$0$1$2 = fma((half)(3.0f), $3, $4);\n", inner,
                              pfx, dst_v, p_is_3 ? pv : cv_n,
                              p_is_3 ? cv_n : pv);
    }
    if (spec.unscaled_v_uses_mul_add) {
      return absl::Substitute("$0$1$2 = (half)($3) * $4 + (half)($5) * $6;\n",
                              inner, pfx, dst_v, p_is_3 ? "0.75f" : "0.25f", pv,
                              p_is_3 ? "0.25f" : "0.75f", cv_n);
    }
    return absl::Substitute(
        "$0$1$2 = fma((half)(0.75f), $3, (half)(0.25f) * $4);\n", inner, pfx,
        dst_v, p_is_3 ? pv : cv_n, p_is_3 ? cv_n : pv);
  };
  auto emit_h1 = [&](absl::string_view m_name, absl::string_view hi_y,
                     absl::string_view lo_y, absl::string_view x_cond) {
    std::string r =
        spec.pre_scaled_16
            ? absl::Substitute("$0half4 $1 = fma((half)(3.0f), $2, $3);\n",
                               inner, m_name, hi_y, lo_y)
            : absl::Substitute(
                  "$0half4 $1 = fma((half)(0.75f), $2, (half)(0.25f) * $3);\n",
                  inner, m_name, hi_y, lo_y);
    r += EmitActivation(gpu_info, relu1_attr, m_name, "relu1", spec.act_style,
                        inner);
    if (!x_cond.empty()) {
      absl::SubstituteAndAppend(&r, "$0$1 = $2 ? $1 : (half4)(0.0f);\n", inner,
                                m_name, x_cond);
    }
    return r;
  };
  auto emit_col_fma = [&](absl::string_view ml, absl::string_view mr, int col) {
    if (spec.compact_col_fma) {
      return absl::Substitute(
          "$0{ half4 kw = w[$1 + $2]; $3_00 = fma($4, kw, $3_00); $3_01 = "
          "fma($5, kw, $3_01); }\n",
          inner, w0_base_expr, col, spec.dv_prefix, ml, mr);
    }
    std::string r;
    auto emit_pair = [&](absl::string_view d0, absl::string_view d1, int wb) {
      absl::SubstituteAndAppend(&r, R"($0{
$0  half4 kw = w[$1];
$0  $2_$3 = fma($4, kw, $2_$3);
$0  $2_$5 = fma($6, kw, $2_$5);
$0}
)",
                                inner, wb + col, spec.dv_prefix, d0, ml, d1,
                                mr);
    };
    if (w0_base >= 0) emit_pair("00", "01", w0_base);
    if (w1_base >= 0) emit_pair("10", "11", w1_base);
    return r;
  };

  std::string s = absl::StrCat(spec.indent, "{\n");
  if (!y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0if ($1) {\n", inner, y_cond);
  }
  s += emit_v(ya, p_a, c_a);
  s += emit_v(yb, p_b, c_b);
  s += emit_h1("ma", ya, yb, "x0_ok");
  s += emit_h1("mb", yb, ya, spec.exact_x ? "" : "x1_ok");
  s += emit_col_fma("ma", "mb", 0);
  s += emit_v(yc, p_c, c_c);
  s += emit_h1("mc", yb, yc, spec.exact_x ? "" : "x2_ok");
  s += emit_col_fma("mb", "mc", 1);
  s += emit_h1("md", yc, yb, "x3_ok");
  s += emit_col_fma("mc", "md", 2);
  if (!y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0}\n", inner);
  }
  absl::SubstituteAndAppend(&s, "$0}\n", spec.indent);
  return s;
}

std::string EmitMali4x1BoundsMask(absl::string_view indent, bool exact_x,
                                  bool exact_y, absl::string_view w_expr,
                                  absl::string_view h_expr, bool declare_var) {
  std::string c;
  absl::SubstituteAndAppend(
      &c,
      "$0$1((ox0 - 1 >= 0 && ox0 - 1 < $2) ? 1 : 0) | ((ox0 + 4 < $2) ? 2 : 0) "
      "| ((oy0 - 1 >= 0 && oy0 - 1 < $3) ? 64 : 0) | ((oy0 + 1 < $3) ? 128 : "
      "0)",
      indent, declare_var ? "int bmask = " : "bmask = ", w_expr, h_expr);
  if (!exact_x) {
    absl::SubstituteAndAppend(
        &c,
        " | ((ox0 < $0) ? 4 : 0) | ((ox0 + 1 < $0) ? 8 : 0) | ((ox0 + 2 < $0) "
        "? 16 : 0) | ((ox0 + 3 < $0) ? 32 : 0)",
        w_expr);
  }
  if (!exact_y) {
    absl::SubstituteAndAppend(&c, " | ((oy0 < $0) ? 256 : 0)", h_expr);
  }
  c += ";\n";
  return c;
}

std::string EmitMali4x1Row(const GpuInfo& gpu_info,
                           const ReLUAttributes* relu1_attr, bool exact_x,
                           absl::string_view dv_prefix,
                           absl::string_view indent, absl::string_view hi_pre,
                           absl::string_view lo_pre, absl::string_view y_cond,
                           int w_base, absl::string_view overwrite_pre) {
  const std::string inner = absl::StrCat(indent, "  ");
  const bool ow = !overwrite_pre.empty();
  const std::string ya = ow ? absl::StrCat(overwrite_pre, "a") : "yp";
  const std::string yb = ow ? absl::StrCat(overwrite_pre, "b") : "yc";
  const std::string yc = ow ? absl::StrCat(overwrite_pre, "c") : "yp";
  const std::string yd = ow ? absl::StrCat(overwrite_pre, "d") : "yc";
  auto emit_m = [&](absl::string_view mn, absl::string_view hi_y,
                    absl::string_view lo_y, absl::string_view x_cond) {
    std::string r;
    absl::SubstituteAndAppend(&r, "$0half4 $1 = fma((half)(3.0f), $2, $3);\n",
                              inner, mn, hi_y, lo_y);
    r += EmitActivation(gpu_info, relu1_attr, mn, "relu1",
                        ActivationStyle::kHalf4MaliFastZero, inner);
    if (!x_cond.empty()) {
      absl::SubstituteAndAppend(&r, "$0$1 = ($2) ? $1 : (half4)(0.0f);\n",
                                inner, mn, x_cond);
    }
    return r;
  };
  std::string s = absl::StrCat(indent, "{\n");
  if (!y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0if ($1) {\n", inner, y_cond);
  }
  absl::SubstituteAndAppend(
      &s, R"($0int4 kw01 = ((__global const int4*)(w + $1))[0];
$0half4 kw0 = as_half4(kw01.xy);
$0half4 kw1 = as_half4(kw01.zw);
$0$2$3 = fma((half)(3.0f), $4a, $5a);
$0$6$7 = fma((half)(3.0f), $4b, $5b);
$0{
)",
      inner, w_base, ow ? "" : "half4 ", ya, hi_pre, lo_pre, ow ? "" : "half4 ",
      yb);
  s += emit_m("m0", ya, yb, "bmask & 1");
  absl::SubstituteAndAppend(&s, R"($0$1_0 = fma(m0, kw0, $1_0);
$0}
$0{
)",
                            inner, dv_prefix);
  s += emit_m("m1", yb, ya, exact_x ? "" : "bmask & 4");
  absl::SubstituteAndAppend(&s, R"($0$1_1 = fma(m1, kw0, $1_1);
$0$1_0 = fma(m1, kw1, $1_0);
$0}
$0$2 = fma((half)(3.0f), $3c, $4c);
$0half4 kw2 = w[$5];
$0{
)",
                            inner, dv_prefix, yc, hi_pre, lo_pre, w_base + 2);
  s += emit_m("m2", yb, yc, exact_x ? "" : "bmask & 8");
  absl::SubstituteAndAppend(&s, R"($0$1_2 = fma(m2, kw0, $1_2);
$0$1_1 = fma(m2, kw1, $1_1);
$0$1_0 = fma(m2, kw2, $1_0);
$0}
$0{
)",
                            inner, dv_prefix);
  s += emit_m("m3", yc, yb, exact_x ? "" : "bmask & 16");
  absl::SubstituteAndAppend(&s, R"($0$1_3 = fma(m3, kw0, $1_3);
$0$1_2 = fma(m3, kw1, $1_2);
$0$1_1 = fma(m3, kw2, $1_1);
$0}
$0$2 = fma((half)(3.0f), $3d, $4d);
$0{
)",
                            inner, dv_prefix, yd, hi_pre, lo_pre);
  s += emit_m("m4", yc, yd, exact_x ? "" : "bmask & 32");
  absl::SubstituteAndAppend(&s, R"($0$1_3 = fma(m4, kw1, $1_3);
$0$1_2 = fma(m4, kw2, $1_2);
$0}
$0{
)",
                            inner, dv_prefix);
  s += emit_m("m5", yd, yc, "bmask & 2");
  absl::SubstituteAndAppend(&s, R"($0$1_3 = fma(m5, kw2, $1_3);
$0}
)",
                            inner, dv_prefix);
  if (!y_cond.empty()) {
    absl::SubstituteAndAppend(&s, "$0}\n", inner);
  }
  absl::SubstituteAndAppend(&s, "$0}\n", indent);
  return s;
}

std::string EmitMali4x1RowBranch(const GpuInfo& gpu_info,
                                 const ReLUAttributes* relu1_attr, bool exact_x,
                                 bool exact_y, absl::string_view dv_prefix,
                                 absl::string_view indent, int dw_w_off,
                                 int dw_row_stride, bool is_top) {
  const std::string b_ind = absl::StrCat(indent, "  ");
  auto r = [&](absl::string_view hi, absl::string_view lo, absl::string_view yc,
               int row, absl::string_view ow) {
    return EmitMali4x1Row(gpu_info, relu1_attr, exact_x, dv_prefix, indent, hi,
                          lo, yc, dw_w_off + row * dw_row_stride, ow);
  };
  if (is_top) {
    std::string s;
    absl::SubstituteAndAppend(&s, "$0if (!is_odd) {\n", b_ind);
    s += r("t", "c", "bmask & 64", 0, "");
    s += r("c", "t", exact_y ? "" : "bmask & 256", 1, "t");
    absl::SubstituteAndAppend(&s, "$0} else {\n", b_ind);
    s += r("c", "t", "bmask & 64", 0, "t");
    absl::SubstituteAndAppend(&s, "$0}\n", b_ind);
    return s;
  }
  std::string s;
  absl::SubstituteAndAppend(&s, "$0if (!is_odd) {\n", b_ind);
  s += r("c", "b", "bmask & 128", 2, "b");
  absl::SubstituteAndAppend(&s, "$0} else {\n", b_ind);
  s += r("c", "b", exact_y ? "" : "bmask & 256", 1, "");
  s += r("b", "c", "bmask & 128", 2, "b");
  absl::SubstituteAndAppend(&s, "$0}\n", b_ind);
  return s;
}

std::string EmitMali4x1SelfSkip(absl::string_view tensor_name, int dst_slices) {
  std::string c;
  for (int d = 0; d < dst_slices; ++d) {
    absl::SubstituteAndAppend(&c, R"(    {
      half4 y0 = fma((half)(0.75f), args.$0.Read(u_m, v_0, $1), (half)(0.25f) * args.$0.Read(u_m, v_a, $1));
      half4 y1 = fma((half)(0.75f), args.$0.Read(u_0, v_0, $1), (half)(0.25f) * args.$0.Read(u_0, v_a, $1));
      acc_0_$1 += fma((half)(0.75f), y1, (half)(0.25f) * y0);
      half4 y2 = fma((half)(0.75f), args.$0.Read(u_1, v_0, $1), (half)(0.25f) * args.$0.Read(u_1, v_a, $1));
      acc_1_$1 += fma((half)(0.75f), y1, (half)(0.25f) * y2);
      acc_2_$1 += fma((half)(0.75f), y2, (half)(0.25f) * y1);
      half4 y3 = fma((half)(0.75f), args.$0.Read(u_p, v_0, $1), (half)(0.25f) * args.$0.Read(u_p, v_a, $1));
      acc_3_$1 += fma((half)(0.75f), y2, (half)(0.25f) * y3);
    }
)",
                              tensor_name, d);
  }
  return c;
}

std::string EmitSelfSkip2x1Mali(absl::string_view tensor_name,
                                absl::string_view slice_expr,
                                absl::string_view acc_suf,
                                absl::string_view v_adj_var, bool reuse_s1_vars,
                                absl::string_view indent) {
  std::string c;
  c += EmitLoadSrcRow3("v_0", slice_expr, "s1m", "s10", "s1p", "half4", indent,
                       tensor_name);
  absl::SubstituteAndAppend(
      &c, R"($0half4 h1_0 = fma((half)(0.25f), s1m, (half)(0.75f) * s10);
$0half4 h1_1 = fma((half)(0.25f), s1p, (half)(0.75f) * s10);
)",
      indent);
  if (v_adj_var == "v_adj") {
    absl::SubstituteAndAppend(&c, "$0int v_adj = is_odd ? v_p : v_m;\n",
                              indent);
  }
  if (reuse_s1_vars) {
    c += EmitLoadSrcRow3(v_adj_var, slice_expr, "s1m", "s10", "s1p", "", indent,
                         tensor_name);
    absl::SubstituteAndAppend(
        &c, R"($0half4 ha_0 = fma((half)(0.25f), s1m, (half)(0.75f) * s10);
$0half4 ha_1 = fma((half)(0.25f), s1p, (half)(0.75f) * s10);
)",
        indent);
  } else {
    c += EmitLoadSrcRow3(v_adj_var, slice_expr, "sam", "sa0", "sap", "half4",
                         indent, tensor_name);
    absl::SubstituteAndAppend(
        &c, R"($0half4 ha_0 = fma((half)(0.25f), sam, (half)(0.75f) * sa0);
$0half4 ha_1 = fma((half)(0.25f), sap, (half)(0.75f) * sa0);
)",
        indent);
  }
  absl::SubstituteAndAppend(
      &c, R"($0acc_00_$1 += fma((half)(0.25f), ha_0, (half)(0.75f) * h1_0);
$0acc_01_$1 += fma((half)(0.25f), ha_1, (half)(0.75f) * h1_1);
)",
      indent, acc_suf);
  return c;
}

enum class MaliConv2AccumMode { kInt4Fma, kScalarFma, kScalarMulAdd };

std::string EmitMaliConv2FmaAccum(MaliConv2AccumMode mode, int n_slices,
                                  int base_off, absl::string_view dv_prefix,
                                  const std::vector<absl::string_view>& tags,
                                  absl::string_view indent) {
  std::string c;
  for (int s = 0; s < n_slices; ++s) {
    const int off = base_off + s * 4;
    if (mode == MaliConv2AccumMode::kInt4Fma) {
      for (int pair = 0; pair < 2; ++pair) {
        const int ch0 = pair * 2;
        const int ch1 = pair * 2 + 1;
        absl::SubstituteAndAppend(&c, R"($0{
$0  int4 cw01 = ((__global const int4*)(w + $1))[0];
$0  half4 cw0 = as_half4(cw01.xy);
)",
                                  indent, off + ch0);
        for (absl::string_view tag : tags) {
          absl::SubstituteAndAppend(
              &c, "$0  acc_$1_$2 = fma(cw0, $3_$1$4, acc_$1_$2);\n", indent,
              tag, s, dv_prefix, kComps[ch0]);
        }
        absl::SubstituteAndAppend(&c, "$0  half4 cw1 = as_half4(cw01.zw);\n",
                                  indent);
        for (absl::string_view tag : tags) {
          absl::SubstituteAndAppend(
              &c, "$0  acc_$1_$2 = fma(cw1, $3_$1$4, acc_$1_$2);\n", indent,
              tag, s, dv_prefix, kComps[ch1]);
        }
        absl::SubstituteAndAppend(&c, "$0}\n", indent);
      }
    } else if (mode == MaliConv2AccumMode::kScalarFma) {
      for (int ch = 0; ch < 4; ++ch) {
        absl::SubstituteAndAppend(&c, R"($0{
$0  half4 cw = w[$1];
)",
                                  indent, off + ch);
        for (absl::string_view tag : tags) {
          absl::SubstituteAndAppend(
              &c, "$0  acc_$1_$2 = fma(cw, $3_$1$4, acc_$1_$2);\n", indent, tag,
              s, dv_prefix, kComps[ch]);
        }
        absl::SubstituteAndAppend(&c, "$0}\n", indent);
      }
    } else {
      absl::SubstituteAndAppend(&c, "$0{\n", indent);
      for (int ch = 0; ch < 4; ++ch) {
        absl::SubstituteAndAppend(&c, "$0  half4 cw$1 = w[$2];\n", indent, ch,
                                  off + ch);
      }
      for (absl::string_view tag : tags) {
        absl::SubstituteAndAppend(&c,
                                  "$0  acc_$1_$2 += $3_$1.x * cw0 + $3_$1.y * "
                                  "cw1 + $3_$1.z * cw2 + $3_$1.w * cw3;\n",
                                  indent, tag, s, dv_prefix);
      }
      absl::SubstituteAndAppend(&c, "$0}\n", indent);
    }
  }
  return c;
}

std::string EmitBilinear2x2CellToMidTile(
    const GpuInfo& gpu_info, const ReLUAttributes* relu1_attr,
    absl::string_view tile_idx, int small_stride, bool compute_coords,
    absl::string_view hu_expr, absl::string_view hv_expr,
    absl::string_view sbi_var, absl::string_view hy_var,
    absl::string_view hx_var, absl::string_view x0_ok, absl::string_view x1_ok,
    absl::string_view y0_ok, absl::string_view y1_ok, bool skip_x1_y1_check,
    bool pre_scaled_16, absl::string_view scal_cast) {
  constexpr absl::string_view kZero = "ucl::Init<Type>(0.0f)";
  std::string sc = "      {\n";
  if (compute_coords) {
    absl::SubstituteAndAppend(&sc, "        int $0 = ($1) * $2 + ($3);\n",
                              sbi_var, hv_expr, small_stride, hu_expr);
  }
  absl::SubstituteAndAppend(&sc, R"(        Type s00 = small_tile[$0][$1];
        Type s01 = small_tile[$0][$1 + 1];
        Type s10 = small_tile[$0][$1 + $2];
        Type s11 = small_tile[$0][$1 + $3];
)",
                            tile_idx, sbi_var, small_stride, small_stride + 1);
  auto emit_pair = [&](absl::string_view dst, absl::string_view a,
                       absl::string_view b) {
    if (pre_scaled_16) {
      absl::SubstituteAndAppend(&sc, "        Type $0 = $13.0f) * $2 + $3;\n",
                                dst, scal_cast, a, b);
    } else {
      absl::SubstituteAndAppend(
          &sc, "        Type $0 = $10.75f) * $2 + $10.25f) * $3;\n", dst,
          scal_cast, a, b);
    }
  };
  emit_pair("h00", "s00", "s01");
  emit_pair("h01", "s01", "s00");
  emit_pair("h10", "s10", "s11");
  emit_pair("h11", "s11", "s10");
  emit_pair("m00", "h00", "h10");
  emit_pair("m01", "h01", "h11");
  emit_pair("m10", "h10", "h00");
  emit_pair("m11", "h11", "h01");
  for (const char* tag : kTags2x2) {
    sc += EmitActivation(gpu_info, relu1_attr, absl::StrCat("m", tag), "relu1",
                         ActivationStyle::kUclInit, "        ");
  }
  absl::SubstituteAndAppend(&sc, "        m00 = ($0 && $1) ? m00 : $2;\n",
                            x0_ok, y0_ok, kZero);
  if (skip_x1_y1_check) {
    absl::SubstituteAndAppend(&sc, R"(        m01 = $0 ? m01 : $1;
        m10 = $2 ? m10 : $1;
)",
                              y0_ok, kZero, x0_ok);
  } else {
    absl::SubstituteAndAppend(&sc, R"(        m01 = ($0 && $1) ? m01 : $2;
        m10 = ($3 && $4) ? m10 : $2;
        m11 = ($0 && $4) ? m11 : $2;
)",
                              x1_ok, y0_ok, kZero, x0_ok, y1_ok);
  }
  if (compute_coords) {
    absl::SubstituteAndAppend(&sc, R"(        int $0 = ($1) * 2;
        int $2 = ($3) * 2;
)",
                              hy_var, hv_expr, hx_var, hu_expr);
  }
  absl::SubstituteAndAppend(&sc, R"(        mid_tile[$0][$1][$2] = m00;
        mid_tile[$0][$1][$2 + 1] = m01;
        mid_tile[$0][$1 + 1][$2] = m10;
        mid_tile[$0][$1 + 1][$2 + 1] = m11;
      }
)",
                            tile_idx, hy_var, hx_var);
  return sc;
}

void EmitMaliStage1HaloConv1(int c_in, int src_slices, int wg_x, int wg_threads,
                             int tile_w, int tile_h, int src_halo_w,
                             int src_halo_pixels, int halo_iters,
                             const MaliCommutedLayout& L,
                             absl::string_view sc_bound, bool is_mali_g2,
                             bool force_multi_pixel_with_scoped_tid,
                             std::string* c) {
  std::vector<std::string> mv_names;
  std::vector<std::string> in_prefixes;
  mv_names.reserve(halo_iters);
  in_prefixes.reserve(halo_iters);
  for (int it = 0; it < halo_iters; ++it) {
    mv_names.push_back(absl::StrCat("mv_", it));
    in_prefixes.push_back(absl::StrCat("in_", it, "_"));
  }
  auto emit_halo_coord = [&](absl::string_view ind, int it,
                             absl::string_view suf, bool always_active) {
    absl::SubstituteAndAppend(c, "$0int p$1 = tid + $2;\n", ind, suf,
                              it * wg_threads);
    if (!always_active && !suf.empty()) {
      absl::SubstituteAndAppend(c, "$0bool active$1 = p$1 < $2;\n", ind, suf,
                                src_halo_pixels);
    } else if (!always_active) {
      absl::SubstituteAndAppend(c, "$0if (p < $1) {\n", ind, src_halo_pixels);
    }
    absl::SubstituteAndAppend(c, R"($0int hv$1 = p$1 / $2;
$0int hu$1 = p$1 - hv$1 * $2;
$0int su$1 = clamp(src_base_x + hu$1 - 1, 0, args.src_tensor.Width() - 1);
$0int sv$1 = clamp(src_base_y + hv$1 - 1, 0, args.src_tensor.Height() - 1);
)",
                              ind, suf, src_halo_w);
  };

  if (is_mali_g2) {
    absl::SubstituteAndAppend(c, R"(    for (int cs = 0; cs < $0; ++cs) {
      __global const half4* w = w_all + $1 + (ms_base + cs) * $2;
      half4 c1_b = w[0];
)",
                              sc_bound, L.header_vec4, L.slice_stride);
    for (int it = 0; it < halo_iters; ++it) {
      absl::SubstituteAndAppend(c, "      half4 mv_$0 = c1_b;\n", it);
    }
    EmitMaliScalarW4Conv1(c_in, src_slices, L.c1_w_off, mv_names, in_prefixes,
                          "      ", c);
    for (int it = 0; it < halo_iters; ++it) {
      const bool always_active = ((it + 1) * wg_threads <= src_halo_pixels);
      absl::SubstituteAndAppend(
          c, "$0small_tile[cs][hv_$1][hu_$1] = mv_$1;\n",
          always_active ? "      "
                        : absl::StrCat("      if (active_", it, ") "),
          it);
    }
    *c += "    }\n";
    return;
  }

  if (force_multi_pixel_with_scoped_tid ||
      (halo_iters <= 2 && src_slices <= 2)) {
    *c += "    {\n";
    if (force_multi_pixel_with_scoped_tid) {
      absl::SubstituteAndAppend(c, R"(      int tid = ly * $0 + lx;
      int src_base_x = (int)(ucl::GetGroupId<0>()) * $1;
      int src_base_y = (int)(ucl::GetGroupId<1>()) * $2;
)",
                                wg_x, tile_w / 2, tile_h / 2);
    }
    for (int it = 0; it < halo_iters; ++it) {
      const bool always_active = ((it + 1) * wg_threads <= src_halo_pixels);
      emit_halo_coord("      ", it, absl::StrCat("_", it), always_active);
      for (int s = 0; s < src_slices; ++s) {
        if (always_active) {
          absl::SubstituteAndAppend(c,
                                    "      half4 in_$0_$1 = "
                                    "args.src_tensor.Read(su_$0, sv_$0, $1);\n",
                                    it, s);
        } else {
          absl::SubstituteAndAppend(
              c,
              "      half4 in_$0_$1 = active_$0 ? args.src_tensor.Read(su_$0, "
              "sv_$0, $1) : (half4)(0.0f);\n",
              it, s);
        }
      }
    }
    absl::SubstituteAndAppend(c, R"(      for (int cs = 0; cs < $0; ++cs) {
        __global const half4* w = w_all + $1 + (ms_base + cs) * $2;
        half4 c1_b = w[0];
)",
                              sc_bound, L.header_vec4, L.slice_stride);
    for (int it = 0; it < halo_iters; ++it) {
      absl::SubstituteAndAppend(c, "        half4 mv_$0 = c1_b;\n", it);
    }
    EmitMaliInt4MultiPixelConv1(c_in, src_slices, L.c1_w_off, mv_names,
                                in_prefixes, "        ", c);
    for (int it = 0; it < halo_iters; ++it) {
      const bool always_active = ((it + 1) * wg_threads <= src_halo_pixels);
      absl::SubstituteAndAppend(
          c, "$0small_tile[cs][hv_$1][hu_$1] = mv_$1;\n",
          always_active ? "        "
                        : absl::StrCat("        if (active_", it, ") "),
          it);
    }
    *c += R"(      }
    }
)";
    return;
  }

  for (int it = 0; it < halo_iters; ++it) {
    const bool always_active = ((it + 1) * wg_threads <= src_halo_pixels);
    *c += "    {\n";
    emit_halo_coord("      ", it, "", always_active);
    for (int s = 0; s < src_slices; ++s) {
      absl::SubstituteAndAppend(
          c, "      half4 in_$0 = args.src_tensor.Read(su, sv, $0);\n", s);
    }
    absl::SubstituteAndAppend(c, R"(      for (int cs = 0; cs < $0; ++cs) {
        __global const half4* w = w_all + $1 + (ms_base + cs) * $2;
        half4 mv = w[0];
)",
                              sc_bound, L.header_vec4, L.slice_stride);
    EmitMaliInt4SinglePixelConv1(c_in, src_slices, L.c1_w_off, "mv", "in_",
                                 "        ", c);
    *c += R"(        small_tile[cs][hv][hu] = mv;
      }
)";
    if (!always_active) *c += "      }\n";
    *c += "    }\n";
  }
}

std::string EmitScopedBlockWrites(
    int block_x, int block_y, int n_slices, bool exact_tile, bool is_4x1,
    absl::string_view x_var, absl::string_view y_var,
    absl::string_view ext_skip_name,
    absl::FunctionRef<std::string(int)> slice_expr) {
  std::string c;
  for (int by = 0; by < block_y; ++by) {
    for (int bx = 0; bx < block_x; ++bx) {
      const std::string tag =
          is_4x1 ? std::to_string(bx) : absl::StrCat(by, bx);
      const std::string xe = (bx == 0)
                                 ? std::string(x_var)
                                 : absl::Substitute("($0 + $1)", x_var, bx);
      const std::string ye = (by == 0)
                                 ? std::string(y_var)
                                 : absl::Substitute("($0 + $1)", y_var, by);
      c += "  {\n";
      if (!exact_tile) {
        absl::SubstituteAndAppend(&c,
                                  "    if ($0 < args.dst_tensor.Width() && $1 "
                                  "< args.dst_tensor.Height()) {\n",
                                  xe, ye);
      }
      for (int ds = 0; ds < n_slices; ++ds) {
        const std::string se = slice_expr(ds);
        if (!ext_skip_name.empty()) {
          absl::SubstituteAndAppend(
              &c, "      acc_$0_$1 += args.$2.Read($3, $4, $5);\n", tag, ds,
              ext_skip_name, xe, ye, se);
        }
        absl::SubstituteAndAppend(
            &c, "      args.dst_tensor.Write(acc_$0_$1, $2, $3, $4);\n", tag,
            ds, xe, ye, se);
      }
      if (!exact_tile) c += "    }\n";
      c += "  }\n";
    }
  }
  return c;
}

std::string EmitGuarded2x2Or2x1Write(int block_y, bool exact_tile, int sb,
                                     absl::string_view ext_skip_name) {
  std::string c;
  if (!ext_skip_name.empty()) {
    absl::SubstituteAndAppend(
        &c, "    acc_00_$0 += args.$1.Read(ox0, oy0, DST_S);\n", sb,
        ext_skip_name);
  }
  absl::SubstituteAndAppend(
      &c, "    args.dst_tensor.Write(acc_00_$0, ox0, oy0, DST_S);\n", sb);
  if (exact_tile) {
    if (!ext_skip_name.empty()) {
      absl::SubstituteAndAppend(
          &c, "    acc_01_$0 += args.$1.Read(ox0 + 1, oy0, DST_S);\n", sb,
          ext_skip_name);
      if (block_y == 2) {
        absl::SubstituteAndAppend(
            &c, R"(    acc_10_$0 += args.$1.Read(ox0, oy0 + 1, DST_S);
    acc_11_$0 += args.$1.Read(ox0 + 1, oy0 + 1, DST_S);
)",
            sb, ext_skip_name);
      }
    }
    absl::SubstituteAndAppend(
        &c, "    args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, DST_S);\n", sb);
    if (block_y == 2) {
      absl::SubstituteAndAppend(
          &c, R"(    args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, DST_S);
    args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, DST_S);
)",
          sb);
    }
  } else {
    c += "    if (ox0 + 1 < args.dst_tensor.Width()) {\n";
    if (!ext_skip_name.empty()) {
      absl::SubstituteAndAppend(
          &c, "      acc_01_$0 += args.$1.Read(ox0 + 1, oy0, DST_S);\n", sb,
          ext_skip_name);
    }
    absl::SubstituteAndAppend(
        &c, R"(      args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, DST_S);
    }
)",
        sb);
    if (block_y == 2) {
      c += "    if (oy0 + 1 < args.dst_tensor.Height()) {\n";
      if (!ext_skip_name.empty()) {
        absl::SubstituteAndAppend(
            &c, "      acc_10_$0 += args.$1.Read(ox0, oy0 + 1, DST_S);\n", sb,
            ext_skip_name);
      }
      absl::SubstituteAndAppend(
          &c, R"(      args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, DST_S);
      if (ox0 + 1 < args.dst_tensor.Width()) {
)",
          sb);
      if (!ext_skip_name.empty()) {
        absl::SubstituteAndAppend(
            &c, "        acc_11_$0 += args.$1.Read(ox0 + 1, oy0 + 1, DST_S);\n",
            sb, ext_skip_name);
      }
      absl::SubstituteAndAppend(
          &c,
          R"(        args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, DST_S);
      }
    }
)",
          sb);
    }
  }
  return c;
}

// ============================================================================
// Regime 3C: Unified Parameterized 3-Stage Resize2x + ReLU1 + DW3x3 + ReLU2
// Leaves Conv2 (and any trailing Add) unconsumed for native Conv1x1 lowering!
// ============================================================================
absl::Status EmitRes2xDW3x3(const GpuInfo& gpu_info, const MatchedMBConv& m,
                            const TensorHandle& src_handle, DataType data_type,
                            const Res2xDW3x3Config& cfg,
                            std::vector<GraphView::OpId>* matched_ops,
                            GpuModelBuilder* model_builder) {
  ABSL_ASSIGN_OR_RETURN(auto c2_in_handle,
                        model_builder->GetTensor(m.conv2_input.id));
  const HalfResScaledConvResult conv1_res =
      EmitHalfResScaledConv1(src_handle, *m.conv1_attr, model_builder);
  const TensorHandle& small_mid = conv1_res.small_mid;
  const bool pre_scaled_16 = conv1_res.pre_scaled_16;
  const MBConvDims d = ExtractMBConvDims(m);

  std::vector<float> dw_packed =
      PackRes2xDW3x3Weights(*m.dw_attr, cfg.use_wave_weights ? 12 : 10);

  FusedSpatialOp operation;
  std::string w_qual = "__global const";
  if (cfg.use_wave_weights) {
    AddWaveMemoryWeightsBuffer(gpu_info, "weights", data_type, dw_packed,
                               &operation.args_);
  } else if (cfg.use_constant_weights && !cfg.use_async_local_weights) {
    const std::string q = AddConstantOrGlobalVec4Buffer(
        "weights", data_type, dw_packed, cfg.max_const_bytes,
        cfg.add_max_const_attr, &operation.args_);
    w_qual = (q == "__constant") ? "__constant" : "__global const";
  } else {
    AddVec4WeightsBuffer("weights", data_type, dw_packed, MemoryType::kGlobal,
                         /*add_max_constant_size_attr=*/false,
                         &operation.args_);
  }
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  operation.AddDstTensor("dst_tensor", c2_in_handle.tensor_desc);

  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const bool exact_tile = (m.conv2_input.shape.w % (wg_x * 2) == 0) &&
                          (m.conv2_input.shape.h % (wg_y * 2) == 0);
  const absl::string_view w_ptr =
      cfg.use_wave_weights ? "weights_cache"
                           : (cfg.use_async_local_weights ? "wf" : "w");
  const absl::string_view zero_vec =
      cfg.use_ucl_init_zero ? "ucl::Init<Type>(0.0f)" : "(Type)(0.0f)";
  const bool use_shared_w = cfg.use_wave_weights || cfg.use_async_local_weights;

  BilinearFormat bil;
  if (cfg.arith_mode == Res2xDW3x3ArithMode::kFmaHalf) {
    bil = {
        BilinearOp::kFma, BilinearOp::kFma, "Type", "(SType)(", "", "", false};
  } else if (cfg.arith_mode == Res2xDW3x3ArithMode::kMadUclInit) {
    bil = {BilinearOp::kMad,
           BilinearOp::kMad,
           "Type",
           "ucl::Init<Type>(",
           "",
           "",
           false};
  }
  const Row2x2DW3x3Spec rspec = {
      bil,
      pre_scaled_16,
      cfg.act_style,
      zero_vec,
      exact_tile,
      cfg.hoist_row0_weights ? YCondMode::kInnerBranch
                             : YCondMode::kZeroMaskAfter,
      DWWeightLoadMode::kRollingScalar,
      cfg.arith_mode == Res2xDW3x3ArithMode::kFmaHalf
          ? DWAccumMode::kFma6
          : (cfg.hoist_row0_weights ? DWAccumMode::kAdd6Grouped
                                    : DWAccumMode::kAdd2Combined),
      "dv",
      w_ptr,
      cfg.hoist_row0_weights ? 1 : -1,
      true,
      "    "};

  std::string c;
  if (cfg.use_wave_weights) {
    c += "#pragma OPENCL EXTENSION ucl_wave_memory: enable\n";
  }
  if (cfg.is_opencl) {
    absl::SubstituteAndAppend(
        &c, "__attribute__((reqd_work_group_size($0, $1, 1)))\n", wg_x, wg_y);
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (cfg.use_wave_weights) {
    c += "  __wave Type weights_cache[12];\n";
  }
  c += R"(  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
  int ms = ucl::GetGroupId<2>();
)";
  if (cfg.use_wave_weights) {
    c +=
        "  ucl::WaveLoad(weights_cache, args.weights.GetPtr(), ms * 12, 12);\n";
  } else if (cfg.use_async_local_weights) {
    c += R"(  __local Type wf[10];
  event_t e = async_work_group_copy(wf, args.weights.GetPtr() + ms * 10, 10, 0);
)";
  }
  c += R"(  int ox0 = u * 2;
  int oy0 = v * 2;
)";
  if (!exact_tile && !use_shared_w) {
    c += "  if (ox0 >= args.dst_tensor.Width() || oy0 >= "
         "args.dst_tensor.Height()) return;\n";
  }
  c += EmitSrcHaloCoords(exact_tile ? HaloCoordMode::kMaxMinMin
                                    : HaloCoordMode::kClampMinMin);
  c += EmitDstBounds(2, exact_tile);

  auto emit_dv_init = [&](bool hoist_kp) {
    absl::SubstituteAndAppend(
        &c, R"(  Type dv_00 = $0[0];
  Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
$1)",
        w_ptr,
        hoist_kp ? "  Type kp0 = w[1], kp1 = w[2], kp2 = w[3];\n"
                 : "  Type kp0, kp1, kp2;\n");
  };
  auto emit_shared_sync = [&]() {
    c += cfg.use_wave_weights ? "  ucl::SyncThreads<WaveLoad>();\n"
                              : "  wait_group_events(1, &e);\n";
    if (!exact_tile) {
      c += "  if (ox0 >= args.dst_tensor.Width() || oy0 >= "
           "args.dst_tensor.Height()) return;\n";
    }
  };

  if (cfg.overlap_row_fetches) {
    if (!use_shared_w) {
      absl::SubstituteAndAppend(
          &c, "  $0 Type* w = args.weights.GetPtr() + ms * 10;\n", w_qual);
    }
    c += EmitLoadSrcRow3("v_m", "ms", "pa", "pb", "pc", "Type", "  ");
    c += EmitLoadSrcRow3("v_0", "ms", "ca", "cb", "cc", "Type", "  ");
    if (!use_shared_w) emit_dv_init(false);
    c += R"(  Type ph0, ph1, ph2, ph3;
  {
    Type a = pa, b = pb, cv = pc;
)";
    c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "    ");
    c += "  }\n";
    if (use_shared_w) {
      emit_shared_sync();
      emit_dv_init(false);
    }
    c += "  {\n";
    c += EmitLoadSrcRow3("v_p", "ms", "na", "nb", "nc", "Type", "    ");
    c += R"(    Type a = ca, b = cb, cv = cc;
    Type ch0, ch1, ch2, ch3;
)";
    c += EmitBilinearHoriz4(bil, pre_scaled_16, "ch", "    ");
    c += EmitRow2x2DW3x3(gpu_info, m.relu1_attr, rspec, "ph", "ch", true,
                         "y0_ok", true, false, 1);
    c += EmitRow2x2DW3x3(gpu_info, m.relu1_attr, rspec, "ph", "ch", false,
                         exact_tile ? "" : "y1_ok", true, true, 4);
    c += R"(    ph0 = ch0; ph1 = ch1; ph2 = ch2; ph3 = ch3;
    a = na; b = nb; cv = nc;
)";
    c += EmitBilinearHoriz4(bil, pre_scaled_16, "ch", "    ");
    c += EmitRow2x2DW3x3(gpu_info, m.relu1_attr, rspec, "ph", "ch", true,
                         exact_tile ? "" : "y2_ok", true, true, 7);
    c += EmitRow2x2DW3x3(gpu_info, m.relu1_attr, rspec, "ph", "ch", false,
                         "y3_ok", false, true, 0);
    c += "  }\n";
  } else {
    if (!use_shared_w) {
      absl::SubstituteAndAppend(
          &c, "  $0 Type* w = args.weights.GetPtr() + ms * 10;\n", w_qual);
      emit_dv_init(cfg.hoist_row0_weights);
    }
    c += R"(  Type ph0, ph1, ph2, ph3;
  {
)";
    c += EmitLoadSrcRow3("v_m", "ms", "a", "b", "cv", "Type", "    ");
    c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "    ");
    c += "  }\n";
    if (use_shared_w) {
      emit_shared_sync();
      emit_dv_init(false);
    }
    c += EmitBilinearRows12DW2x2(
        gpu_info, m.relu1_attr, rspec, "  ", "    ",
        EmitLoadSrcRow3("v_0", "ms", "a", "b", "cv", "Type", "    "),
        EmitLoadSrcRow3("v_p", "ms", "a", "b", "cv", "Type", "    "),
        /*declare_ch_inline=*/false, /*declare_ch_before_load=*/false,
        exact_tile, 1, 4, 7);
  }

  c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", cfg.act_style, "  ");
  if (exact_tile) {
    c += R"(  args.dst_tensor.Write(dv_00, ox0, oy0, ms);
  args.dst_tensor.Write(dv_01, ox0 + 1, oy0, ms);
  args.dst_tensor.Write(dv_10, ox0, oy0 + 1, ms);
  args.dst_tensor.Write(dv_11, ox0 + 1, oy0 + 1, ms);
)";
  } else {
    c += R"(  if (ox0 < args.dst_tensor.Width()) {
    args.dst_tensor.Write(dv_00, ox0, oy0, ms);
    if (ox0 + 1 < args.dst_tensor.Width()) args.dst_tensor.Write(dv_01, ox0 + 1, oy0, ms);
    if (oy0 + 1 < args.dst_tensor.Height()) {
      args.dst_tensor.Write(dv_10, ox0, oy0 + 1, ms);
      if (ox0 + 1 < args.dst_tensor.Width()) args.dst_tensor.Write(dv_11, ox0 + 1, oy0 + 1, ms);
    }
  }
)";
  }
  c += "}\n";

  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(wg_x * 2, wg_y * 2), /*tile_z=*/1,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape),
      cfg.compiler_options, {small_mid.id}, m.conv2_input.id,
      absl::StrCat("res2x_dw3x3(", d.c_mid, ")"), matched_ops, model_builder,
      /*match_conv2_only_prefix=*/true);
}

// ============================================================================
// Regime 3A: Single-Kernel Local-Memory Commuted MBConv (D4a)
// ============================================================================

std::string EmitMaliSingleKernelSelfSkip(bool is_4x1, bool is_gen2, int block_y,
                                         int tile_w, int tile_h,
                                         int dst_slices) {
  std::string c;
  if (is_4x1) {
    absl::SubstituteAndAppend(&c, R"(  {
    int u0 = (int)(ucl::GetGroupId<0>()) * $0 + lx * 2;
    int v = (int)(ucl::GetGroupId<1>()) * $1 + (ly >> 1);
    int u_m = max(u0 - 1, 0);
    int u_0 = min(u0, args.src_tensor.Width() - 1);
    int u_1 = min(u0 + 1, args.src_tensor.Width() - 1);
    int u_p = min(u0 + 2, args.src_tensor.Width() - 1);
    int v_0 = min(v, args.src_tensor.Height() - 1);
    int v_a = ((ly & 1) != 0) ? min(v + 1, args.src_tensor.Height() - 1) : max(v - 1, 0);
)",
                              tile_w / 2, tile_h / 2);
    c += EmitMali4x1SelfSkip("src_tensor", dst_slices);
    c += "  }\n";
  } else if (block_y == 1) {
    c += R"(  {
    int u = src_base_x + lx;
    int v = src_base_y + v_row;
    int u_m = max(u - 1, 0);
    int u_0 = min(u, args.src_tensor.Width() - 1);
    int u_p = min(u + 1, args.src_tensor.Width() - 1);
    int v_0 = min(v, args.src_tensor.Height() - 1);
    int v_a = is_odd ? min(v + 1, args.src_tensor.Height() - 1) : max(v - 1, 0);
)";
    for (int ds = 0; ds < dst_slices; ++ds) {
      const std::string sds = std::to_string(ds);
      c += "    {\n";
      c += EmitSelfSkip2x1Mali("src_tensor", sds, sds, "v_a",
                               /*reuse_s1_vars=*/is_gen2, "      ");
      c += "    }\n";
    }
    c += "  }\n";
  } else {
    c += R"(  {
    int u = src_base_x + lx;
    int v = src_base_y + ly;
)";
    c += EmitSrcHaloCoords(HaloCoordMode::kMaxMinMin, "    ");
    for (int ds = 0; ds < dst_slices; ++ds) {
      const std::string sds = std::to_string(ds);
      c += "    {\n";
      c += EmitLoadSrcRow3("v_m", sds, "s00", "s01", "s02", "half4", "      ");
      c += EmitLoadSrcRow3("v_0", sds, "s10", "s11", "s12", "half4", "      ");
      c += EmitLoadSrcRow3("v_p", sds, "s20", "s21", "s22", "half4", "      ");
      absl::SubstituteAndAppend(
          &c,
          R"(      half4 r0_e = fma((half)(0.25f), s00, (half)(0.75f) * s01);
      half4 r0_o = fma((half)(0.25f), s02, (half)(0.75f) * s01);
      half4 r1_e = fma((half)(0.25f), s10, (half)(0.75f) * s11);
      half4 r1_o = fma((half)(0.25f), s12, (half)(0.75f) * s11);
      half4 r2_e = fma((half)(0.25f), s20, (half)(0.75f) * s21);
      half4 r2_o = fma((half)(0.25f), s22, (half)(0.75f) * s21);
      acc_00_$0 += fma((half)(0.25f), r0_e, (half)(0.75f) * r1_e);
      acc_01_$0 += fma((half)(0.25f), r0_o, (half)(0.75f) * r1_o);
      acc_10_$0 += fma((half)(0.25f), r2_e, (half)(0.75f) * r1_e);
      acc_11_$0 += fma((half)(0.25f), r2_o, (half)(0.75f) * r1_o);
    }
)",
          ds);
    }
    c += "  }\n";
  }
  return c;
}

absl::Status EmitMaliSingleKernel(const GpuInfo& gpu_info,
                                  const MatchedMBConv& m,
                                  const MaliSingleKernelConfig& cfg,
                                  const TensorDescriptor& src_td,
                                  const TensorDescriptor& dst_td,
                                  std::vector<GraphView::OpId>* matched_ops,
                                  GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const bool is_gen2 = (cfg.mode == MaliSingleKernelMode::kGen2VertStream2x1);
  const bool is_4x1 = (cfg.mode == MaliSingleKernelMode::kGen3_4x1);
  const int wg_x = 16;
  const int block_x = is_4x1 ? 4 : 2;
  const int block_y = (is_gen2 || is_4x1)
                          ? 1
                          : ((d.src_slices <= 4 && d.dst_slices <= 2) ? 2 : 1);
  const int wg_y = (is_gen2 || is_4x1 || block_y == 2) ? 8 : 16;
  const int tile_w = wg_x * block_x;
  const int tile_h = wg_y * block_y;
  const int src_halo_w = tile_w / 2 + 2;
  const int src_halo_h = tile_h / 2 + 2;
  const int wg_threads = wg_x * wg_y;
  const int src_halo_pixels = src_halo_w * src_halo_h;
  const int halo_iters = DivideRoundUp(src_halo_pixels, wg_threads);

  int s_chunk = 1;
  bool single_pass = false;
  if (is_gen2) {
    for (int sc = std::min(12, d.mid_slices); sc >= 1; --sc) {
      if (d.mid_slices % sc == 0) {
        s_chunk = sc;
        break;
      }
    }
    single_pass = (s_chunk == d.mid_slices);
  } else if (is_4x1) {
    for (int sc : {12, 6, 4, 2, 1}) {
      if (d.mid_slices % sc == 0 && sc * src_halo_h * src_halo_w * 8 <= 24576) {
        s_chunk = sc;
        break;
      }
    }
    single_pass = (s_chunk == d.mid_slices);
  } else {
    single_pass = !cfg.is_mali_g2 && block_y == 2 && (d.mid_slices <= 12);
    if (single_pass) {
      s_chunk = d.mid_slices;
    } else {
      for (int sc : {6, 4, 2, 1}) {
        if (d.mid_slices % sc == 0) {
          s_chunk = sc;
          break;
        }
      }
    }
  }

  const MaliCommutedLayout L = ComputeMaliCommutedLayout(
      d.src_slices, d.dst_slices, /*align_even=*/!cfg.is_mali_g2);
  std::vector<float> packed = PackMaliCommutedMBConvWeights(
      *m.conv1_attr, *m.dw_attr, *m.conv2_attr, L);

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("weights", packed, &operation.args_);
  operation.AddSrcTensor("src_tensor", src_td);
  operation.AddDstTensor("dst_tensor", dst_td);
  operation.args_.AddInt("interm_w", d.interm_shape.w);
  operation.args_.AddInt("interm_h", d.interm_shape.h);
  if (!cfg.is_mali_g2) {
    operation.args_.AddInt("mid_slices", d.mid_slices);
    operation.args_.AddInt("s_chunk", s_chunk);
  }

  const bool exact_x = (d.dst_shape.w % tile_w == 0);
  const bool exact_y = (d.dst_shape.h % tile_h == 0);
  const bool exact_tile = exact_x && exact_y;
  const std::string ms_bound =
      cfg.is_mali_g2 ? std::to_string(d.mid_slices) : "args.mid_slices";
  const std::string sc_bound =
      cfg.is_mali_g2 ? std::to_string(s_chunk) : "args.s_chunk";

  auto emit_acc_init = [&](std::string* out) {
    for (int ds = 0; ds < d.dst_slices; ++ds) {
      if (is_4x1) {
        absl::SubstituteAndAppend(out, R"(  half4 acc_0_$0 = w_all[$0];
  half4 acc_1_$0 = acc_0_$0;
  half4 acc_2_$0 = acc_0_$0;
  half4 acc_3_$0 = acc_0_$0;
)",
                                  ds);
      } else {
        absl::SubstituteAndAppend(out, R"(  half4 acc_00_$0 = w_all[$0];
  half4 acc_01_$0 = acc_00_$0;
)",
                                  ds);
        if (block_y == 2) {
          absl::SubstituteAndAppend(out, R"(  half4 acc_10_$0 = acc_00_$0;
  half4 acc_11_$0 = acc_00_$0;
)",
                                    ds);
        }
      }
    }
  };

  std::string c;
  absl::SubstituteAndAppend(&c,
                            R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
  __local half4 small_tile[$2][$3][$4]$5;
  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
)",
                            wg_x, wg_y, s_chunk, src_halo_h, src_halo_w,
                            is_4x1 ? " __attribute__((aligned(16)))" : "");

  if (is_4x1) {
    absl::SubstituteAndAppend(&c, R"(  int bmask;
  {
    int ox0 = (int)(ucl::GetGroupId<0>()) * $0 + lx * 4;
    int oy0 = (int)(ucl::GetGroupId<1>()) * $1 + ly;
)",
                              tile_w, tile_h);
    c += EmitMali4x1BoundsMask("    ", exact_x, exact_y, "args.interm_w",
                               "args.interm_h", /*declare_var=*/false);
    c += "  }\n";
  } else {
    absl::SubstituteAndAppend(&c, R"(  int tid = ly * $0 + lx;
  int base_x = ucl::GetGroupId<0>() * $1;
  int base_y = ucl::GetGroupId<1>() * $2;
  int src_base_x = ucl::GetGroupId<0>() * $3;
  int src_base_y = ucl::GetGroupId<1>() * $4;
)",
                              wg_x, tile_w, tile_h, tile_w / 2, tile_h / 2);
    if (cfg.is_mali_g2) {
      for (int it = 0; it < halo_iters; ++it) {
        const bool always_active = ((it + 1) * wg_threads <= src_halo_pixels);
        absl::SubstituteAndAppend(&c, "  int p_$0 = tid + $1;\n", it,
                                  it * wg_threads);
        if (!always_active) {
          absl::SubstituteAndAppend(&c, "  bool active_$0 = p_$0 < $1;\n", it,
                                    src_halo_pixels);
        }
        absl::SubstituteAndAppend(&c, R"(  int hv_$0 = p_$0 / $1;
  int hu_$0 = p_$0 - hv_$0 * $1;
  int su_$0 = clamp(src_base_x + hu_$0 - 1, 0, args.src_tensor.Width() - 1);
  int sv_$0 = clamp(src_base_y + hv_$0 - 1, 0, args.src_tensor.Height() - 1);
)",
                                  it, src_halo_w);
        for (int s = 0; s < d.src_slices; ++s) {
          absl::SubstituteAndAppend(&c, "  half4 in_$0_$1 = (half4)(0.0f);\n",
                                    it, s);
        }
        if (!always_active) {
          absl::SubstituteAndAppend(&c, "  if (active_$0) {\n", it);
        }
        for (int s = 0; s < d.src_slices; ++s) {
          absl::SubstituteAndAppend(
              &c, "    in_$0_$1 = args.src_tensor.Read(su_$0, sv_$0, $1);\n",
              it, s);
        }
        if (!always_active) c += "  }\n";
      }
    }
    if (is_gen2) {
      c += R"(  int ox0 = base_x + lx * 2;
  int oy0 = base_y + ly;
)";
      c += EmitAxisBounds("x", "ox0", "args.interm_w", 2, exact_x);
      c += EmitAxisBounds("y", "oy0", "args.interm_h", 1, exact_y);
      c += R"(  int v_row = ly >> 1;
  bool is_odd = (ly & 1) != 0;
)";
    } else {
      c += "  int ox0 = base_x + lx * 2;\n";
      c += EmitAxisBounds("x", "ox0", "args.interm_w", 2, exact_x);
      absl::SubstituteAndAppend(
          &c, "$0$1",
          block_y == 2 ? "  int oy0 = base_y + ly * 2;\n"
                       : "  int oy0 = base_y + ly;\n",
          EmitAxisBounds("y", "oy0", "args.interm_h", block_y, exact_y));
      if (block_y == 1) {
        c += R"(  int v_row = ly >> 1;
  bool is_odd = (ly & 1) != 0;
)";
      }
    }
  }

  c += "  __global const half4* w_all = args.weights.GetPtr();\n";
  if (!(is_4x1 && single_pass)) emit_acc_init(&c);

  if (single_pass) {
    c += R"(  {
    const int ms_base = 0;
)";
  } else {
    absl::SubstituteAndAppend(
        &c, "  for (int ms_base = 0; ms_base < $0; ms_base += $1) {\n",
        ms_bound, s_chunk);
  }

  EmitMaliStage1HaloConv1(d.c_in, d.src_slices, wg_x, wg_threads, tile_w,
                          tile_h, src_halo_w, src_halo_pixels, halo_iters, L,
                          sc_bound, cfg.is_mali_g2, is_4x1, &c);
  c += "    ucl::SyncThreads<WorkGroup, Local>();\n";

  if (is_4x1 && single_pass) {
    c += "  }\n";
    emit_acc_init(&c);
    c += R"(  {
    const int ms_base = 0;
)";
  }
  if (is_4x1) {
    c += R"(    int v_row = ly >> 1;
    bool is_odd = (ly & 1) != 0;
)";
  }

  // Stage 2: 2x Bilinear + ReLU1 + DW3x3 + ReLU2 + Conv2.
  absl::SubstituteAndAppend(&c, R"(    for (int cs = 0; cs < $0; ++cs) {
      __global const half4* w = w_all + $1 + (ms_base + cs) * $2;
)",
                            sc_bound, L.header_vec4, L.slice_stride);

  if (is_gen2) {
    const MaliVertStreamSpec vspec = {
        true, false, ActivationStyle::kHalf4, "dw", exact_x, false, "      "};
    auto emit_vs = [&](absl::string_view pa, absl::string_view pb,
                       absl::string_view pc, absl::string_view ca,
                       absl::string_view cb, absl::string_view cc, bool p3,
                       absl::string_view yc, int wb, bool ow_p) {
      return EmitMaliVertStream(gpu_info, m.relu1_attr, vspec, pa, pb, pc, ca,
                                cb, cc, p3, ow_p ? pa : "", ow_p ? pb : "",
                                ow_p ? pc : "", yc, "", wb, -1);
    };
    absl::SubstituteAndAppend(&c, R"(      half4 dw_00 = w[$0];
      half4 dw_01 = dw_00;
      {
        __local const half4* st = &small_tile[cs][v_row][lx];
        half4 pa = st[$1], pb = st[$2], pc = st[$3];
        {
          half4 ca = st[0], cb = st[1], cc = st[2];
          if (!is_odd) {
)",
                              L.dw_rel_off, src_halo_w, src_halo_w + 1,
                              src_halo_w + 2);
    c += emit_vs("ca", "cb", "cc", "pa", "pb", "pc", true, "y0_ok", L.dw_w_off,
                 false);
    c += emit_vs("ca", "cb", "cc", "pa", "pb", "pc", false,
                 exact_y ? "" : "y1_ok", L.dw_w_off + L.dw_row_stride, true);
    c += "          } else {\n";
    c += emit_vs("ca", "cb", "cc", "pa", "pb", "pc", false, "y0_ok", L.dw_w_off,
                 true);
    absl::SubstituteAndAppend(&c, R"(          }
        }
        {
          half4 ca = st[$0], cb = st[$1], cc = st[$2];
          if (!is_odd) {
)",
                              2 * src_halo_w, 2 * src_halo_w + 1,
                              2 * src_halo_w + 2);
    c += emit_vs("pa", "pb", "pc", "ca", "cb", "cc", true, "y2_ok",
                 L.dw_w_off + 2 * L.dw_row_stride, true);
    c += "          } else {\n";
    c += emit_vs("pa", "pb", "pc", "ca", "cb", "cc", true,
                 exact_y ? "" : "y1_ok", L.dw_w_off + L.dw_row_stride, false);
    c += emit_vs("pa", "pb", "pc", "ca", "cb", "cc", false, "y2_ok",
                 L.dw_w_off + 2 * L.dw_row_stride, true);
    c += R"(          }
        }
      }
)";
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_00", "relu2",
                        ActivationStyle::kHalf4, "      ");
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_01", "relu2",
                        ActivationStyle::kHalf4, "      ");
    c += EmitMaliConv2FmaAccum(MaliConv2AccumMode::kInt4Fma, d.dst_slices,
                               L.c2_rel_off, "dw", {"00", "01"}, "      ");
  } else if (is_4x1) {
    absl::SubstituteAndAppend(&c, R"(      half4 dw_0 = w[$0];
      half4 dw_1 = dw_0, dw_2 = dw_0, dw_3 = dw_0;
      {
        __local const int4* st_c = (__local const int4*)(&small_tile[cs][v_row + 1][lx * 2]);
        int4 c01 = st_c[0];
        int4 c23 = st_c[1];
        half4 ca = as_half4(c01.xy), cb = as_half4(c01.zw);
        half4 cc = as_half4(c23.xy), cd = as_half4(c23.zw);
        {
          __local const int4* st_t = (__local const int4*)(&small_tile[cs][v_row][lx * 2]);
          int4 t01 = st_t[0];
          int4 t23 = st_t[1];
          half4 ta = as_half4(t01.xy), tb = as_half4(t01.zw);
          half4 tc = as_half4(t23.xy), td = as_half4(t23.zw);
)",
                              L.dw_rel_off);
    c += EmitMali4x1RowBranch(gpu_info, m.relu1_attr, exact_x, exact_y, "dw",
                              "        ", L.dw_w_off, L.dw_row_stride, true);
    c += R"(        }
        {
          __local const int4* st_b = (__local const int4*)(&small_tile[cs][v_row + 2][lx * 2]);
          int4 b01 = st_b[0];
          int4 b23 = st_b[1];
          half4 ba = as_half4(b01.xy), bb = as_half4(b01.zw);
          half4 bc = as_half4(b23.xy), bd = as_half4(b23.zw);
)";
    c += EmitMali4x1RowBranch(gpu_info, m.relu1_attr, exact_x, exact_y, "dw",
                              "        ", L.dw_w_off, L.dw_row_stride, false);
    c += R"(        }
      }
)";
    for (int k = 0; k < 4; ++k) {
      c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", k),
                          "relu2", ActivationStyle::kHalf4MaliFastZero,
                          "      ");
    }
    c += EmitMaliConv2FmaAccum(MaliConv2AccumMode::kInt4Fma, d.dst_slices,
                               L.c2_rel_off, "dw", {"0", "1", "2", "3"},
                               "      ");
  } else {
    const BilinearFormat bil = {
        BilinearOp::kFma, BilinearOp::kFma, "half4", "(half)(", "", "", false};
    const Row2x2DW3x3Spec rspec = {
        bil,
        true,
        ActivationStyle::kHalf4MaliFastZero,
        "(half4)(0.0f)",
        exact_x,
        YCondMode::kZeroMaskAfter,
        block_y == 2 ? (cfg.is_mali_g2 ? DWWeightLoadMode::kRollingScalar
                                       : DWWeightLoadMode::kRollingInt4)
                     : (cfg.is_mali_g2 ? DWWeightLoadMode::kLocalScalarAdd2
                                       : DWWeightLoadMode::kLocalInt4Fma),
        cfg.is_mali_g2 ? DWAccumMode::kAdd2Combined : DWAccumMode::kFma6,
        "dw",
        "w",
        -1,
        /*fold_w_offset=*/false,
        "        "};
    absl::SubstituteAndAppend(&c, R"(      half4 dw_00 = w[$0];
      half4 dw_01 = dw_00;
)",
                              L.dw_rel_off);
    if (block_y == 2) {
      c += R"(      half4 dw_10 = dw_00;
      half4 dw_11 = dw_00;
      half4 kp0, kp1, kp2;
      half4 ph0, ph1, ph2, ph3;
      __local const half4* st = &small_tile[cs][ly][lx];
      {
        half4 a = st[0], b = st[1], cv = st[2];
)";
      c += EmitBilinearHoriz4(bil, true, "ph", "        ");
      c += "      }\n";
      c += EmitBilinearRows12DW2x2(
          gpu_info, m.relu1_attr, rspec, "      ", "        ",
          absl::Substitute(
              "        half4 a = st[$0], b = st[$1], cv = st[$2];\n",
              src_halo_w + 0, src_halo_w + 1, src_halo_w + 2),
          absl::Substitute(
              "        half4 a = st[$0], b = st[$1], cv = st[$2];\n",
              2 * src_halo_w + 0, 2 * src_halo_w + 1, 2 * src_halo_w + 2),
          /*declare_ch_inline=*/true, /*declare_ch_before_load=*/false, exact_y,
          L.dw_w_off, L.dw_w_off + L.dw_row_stride,
          L.dw_w_off + 2 * L.dw_row_stride);
    } else {
      auto load_st = [&](int row_off) {
        return absl::Substitute(
            R"(        half4 a = small_tile[cs][v_row + $0][lx];
        half4 b = small_tile[cs][v_row + $0][lx + 1];
        half4 cv = small_tile[cs][v_row + $0][lx + 2];
)",
            row_off);
      };
      auto r1 = [&](bool p3, absl::string_view yc, int row) {
        return EmitRow2x2DW3x3(gpu_info, m.relu1_attr, rspec, "ph", "ch", p3,
                               yc, true, false,
                               L.dw_w_off + row * L.dw_row_stride);
      };
      c += R"(      half4 ph0, ph1, ph2, ph3;
      {
)";
      c += load_st(0);
      c += EmitBilinearHoriz4(bil, true, "ph", "        ");
      c += R"(      }
      {
)";
      c += load_st(1);
      c += EmitBilinearHoriz4(bil, true, "ch", "        ", true);
      c += "        if (!is_odd) {\n";
      c += r1(true, "y0_ok", 0);
      c += r1(false, exact_y ? "" : "y1_ok", 1);
      c += "        } else {\n";
      c += r1(false, "y0_ok", 0);
      c += R"(        }
        ph0 = ch0; ph1 = ch1; ph2 = ch2; ph3 = ch3;
      }
      {
)";
      c += load_st(2);
      c += EmitBilinearHoriz4(bil, true, "ch", "        ", true);
      c += "        if (!is_odd) {\n";
      c += r1(true, "y2_ok", 2);
      c += "        } else {\n";
      c += r1(true, exact_y ? "" : "y1_ok", 1);
      c += r1(false, "y2_ok", 2);
      c += R"(        }
      }
)";
    }
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_00", "relu2",
                        ActivationStyle::kHalf4MaliFastZero, "      ");
    c += EmitActivation(gpu_info, m.relu2_attr, "dw_01", "relu2",
                        ActivationStyle::kHalf4MaliFastZero, "      ");
    if (block_y == 2) {
      c += EmitActivation(gpu_info, m.relu2_attr, "dw_10", "relu2",
                          ActivationStyle::kHalf4MaliFastZero, "      ");
      c += EmitActivation(gpu_info, m.relu2_attr, "dw_11", "relu2",
                          ActivationStyle::kHalf4MaliFastZero, "      ");
    }
    const std::vector<absl::string_view> tags =
        (block_y == 2) ? std::vector<absl::string_view>{"00", "01", "10", "11"}
                       : std::vector<absl::string_view>{"00", "01"};
    c +=
        EmitMaliConv2FmaAccum(cfg.is_mali_g2 ? MaliConv2AccumMode::kScalarMulAdd
                                             : MaliConv2AccumMode::kInt4Fma,
                              d.dst_slices, L.c2_rel_off, "dw", tags, "      ");
  }

  c += "    }\n";
  if (!single_pass) {
    absl::SubstituteAndAppend(&c, R"(    if (ms_base + $0 < $1) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
)",
                              s_chunk, d.mid_slices);
  }
  c += "  }\n";

  if (m.has_self_skip) {
    c += EmitMaliSingleKernelSelfSkip(is_4x1, is_gen2, block_y, tile_w, tile_h,
                                      d.dst_slices);
  }

  if (is_4x1) {
    absl::SubstituteAndAppend(
        &c, R"(  int DST_X0 = (int)(ucl::GetGroupId<0>()) * $0 + lx * 4;
  int DST_Y0 = (int)(ucl::GetGroupId<1>()) * $1 + ly;
)",
        tile_w, tile_h);
  } else {
    c += R"(  int DST_X0 = ox0;
  int DST_Y0 = oy0;
)";
  }
  c += EmitScopedBlockWrites(block_x, block_y, d.dst_slices, exact_tile, is_4x1,
                             "DST_X0", "DST_Y0", "",
                             [](int ds) { return std::to_string(ds); });
  c += "}\n";

  std::vector<CompilerOptions> opts = {CompilerOptions::kClFastRelaxedMath};
  if (cfg.use_reg_alloc_64) {
    opts.push_back(CompilerOptions::kClRegisterAllocation64);
  }
  const std::string op_name =
      absl::Substitute("mbconv_commuted_res2x(c$0->$1->dw3x3->c$2$3", d.c_in,
                       d.c_mid, d.c_out, m.has_self_skip ? "+skip)" : ")");
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), DataType::kFloat16,
      /*finalize_type_aliases=*/false, int3(wg_x, wg_y, 1),
      int2(tile_w, tile_h), /*tile_z=*/0,
      GetConvolutionFlops(m.external_input.shape, d.c1_w_shape) +
          GetDepthwiseConvolutionFlops(m.conv2_input.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      std::move(opts), {m.external_input.id}, m.final_output.id, op_name,
      matched_ops, model_builder);
}

std::string EmitLocalMemSelfSkip2x2(int dst_slices) {
  std::string c = EmitSrcHaloCoords(HaloCoordMode::kAllClamp, "  ", "su", "sv",
                                    "src_base_x + lx", "src_base_y + ly");
  for (int ds = 0; ds < dst_slices; ++ds) {
    absl::SubstituteAndAppend(&c, R"(  {
    Type s0m = args.src_tensor.Read(su_m, sv_m, $0);
    Type s00 = (SType)(0.75f) * args.src_tensor.Read(su_0, sv_m, $0);
    Type s0p = args.src_tensor.Read(su_p, sv_m, $0);
    Type h0_0 = (SType)(0.25f) * s0m + s00;
    Type h0_1 = (SType)(0.25f) * s0p + s00;
    Type s1m = args.src_tensor.Read(su_m, sv_0, $0);
    Type s10 = (SType)(0.75f) * args.src_tensor.Read(su_0, sv_0, $0);
    Type s1p = args.src_tensor.Read(su_p, sv_0, $0);
    Type h1_0 = (SType)(0.25f) * s1m + s10;
    Type h1_1 = (SType)(0.25f) * s1p + s10;
    acc_00_$0 += (SType)(0.25f) * h0_0 + (SType)(0.75f) * h1_0;
    acc_01_$0 += (SType)(0.25f) * h0_1 + (SType)(0.75f) * h1_1;
    Type s2m = args.src_tensor.Read(su_m, sv_p, $0);
    Type s20 = (SType)(0.75f) * args.src_tensor.Read(su_0, sv_p, $0);
    Type s2p = args.src_tensor.Read(su_p, sv_p, $0);
    Type h2_0 = (SType)(0.25f) * s2m + s20;
    Type h2_1 = (SType)(0.25f) * s2p + s20;
    acc_10_$0 += (SType)(0.75f) * h1_0 + (SType)(0.25f) * h2_0;
    acc_11_$0 += (SType)(0.75f) * h1_1 + (SType)(0.25f) * h2_1;
  }
)",
                              ds);
  }
  return c;
}

absl::Status EmitLocalMemSingleKernel(const GpuInfo& gpu_info,
                                      const MatchedMBConv& m,
                                      const LocalMemSingleKernelConfig& cfg,
                                      const TensorDescriptor& src_td,
                                      const TensorDescriptor& dst_td,
                                      std::vector<GraphView::OpId>* matched_ops,
                                      GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const int wg_x = 16;
  const int wg_y = 8;
  const int tile_w = 32;
  const int tile_h = 16;
  const int src_halo_w = 18;
  const int src_halo_h = 10;
  const int src_halo_pixels = src_halo_w * src_halo_h;  // 180

  const CompactMBConvWeightsLayout L =
      ComputeCompactMBConvLayout(d.src_slices, 3, 3, d.dst_slices,
                                 /*align_stride_4=*/cfg.use_wave_weights);
  std::vector<float> packed = PackCompactMBConvWeights(
      *m.conv1_attr, *m.dw_attr, *m.conv2_attr, 0.0625f, L);
  const size_t packed_bytes = SizeOf(data_type) * packed.size();

  FusedSpatialOp operation;
  bool use_const_w = false;
  if (cfg.use_wave_weights) {
    AddWaveMemoryWeightsBuffer(gpu_info, "weights", data_type, packed,
                               &operation.args_);
  } else {
    const std::string w_qual_raw = AddConstantOrGlobalVec4Buffer(
        "weights", data_type, packed, cfg.max_const_bytes,
        cfg.add_max_const_attr, &operation.args_);
    use_const_w = (w_qual_raw == "__constant");
  }
  const bool full_literal_const =
      !cfg.is_apple && !cfg.use_wave_weights && use_const_w &&
      d.mid_slices <= 8 &&
      static_cast<int>(packed_bytes) <= kAdreno830FullLiteralConstBytes;
  const absl::string_view w_qual =
      use_const_w ? "__constant" : "__global const";
  const absl::string_view zero_vec =
      cfg.is_apple ? "ucl::Init<Type>(0.0f)" : "(Type)(0.0f)";

  AddPaddedBiasTensor(gpu_info, "biases", data_type, m.conv2_attr->bias,
                      d.c_out, &operation.args_);
  operation.AddSrcTensor("src_tensor", src_td);
  if (m.extra_skip_input.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto sk_handle,
                          model_builder->GetTensor(m.extra_skip_input->id));
    operation.AddSrcTensor("extra_skip", sk_handle.tensor_desc);
  }
  operation.AddDstTensor("dst_tensor", dst_td);
  operation.args_.AddInt("interm_w", d.interm_shape.w);
  operation.args_.AddInt("interm_h", d.interm_shape.h);
  operation.args_.AddInt("mid_slices", d.mid_slices);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const int apple_s_chunk = !cfg.use_mid_tile
                                ? 1
                                : ((data_type == DataType::kFloat16 &&
                                    !cfg.is_pre_apple9 && d.mid_slices % 2 == 0)
                                       ? 2
                                       : 1);

  auto emit_conv1_mac = [&](absl::string_view mv, absl::string_view in_pfx,
                            absl::string_view w_name, int wb,
                            absl::string_view ind) {
    std::string sc;
    for (int s = 0; s < d.src_slices; ++s) {
      const int cb = wb + L.c1_off + s * 4;
      const std::string iv = absl::StrCat(in_pfx, s);
      if (cfg.is_apple) {
        absl::SubstituteAndAppend(&sc,
                                  "$0$1 += ($2.x * $3[$4] + $2.y * $3[$5]) + "
                                  "($2.z * $3[$6] + $2.w * $3[$7]);\n",
                                  ind, mv, iv, w_name, cb + 0, cb + 1, cb + 2,
                                  cb + 3);
      } else {
        sc += EmitConv4(mv, iv, w_name, cb, ind);
      }
    }
    return sc;
  };
  auto emit_conv2_macs = [&](absl::string_view w_name, int wb) {
    std::string sc;
    for (int ds = 0; ds < d.dst_slices; ++ds) {
      const int cb = wb + L.c2_off + ds * 4;
      if (cfg.is_apple) {
        for (int cm = 0; cm < 4; ++cm) {
          absl::SubstituteAndAppend(&sc, R"(      {
        Type cw = $0[$1];
)",
                                    w_name, cb + cm);
          for (const char* tag : kTags2x2) {
            absl::SubstituteAndAppend(&sc,
                                      "        acc_$0_$1 += dw_$0$2 * cw;\n",
                                      tag, ds, kComps[cm]);
          }
          sc += "      }\n";
        }
      } else {
        for (const char* tag : kTags2x2) {
          sc += EmitConv4(absl::StrCat("acc_", tag, "_", ds),
                          absl::StrCat("dw_", tag), w_name, cb, "      ");
        }
      }
    }
    return sc;
  };

  std::string c;
  if (cfg.use_wave_weights) {
    c += "#pragma OPENCL EXTENSION ucl_wave_memory: enable\n";
  }
  if (cfg.is_opencl) {
    c += "__attribute__((reqd_work_group_size(16, 8, 1)))\n";
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (cfg.use_wave_weights) {
    absl::SubstituteAndAppend(&c, "  __wave Type weights_cache[$0];\n",
                              L.slice_stride);
  }
  if (cfg.use_mid_tile) {
    absl::SubstituteAndAppend(&c, R"(  __local Type small_tile[$0][$1];
  __local Type mid_tile[$0][18][34];
)",
                              apple_s_chunk, src_halo_pixels);
  } else {
    absl::SubstituteAndAppend(
        &c, "  __local Type small_tile[$0]$1;\n",
        (cfg.double_buf_tile ? 2 : 1) * src_halo_pixels,
        cfg.is_opencl ? " __attribute__((aligned(16)))" : "");
  }
  c += R"(  int lx = ucl::GetLocalId<0>();
  int ly = ucl::GetLocalId<1>();
  int tid = ly * 16 + lx;
  int base_x = ucl::GetGroupId<0>() * 32;
  int base_y = ucl::GetGroupId<1>() * 16;
  int src_base_x = ucl::GetGroupId<0>() * 16;
  int src_base_y = ucl::GetGroupId<1>() * 8;
)";
  if (!cfg.use_mid_tile) {
    absl::SubstituteAndAppend(&c, "  int s_base = ly * $0 + lx;\n", src_halo_w);
  }
  if (cfg.use_wave_weights) {
    absl::SubstituteAndAppend(&c, R"(  int f_offset = $0;
  ucl::WaveLoad(weights_cache, args.weights.GetPtr(), 0, $0);
)",
                              L.slice_stride);
  }
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(&c, "  Type in_0_$0, in_1_$0;\n", s);
  }
  c += R"(  {
    int hv0 = tid / 18;
    int hu0 = tid - hv0 * 18;
    int su0 = clamp(src_base_x + hu0 - 1, 0, args.src_tensor.Width() - 1);
    int sv0 = clamp(src_base_y + hv0 - 1, 0, args.src_tensor.Height() - 1);
)";
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c, "    in_0_$0 = args.src_tensor.Read(su0, sv0, $0);\n", s);
  }
  absl::SubstituteAndAppend(&c, R"(  }
  bool active_h1 = tid < $0;
  {
    int p1 = tid + 128;
    int hv1 = p1 / 18;
    int hu1 = p1 - hv1 * 18;
    int su1 = clamp(src_base_x + hu1 - 1, 0, args.src_tensor.Width() - 1);
    int sv1 = clamp(src_base_y + hv1 - 1, 0, args.src_tensor.Height() - 1);
)",
                            src_halo_pixels - 128);
  for (int s = 0; s < d.src_slices; ++s) {
    absl::SubstituteAndAppend(
        &c,
        "    in_1_$0 = active_h1 ? args.src_tensor.Read(su1, sv1, $0) : $1;\n",
        s, zero_vec);
  }
  c += R"(  }
  int ox0 = base_x + lx * 2;
  int oy0 = base_y + ly * 2;
)";

  if (cfg.use_mid_tile) {
    c += R"(  int p1_mx0 = ox0 - 1;
  int p1_my0 = oy0 - 1;
  bool p1_x0_ok = (p1_mx0 >= 0 && p1_mx0 < args.interm_w);
  bool p1_y0_ok = (p1_my0 >= 0 && p1_my0 < args.interm_h);
)";
    if (!exact_tile) {
      c += R"(  bool p1_x1_ok = (p1_mx0 + 1 < args.interm_w);
  bool p1_y1_ok = (p1_my0 + 1 < args.interm_h);
)";
    }
    c += R"(  bool active_p2 = (tid < 25);
  int p2_hu = (tid < 16) ? tid : 16;
  int p2_hv = (tid < 16) ? 8 : (tid - 16);
  int p2_mx0 = base_x + p2_hu * 2 - 1;
  int p2_my0 = base_y + p2_hv * 2 - 1;
  bool p2_x0_ok = (p2_mx0 >= 0 && p2_mx0 < args.interm_w);
  bool p2_x1_ok = (p2_mx0 + 1 >= 0 && p2_mx0 + 1 < args.interm_w);
  bool p2_y0_ok = (p2_my0 >= 0 && p2_my0 < args.interm_h);
  bool p2_y1_ok = (p2_my0 + 1 >= 0 && p2_my0 + 1 < args.interm_h);
)";
  } else {
    c += EmitDstBounds(2, exact_tile, "ox0", "oy0", "args.interm_w",
                       "args.interm_h");
  }

  for (int ds = 0; ds < d.dst_slices; ++ds) {
    absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = args.biases.Read($0);
  Type acc_01_$0 = acc_00_$0, acc_10_$0 = acc_00_$0, acc_11_$0 = acc_00_$0;
)",
                              ds);
  }
  if (!cfg.use_wave_weights) {
    absl::SubstituteAndAppend(&c, "  $0 Type* w = args.weights.GetPtr();\n",
                              w_qual);
  }

  auto emit_d4a_stage1 = [&](absl::string_view w_name, int wb,
                             absl::string_view tile_off_prefix) {
    std::string s;
    absl::SubstituteAndAppend(&s, R"(    {
      Type mv0 = $0[$1];
)",
                              w_name, wb);
    s += emit_conv1_mac("mv0", "in_0_", w_name, wb, "      ");
    absl::SubstituteAndAppend(&s, R"(      small_tile[$0tid] = mv0;
      if (active_h1) {
        Type mv1 = $1[$2];
)",
                              tile_off_prefix, w_name, wb);
    s += emit_conv1_mac("mv1", "in_1_", w_name, wb, "        ");
    absl::SubstituteAndAppend(&s, R"(        small_tile[$0tid + 128] = mv1;
      }
    }
)",
                              tile_off_prefix);
    return s;
  };
  auto emit_d4a_stage2 = [&](absl::string_view w_name, int wb,
                             absl::string_view tile_off_prefix) {
    auto tref = [&](int off) {
      return absl::Substitute("small_tile[$0s_base + $1]", tile_off_prefix,
                              off);
    };
    std::string sc;
    absl::SubstituteAndAppend(&sc, R"(    {
      Type dw_00 = $0[$1];
      Type dw_01 = dw_00, dw_10 = dw_00, dw_11 = dw_00;
)",
                              w_name, wb + 1);
    if (cfg.use_vert_stream) {
      const AdrenoVertStreamSpec vspec = {
          true,          true, false,  "(Type)(3.0f)", "(SType)(", zero_vec,
          cfg.act_style, "dw", w_name, exact_tile,     "        "};
      absl::SubstituteAndAppend(&sc, R"(      {
        Type pa = $0, pb = $1, pc = $2;
        Type ca = $3, cb = $4, cc = $5;
)",
                                tref(0), tref(1), tref(2), tref(18), tref(19),
                                tref(20));
      sc += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true,
                                    "y0_ok", wb + L.dw_off + 0, -1);
      sc += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false,
                                    exact_tile ? "" : "y1_ok",
                                    wb + L.dw_off + 3, wb + L.dw_off + 0);
      absl::SubstituteAndAppend(&sc, R"(        pa = ca; pb = cb; pc = cc;
        ca = $0; cb = $1; cc = $2;
)",
                                tref(36), tref(37), tref(38));
      sc += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true,
                                    exact_tile ? "" : "y2_ok",
                                    wb + L.dw_off + 6, wb + L.dw_off + 3);
      sc += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false,
                                    "y3_ok", -1, wb + L.dw_off + 6);
      sc += "      }\n";
    } else {
      const BilinearFormat bil;
      const Row2x2DW3x3Spec rspec = {bil,
                                     true,
                                     cfg.act_style,
                                     zero_vec,
                                     exact_tile,
                                     YCondMode::kOuterBranch,
                                     DWWeightLoadMode::kDirect,
                                     cfg.is_apple
                                         ? DWAccumMode::kDirectAppleScoped
                                         : DWAccumMode::kDirectAdd2,
                                     "dw",
                                     w_name,
                                     -1,
                                     true,
                                     "        "};
      auto load_t = [&](int base) {
        return absl::Substitute(R"(          Type a = $0;
          Type b = $1;
          Type cv = $2;
)",
                                tref(base + 0), tref(base + 1), tref(base + 2));
      };
      sc += R"(      {
        Type ph0, ph1, ph2, ph3;
        {
)";
      sc += load_t(0);
      sc += EmitBilinearHoriz4(bil, true, "ph", "        ");
      sc += "        }\n";
      sc += EmitBilinearRows12DW2x2(gpu_info, m.relu1_attr, rspec, "        ",
                                    "        ", load_t(18), load_t(36), false,
                                    false, exact_tile, wb + L.dw_off + 0,
                                    wb + L.dw_off + 3, wb + L.dw_off + 6);
      sc += "      }\n";
    }
    sc += EmitRelu2x2(gpu_info, m.relu2_attr, "dw", cfg.act_style, "      ");
    sc += emit_conv2_macs(w_name, wb);
    sc += "    }\n";
    return sc;
  };

  if (cfg.use_mid_tile) {
    if (cfg.is_pre_apple9) {
      c += "  #pragma clang loop unroll(disable)\n";
    }
    absl::SubstituteAndAppend(
        &c, "  for (int ms = 0; ms < args.mid_slices; ms += $0) {\n",
        apple_s_chunk);
    for (int cs = 0; cs < apple_s_chunk; ++cs) {
      const int wb = cs * L.slice_stride;
      absl::SubstituteAndAppend(&c, R"(    {
      Type mv0 = w[$0];
)",
                                wb);
      c += emit_conv1_mac("mv0", "in_0_", "w", wb, "      ");
      absl::SubstituteAndAppend(&c, R"(      small_tile[$0][tid] = mv0;
    }
)",
                                cs);
    }
    c += "    if (active_h1) {\n";
    for (int cs = 0; cs < apple_s_chunk; ++cs) {
      const int wb = cs * L.slice_stride;
      absl::SubstituteAndAppend(&c, R"(      {
        Type mv1 = w[$0];
)",
                                wb);
      c += emit_conv1_mac("mv1", "in_1_", "w", wb, "        ");
      absl::SubstituteAndAppend(&c, R"(        small_tile[$0][tid + 128] = mv1;
      }
)",
                                cs);
    }
    c += R"(    }
    ucl::SyncThreads<WorkGroup, Local>();
)";
    for (int cs = 0; cs < apple_s_chunk; ++cs) {
      c += EmitBilinear2x2CellToMidTile(
          gpu_info, m.relu1_attr, std::to_string(cs), 18, true, "lx", "ly",
          "sbi", "hy", "hx", "p1_x0_ok", "p1_x1_ok", "p1_y0_ok", "p1_y1_ok",
          exact_tile, true, "(SType)(");
    }
    c += "    if (active_p2) {\n";
    for (int cs = 0; cs < apple_s_chunk; ++cs) {
      c += EmitBilinear2x2CellToMidTile(
          gpu_info, m.relu1_attr, std::to_string(cs), 18, true, "p2_hu",
          "p2_hv", "sbi", "hy", "hx", "p2_x0_ok", "p2_x1_ok", "p2_y0_ok",
          "p2_y1_ok", false, true, "(SType)(");
    }
    c += R"(    }
    ucl::SyncThreads<WorkGroup, Local>();
)";
    for (int cs = 0; cs < apple_s_chunk; ++cs) {
      const int wb = cs * L.slice_stride;
      absl::SubstituteAndAppend(&c, R"(    {
      Type dw_00 = w[$0];
      Type dw_01 = dw_00, dw_10 = dw_00, dw_11 = dw_00;
)",
                                wb + 1);
      for (int r = 0; r < 4; ++r) {
        absl::SubstituteAndAppend(&c, R"(      {
        __local const Type* rp = &mid_tile[$0][ly * 2 + $1][lx * 2];
        Type m0 = rp[0], m1 = rp[1], m2 = rp[2], m3 = rp[3];
)",
                                  cs, r);
        for (int k = 0; k < 3; ++k) {
          if (r < 3) {
            absl::SubstituteAndAppend(&c, R"(        {
          Type kw = w[$0];
          dw_00 += m$1 * kw;
          dw_01 += m$2 * kw;
        }
)",
                                      wb + L.dw_off + r * 3 + k, k, k + 1);
          }
          if (r >= 1) {
            absl::SubstituteAndAppend(&c, R"(        {
          Type kw = w[$0];
          dw_10 += m$1 * kw;
          dw_11 += m$2 * kw;
        }
)",
                                      wb + L.dw_off + (r - 1) * 3 + k, k,
                                      k + 1);
          }
        }
        c += "      }\n";
      }
      c += EmitRelu2x2(gpu_info, m.relu2_attr, "dw", cfg.act_style, "      ");
      c += emit_conv2_macs("w", wb);
      c += "    }\n";
    }
    absl::SubstituteAndAppend(&c, R"(    w += $0;
  }
)",
                              apple_s_chunk * L.slice_stride);
  } else if (cfg.use_wave_weights) {
    absl::SubstituteAndAppend(
        &c, R"(  for (int ms = 0; ms < args.mid_slices; ++ms) {
    if (ms != 0) {
      ucl::WaveLoad(weights_cache, args.weights.GetPtr(), f_offset, $0);
      f_offset += $0;
    }
    ucl::SyncThreads<WaveLoad>();
)",
        L.slice_stride);
    if (cfg.double_buf_tile) {
      absl::SubstituteAndAppend(&c, "    int tile_off = (ms & 1) * $0;\n",
                                src_halo_pixels);
      c += emit_d4a_stage1("weights_cache", 0, "tile_off + ");
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      c += emit_d4a_stage2("weights_cache", 0, "tile_off + ");
    } else {
      c += emit_d4a_stage1("weights_cache", 0, "");
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      c += emit_d4a_stage2("weights_cache", 0, "");
      c += R"(    if (ms + 1 < args.mid_slices) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
)";
    }
    c += "  }\n";
  } else if (full_literal_const) {
    for (int ms = 0; ms < d.mid_slices; ++ms) {
      const std::string tile_off = (cfg.double_buf_tile && (ms & 1))
                                       ? absl::StrCat(src_halo_pixels, " + ")
                                       : "";
      c += emit_d4a_stage1("w", ms * L.slice_stride, tile_off);
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      c += emit_d4a_stage2("w", ms * L.slice_stride, tile_off);
      if (!cfg.double_buf_tile && ms + 1 < d.mid_slices) {
        c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      }
    }
  } else {
    if (cfg.double_buf_tile && cfg.is_pre_apple9) {
      c += "  #pragma clang loop unroll(disable)\n";
    }
    c += "  for (int ms = 0; ms < args.mid_slices; ++ms) {\n";
    if (cfg.double_buf_tile) {
      absl::SubstituteAndAppend(&c, "    int tile_off = (ms & 1) * $0;\n",
                                src_halo_pixels);
      c += emit_d4a_stage1("w", 0, "tile_off + ");
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      c += emit_d4a_stage2("w", 0, "tile_off + ");
    } else {
      c += emit_d4a_stage1("w", 0, "");
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
      c += emit_d4a_stage2("w", 0, "");
      c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
    }
    absl::SubstituteAndAppend(&c, R"(    w += $0;
  }
)",
                              L.slice_stride);
  }

  if (m.has_self_skip) {
    c += EmitLocalMemSelfSkip2x2(d.dst_slices);
  }

  c +=
      EmitScopedBlockWrites(2, 2, d.dst_slices, exact_tile, false, "ox0", "oy0",
                            m.extra_skip_input.has_value() ? "extra_skip" : "",
                            [](int ds) { return std::to_string(ds); });
  c += "}\n";

  std::vector<CompilerOptions> opts;
  if (cfg.is_opencl) opts.push_back(CompilerOptions::kClFastRelaxedMath);
  std::vector<ValueId> in_ids = {m.external_input.id};
  if (m.extra_skip_input.has_value()) in_ids.push_back(m.extra_skip_input->id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(tile_w, tile_h), /*tile_z=*/0,
      GetConvolutionFlops(m.external_input.shape, d.c1_w_shape) +
          GetDepthwiseConvolutionFlops(m.conv2_input.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      std::move(opts), std::move(in_ids), m.final_output.id,
      absl::Substitute("res2x_mbconv_lmem(c$0->$1->dw3x3->c$2$3)", d.c_in,
                       d.c_mid, d.c_out, m.has_self_skip ? "+skip" : ""),
      matched_ops, model_builder);
}

// ============================================================================
// Regime 3B: 2-Stage (Half-Res Native Conv1 + Zero-Lmem Resize2x+DW3x3+Conv2)
// ============================================================================

absl::Status EmitMaliValhallTwoStage(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const MaliTwoStageConfig& cfg, const TensorHandle& src_handle,
    const TensorDescriptor& dst_td, const TensorHandle& small_mid,
    bool pre_scaled_16, std::vector<GraphView::OpId>* matched_ops,
    GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const bool is_gen2 = (cfg.mode == MaliTwoStageMode::kGen2VertStream2x1);
  const bool is_4x1 = (cfg.mode == MaliTwoStageMode::kGen34_4x1);
  const bool explicit_odd = is_gen2 && (d.dst_slices <= 2);

  const int block_x = is_4x1 ? 4 : 2;
  const int block_y = (!is_gen2 && !is_4x1 && d.dst_slices <= 2) ? 2 : 1;
  const int s_block =
      is_4x1
          ? d.dst_slices
          : (is_gen2 ? (explicit_odd ? d.dst_slices : std::min(4, d.dst_slices))
                     : (block_y == 1 ? std::min(4, d.dst_slices)
                                     : std::min(2, d.dst_slices)));
  const int out_z_groups = is_4x1 ? 1 : DivideRoundUp(d.dst_slices, s_block);
  const int wg_x =
      is_4x1 ? 16
             : (is_gen2 ? (explicit_odd ? 16 : 8) : (block_y == 2 ? 8 : 16));
  const int wg_y =
      is_4x1 ? 4 : (is_gen2 ? (explicit_odd ? 4 : 8) : (block_y == 2 ? 8 : 4));
  const int tile_w = wg_x * block_x;
  const int tile_h = wg_y * block_y;

  const TwoStageDWConv2Layout L = ComputeTwoStageDWConv2Layout(
      s_block, out_z_groups, /*align_header_even=*/true,
      /*align_dw_even=*/is_4x1 || cfg.use_int4_dw);
  std::vector<float> packed = PackTwoStageDWConv2Weights(
      *m.dw_attr, *m.conv2_attr, s_block, out_z_groups, L);

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("weights", packed, &operation.args_);
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) {
    operation.AddSrcTensor("skip_tensor", src_handle.tensor_desc);
  }
  operation.AddDstTensor("dst_tensor", dst_td);
  if (is_4x1) operation.args_.AddInt("mid_slices", d.mid_slices);

  const bool exact_x = (d.dst_shape.w % tile_w == 0);
  const bool exact_y = (d.dst_shape.h % tile_h == 0);
  const bool exact_tile = exact_x && exact_y;
  const bool exact_z = (d.dst_slices % s_block == 0);

  std::string c;
  absl::SubstituteAndAppend(&c,
                            R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
)",
                            wg_x, wg_y);
  if (!is_4x1) c += "  int gz = ucl::GetGroupId<2>();\n";

  if (is_4x1) {
    c += R"(  int u0 = (int)(ucl::GetGlobalId<0>()) * 2;
  int oy0 = (int)(ucl::GetGlobalId<1>());
  int ox0 = u0 * 2;
)";
  } else if (block_y == 2) {
    c += R"(  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
  int ox0 = u * 2;
  int oy0 = v * 2;
)";
  } else {
    c += R"(  int u = ucl::GetGlobalId<0>();
  int oy0 = ucl::GetGlobalId<1>();
  int ox0 = u * 2;
)";
  }
  if (!exact_tile) {
    c += "  if (ox0 >= args.dst_tensor.Width() || oy0 >= "
         "args.dst_tensor.Height()) return;\n";
  }
  if (block_y == 1) {
    c += R"(  int v = oy0 >> 1;
  bool is_odd = (oy0 & 1) != 0;
)";
  }
  if (is_4x1) {
    c += R"(  int u_m = max(u0 - 1, 0);
  int u_0 = min(u0, args.src_tensor.Width() - 1);
  int u_1 = min(u0 + 1, args.src_tensor.Width() - 1);
  int u_p = min(u0 + 2, args.src_tensor.Width() - 1);
  int v_m = max(v - 1, 0);
  int v_0 = min(v, args.src_tensor.Height() - 1);
  int v_p = min(v + 1, args.src_tensor.Height() - 1);
)";
    c +=
        EmitMali4x1BoundsMask("  ", exact_x, exact_y, "args.dst_tensor.Width()",
                              "args.dst_tensor.Height()", /*declare_var=*/true);
  } else {
    c += EmitSrcHaloCoords(HaloCoordMode::kMaxMinMin);
    c += EmitDstBounds(block_y, exact_tile);
    if (is_gen2 && !explicit_odd) {
      absl::SubstituteAndAppend(&c, R"(  int v_near = is_odd ? v_p : v_m;
  int v_far = is_odd ? v_m : v_p;
  bool y_near_ok = is_odd ? y2_ok : y0_ok;
  bool y_far_ok = is_odd ? y0_ok : y2_ok;
  int w_near_off = is_odd ? $0 : $1;
  int w_far_off = is_odd ? $1 : $0;
)",
                                L.dw_w_off + 2 * L.dw_row_stride, L.dw_w_off);
    }
  }

  c += "  __global const half4* w_all = args.weights.GetPtr();\n";
  for (int sb = 0; sb < s_block; ++sb) {
    if (is_4x1) {
      absl::SubstituteAndAppend(&c, R"(  half4 acc_0_$0 = w_all[$0];
  half4 acc_1_$0 = acc_0_$0;
  half4 acc_2_$0 = acc_0_$0;
  half4 acc_3_$0 = acc_0_$0;
)",
                                sb);
    } else {
      absl::SubstituteAndAppend(&c, R"(  half4 acc_00_$0 = w_all[gz * $1 + $0];
  half4 acc_01_$0 = acc_00_$0;
)",
                                sb, s_block);
      if (block_y == 2) {
        absl::SubstituteAndAppend(&c, R"(  half4 acc_10_$0 = acc_00_$0;
  half4 acc_11_$0 = acc_00_$0;
)",
                                  sb);
      }
    }
  }

  if (is_4x1) {
    absl::SubstituteAndAppend(
        &c, R"(  for (int ms = 0; ms < args.mid_slices; ++ms) {
    __global const half4* w = w_all + $0 + ms * $1;
    half4 dv_0 = w[0];
    half4 dv_1 = dv_0, dv_2 = dv_0, dv_3 = dv_0;
    {
      half4 ca = args.src_tensor.Read(u_m, v_0, ms);
      half4 cb = args.src_tensor.Read(u_0, v_0, ms);
      half4 cc = args.src_tensor.Read(u_1, v_0, ms);
      half4 cd = args.src_tensor.Read(u_p, v_0, ms);
      {
        half4 ta = args.src_tensor.Read(u_m, v_m, ms);
        half4 tb = args.src_tensor.Read(u_0, v_m, ms);
        half4 tc = args.src_tensor.Read(u_1, v_m, ms);
        half4 td = args.src_tensor.Read(u_p, v_m, ms);
)",
        L.header_vec4, L.slice_stride);
    c += EmitMali4x1RowBranch(gpu_info, m.relu1_attr, exact_x, exact_y, "dv",
                              "      ", L.dw_w_off, L.dw_row_stride, true);
    c += R"(      }
      {
        half4 ba = args.src_tensor.Read(u_m, v_p, ms);
        half4 bb = args.src_tensor.Read(u_0, v_p, ms);
        half4 bc = args.src_tensor.Read(u_1, v_p, ms);
        half4 bd = args.src_tensor.Read(u_p, v_p, ms);
)";
    c += EmitMali4x1RowBranch(gpu_info, m.relu1_attr, exact_x, exact_y, "dv",
                              "      ", L.dw_w_off, L.dw_row_stride, false);
    c += R"(      }
    }
)";
    for (int k = 0; k < 4; ++k) {
      c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dv_", k),
                          "relu2", cfg.act_style, "    ");
    }
    c += EmitMaliConv2FmaAccum(MaliConv2AccumMode::kInt4Fma, d.dst_slices,
                               L.dw_stride, "dv", {"0", "1", "2", "3"}, "    ");
    c += "  }\n";
    if (m.has_self_skip) {
      c += R"(  {
    int v_a = is_odd ? v_p : v_m;
)";
      c += EmitMali4x1SelfSkip("skip_tensor", d.dst_slices);
      c += "  }\n";
    }
    c += EmitScopedBlockWrites(4, 1, d.dst_slices, exact_tile, true, "ox0",
                               "oy0", "",
                               [](int ds) { return std::to_string(ds); });
  } else {
    absl::SubstituteAndAppend(
        &c, R"(  __global const half4* w = w_all + $0 + gz * $1;
  for (int ms = 0; ms < $2; ++ms) {
    half4 dv_00 = w[0];
)",
        L.header_vec4, d.mid_slices * L.slice_stride, d.mid_slices);
    if (is_gen2) {
      const MaliVertStreamSpec vspec = {
          pre_scaled_16, false, ActivationStyle::kHalf4, "dv", exact_tile,
          true,          "    "};
      auto vr = [&](absl::string_view ha, absl::string_view hb,
                    absl::string_view hc, absl::string_view la,
                    absl::string_view lb, absl::string_view lc,
                    absl::string_view yc, absl::string_view we, bool ow_lo) {
        return EmitMaliVertStream(
            gpu_info, m.relu1_attr, vspec, ha, hb, hc, la, lb, lc, true,
            ow_lo ? la : "", ow_lo ? lb : "", ow_lo ? lc : "", yc, we, -1, -1);
      };
      const std::string w0 = std::to_string(L.dw_w_off);
      const std::string w1 = std::to_string(L.dw_w_off + L.dw_row_stride);
      const std::string w2 = std::to_string(L.dw_w_off + 2 * L.dw_row_stride);
      c += R"(    half4 dv_01 = dv_00;
    half4 c0, c1, c2, n0, n1, n2;
)";
      c += EmitLoadSrcRow3("v_0", "ms", "c0", "c1", "c2", "", "    ");
      if (!explicit_odd) {
        c += EmitLoadSrcRow3("v_near", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("n0", "n1", "n2", "c0", "c1", "c2", "y_near_ok", "w_near_off",
                false);
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", exact_tile ? "" : "y1_ok",
                w1, true);
        c += EmitLoadSrcRow3("v_far", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", "y_far_ok", "w_far_off",
                true);
      } else {
        c += "    if (!is_odd) {\n";
        c += EmitLoadSrcRow3("v_m", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("n0", "n1", "n2", "c0", "c1", "c2", "y0_ok", w0, false);
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", exact_tile ? "" : "y1_ok",
                w1, true);
        c += EmitLoadSrcRow3("v_p", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", "y2_ok", w2, true);
        c += "    } else {\n";
        c += EmitLoadSrcRow3("v_m", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", "y0_ok", w0, true);
        c += EmitLoadSrcRow3("v_p", "ms", "n0", "n1", "n2", "", "    ");
        c += vr("c0", "c1", "c2", "n0", "n1", "n2", exact_tile ? "" : "y1_ok",
                w1, false);
        c += vr("n0", "n1", "n2", "c0", "c1", "c2", "y2_ok", w2, true);
        c += "    }\n";
      }
    } else if (block_y == 2) {
      const MaliVertStreamSpec vspec = {
          pre_scaled_16, true,  cfg.act_style, "dv",
          exact_tile,    false, "      "};
      auto vy2 = [&](bool p3, absl::string_view yc, int wb0, int wb1,
                     bool ow_p) {
        return EmitMaliVertStream(gpu_info, m.relu1_attr, vspec, "pa", "pb",
                                  "pc", "ca", "cb", "cc", p3, ow_p ? "pa" : "",
                                  ow_p ? "pb" : "", ow_p ? "pc" : "", yc, "",
                                  wb0, wb1);
      };
      c += R"(    half4 dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
    half4 pa, pb, pc;
    {
)";
      c += EmitLoadSrcRow3("v_m", "ms", "pa", "pb", "pc", "", "      ");
      c += R"(    }
    half4 ca, cb, cc;
    {
)";
      c += EmitLoadSrcRow3("v_0", "ms", "ca", "cb", "cc", "", "      ");
      c += "    }\n";
      c += vy2(true, "y0_ok", L.dw_w_off, -1, false);
      c += vy2(false, exact_tile ? "" : "y1_ok", L.dw_w_off + L.dw_row_stride,
               L.dw_w_off, true);
      c += R"(    pa = ca; pb = cb; pc = cc;
    {
)";
      c += EmitLoadSrcRow3("v_p", "ms", "ca", "cb", "cc", "", "      ");
      c += "    }\n";
      c +=
          vy2(true, exact_tile ? "" : "y2_ok", L.dw_w_off + 2 * L.dw_row_stride,
              L.dw_w_off + L.dw_row_stride, false);
      c += vy2(false, "y3_ok", -1, L.dw_w_off + 2 * L.dw_row_stride, true);
    } else {
      const BilinearFormat bil = {BilinearOp::kFma,
                                  BilinearOp::kFma,
                                  "half4",
                                  "(half)(",
                                  "",
                                  "",
                                  false};
      auto emit_y1 = [&](bool p3, absl::string_view yc, int wb) {
        auto em = [&](absl::string_view mn, int idx, absl::string_view xc) {
          std::string r =
              pre_scaled_16
                  ? absl::Substitute(
                        "        half4 $0 = fma((half)(3.0f), $1$2, $3$2);\n",
                        mn, p3 ? "ph" : "ch", idx, p3 ? "ch" : "ph")
                  : absl::Substitute(
                        "        half4 $0 = (half)($1) * ph$2 + (half)($3) * "
                        "ch$2;\n",
                        mn, p3 ? "0.75f" : "0.25f", idx,
                        p3 ? "0.25f" : "0.75f");
          r += EmitActivation(gpu_info, m.relu1_attr, mn, "relu1",
                              cfg.act_style, "        ");
          if (!xc.empty()) {
            absl::SubstituteAndAppend(
                &r, "        $0 = $1 ? $0 : (half4)(0.0f);\n", mn, xc);
          }
          return r;
        };
        std::string s = "      {\n";
        if (!yc.empty()) {
          absl::SubstituteAndAppend(&s, "        if ($0) {\n", yc);
        }
        s += em("ma", 0, "x0_ok");
        s += em("mb", 1, exact_tile ? "" : "x1_ok");
        if (cfg.use_int4_dw) {
          absl::SubstituteAndAppend(
              &s, R"(        int4 kw01 = ((__global const int4*)(w + $0))[0];
        half4 kw0 = as_half4(kw01.xy);
        dv_00 = fma(ma, kw0, dv_00);
        dv_01 = fma(mb, kw0, dv_01);
)",
              wb);
          s += em("mc", 2, exact_tile ? "" : "x2_ok");
          s += R"(        half4 kw1 = as_half4(kw01.zw);
        dv_00 = fma(mb, kw1, dv_00);
        dv_01 = fma(mc, kw1, dv_01);
)";
          s += em("md", 3, "x3_ok");
          absl::SubstituteAndAppend(&s, R"(        half4 kw2 = w[$0 + 2];
        dv_00 = fma(mc, kw2, dv_00);
        dv_01 = fma(md, kw2, dv_01);
)",
                                    wb);
        } else {
          absl::SubstituteAndAppend(&s, R"(        half4 kw = w[$0 + 0];
        dv_00 = fma(ma, kw, dv_00);
        dv_01 = fma(mb, kw, dv_01);
)",
                                    wb);
          s += em("mc", 2, exact_tile ? "" : "x2_ok");
          absl::SubstituteAndAppend(&s, R"(        kw = w[$0 + 1];
        dv_00 = fma(mb, kw, dv_00);
        dv_01 = fma(mc, kw, dv_01);
)",
                                    wb);
          s += em("md", 3, "x3_ok");
          absl::SubstituteAndAppend(&s, R"(        kw = w[$0 + 2];
        dv_00 = fma(mc, kw, dv_00);
        dv_01 = fma(md, kw, dv_01);
)",
                                    wb);
        }
        if (!yc.empty()) s += "        }\n";
        s += "      }\n";
        return s;
      };
      c += R"(    half4 dv_01 = dv_00;
    half4 ph0, ph1, ph2, ph3;
    {
)";
      c += EmitLoadSrcRow3("v_m", "ms", "a", "b", "cv", "half4", "      ");
      c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "      ");
      c += R"(    }
    {
)";
      c += EmitLoadSrcRow3("v_0", "ms", "a", "b", "cv", "half4", "      ");
      c += "      half4 ch0, ch1, ch2, ch3;\n";
      c += EmitBilinearHoriz4(bil, pre_scaled_16, "ch", "      ");
      c += "      if (!is_odd) {\n";
      c += emit_y1(true, "y0_ok", L.dw_w_off);
      c += emit_y1(false, exact_tile ? "" : "y1_ok",
                   L.dw_w_off + L.dw_row_stride);
      c += "      } else {\n";
      c += emit_y1(false, "y0_ok", L.dw_w_off);
      c += R"(      }
      ph0 = ch0; ph1 = ch1; ph2 = ch2; ph3 = ch3;
    }
    {
)";
      c += EmitLoadSrcRow3("v_p", "ms", "a", "b", "cv", "half4", "      ");
      c += "      half4 ch0, ch1, ch2, ch3;\n";
      c += EmitBilinearHoriz4(bil, pre_scaled_16, "ch", "      ");
      c += "      if (!is_odd) {\n";
      c += emit_y1(true, "y2_ok", L.dw_w_off + 2 * L.dw_row_stride);
      c += "      } else {\n";
      c += emit_y1(true, exact_tile ? "" : "y1_ok",
                   L.dw_w_off + L.dw_row_stride);
      c += emit_y1(false, "y2_ok", L.dw_w_off + 2 * L.dw_row_stride);
      c += R"(      }
    }
)";
    }

    c += EmitActivation(gpu_info, m.relu2_attr, "dv_00", "relu2", cfg.act_style,
                        "    ");
    c += EmitActivation(gpu_info, m.relu2_attr, "dv_01", "relu2", cfg.act_style,
                        "    ");
    if (block_y == 2) {
      c += EmitActivation(gpu_info, m.relu2_attr, "dv_10", "relu2",
                          cfg.act_style, "    ");
      c += EmitActivation(gpu_info, m.relu2_attr, "dv_11", "relu2",
                          cfg.act_style, "    ");
    }
    const bool aligned_c2_w =
        is_gen2 || ((L.header_vec4 % 2 == 0) && (L.slice_stride % 2 == 0) &&
                    (L.dw_stride % 2 == 0));
    const std::vector<absl::string_view> tags =
        (block_y == 2) ? std::vector<absl::string_view>{"00", "01", "10", "11"}
                       : std::vector<absl::string_view>{"00", "01"};
    c += EmitMaliConv2FmaAccum(aligned_c2_w ? MaliConv2AccumMode::kInt4Fma
                                            : MaliConv2AccumMode::kScalarFma,
                               s_block, L.dw_stride, "dv", tags, "    ");
    absl::SubstituteAndAppend(&c, R"(    w += $0;
  }
)",
                              L.slice_stride);

    for (int sb = 0; sb < s_block; ++sb) {
      const std::string sbs = std::to_string(sb);
      absl::SubstituteAndAppend(&c, R"(  {
    int DST_S = gz * $0 + $1;
)",
                                s_block, sb);
      if (!exact_z) {
        c += "    if (DST_S < args.dst_tensor.Slices()) {\n";
      }
      if (m.has_self_skip) {
        if (block_y == 1) {
          c += EmitSelfSkip2x1Mali("skip_tensor", "DST_S", sbs, "v_adj", false,
                                   "    ");
        } else {
          c += EmitLoadSrcRow3("v_0", "DST_S", "s1m", "s10", "s1p", "half4",
                               "    ", "skip_tensor");
          c += R"(    half4 h1_0 = fma((half)(0.25f), s1m, (half)(0.75f) * s10);
    half4 h1_1 = fma((half)(0.25f), s1p, (half)(0.75f) * s10);
)";
          c += EmitLoadSrcRow3("v_m", "DST_S", "s0m", "s00", "s0p", "half4",
                               "    ", "skip_tensor");
          c += EmitLoadSrcRow3("v_p", "DST_S", "s2m", "s20", "s2p", "half4",
                               "    ", "skip_tensor");
          absl::SubstituteAndAppend(
              &c,
              R"(    half4 h0_0 = fma((half)(0.25f), s0m, (half)(0.75f) * s00);
    half4 h0_1 = fma((half)(0.25f), s0p, (half)(0.75f) * s00);
    half4 h2_0 = fma((half)(0.25f), s2m, (half)(0.75f) * s20);
    half4 h2_1 = fma((half)(0.25f), s2p, (half)(0.75f) * s20);
    acc_00_$0 += fma((half)(0.25f), h0_0, (half)(0.75f) * h1_0);
    acc_01_$0 += fma((half)(0.25f), h0_1, (half)(0.75f) * h1_1);
    acc_10_$0 += fma((half)(0.25f), h2_0, (half)(0.75f) * h1_0);
    acc_11_$0 += fma((half)(0.25f), h2_1, (half)(0.75f) * h1_1);
)",
              sb);
        }
      }
      c += EmitGuarded2x2Or2x1Write(block_y, exact_tile, sb, "");
      if (!exact_z) c += "    }\n";
      c += "  }\n";
    }
  }
  c += "}\n";

  std::vector<CompilerOptions> opts = {CompilerOptions::kClFastRelaxedMath};
  if (cfg.use_reg_alloc_64) {
    opts.push_back(CompilerOptions::kClRegisterAllocation64);
  }
  std::vector<ValueId> src_ids = {small_mid.id};
  if (m.has_self_skip) src_ids.push_back(m.external_input.id);
  const std::string op_name =
      absl::Substitute("res2x_dw3x3_fma_conv1x1($0->c$1$2", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip)" : ")");
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), DataType::kFloat16,
      /*finalize_type_aliases=*/false, int3(wg_x, wg_y, 1),
      int2(tile_w, tile_h), s_block,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      std::move(opts), std::move(src_ids), m.final_output.id, op_name,
      matched_ops, model_builder);
}

absl::Status EmitMaliG2WaveMatrixTwoStage(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const TensorHandle& src_handle, const TensorDescriptor& dst_td,
    const TensorHandle& small_mid, bool pre_scaled_16,
    std::vector<GraphView::OpId>* matched_ops, GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const int mid_pairs = d.mid_slices / 2;
  const int block_y = 2;
  const int s_block = 1;
  const int out_z_groups = DivideRoundUp(d.dst_slices, s_block * 4);
  const int wg_y = (d.dst_shape.h >= 32) ? 2 : 1;

  std::vector<float> dw_packed = PackRes2xDW3x3Weights(*m.dw_attr);
  const auto& c2_w = GetFloatWeights(*m.conv2_attr);
  std::vector<float> c2_packed;
  c2_packed.reserve(out_z_groups * mid_pairs * s_block * 128);
  for (int gz = 0; gz < out_z_groups; ++gz) {
    for (int p = 0; p < mid_pairs; ++p) {
      for (int sb = 0; sb < s_block; ++sb) {
        PackWaveMatrixBlock8x16(c2_w, p * 8, (gz * s_block + sb) * 16,
                                &c2_packed);
      }
    }
  }

  FusedSpatialOp operation;
  AddF16GlobalWeightsBuffer("dw_weights", dw_packed, &operation.args_);
  AddF16GlobalWeightsBuffer("conv_weights", c2_packed, &operation.args_);
  AddPaddedBiasTensor(gpu_info, "biases", DataType::kFloat16,
                      m.conv2_attr->bias, d.c_out, &operation.args_);
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) {
    operation.AddSrcTensor("skip_tensor", src_handle.tensor_desc);
  }
  operation.AddDstTensor("dst_tensor", dst_td);

  const bool exact_tile =
      (d.dst_shape.w % 16 == 0) && (d.dst_shape.h % (wg_y * block_y) == 0);
  const BilinearFormat bil = {
      BilinearOp::kFma, BilinearOp::kFma, "half4", "(half)(", "", "", false};
  const Row2x2DW3x3Spec rspec = {bil,
                                 pre_scaled_16,
                                 ActivationStyle::kHalf4,
                                 "(half4)(0.0f)",
                                 exact_tile,
                                 YCondMode::kZeroMaskAfter,
                                 DWWeightLoadMode::kRollingScalar,
                                 DWAccumMode::kAdd2Combined,
                                 "dv",
                                 "dw_ptr",
                                 -1,
                                 /*fold_w_offset=*/false,
                                 "      "};

  std::string c = R"(
half4 arm_simd16_mmul8x4x8(half2 a, half2 b, half4 acc) {
  acc.xy = arm_matrix_multiply_af0(a, b, acc.xy);
  acc.zw = arm_matrix_multiply_af1(a, b, acc.zw);
  return acc;
}
)";
  absl::SubstituteAndAppend(&c,
                            R"(__attribute__((reqd_work_group_size(16, $0, 1)))
MAIN_FUNCTION($$0) {
  int lane = ucl::GetLocalId<0>();
  int sg_y = ucl::GetLocalId<1>();
  int gz = ucl::GetGroupId<2>();
  int slices_sub_id = lane & 1;
  int x_sub_id = lane >> 1;
  int u_base = ucl::GetGroupId<0>() * 8;
  int v = ucl::GetGroupId<1>() * $0 + sg_y;
  int oy_base = v * 2;
  int u = u_base + x_sub_id;
  int ox_base = u_base * 2;
)",
                            wg_y);
  c += EmitSrcHaloCoords(HaloCoordMode::kMaxMinMin);
  c += "  int ox0 = u * 2;\n";
  c += EmitDstBounds(2, exact_tile, "ox0", "oy_base");

  for (int sb = 0; sb < s_block; ++sb) {
    for (const char* tag : kTags2x2) {
      absl::SubstituteAndAppend(&c,
                                "  half4 acc_$0_b$1_s0 = (half4)(0.0f), "
                                "acc_$0_b$1_s1 = (half4)(0.0f);\n",
                                tag, sb);
    }
  }
  absl::SubstituteAndAppend(
      &c, R"(  __global const half4* dw_w_base = args.dw_weights.GetPtr();
  __global const half8* c_w_ptr = ((__global const half8*)(args.conv_weights.GetPtr())) + gz * $0 + lane;
  for (int p = 0; p < $1; ++p) {
    int s = p * 2 + slices_sub_id;
    __global const half4* dw_ptr = dw_w_base + s * 10;
    half4 dv_00 = dw_ptr[0];
    half4 dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
    half4 kp0, kp1, kp2;
    half4 ph0, ph1, ph2, ph3;
    {
)",
      mid_pairs * s_block * 16, mid_pairs);
  c += EmitLoadSrcRow3("v_m", "s", "a", "b", "cv", "half4", "      ");
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "      ");
  c += "    }\n";
  c += EmitBilinearRows12DW2x2(
      gpu_info, m.relu1_attr, rspec, "    ", "      ",
      EmitLoadSrcRow3("v_0", "s", "a", "b", "cv", "half4", "      "),
      EmitLoadSrcRow3("v_p", "s", "a", "b", "cv", "half4", "      "),
      /*declare_ch_inline=*/false, /*declare_ch_before_load=*/false, exact_tile,
      1, 4, 7);
  c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", ActivationStyle::kHalf4,
                   "    ");

  for (int sb = 0; sb < s_block; ++sb) {
    absl::SubstituteAndAppend(&c, R"(    {
      half8 W = c_w_ptr[$0];
)",
                              sb * 16);
    for (const char* tag : kTags2x2) {
      std::string a0;
      absl::SubstituteAndAppend(&a0, "acc_$0_b$1_s0", tag, sb);
      std::string a1;
      absl::SubstituteAndAppend(&a1, "acc_$0_b$1_s1", tag, sb);
      absl::SubstituteAndAppend(
          &c, R"(      $0 = arm_simd16_mmul8x4x8(dv_$1.xy, W.s01, $0);
      $0 = arm_simd16_mmul8x4x8(dv_$1.zw, W.s23, $0);
      $2 = arm_simd16_mmul8x4x8(dv_$1.xy, W.s45, $2);
      $2 = arm_simd16_mmul8x4x8(dv_$1.zw, W.s67, $2);
)",
          a0, tag, a1);
    }
    c += "    }\n";
  }
  absl::SubstituteAndAppend(&c, R"(    c_w_ptr += $0;
  }
  int cs_out = lane & 3;
  int k_pair = (lane >> 2) * 2;
  int x_e0 = ox_base + 2 * k_pair;
  int x_o0 = x_e0 + 1;
  int x_e1 = ox_base + 2 * (k_pair + 1);
  int x_o1 = x_e1 + 1;
)",
                            s_block * 16);
  if (m.has_self_skip) {
    c += R"(  int su0 = u_base + k_pair;
  int sk_u0 = max(su0 - 1, 0);
  int sk_u1 = min(su0, args.skip_tensor.Width() - 1);
  int sk_u2 = min(su0 + 1, args.skip_tensor.Width() - 1);
  int sk_u3 = min(su0 + 2, args.skip_tensor.Width() - 1);
)";
  }
  for (int sb = 0; sb < s_block; ++sb) {
    absl::SubstituteAndAppend(&c, R"(  {
    int DST_S = (gz * $0 + $1) * 4 + cs_out;
    if (DST_S < args.dst_tensor.Slices()) {
      half4 bias_val = args.biases.Read(DST_S);
)",
                              s_block, sb);
    if (m.has_self_skip) {
      c += R"(      half4 s10 = args.skip_tensor.Read(sk_u0, v_0, DST_S);
      half4 s11 = args.skip_tensor.Read(sk_u1, v_0, DST_S);
      half4 s12 = args.skip_tensor.Read(sk_u2, v_0, DST_S);
      half4 s13 = args.skip_tensor.Read(sk_u3, v_0, DST_S);
      half4 r1_e0 = fma((half)(0.25f), s10, (half)(0.75f) * s11);
      half4 r1_o0 = fma((half)(0.25f), s12, (half)(0.75f) * s11);
      half4 r1_e1 = fma((half)(0.25f), s11, (half)(0.75f) * s12);
      half4 r1_o1 = fma((half)(0.25f), s13, (half)(0.75f) * s12);
)";
    }
    for (int ry = 0; ry < block_y; ++ry) {
      const absl::string_view v_row = (ry == 0) ? "v_m" : "v_p";
      absl::SubstituteAndAppend(&c, R"(      {
        int DST_Y = $0;
)",
                                ry == 0 ? "oy_base" : "(oy_base + 1)");
      if (m.has_self_skip) {
        absl::SubstituteAndAppend(
            &c, R"(        half4 sa0 = args.skip_tensor.Read(sk_u0, $0, DST_S);
        half4 sa1 = args.skip_tensor.Read(sk_u1, $0, DST_S);
        half4 sa2 = args.skip_tensor.Read(sk_u2, $0, DST_S);
        half4 sa3 = args.skip_tensor.Read(sk_u3, $0, DST_S);
        half4 ra_e0 = fma((half)(0.25f), sa0, (half)(0.75f) * sa1);
        half4 ra_o0 = fma((half)(0.25f), sa2, (half)(0.75f) * sa1);
        half4 ra_e1 = fma((half)(0.25f), sa1, (half)(0.75f) * sa2);
        half4 ra_o1 = fma((half)(0.25f), sa3, (half)(0.75f) * sa2);
)",
            v_row);
      }
      if (!exact_tile) {
        c += "        if (DST_Y < args.dst_tensor.Height()) {\n";
      }
      auto emit_w = [&](absl::string_view x_var, int col, bool first_half,
                        absl::string_view sk_suf) {
        std::string a0;
        absl::SubstituteAndAppend(&a0, "acc_$0$1_b$2_s0", ry, col, sb);
        std::string a1;
        absl::SubstituteAndAppend(&a1, "acc_$0$1_b$2_s1", ry, col, sb);
        absl::SubstituteAndAppend(
            &c,
            "$0            half4 R = (half4)($1$2$1$3$4$5$4$6) + bias_val;\n",
            !exact_tile ? absl::StrCat("          if (", x_var,
                                       " < args.dst_tensor.Width()) {\n")
                        : "          {\n",
            a0, first_half ? ".x, " : ".z, ", first_half ? ".y, " : ".w, ", a1,
            first_half ? ".x, " : ".z, ", first_half ? ".y" : ".w");
        if (m.has_self_skip) {
          absl::SubstituteAndAppend(&c,
                                    "            R += fma((half)(0.25f), "
                                    "ra_$0, (half)(0.75f) * r1_$0);\n",
                                    sk_suf);
        }
        absl::SubstituteAndAppend(
            &c, R"(            args.dst_tensor.Write(R, $0, DST_Y, DST_S);
          }
)",
            x_var);
      };
      emit_w("x_e0", 0, true, "e0");
      emit_w("x_o0", 1, true, "o0");
      emit_w("x_e1", 0, false, "e1");
      emit_w("x_o1", 1, false, "o1");
      if (!exact_tile) c += "        }\n";
      c += "      }\n";
    }
    c += R"(    }
  }
)";
  }
  c += "}\n";

  std::vector<ValueId> src_ids = {small_mid.id};
  if (m.has_self_skip) src_ids.push_back(m.external_input.id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), DataType::kFloat16,
      /*finalize_type_aliases=*/false, int3(16, wg_y, 1),
      int2(16, wg_y * block_y), s_block * 4,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      {CompilerOptions::kClFastRelaxedMath}, std::move(src_ids),
      m.final_output.id,
      absl::Substitute("res2x_dw3x3_wm_conv1x1($0->c$1$2", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip)" : ")"),
      matched_ops, model_builder);
}

std::string EmitAdreno840WaveTwoStageBody(
    const GpuInfo& gpu_info, const MatchedMBConv& m, const MBConvDims& d,
    int s_out, int grid_z, int slice_stride, int ms_unroll, int load_vec4,
    bool exact_tile, bool exact_z, bool pre_scaled_16) {
  std::string c;
  absl::SubstituteAndAppend(&c, R"(  __wave Type wc[$0];
  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
)",
                            load_vec4);
  if (grid_z > 1) c += "  int gz = ucl::GetGroupId<2>();\n";
  c += R"(  int ox0 = u * 2;
  int oy0 = v * 2;
)";
  c += EmitSrcHaloCoords(exact_tile ? HaloCoordMode::kMaxMinMin
                                    : HaloCoordMode::kClampMinMin);
  c += EmitDstBounds(2, exact_tile);
  if (grid_z > 1) {
    absl::SubstituteAndAppend(
        &c, "  __global const Type* b_ptr = args.biases.GetPtr() + gz * $0;\n",
        s_out);
  } else {
    c += "  __global const Type* b_ptr = args.biases.GetPtr();\n";
  }
  for (int sb = 0; sb < s_out; ++sb) {
    absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = b_ptr[$0];
  Type acc_01_$0 = acc_00_$0;
  Type acc_10_$0 = acc_00_$0;
  Type acc_11_$0 = acc_00_$0;
)",
                              sb);
  }
  absl::SubstituteAndAppend(
      &c, R"($0  for (int ms_base = 0; ms_base < $1; ms_base += $2) {
    if (ms_base != 0) {
      ucl::SyncThreads<WaveLoad>();
    }
    ucl::WaveLoad(wc, args.weights.GetPtr(), f_offset, $3);
    f_offset += $3;
)",
      grid_z > 1 ? absl::StrCat("  int f_offset = gz * ",
                                d.mid_slices * slice_stride, ";\n")
                 : "  int f_offset = 0;\n",
      d.mid_slices, ms_unroll, load_vec4);
  c += EmitLoadSrcRow3("v_m", "ms_base", "pa", "pb", "pc", "Type", "    ");
  c += EmitLoadSrcRow3("v_0", "ms_base", "ca", "cb", "cc", "Type", "    ");
  c += "    ucl::SyncThreads<WaveLoad>();\n";

  const AdrenoVertStreamSpec vspec = {pre_scaled_16,
                                      false,
                                      true,
                                      "ucl::Init<Type>(3.0f)",
                                      "ucl::Init<Type>(",
                                      "ucl::Init<Type>(0.0f)",
                                      ActivationStyle::kUclInit,
                                      "dv",
                                      "wc",
                                      exact_tile,
                                      "        "};
  for (int ui = 0; ui < ms_unroll; ++ui) {
    const int cb_off = ui * slice_stride;
    const std::string ms_e =
        ui == 0 ? "ms_base" : absl::StrCat("(ms_base + ", ui, ")");
    absl::SubstituteAndAppend(&c, R"(    {
      Type dv_00 = wc[$0];
      Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
)",
                              cb_off);
    c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true, "y0_ok",
                                 cb_off + 1, -1);
    c += EmitLoadSrcRow3("v_p", ms_e, "na", "nb", "nc", "Type", "      ");
    c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false,
                                 exact_tile ? "" : "y1_ok", cb_off + 4,
                                 cb_off + 1);
    c += R"(      pa = ca; pb = cb; pc = cc;
      ca = na; cb = nb; cc = nc;
)";
    c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true,
                                 exact_tile ? "" : "y2_ok", cb_off + 7,
                                 cb_off + 4);
    c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false, "y3_ok",
                                 -1, cb_off + 7);
    if (ui + 1 < ms_unroll) {
      const std::string ms_next = absl::StrCat("(ms_base + ", ui + 1, ")");
      c += EmitLoadSrcRow3("v_m", ms_next, "pa", "pb", "pc", "", "      ");
      c += EmitLoadSrcRow3("v_0", ms_next, "ca", "cb", "cc", "", "      ");
    }
    c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", ActivationStyle::kUclInit,
                     "      ");
    for (int sb = 0; sb < s_out; ++sb) {
      const int off = cb_off + 10 + sb * 4;
      for (int cm = 0; cm < 4; ++cm) {
        for (const char* tag : kTags2x2) {
          absl::SubstituteAndAppend(&c,
                                    "      acc_$0_$1 += dv_$0$2 * wc[$3];\n",
                                    tag, sb, kComps[cm], off + cm);
        }
      }
    }
    c += "    }\n";
  }
  c += "  }\n";

  for (int sb = 0; sb < s_out; ++sb) {
    const std::string de = grid_z > 1 ? absl::StrCat("gz * ", s_out, " + ", sb)
                                      : std::to_string(sb);
    if (!exact_z) {
      absl::SubstituteAndAppend(&c, "  if ($0 < args.dst_tensor.Slices()) {\n",
                                de);
    }
    if (m.has_self_skip && m.extra_skip_input.has_value() && exact_tile) {
      absl::SubstituteAndAppend(&c, R"(    {
      Type e00 = args.ext_skip.Read(ox0, oy0, $0);
      Type e01 = args.ext_skip.Read(ox0 + 1, oy0, $0);
      Type e10 = args.ext_skip.Read(ox0, oy0 + 1, $0);
      Type e11 = args.ext_skip.Read(ox0 + 1, oy0 + 1, $0);
)",
                                de);
      c += EmitLoadSrcRow3("v_m", de, "sm", "s0", "sp", "Type", "      ",
                           "orig_src");
      c += R"(      Type s0_75 = ucl::Init<Type>(0.75f) * s0;
      Type hm0 = mad(ucl::Init<Type>(0.25f), sm, s0_75);
      Type hm1 = mad(ucl::Init<Type>(0.25f), sp, s0_75);
)";
      c += EmitLoadSrcRow3("v_0", de, "sm", "s0", "sp", "", "      ",
                           "orig_src");
      c += R"(      s0_75 = ucl::Init<Type>(0.75f) * s0;
      Type h00 = mad(ucl::Init<Type>(0.25f), sm, s0_75);
      Type h01 = mad(ucl::Init<Type>(0.25f), sp, s0_75);
)";
      c += EmitLoadSrcRow3("v_p", de, "sm", "s0", "sp", "", "      ",
                           "orig_src");
      absl::SubstituteAndAppend(
          &c, R"(      Type h00_75 = ucl::Init<Type>(0.75f) * h00;
      Type h01_75 = ucl::Init<Type>(0.75f) * h01;
      acc_00_$0 += e00 + mad(ucl::Init<Type>(0.25f), hm0, h00_75);
      acc_01_$0 += e01 + mad(ucl::Init<Type>(0.25f), hm1, h01_75);
      s0_75 = ucl::Init<Type>(0.75f) * s0;
      Type hp0 = mad(ucl::Init<Type>(0.25f), sm, s0_75);
      Type hp1 = mad(ucl::Init<Type>(0.25f), sp, s0_75);
      acc_10_$0 += e10 + mad(ucl::Init<Type>(0.25f), hp0, h00_75);
      acc_11_$0 += e11 + mad(ucl::Init<Type>(0.25f), hp1, h01_75);
    }
    args.dst_tensor.Write(acc_00_$0, ox0, oy0, $1);
    args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, $1);
    args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, $1);
    args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, $1);
)",
          sb, de);
    } else {
      if (m.has_self_skip) {
        c += "    {\n";
        c += EmitLoadSrcRow3("v_m", de, "sm", "s0", "sp", "Type", "      ",
                             "orig_src");
        c +=
            R"(      Type hm0 = ucl::Init<Type>(0.25f) * sm + ucl::Init<Type>(0.75f) * s0;
      Type hm1 = ucl::Init<Type>(0.25f) * sp + ucl::Init<Type>(0.75f) * s0;
)";
        c += EmitLoadSrcRow3("v_0", de, "sm", "s0", "sp", "", "      ",
                             "orig_src");
        absl::SubstituteAndAppend(
            &c,
            R"(      Type h00 = ucl::Init<Type>(0.25f) * sm + ucl::Init<Type>(0.75f) * s0;
      Type h01 = ucl::Init<Type>(0.25f) * sp + ucl::Init<Type>(0.75f) * s0;
      acc_00_$0 += ucl::Init<Type>(0.25f) * hm0 + ucl::Init<Type>(0.75f) * h00;
      acc_01_$0 += ucl::Init<Type>(0.25f) * hm1 + ucl::Init<Type>(0.75f) * h01;
)",
            sb);
        c += EmitLoadSrcRow3("v_p", de, "sm", "s0", "sp", "", "      ",
                             "orig_src");
        absl::SubstituteAndAppend(
            &c,
            R"(      Type hp0 = ucl::Init<Type>(0.25f) * sm + ucl::Init<Type>(0.75f) * s0;
      Type hp1 = ucl::Init<Type>(0.25f) * sp + ucl::Init<Type>(0.75f) * s0;
      acc_10_$0 += ucl::Init<Type>(0.75f) * h00 + ucl::Init<Type>(0.25f) * hp0;
      acc_11_$0 += ucl::Init<Type>(0.75f) * h01 + ucl::Init<Type>(0.25f) * hp1;
    }
)",
            sb);
      }
      if (exact_tile) {
        if (m.extra_skip_input.has_value()) {
          absl::SubstituteAndAppend(
              &c, R"(    acc_00_$0 += args.ext_skip.Read(ox0, oy0, $1);
    acc_01_$0 += args.ext_skip.Read(ox0 + 1, oy0, $1);
    acc_10_$0 += args.ext_skip.Read(ox0, oy0 + 1, $1);
    acc_11_$0 += args.ext_skip.Read(ox0 + 1, oy0 + 1, $1);
)",
              sb, de);
        }
        absl::SubstituteAndAppend(
            &c, R"(    args.dst_tensor.Write(acc_00_$0, ox0, oy0, $1);
    args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, $1);
    args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, $1);
    args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, $1);
)",
            sb, de);
      } else {
        auto ew = [&](absl::string_view tag, absl::string_view xe,
                      absl::string_view ye) {
          std::string r;
          if (m.extra_skip_input.has_value()) {
            absl::SubstituteAndAppend(
                &r, "      acc_$0_$1 += args.ext_skip.Read($2, $3, $4);\n", tag,
                sb, xe, ye, de);
          }
          absl::SubstituteAndAppend(
              &r, "      args.dst_tensor.Write(acc_$0_$1, $2, $3, $4);\n", tag,
              sb, xe, ye, de);
          return r;
        };
        c += "    if (ox0 < args.dst_tensor.Width() && oy0 < "
             "args.dst_tensor.Height()) {\n";
        c += ew("00", "ox0", "oy0");
        c += "      if (ox0 + 1 < args.dst_tensor.Width()) {\n";
        c += ew("01", "ox0 + 1", "oy0");
        c += R"(      }
      if (oy0 + 1 < args.dst_tensor.Height()) {
)";
        c += ew("10", "ox0", "oy0 + 1");
        c += "        if (ox0 + 1 < args.dst_tensor.Width()) {\n";
        c += ew("11", "ox0 + 1", "oy0 + 1");
        c += R"(        }
      }
    }
)";
      }
    }
    if (!exact_z) c += "  }\n";
  }
  return c;
}

absl::Status EmitAdrenoWaveTwoStage(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const AdrenoWaveTwoStageConfig& cfg, const TensorDescriptor& src_td,
    const TensorDescriptor& dst_td, const TensorDescriptor& ext_skip_td,
    const TensorHandle& small_mid, bool pre_scaled_16,
    std::vector<GraphView::OpId>* matched_ops, GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const bool is_a7xx = (cfg.profile == AdrenoWaveProfile::kAdreno7xx);
  const bool is_a840 = (cfg.profile == AdrenoWaveProfile::kAdreno840);

  // Adreno 7xx BUFFER storage adds 64-bit pointer/stride GPRs under full-SIMD
  // wave memory; cap s_out to 2 to stay within compiler register budgets.
  const bool uses_buffer =
      src_td.GetStorageType() == TensorStorageType::kBuffer ||
      dst_td.GetStorageType() == TensorStorageType::kBuffer ||
      small_mid.tensor_desc.GetStorageType() == TensorStorageType::kBuffer;
  const int s_out = is_a840
                        ? ((d.dst_slices <= 4) ? d.dst_slices : 2)
                        : ((data_type == DataType::kFloat16 &&
                            !(is_a7xx && uses_buffer) && d.dst_slices % 4 == 0)
                               ? 4
                               : ((d.dst_slices % 2 == 0) ? 2 : 1));
  const int grid_z = DivideRoundUp(d.dst_slices, s_out);
  const int slice_stride = AlignByN(10 + 4 * s_out, 4);
  const int ms_unroll =
      !is_a840
          ? 1
          : ((data_type == DataType::kFloat16 && slice_stride <= 20 &&
              d.mid_slices % 3 == 0)
                 ? 3
                 : ((data_type == DataType::kFloat16 && d.mid_slices % 2 == 0)
                        ? 2
                        : 1));
  const int load_vec4 = ms_unroll * slice_stride;
  const int wg_x =
      is_a840 ? ((d.dst_shape.w >= 128) ? 64 : 32)
              : ((is_a7xx && d.dst_shape.w % 128 == 0)
                     ? 64
                     : ((is_a7xx && d.dst_shape.w % 64 == 0) ? 32 : 16));
  const int wg_y = (wg_x == 64) ? 2 : ((wg_x == 32) ? 4 : 8);
  const bool exact_tile =
      (d.dst_shape.w % (wg_x * 2) == 0) && (d.dst_shape.h % (wg_y * 2) == 0);
  const bool exact_z = (d.dst_slices % s_out == 0);

  std::vector<float> packed =
      PackWaveDWConv1x1Weights(*m.dw_attr, *m.conv2_attr, s_out, slice_stride);

  FusedSpatialOp operation;
  if (is_a840) {
    // Store biases in __global so wave memory is the ONLY __constant buffer
    // (required for kClAdrenoFixBinary on Adreno 840+).
    std::vector<float> c2_bias;
    c2_bias.reserve(grid_z * s_out * 4);
    AppendLinearFloats(m.conv2_attr->bias,
                       std::min(d.c_out, grid_z * s_out * 4), &c2_bias);
    c2_bias.resize(grid_z * s_out * 4, 0.0f);
    AddVec4WeightsBuffer("biases", data_type, c2_bias, MemoryType::kGlobal,
                         /*add_max_constant_size_attr=*/false,
                         &operation.args_);
    AddWaveMemoryWeightsBuffer(gpu_info, "weights", data_type, packed,
                               &operation.args_);
    operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
    if (m.has_self_skip) operation.AddSrcTensor("orig_src", src_td);
    if (m.extra_skip_input.has_value()) {
      operation.AddSrcTensor("ext_skip", ext_skip_td);
    }
    operation.AddDstTensor("dst_tensor", dst_td);
  } else {
    AddWaveMemoryWeightsBuffer(gpu_info, "weights", data_type, packed,
                               &operation.args_);
    AddPaddedBiasTensor(gpu_info, "biases", data_type, m.conv2_attr->bias,
                        d.c_out, &operation.args_);
    operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
    if (m.has_self_skip) operation.AddSrcTensor("self_skip_src", src_td);
    if (m.extra_skip_input.has_value()) {
      operation.AddSrcTensor("extra_skip", ext_skip_td);
    }
    operation.AddDstTensor("dst_tensor", dst_td);
    operation.args_.AddInt("mid_slices", d.mid_slices);
  }

  std::string c;
  absl::SubstituteAndAppend(&c,
                            R"(#pragma OPENCL EXTENSION ucl_wave_memory: enable
__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
)",
                            wg_x, wg_y);

  if (is_a840) {
    c += EmitAdreno840WaveTwoStageBody(gpu_info, m, d, s_out, grid_z,
                                       slice_stride, ms_unroll, load_vec4,
                                       exact_tile, exact_z, pre_scaled_16);
  } else {
    auto d_expr = [&](int ds) -> std::string {
      if (grid_z == 1) return std::to_string(ds);
      return ds == 0 ? "d_base" : absl::StrCat("(d_base + ", ds, ")");
    };
    c += R"(  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
)";
    if (grid_z > 1) {
      absl::SubstituteAndAppend(&c, R"(  int z_grp = ucl::GetGroupId<2>();
  int d_base = z_grp * $0;
)",
                                s_out);
    }
    c += R"(  int ox0 = u * 2;
  int oy0 = v * 2;
)";
    c += EmitSrcHaloCoords(is_a7xx ? HaloCoordMode::kMaxMinMin
                                   : HaloCoordMode::kAllClamp);
    c += EmitDstBounds(2, exact_tile);
    absl::SubstituteAndAppend(
        &c, "  __wave Type weights_cache[$0];\n$1", slice_stride,
        grid_z > 1 ? absl::StrCat("  int f_offset = z_grp * ",
                                  d.mid_slices * slice_stride, ";\n")
                   : "  int f_offset = 0;\n");
    for (int ds = 0; ds < s_out; ++ds) {
      absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = args.biases.Read($1);
  Type acc_01_$0 = acc_00_$0, acc_10_$0 = acc_00_$0, acc_11_$0 = acc_00_$0;
)",
                                ds, d_expr(ds));
    }
    absl::SubstituteAndAppend(
        &c, R"(  for (int ms = 0; ms < args.mid_slices; ++ms) {
    ucl::WaveLoad(weights_cache, args.weights.GetPtr(), f_offset, $0);
    f_offset += $0;
    {
)",
        slice_stride);
    if (is_a7xx) {
      const AdrenoVertStreamSpec vspec = {pre_scaled_16,
                                          true,
                                          false,
                                          "(Type)(3.0f)",
                                          "(SType)(",
                                          "(Type)(0.0f)",
                                          ActivationStyle::kTypeCast,
                                          "dv",
                                          "weights_cache",
                                          exact_tile,
                                          "      "};
      c += EmitLoadSrcRow3("v_m", "ms", "pa", "pb", "pc", "Type", "      ");
      c += R"(      ucl::SyncThreads<WaveLoad>();
      Type dv_00 = weights_cache[0];
      Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
)";
      c += EmitLoadSrcRow3("v_0", "ms", "ca", "cb", "cc", "Type", "      ");
      c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true, "y0_ok",
                                   1, -1);
      c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false,
                                   exact_tile ? "" : "y1_ok", 4, 1);
      c += "      pa = ca; pb = cb; pc = cc;\n";
      c += EmitLoadSrcRow3("v_p", "ms", "ca", "cb", "cc", "", "      ");
      c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, true,
                                   exact_tile ? "" : "y2_ok", 7, 4);
      c += EmitAdrenoVertStream2x2(gpu_info, m.relu1_attr, vspec, false,
                                   "y3_ok", -1, 7);
    } else {
      const BilinearFormat bil = {BilinearOp::kMulAdd,
                                  BilinearOp::kMulAdd,
                                  "Type",
                                  "(SType)(",
                                  "",
                                  "",
                                  /*comma_b75_b25=*/true};
      const Row2x2DW3x3Spec rspec = {bil,
                                     pre_scaled_16,
                                     ActivationStyle::kTypeCast,
                                     "(Type)(0.0f)",
                                     exact_tile,
                                     YCondMode::kOuterBranch,
                                     DWWeightLoadMode::kDirect,
                                     DWAccumMode::kDirectAdd2,
                                     "dv",
                                     "weights_cache",
                                     -1,
                                     true,
                                     "      "};
      c += R"(      Type ph0, ph1, ph2, ph3;
      {
)";
      c += EmitLoadSrcRow3("v_m", "ms", "a", "b", "cv", "Type", "        ");
      c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "      ");
      c += R"(      }
      ucl::SyncThreads<WaveLoad>();
      Type dv_00 = weights_cache[0];
      Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
)";
      c += EmitBilinearRows12DW2x2(
          gpu_info, m.relu1_attr, rspec, "      ", "      ",
          EmitLoadSrcRow3("v_0", "ms", "a", "b", "cv", "Type", "        "),
          EmitLoadSrcRow3("v_p", "ms", "a", "b", "cv", "Type", "        "),
          false, false, exact_tile, 1, 4, 7);
    }
    c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", ActivationStyle::kTypeCast,
                     "      ");
    for (int ds = 0; ds < s_out; ++ds) {
      const int cw = 10 + ds * 4;
      for (const char* tag : kTags2x2) {
        c += EmitConv4(absl::StrCat("acc_", tag, "_", ds),
                       absl::StrCat("dv_", tag), "weights_cache", cw, "      ");
      }
    }
    c += R"(    }
  }
)";

    if (is_a7xx && m.has_self_skip && m.extra_skip_input.has_value() &&
        exact_tile) {
      for (int ds = 0; ds < s_out; ++ds) {
        const std::string de = d_expr(ds);
        c += "  {\n";
        c += EmitLoadSrcRow3("v_m", de, "s0m", "s00", "s0p", "Type", "    ",
                             "self_skip_src");
        c += R"(    Type s00_75 = (SType)(0.75f) * s00;
    Type h0_0 = mad((Type)(0.25f), s0m, s00_75);
    Type h0_1 = mad((Type)(0.25f), s0p, s00_75);
)";
        c += EmitLoadSrcRow3("v_0", de, "s1m", "s10", "s1p", "Type", "    ",
                             "self_skip_src");
        absl::SubstituteAndAppend(&c, R"(    Type s10_75 = (SType)(0.75f) * s10;
    Type h1_0_75 = (SType)(0.75f) * mad((Type)(0.25f), s1m, s10_75);
    Type h1_1_75 = (SType)(0.75f) * mad((Type)(0.25f), s1p, s10_75);
    Type e00 = args.extra_skip.Read(ox0, oy0, $0);
    Type e01 = args.extra_skip.Read(ox0 + 1, oy0, $0);
    acc_00_$1 += e00 + mad((Type)(0.25f), h0_0, h1_0_75);
    acc_01_$1 += e01 + mad((Type)(0.25f), h0_1, h1_1_75);
    args.dst_tensor.Write(acc_00_$1, ox0, oy0, $0);
    args.dst_tensor.Write(acc_01_$1, ox0 + 1, oy0, $0);
)",
                                  de, ds);
        c += EmitLoadSrcRow3("v_p", de, "s2m", "s20", "s2p", "Type", "    ",
                             "self_skip_src");
        absl::SubstituteAndAppend(&c, R"(    Type s20_75 = (SType)(0.75f) * s20;
    Type h2_0 = mad((Type)(0.25f), s2m, s20_75);
    Type h2_1 = mad((Type)(0.25f), s2p, s20_75);
    Type e10 = args.extra_skip.Read(ox0, oy0 + 1, $0);
    Type e11 = args.extra_skip.Read(ox0 + 1, oy0 + 1, $0);
    acc_10_$1 += e10 + mad((Type)(0.25f), h2_0, h1_0_75);
    acc_11_$1 += e11 + mad((Type)(0.25f), h2_1, h1_1_75);
    args.dst_tensor.Write(acc_10_$1, ox0, oy0 + 1, $0);
    args.dst_tensor.Write(acc_11_$1, ox0 + 1, oy0 + 1, $0);
  }
)",
                                  de, ds);
      }
    } else {
      if (m.has_self_skip) {
        for (int ds = 0; ds < s_out; ++ds) {
          const std::string de = d_expr(ds);
          c += "  {\n";
          c += EmitLoadSrcRow3("v_m", de, "s0m", "s00", "s0p", "Type", "    ",
                               "self_skip_src");
          c += R"(    Type h0_0 = (SType)(0.25f) * s0m + (SType)(0.75f) * s00;
    Type h0_1 = (SType)(0.25f) * s0p + (SType)(0.75f) * s00;
)";
          c += EmitLoadSrcRow3("v_0", de, "s1m", "s10", "s1p", "Type", "    ",
                               "self_skip_src");
          absl::SubstituteAndAppend(
              &c,
              R"(    Type h1_0 = (SType)(0.25f) * s1m + (SType)(0.75f) * s10;
    Type h1_1 = (SType)(0.25f) * s1p + (SType)(0.75f) * s10;
    acc_00_$0 += (SType)(0.25f) * h0_0 + (SType)(0.75f) * h1_0;
    acc_01_$0 += (SType)(0.25f) * h0_1 + (SType)(0.75f) * h1_1;
)",
              ds);
          c += EmitLoadSrcRow3("v_p", de, "s2m", "s20", "s2p", "Type", "    ",
                               "self_skip_src");
          absl::SubstituteAndAppend(
              &c,
              R"(    Type h2_0 = (SType)(0.25f) * s2m + (SType)(0.75f) * s20;
    Type h2_1 = (SType)(0.25f) * s2p + (SType)(0.75f) * s20;
    acc_10_$0 += (SType)(0.75f) * h1_0 + (SType)(0.25f) * h2_0;
    acc_11_$0 += (SType)(0.75f) * h1_1 + (SType)(0.25f) * h2_1;
  }
)",
              ds);
        }
      }
      c += EmitScopedBlockWrites(
          2, 2, s_out, exact_tile, false, "ox0", "oy0",
          m.extra_skip_input.has_value() ? "extra_skip" : "", d_expr);
    }
  }
  c += "}\n";

  std::vector<CompilerOptions> opts = {CompilerOptions::kClFastRelaxedMath};
  if (cfg.use_fix_binary) opts.push_back(CompilerOptions::kClAdrenoFixBinary);
  std::vector<ValueId> in_ids = {small_mid.id};
  if (m.has_self_skip) in_ids.push_back(m.external_input.id);
  if (m.extra_skip_input.has_value()) in_ids.push_back(m.extra_skip_input->id);
  const std::string op_name =
      absl::Substitute("res2x_dw3x3_c1x1($0->c$1$2", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip)" : ")");
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(wg_x * 2, wg_y * 2), s_out,
      GetDepthwiseConvolutionFlops(m.conv2_input.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      std::move(opts), std::move(in_ids), m.final_output.id, op_name,
      matched_ops, model_builder);
}

// Apple10+ NAX Register-Mode (`RegsToMatrix` + `execution_simdgroup` 32x16x16
// x 2 vertical tiles sharing b0) + per-simdgroup `mid_tile` Two-Stage emitter.
absl::Status EmitAppleNaxRegTwoStageDWConv2(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const TensorDescriptor& src_td, const TensorDescriptor& dst_td,
    const TensorDescriptor& ext_skip_td, const TensorHandle& small_mid,
    bool pre_scaled_16, std::vector<GraphView::OpId>* matched_ops,
    GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const int wg_x = 32;
  const int wg_y = 4;
  const int tile_w = 16;
  const int tile_h = 16;
  const int num_k_steps = d.mid_slices / 4;

  std::vector<float> dw_packed = PackRes2xDW3x3Weights(*m.dw_attr);

  // Pack Conv2 weights in `ConvWaveMatrixApple` FP16 `kCustomGroups` layout:
  // `{I4, O4, I4, O4, K_step}` -> 256 halfs (32 uint4s) per K=16 step.
  const auto& c2_w = GetFloatWeights(*m.conv2_attr);
  std::vector<float> c2_packed(num_k_steps * 256, 0.0f);
  for (int ks = 0; ks < num_k_steps; ++ks) {
    for (int o1 = 0; o1 < 4; ++o1) {
      for (int i1 = 0; i1 < 4; ++i1) {
        for (int o0 = 0; o0 < 4; ++o0) {
          for (int i0 = 0; i0 < 4; ++i0) {
            const int k = ks * 16 + i1 * 4 + i0;
            const int n = o1 * 4 + o0;
            if (k < d.c_mid && n < d.c_out) {
              const int idx = ks * 256 + ((o1 * 4 + i1) * 4 + o0) * 4 + i0;
              c2_packed[idx] =
                  c2_w.data[d.c2_w_shape.LinearIndex({n, 0, 0, k})];
            }
          }
        }
      }
    }
  }

  FusedSpatialOp operation;
  const std::string dw_qual_raw = AddConstantOrGlobalVec4Buffer(
      "dw_weights", data_type, dw_packed, 65536,
      /*add_max_constant_size_attr=*/false, &operation.args_);
  const absl::string_view dw_qual =
      (dw_qual_raw == "__constant") ? "__constant" : "__global const";
  AddVec4WeightsBuffer("c2_weights", data_type, c2_packed, MemoryType::kGlobal,
                       /*add_max_constant_size_attr=*/false, &operation.args_);
  AddPaddedBiasTensor(gpu_info, "biases", data_type, m.conv2_attr->bias,
                      d.c_out, &operation.args_);
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) operation.AddSrcTensor("skip_tensor", src_td);
  if (m.extra_skip_input.has_value()) {
    operation.AddSrcTensor("ext_skip_tensor", ext_skip_td);
  }
  operation.AddDstTensor("dst_tensor", dst_td);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const absl::string_view zero_vec = "ucl::Init<Type>(0.0f)";
  auto emit_resize_pass = [&](absl::string_view pfx) {
    return EmitBilinear2x2CellToMidTile(
        gpu_info, m.relu1_attr, "sg_id", 10, /*compute_coords=*/false, "", "",
        absl::StrCat("rsbi_", pfx), absl::StrCat("rhy_", pfx),
        absl::StrCat("rhx_", pfx), absl::StrCat("rx0_", pfx),
        absl::StrCat("rx1_", pfx), absl::StrCat("ry0_", pfx),
        absl::StrCat("ry1_", pfx), /*skip_x1_y1_check=*/false, pre_scaled_16,
        "(Scalar)(");
  };

  std::string c =
      "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      "template <typename T, typename Vec4>\n"
      "inline void RegsToMatrix(thread T& mat, int off, Vec4 p0, Vec4 p1) {\n"
      "  mat[off + 0] = p0.x;\n"
      "  mat[off + 1] = p0.y;\n"
      "  mat[off + 2] = p0.z;\n"
      "  mat[off + 3] = p0.w;\n"
      "  mat[off + 4] = p1.x;\n"
      "  mat[off + 5] = p1.y;\n"
      "  mat[off + 6] = p1.z;\n"
      "  mat[off + 7] = p1.w;\n"
      "}\n"
      "MAIN_FUNCTION($0) {\n"
      "  __local Type small_tile[4][100];\n"
      "  __local Type mid_tile[4][18][18];\n"
      "  const int lane = ucl::GetSubGroupLocalId();\n"
      "  const int sg_id = ucl::GetSubGroupId();\n"
      "  const int tid = sg_id * 32 + lane;\n"
      "  const short quad_id = lane >> 2;\n"
      "  const short fm = ((quad_id & 4) | ((lane >> 1) & 3));\n"
      "  const short slice_sub_id = ((quad_id & 2) | (lane & 1));\n"
      "  const int sg_x = sg_id & 1;\n"
      "  const int sg_y = sg_id >> 1;\n"
      "  const int base_x = ucl::GetGroupId<0>() * 16;\n"
      "  const int base_y = ucl::GetGroupId<1>() * 16;\n"
      "  const int src_base_x = ucl::GetGroupId<0>() * 8;\n"
      "  const int src_base_y = ucl::GetGroupId<1>() * 8;\n"
      "  const bool active_in = (tid < 100);\n"
      "  const int hv_in = tid / 10;\n"
      "  const int hu_in = tid - hv_in * 10;\n"
      "  const int su_in = clamp(src_base_x + hu_in - 1, 0, "
      "args.src_tensor.Width() - 1);\n"
      "  const int sv_in = clamp(src_base_y + hv_in - 1, 0, "
      "args.src_tensor.Height() - 1);\n";

  for (int pass = 0; pass < 3; ++pass) {
    absl::SubstituteAndAppend(&c, R"(  const int rc_$0 = lane + $1;
  const int rhv_$0 = rc_$0 / 9;
  const int rhu_$0 = rc_$0 - rhv_$0 * 9;
  const int rsbi_$0 = rhv_$0 * 10 + rhu_$0;
  const int rhx_$0 = rhu_$0 * 2;
  const int rhy_$0 = rhv_$0 * 2;
  const int rmx_$0 = base_x + rhx_$0 - 1;
  const int rmy_$0 = base_y + rhy_$0 - 1;
  const bool rx0_$0 = (rmx_$0 >= 0 && rmx_$0 < args.dst_tensor.Width());
  const bool rx1_$0 = (rmx_$0 + 1 >= 0 && rmx_$0 + 1 < args.dst_tensor.Width());
  const bool ry0_$0 = (rmy_$0 >= 0 && rmy_$0 < args.dst_tensor.Height());
  const bool ry1_$0 = (rmy_$0 + 1 >= 0 && rmy_$0 + 1 < args.dst_tensor.Height());
)",
                              pass, pass * 32);
  }

  absl::SubstituteAndAppend(&c, R"(  const device uint4* b_ptr =
      reinterpret_cast<const device uint4*>(args.c2_weights.GetPtr()) +
      (((fm >> 1) * 4 + slice_sub_id) * 2 + (fm & 1));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 16, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a0 = op.get_left_input_cooperative_tensor<half, half, half>();
  auto b0 = op.get_right_input_cooperative_tensor<half, half, half>();
  auto c_0 = op.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, half>();
  auto c_1 = op.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, half>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < 16; ++i) {
    c_0[i] = half(0.0h);
    c_1[i] = half(0.0h);
  }
  const int cx = sg_x * 8 + fm;
  const int cy = sg_y * 8;
  const int ox = base_x + cx;
  $0 Type* dw_w = args.dw_weights.GetPtr() + slice_sub_id * 10;
  #pragma clang loop unroll(disable)
  for (int ms = 0; ms < $1; ms += 4) {
    if (active_in) {
)",
                            dw_qual, d.mid_slices);
  for (int cs = 0; cs < 4; ++cs) {
    absl::SubstituteAndAppend(&c,
                              "      small_tile[$0][tid] = "
                              "args.src_tensor.Read(su_in, sv_in, ms + $0);\n",
                              cs);
  }
  c += R"(    }
    ucl::SyncThreads<WorkGroup, Local>();
)";
  c += emit_resize_pass("0");
  c += emit_resize_pass("1");
  c += "    if (lane < 17) {\n";
  c += emit_resize_pass("2");
  c += R"(    }
    ucl::SyncThreads<WorkGroup, Local>();
    {
      Type dw_b = dw_w[0];
      Type dw_0 = dw_b, dw_1 = dw_b, dw_2 = dw_b, dw_3 = dw_b;
      Type dw_4 = dw_b, dw_5 = dw_b;
)";
  for (int k = 0; k < 9; ++k) {
    absl::SubstituteAndAppend(&c, "      Type kw$0 = dw_w[$1];\n", k, 1 + k);
  }
  auto emit_dw_rows = [&](int r_start, int r_end, int px_lo, int px_hi) {
    for (int r = r_start; r < r_end; ++r) {
      absl::SubstituteAndAppend(&c, R"(      {
        __local const Type* rp = &mid_tile[slice_sub_id][cy + $0][cx];
        Type m0 = rp[0], m1 = rp[1], m2 = rp[2];
)",
                                r);
      for (int px = std::max(px_lo, r - 2); px <= std::min(px_hi, r); ++px) {
        const int krow = (r - px) * 3;
        absl::SubstituteAndAppend(
            &c, "        dw_$0 += m0 * kw$1 + m1 * kw$2 + m2 * kw$3;\n", px,
            krow, krow + 1, krow + 2);
      }
      c += "      }\n";
    }
  };
  emit_dw_rows(0, 6, 0, 5);
  for (int px = 0; px < 4; ++px) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", px),
                        "relu2", ActivationStyle::kUclInit, "      ");
  }
  c += R"(      uint4 b_k0 = b_ptr[0];
      b_ptr += 32;
      RegsToMatrix(a0, 0, dw_0, dw_1);
      RegsToMatrix(a0, 8, dw_2, dw_3);
      RegsToMatrix(b0, 0, as_type<half4>(b_k0.xy), as_type<half4>(b_k0.zw));
      op.run(a0, b0, c_0);
      Type dw_6 = dw_b, dw_7 = dw_b;
)";
  emit_dw_rows(6, 10, 4, 7);
  for (int px = 4; px < 8; ++px) {
    c += EmitActivation(gpu_info, m.relu2_attr, absl::StrCat("dw_", px),
                        "relu2", ActivationStyle::kUclInit, "      ");
  }
  absl::SubstituteAndAppend(&c, R"(      RegsToMatrix(a0, 0, dw_4, dw_5);
      RegsToMatrix(a0, 8, dw_6, dw_7);
      op.run(a0, b0, c_1);
    }
    dw_w += 40;
  }
  const short out_slice_sub_id = ((slice_sub_id & 1) << 1) | (slice_sub_id >> 1);
  const Type bias_s = (out_slice_sub_id < $0) ? args.biases.Read(out_slice_sub_id) : ucl::Init<Type>(0.0f);
)",
                            d.dst_slices);

  if (m.has_self_skip) {
    absl::SubstituteAndAppend(
        &c, R"(  const int u_c = min(ox >> 1, args.skip_tensor.Width() - 1);
  const int u_n = clamp((ox >> 1) + ((ox & 1) ? 1 : -1), 0, args.skip_tensor.Width() - 1);
  const int base_v = (base_y + cy) >> 1;
  Type h_prev = $0, h_curr = $0;
  if (out_slice_sub_id < $1) {
    const int vm1 = clamp(base_v - 1, 0, args.skip_tensor.Height() - 1);
    const int v0 = clamp(base_v, 0, args.skip_tensor.Height() - 1);
    h_prev = (Scalar)(0.75f) * args.skip_tensor.Read(u_c, vm1, out_slice_sub_id) + (Scalar)(0.25f) * args.skip_tensor.Read(u_n, vm1, out_slice_sub_id);
    h_curr = (Scalar)(0.75f) * args.skip_tensor.Read(u_c, v0, out_slice_sub_id) + (Scalar)(0.25f) * args.skip_tensor.Read(u_n, v0, out_slice_sub_id);
  }
)",
        zero_vec, d.dst_slices);
  }
  for (int pair = 0; pair < 4; ++pair) {
    const absl::string_view c_var = (pair < 2) ? "c_0" : "c_1";
    const int be = (pair & 1) * 8;
    const int bo = be + 4;
    absl::SubstituteAndAppend(&c, R"(  {
    half4 mine_e = half4($0[$1], $0[$2], $0[$3], $0[$4]);
    half4 other_e = simd_shuffle_xor(mine_e, 8);
    half4 mine_o = half4($0[$5], $0[$6], $0[$7], $0[$8]);
    half4 other_o = simd_shuffle_xor(mine_o, 8);
    if (out_slice_sub_id < $9) {
      half4 res_e = (slice_sub_id & 2)
          ? half4(other_e.z, mine_e.z, other_e.w, mine_e.w)
          : half4(mine_e.x, other_e.x, mine_e.y, other_e.y);
      half4 res_o = (slice_sub_id & 2)
          ? half4(other_o.z, mine_o.z, other_o.w, mine_o.w)
          : half4(mine_o.x, other_o.x, mine_o.y, other_o.y);
      res_e += bias_s;
      res_o += bias_s;
)",
                              c_var, be + 0, be + 1, be + 2, be + 3, bo + 0,
                              bo + 1, bo + 2, bo + 3, d.dst_slices);
    if (m.has_self_skip) {
      absl::SubstituteAndAppend(
          &c,
          R"(      const int vn = clamp(base_v + $0, 0, args.skip_tensor.Height() - 1);
      Type h_next = (Scalar)(0.75f) * args.skip_tensor.Read(u_c, vn, out_slice_sub_id) + (Scalar)(0.25f) * args.skip_tensor.Read(u_n, vn, out_slice_sub_id);
      res_e += (Scalar)(0.75f) * h_curr + (Scalar)(0.25f) * h_prev;
      res_o += (Scalar)(0.75f) * h_curr + (Scalar)(0.25f) * h_next;
      h_prev = h_curr; h_curr = h_next;
)",
          pair + 1);
    }
    absl::SubstituteAndAppend(&c, R"(      const int oy_e = base_y + cy + $0;
      const int oy_o = base_y + cy + $1;
)",
                              pair * 2, pair * 2 + 1);
    for (const char* suf : {"e", "o"}) {
      if (!exact_tile) {
        absl::SubstituteAndAppend(&c,
                                  "      if (ox < args.dst_tensor.Width() && "
                                  "oy_$0 < args.dst_tensor.Height()) {\n",
                                  suf);
      }
      if (m.extra_skip_input.has_value()) {
        absl::SubstituteAndAppend(
            &c,
            "        res_$0 += args.ext_skip_tensor.Read(ox, oy_$0, "
            "out_slice_sub_id);\n",
            suf);
      }
      absl::SubstituteAndAppend(&c,
                                "        args.dst_tensor.Write(res_$0, ox, "
                                "oy_$0, out_slice_sub_id);\n",
                                suf);
      if (!exact_tile) c += "      }\n";
    }
    c += R"(    }
  }
)";
  }
  c += "}\n";

  std::vector<ValueId> src_ids = {small_mid.id};
  if (m.has_self_skip) src_ids.push_back(m.external_input.id);
  if (m.extra_skip_input.has_value()) src_ids.push_back(m.extra_skip_input->id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(tile_w, tile_h), d.dst_slices,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      {}, std::move(src_ids), m.final_output.id,
      absl::Substitute("res2x_dw3x3_wm_conv1x1($0->c$1$2$3", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip" : "",
                       m.extra_skip_input.has_value() ? "+ext)" : ")"),
      matched_ops, model_builder);
}

// Pre-Apple9 Metal FP32 simdgroup_matrix 8x8x8 fused Resize2x + DW3x3 + Conv2.
absl::Status EmitAppleSimd8x8TwoStageDWConv2(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const TensorDescriptor& src_td, const TensorDescriptor& dst_td,
    const TensorDescriptor& ext_skip_td, const TensorHandle& small_mid,
    bool pre_scaled_16, std::vector<GraphView::OpId>* matched_ops,
    GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const int out_n8 = DivideRoundUp(d.dst_slices, 2);
  const DataType data_type = src_td.GetDataType();
  const int wg_x = 32;
  const int wg_y = 4;
  const int tile_w = 16;
  const int tile_h = 8;
  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);

  std::vector<float> dw_packed =
      PackRes2xDW3x3Weights(*m.dw_attr, 10, m.conv2_attr);

  const int num_k8 = d.mid_slices / 2;
  std::vector<float> c2_packed(num_k8 * out_n8 * 64, 0.0f);
  const auto& c2_w = GetFloatWeights(*m.conv2_attr);
  for (int kb = 0; kb < num_k8; ++kb) {
    for (int nb = 0; nb < out_n8; ++nb) {
      const int blk_base = (kb * out_n8 + nb) * 64;
      for (int k = 0; k < 8; ++k) {
        const int in_ch = kb * 8 + k;
        for (int n = 0; n < 8; ++n) {
          const int out_ch = nb * 8 + n;
          if (in_ch < d.c_mid && out_ch < d.c_out) {
            c2_packed[blk_base + k * 8 + n] =
                c2_w.data[d.c2_w_shape.LinearIndex({out_ch, 0, 0, in_ch})];
          }
        }
      }
    }
  }

  FusedSpatialOp operation;
  const std::string dw_qual_raw = AddConstantOrGlobalVec4Buffer(
      "dw_weights", data_type, dw_packed, 65536,
      /*add_max_constant_size_attr=*/false, &operation.args_);
  const absl::string_view dw_qual =
      (dw_qual_raw == "__constant") ? "__constant" : "__global const";
  BufferDescriptor c2_desc;
  c2_desc.element_type = data_type;
  c2_desc.element_size = 1;
  c2_desc.memory_type = MemoryType::kGlobal;
  c2_desc.size = SizeOf(data_type) * c2_packed.size();
  CopyFloatsToDataType(data_type, c2_packed, &c2_desc.data);
  operation.args_.AddObject(
      "c2_weights", std::make_unique<BufferDescriptor>(std::move(c2_desc)));
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) operation.AddSrcTensor("skip_tensor", src_td);
  if (m.extra_skip_input.has_value()) {
    operation.AddSrcTensor("ext_skip_tensor", ext_skip_td);
  }
  operation.AddDstTensor("dst_tensor", dst_td);

  const absl::string_view zero_vec = "ucl::Init<Type>(0.0f)";
  const BilinearFormat bil = {BilinearOp::kMulAdd,
                              BilinearOp::kMulAdd,
                              "Type",
                              "(Scalar)(",
                              "ucl::Init<Type>(",
                              "",
                              false};
  auto emit_row_2x1 = [&](absl::string_view hi_pre, absl::string_view lo_pre,
                          absl::string_view y_cond,
                          absl::string_view w_base_expr) {
    std::string s = "        {\n";
    if (!y_cond.empty()) {
      absl::SubstituteAndAppend(&s, "          if ($0) {\n", y_cond);
    }
    for (int i = 0; i < 4; ++i) {
      if (pre_scaled_16) {
        absl::SubstituteAndAppend(
            &s, "          Type m$0 = (Scalar)(3.0f) * $1$0 + $2$0;\n", i,
            hi_pre, lo_pre);
      } else {
        absl::SubstituteAndAppend(&s,
                                  "          Type m$0 = (Scalar)(0.75f) * $1$0 "
                                  "+ (Scalar)(0.25f) * $2$0;\n",
                                  i, hi_pre, lo_pre);
      }
    }
    for (int i = 0; i < 4; ++i) {
      s += EmitActivation(gpu_info, m.relu1_attr, absl::StrCat("m", i), "relu1",
                          ActivationStyle::kUclInit, "          ");
    }
    absl::SubstituteAndAppend(&s, R"(          m0 = x0_ok ? m0 : $0;
          m3 = x3_ok ? m3 : $0;
)",
                              zero_vec);
    if (!exact_tile) {
      absl::SubstituteAndAppend(&s, R"(          m1 = x1_ok ? m1 : $0;
          m2 = x2_ok ? m2 : $0;
)",
                                zero_vec);
    }
    for (int k = 0; k < 3; ++k) {
      absl::SubstituteAndAppend(&s, R"(          { Type kw = dw_w[$0 + $1];
            dv_0 += m$1 * kw;
            dv_1 += m$2 * kw; }
)",
                                w_base_expr, k, k + 1);
    }
    if (!y_cond.empty()) s += "          }\n";
    s += "        }\n";
    return s;
  };

  std::string c;
  c += R"(#pragma OPENCL EXTENSION ucl_wave_matrix: enable
MAIN_FUNCTION($0) {
  __local Type small_tile[2][2][6][10];
  __local Type dw_tile_x4[256];
  __local Scalar* dw_tile = (__local Scalar*)dw_tile_x4;
  int lane = ucl::GetSubGroupLocalId();
  int sg = ucl::GetSubGroupId();
  int tid = sg * 32 + lane;
  int base_x = ucl::GetGroupId<0>() * 16;
  int base_y = ucl::GetGroupId<1>() * 8;
  int src_base_x = ucl::GetGroupId<0>() * 8;
  int src_base_y = ucl::GetGroupId<1>() * 4;
  bool has0 = (tid < 120);
  int ms0 = (tid >= 60) ? 1 : 0;
  int rem0 = (tid >= 60) ? (tid - 60) : tid;
  int hv0 = rem0 / 10;
  int hu0 = rem0 - hv0 * 10;
  int su0 = clamp(src_base_x + hu0 - 1, 0, args.src_tensor.Width() - 1);
  int sv0 = clamp(src_base_y + hv0 - 1, 0, args.src_tensor.Height() - 1);
  int u_local = lane & 7;
  int row_sub = (lane >> 3) & 1;
  int ms_sub = lane >> 4;
  int ox0 = base_x + u_local * 2;
  int oy_dw = base_y + sg * 2 + row_sub;
)";
  c += EmitDstBounds(1, exact_tile, "ox0", "oy_dw");
  absl::SubstituteAndAppend(&c,
                            R"(  int v_near = (row_sub == 0) ? sg : (sg + 2);
  int v_far = (row_sub == 0) ? (sg + 2) : sg;
  int w_near_off = (row_sub == 0) ? 1 : 7;
  int w_far_off = (row_sub == 0) ? 7 : 1;
  bool y_near_ok = (row_sub == 0) ? y0_ok : y2_ok;
  bool y_far_ok = (row_sub == 0) ? y2_ok : y0_ok;
  int dw_store_base = sg * 64 + row_sub * 32 + u_local * 4 + ms_sub;
  int sg_scalar_off = sg * 256;
  $0 Type* w_all = args.dw_weights.GetPtr();
  __global const Scalar* c2_w = args.c2_weights.GetPtr();
)",
                            dw_qual);

  for (int m8 = 0; m8 < 4; ++m8) {
    for (int n8 = 0; n8 < out_n8; ++n8) {
      absl::SubstituteAndAppend(
          &c,
          "  ucl::wave_matrix<accum, Scalar, 8, 8> acc_$0_$1 = "
          "ucl::wave_matrix<accum, Scalar, 8, 8>((Scalar)(0.0f));\n",
          m8, n8);
    }
  }

  auto load_st = [&](absl::string_view row_expr) {
    return absl::Substitute(
        R"(        Type a = small_tile[buf][ms_sub][$0][u_local];
        Type b = small_tile[buf][ms_sub][$0][u_local + 1];
        Type cv = small_tile[buf][ms_sub][$0][u_local + 2];
)",
        row_expr);
  };
  absl::SubstituteAndAppend(&c, R"(  #pragma clang loop unroll(disable)
  for (int ms = 0; ms < $0; ms += 2) {
    int buf = (ms >> 1) & 1;
    if (has0) small_tile[buf][ms0][hv0][hu0] = args.src_tensor.Read(su0, sv0, ms + ms0);
    ucl::SyncThreads<WorkGroup, Local>();
    {
      $1 Type* dw_w = w_all + $2 + (ms + ms_sub) * 10;
      Type dv_0 = dw_w[0];
      Type dv_1 = dv_0;
      Type ch0, ch1, ch2, ch3;
      {
)",
                            d.mid_slices, dw_qual, d.dst_slices);
  c += load_st("sg + 1");
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "ch", "        ");
  c += R"(      }
      {
)";
  c += load_st("v_near");
  c += "        Type nh0, nh1, nh2, nh3;\n";
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "nh", "        ");
  c += emit_row_2x1("nh", "ch", "y_near_ok", "w_near_off");
  c += emit_row_2x1("ch", "nh", exact_tile ? "" : "y1_ok", "4");
  c += R"(      }
      {
)";
  c += load_st("v_far");
  c += "        Type nh0, nh1, nh2, nh3;\n";
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "nh", "        ");
  c += emit_row_2x1("ch", "nh", "y_far_ok", "w_far_off");
  c += "      }\n";
  c += EmitActivation(gpu_info, m.relu2_attr, "dv_0", "relu2",
                      ActivationStyle::kUclInit, "      ");
  c += EmitActivation(gpu_info, m.relu2_attr, "dv_1", "relu2",
                      ActivationStyle::kUclInit, "      ");
  absl::SubstituteAndAppend(&c, R"(      dw_tile_x4[dw_store_base] = dv_0;
      dw_tile_x4[dw_store_base + 2] = dv_1;
    }
    ucl::SyncThreads<SubGroup, Local>();
    {
      int kb_base = (ms >> 1) * $0;
      ucl::wave_matrix<left, Scalar, 8, 8> mat_a;
)",
                            out_n8 * 64);
  for (int n8 = 0; n8 < out_n8; ++n8) {
    absl::SubstituteAndAppend(
        &c, R"(      ucl::wave_matrix<right, Scalar, 8, 8> mat_b_$0;
      ucl::WaveMatrixLoad(mat_b_$0, c2_w, kb_base + $1, 8, true);
)",
        n8, n8 * 64);
  }
  for (int m8 = 0; m8 < 4; ++m8) {
    absl::SubstituteAndAppend(&c,
                              "      ucl::WaveMatrixLoad(mat_a, dw_tile, "
                              "sg_scalar_off + $0, 8, true);\n",
                              m8 * 64);
    for (int n8 = 0; n8 < out_n8; ++n8) {
      absl::SubstituteAndAppend(
          &c, "      ucl::WaveMatrixMAC(acc_$0_$1, mat_a, mat_b_$1);\n", m8,
          n8);
    }
  }
  c += R"(    }
  }
  int ox = base_x + (lane & 15);
  int oy = base_y + sg * 2 + (lane >> 4);
)";
  if (m.has_self_skip) {
    c += R"(  int su = ox >> 1;
  int sv = oy >> 1;
  int su_c = min(su, args.skip_tensor.Width() - 1);
  int su_a = ((ox & 1) != 0) ? min(su + 1, args.skip_tensor.Width() - 1) : max(su - 1, 0);
  int sv_c = min(sv, args.skip_tensor.Height() - 1);
  int sv_a = ((oy & 1) != 0) ? min(sv + 1, args.skip_tensor.Height() - 1) : max(sv - 1, 0);
)";
  }
  c += "  int out_base = sg * 64 + lane * 2;\n";
  for (int n8 = 0; n8 < out_n8; ++n8) {
    c += "  ucl::SyncThreads<SubGroup, Local>();\n";
    for (int m8 = 0; m8 < 4; ++m8) {
      absl::SubstituteAndAppend(&c,
                                "  ucl::WaveMatrixStore(acc_$0_$1, dw_tile, "
                                "sg_scalar_off + $2, 8);\n",
                                m8, n8, m8 * 64);
    }
    c += "  ucl::SyncThreads<SubGroup, Local>();\n";
    if (!exact_tile) {
      c += "  if (ox < args.dst_tensor.Width() && oy < "
           "args.dst_tensor.Height()) {\n";
    }
    for (int sub_d = 0; sub_d < 2; ++sub_d) {
      const int ds = n8 * 2 + sub_d;
      if (ds >= d.dst_slices) continue;
      absl::SubstituteAndAppend(&c, R"(    {
      Type res = dw_tile_x4[out_base + $0] + w_all[$1];
)",
                                sub_d, ds);
      if (m.has_self_skip) {
        absl::SubstituteAndAppend(
            &c,
            R"(      Type h0 = (Scalar)(0.75f) * args.skip_tensor.Read(su_c, sv_c, $0) + (Scalar)(0.25f) * args.skip_tensor.Read(su_a, sv_c, $0);
      Type h1 = (Scalar)(0.75f) * args.skip_tensor.Read(su_c, sv_a, $0) + (Scalar)(0.25f) * args.skip_tensor.Read(su_a, sv_a, $0);
      res += (Scalar)(0.75f) * h0 + (Scalar)(0.25f) * h1;
)",
            ds);
      }
      if (m.extra_skip_input.has_value()) {
        absl::SubstituteAndAppend(
            &c, "      res += args.ext_skip_tensor.Read(ox, oy, $0);\n", ds);
      }
      absl::SubstituteAndAppend(&c,
                                R"(      args.dst_tensor.Write(res, ox, oy, $0);
    }
)",
                                ds);
    }
    if (!exact_tile) c += "  }\n";
  }
  c += "}\n";

  std::vector<ValueId> src_ids = {small_mid.id};
  if (m.has_self_skip) src_ids.push_back(m.external_input.id);
  if (m.extra_skip_input.has_value()) src_ids.push_back(m.extra_skip_input->id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(tile_w, tile_h), d.dst_slices,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      {}, std::move(src_ids), m.final_output.id,
      absl::Substitute("res2x_dw3x3_wm_conv1x1($0->c$1$2$3", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip" : "",
                       m.extra_skip_input.has_value() ? "+ext)" : ")"),
      matched_ops, model_builder);
}

absl::Status EmitZeroLmemScalarTwoStage(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const ZeroLmemTwoStageConfig& cfg, const TensorDescriptor& src_td,
    const TensorDescriptor& dst_td, const TensorDescriptor& ext_skip_td,
    const TensorHandle& small_mid, bool pre_scaled_16,
    std::vector<GraphView::OpId>* matched_ops, GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const int s_block = std::min(cfg.max_s_block, d.dst_slices);
  const int out_z_groups = DivideRoundUp(d.dst_slices, s_block);
  const int wg_x = cfg.wg_x;
  const int wg_y = cfg.wg_y;
  const int tile_w = wg_x * 2;
  const int tile_h = wg_y * 2;

  const TwoStageDWConv2Layout L = ComputeTwoStageDWConv2Layout(
      s_block, out_z_groups, /*align_header_even=*/false,
      /*align_dw_even=*/false);
  std::vector<float> packed = PackTwoStageDWConv2Weights(
      *m.dw_attr, *m.conv2_attr, s_block, out_z_groups, L);

  FusedSpatialOp operation;
  const std::string w_qual_raw = AddConstantOrGlobalVec4Buffer(
      "weights", data_type, packed, cfg.max_const_bytes,
      /*add_max_constant_size_attr=*/false, &operation.args_);
  const absl::string_view w_qual =
      (w_qual_raw == "__constant") ? "__constant" : "__global const";
  const absl::string_view zero_vec =
      cfg.is_apple ? "ucl::Init<Type>(0.0f)" : "(Type)(0.0f)";
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) operation.AddSrcTensor("skip_tensor", src_td);
  if (m.extra_skip_input.has_value()) {
    operation.AddSrcTensor("ext_skip_tensor", ext_skip_td);
  }
  operation.AddDstTensor("dst_tensor", dst_td);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const bool exact_z = (d.dst_slices % s_block == 0);
  const BilinearFormat bil = {BilinearOp::kMulAdd,
                              BilinearOp::kMulAdd,
                              "Type",
                              "(Scalar)(",
                              cfg.is_apple ? "ucl::Init<Type>(" : "(Type)(",
                              "",
                              false};
  const Row2x2DW3x3Spec rspec = {
      bil,
      pre_scaled_16,
      cfg.act_style,
      zero_vec,
      exact_tile,
      YCondMode::kInnerBranch,
      DWWeightLoadMode::kRollingScalar,
      cfg.is_apple ? DWAccumMode::kAdd6Interleaved : DWAccumMode::kAdd6Grouped,
      "dv",
      "w",
      L.dw_w_off,
      true,
      "      "};

  std::string c;
  if (cfg.is_opencl) {
    absl::SubstituteAndAppend(
        &c, "__attribute__((reqd_work_group_size($0, $1, 1)))\n", wg_x, wg_y);
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (out_z_groups > 1) {
    c += "  int gz = ucl::GetGroupId<2>();\n";
  }
  c += R"(  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
  int ox0 = u * 2;
  int oy0 = v * 2;
)";
  if (!exact_tile) {
    c += "  if (ox0 >= args.dst_tensor.Width() || oy0 >= "
         "args.dst_tensor.Height()) return;\n";
  }
  c += EmitSrcHaloCoords(HaloCoordMode::kMaxMinMin);
  c += EmitDstBounds(2, exact_tile);
  absl::SubstituteAndAppend(&c, "  $0 Type* w_all = args.weights.GetPtr();\n",
                            w_qual);
  for (int sb = 0; sb < s_block; ++sb) {
    if (out_z_groups == 1) {
      absl::SubstituteAndAppend(&c, "  Type acc_00_$0 = w_all[$0];\n", sb);
    } else {
      absl::SubstituteAndAppend(&c, "  Type acc_00_$0 = w_all[gz * $1 + $0];\n",
                                sb, s_block);
    }
    absl::SubstituteAndAppend(&c, R"(  Type acc_01_$0 = acc_00_$0;
  Type acc_10_$0 = acc_00_$0;
  Type acc_11_$0 = acc_00_$0;
)",
                              sb);
  }
  if (out_z_groups > 1) {
    absl::SubstituteAndAppend(&c, "  $0 Type* w_gz = w_all + $1 + gz * $2;\n",
                              w_qual, L.header_vec4,
                              d.mid_slices * L.slice_stride);
  } else {
    absl::SubstituteAndAppend(&c, "  $0 Type* w_gz = w_all + $1;\n", w_qual,
                              L.header_vec4);
  }
  if (cfg.is_pre_apple9) {
    c += "  #pragma clang loop unroll(disable)\n";
  }
  absl::SubstituteAndAppend(&c, R"(  for (int ms = 0; ms < $0; ++ms) {
    $1 Type* w = w_gz + ms * $2;
    Type dv_00 = w[0];
    Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
    Type kp0 = w[$3], kp1 = w[$4], kp2 = w[$5];
    Type ph0, ph1, ph2, ph3;
    {
)",
                            d.mid_slices, w_qual, L.slice_stride,
                            L.dw_w_off + 0, L.dw_w_off + 1, L.dw_w_off + 2);
  c += EmitLoadSrcRow3("v_m", "ms", "a", "b", "cv", "Type", "      ");
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "      ");
  c += "    }\n";
  c += EmitBilinearRows12DW2x2(
      gpu_info, m.relu1_attr, rspec, "    ", "      ",
      EmitLoadSrcRow3("v_0", "ms", "a", "b", "cv", "Type", "      "),
      EmitLoadSrcRow3("v_p", "ms", "a", "b", "cv", "Type", "      "), false,
      false, exact_tile, L.dw_w_off, L.dw_w_off + 3, L.dw_w_off + 6);
  c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", cfg.act_style, "    ");
  for (int sb = 0; sb < s_block; ++sb) {
    const int c_off = L.dw_stride + sb * 4;
    for (int ch = 0; ch < 4; ++ch) {
      absl::SubstituteAndAppend(&c, R"(    {
      Type cw = w[$0];
)",
                                c_off + ch);
      for (const char* tag : kTags2x2) {
        absl::SubstituteAndAppend(&c, "      acc_$0_$1 += cw * dv_$0$2;\n", tag,
                                  sb, kComps[ch]);
      }
      c += "    }\n";
    }
  }
  c += "  }\n";

  for (int sb = 0; sb < s_block; ++sb) {
    c += out_z_groups > 1 ? absl::Substitute(R"(  {
    int DST_S = gz * $0 + $1;
)",
                                             s_block, sb)
                          : absl::StrCat("  {\n    int DST_S = ", sb, ";\n");
    if (!exact_z) {
      c += "    if (DST_S < args.dst_tensor.Slices()) {\n";
    }
    if (m.has_self_skip) {
      c += "    {\n";
      c += EmitLoadSrcRow3("v_m", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      absl::SubstituteAndAppend(
          &c,
          R"(      acc_00_$0 += (Scalar)(0.0625f) * s0 + (Scalar)(0.1875f) * s1;
      acc_01_$0 += (Scalar)(0.0625f) * s2 + (Scalar)(0.1875f) * s1;
    }
    {
)",
          sb);
      c += EmitLoadSrcRow3("v_0", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      absl::SubstituteAndAppend(
          &c,
          R"(      Type h0 = (Scalar)(0.1875f) * s0 + (Scalar)(0.5625f) * s1;
      Type h1 = (Scalar)(0.1875f) * s2 + (Scalar)(0.5625f) * s1;
      acc_00_$0 += h0; acc_10_$0 += h0;
      acc_01_$0 += h1; acc_11_$0 += h1;
    }
    {
)",
          sb);
      c += EmitLoadSrcRow3("v_p", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      absl::SubstituteAndAppend(
          &c,
          R"(      acc_10_$0 += (Scalar)(0.0625f) * s0 + (Scalar)(0.1875f) * s1;
      acc_11_$0 += (Scalar)(0.0625f) * s2 + (Scalar)(0.1875f) * s1;
    }
)",
          sb);
    }
    c += EmitGuarded2x2Or2x1Write(
        2, exact_tile, sb,
        m.extra_skip_input.has_value() ? "ext_skip_tensor" : "");
    if (!exact_z) c += "    }\n";
    c += "  }\n";
  }
  c += "}\n";

  std::vector<ValueId> src_ids = {small_mid.id};
  if (m.has_self_skip) src_ids.push_back(m.external_input.id);
  if (m.extra_skip_input.has_value()) src_ids.push_back(m.extra_skip_input->id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(tile_w, tile_h), s_block,
      GetDepthwiseConvolutionFlops(m.dw_output.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      cfg.compiler_options, std::move(src_ids), m.final_output.id,
      absl::Substitute("res2x_dw3x3_c1x1($0->c$1$2$3", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip" : "",
                       m.extra_skip_input.has_value() ? "+ext)" : ")"),
      matched_ops, model_builder);
}

absl::Status EmitPowerVRCxtImgMatMulTwoStage(
    const GpuInfo& gpu_info, const MatchedMBConv& m,
    const TensorDescriptor& src_td, const TensorDescriptor& dst_td,
    const TensorHandle& small_mid, bool pre_scaled_16,
    std::vector<GraphView::OpId>* matched_ops, GpuModelBuilder* model_builder) {
  const MBConvDims d = ExtractMBConvDims(m);
  const DataType data_type = src_td.GetDataType();
  const bool use_img_matmul = (data_type == DataType::kFloat16);

  const int s_block = std::min(2, d.dst_slices);
  const int out_z_groups = DivideRoundUp(d.dst_slices, s_block);
  const int wg_x = 16;
  const int wg_y = (d.dst_shape.h >= 512) ? 8 : 4;
  const int tile_w = wg_x * 2;
  const int tile_h = wg_y * 2;
  const TwoStageDWConv2Layout L = ComputeTwoStageDWConv2Layout(
      s_block, out_z_groups, /*align_header_even=*/true,
      /*align_dw_even=*/false);

  int w_chunk = 1;
  const int target_chunk = (data_type == DataType::kFloat16) ? 12 : 4;
  for (int wc : {12, 8, 6, 4, 2, 1}) {
    if (wc <= target_chunk && d.mid_slices % wc == 0 &&
        wc * L.slice_stride * SizeOf(data_type) * 4 <= 2560) {
      w_chunk = wc;
      break;
    }
  }
  std::vector<float> packed = PackTwoStageDWConv2Weights(
      *m.dw_attr, *m.conv2_attr, s_block, out_z_groups, L, use_img_matmul);

  FusedSpatialOp operation;
  AddVec4WeightsBuffer("weights", data_type, packed, MemoryType::kGlobal,
                       /*add_max_constant_size_attr=*/false, &operation.args_);
  operation.AddSrcTensor("src_tensor", small_mid.tensor_desc);
  if (m.has_self_skip) operation.AddSrcTensor("skip_tensor", src_td);
  operation.AddDstTensor("dst_tensor", dst_td);

  const bool exact_tile =
      (d.dst_shape.w % tile_w == 0) && (d.dst_shape.h % tile_h == 0);
  const bool exact_z = (d.dst_slices % s_block == 0);
  const int chunk_elems = w_chunk * L.slice_stride;
  const bool single_chunk = (w_chunk == d.mid_slices);

  const BilinearFormat bil = {BilinearOp::kMulAdd,
                              BilinearOp::kMulAdd,
                              "Type",
                              "(Type)(",
                              "",
                              "",
                              false};
  const Row2x2DW3x3Spec rspec = {bil,
                                 pre_scaled_16,
                                 ActivationStyle::kTypeCast,
                                 "(Type)(0.0f)",
                                 exact_tile,
                                 YCondMode::kZeroMaskAfter,
                                 DWWeightLoadMode::kRollingScalar,
                                 DWAccumMode::kAdd2Combined,
                                 "dv",
                                 "w",
                                 -1,
                                 /*fold_w_offset=*/false,
                                 "      "};

  std::string c;
  absl::SubstituteAndAppend(
      &c, R"(__attribute__((reqd_work_group_size($0, $1, 1)))
MAIN_FUNCTION($$0) {
  __local Type w_loc[$2] __attribute__((aligned(16)));
  int gz = ucl::GetGroupId<2>();
  __global const Type* w_all = args.weights.GetPtr();
  __global const Type* w_grp = w_all + $3 + gz * $4;
)",
      wg_x, wg_y, chunk_elems, L.header_vec4, d.mid_slices * L.slice_stride);
  if (single_chunk) {
    absl::SubstituteAndAppend(
        &c, "  event_t wev = async_work_group_copy(w_loc, w_grp, $0, 0);\n",
        chunk_elems);
  }
  c += R"(  int u = ucl::GetGlobalId<0>();
  int v = ucl::GetGlobalId<1>();
  int ox0 = u * 2;
  int oy0 = v * 2;
)";
  c += EmitSrcHaloCoords(exact_tile ? HaloCoordMode::kMaxMinMin
                                    : HaloCoordMode::kClampMinMin);
  c += EmitDstBounds(2, exact_tile);
  for (int sb = 0; sb < s_block; ++sb) {
    absl::SubstituteAndAppend(&c, R"(  Type acc_00_$0 = w_all[gz * $1 + $0];
  Type acc_01_$0 = acc_00_$0;
  Type acc_10_$0 = acc_00_$0;
  Type acc_11_$0 = acc_00_$0;
)",
                              sb, s_block);
  }

  if (single_chunk) {
    absl::SubstituteAndAppend(&c, R"(  wait_group_events(1, &wev);
  for (int ms = 0; ms < $0; ++ms) {
    __local const Type* w = w_loc + ms * $1;
)",
                              d.mid_slices, L.slice_stride);
  } else {
    absl::SubstituteAndAppend(
        &c, R"(  for (int ms_base = 0; ms_base < $0; ms_base += $1) {
    event_t wev = async_work_group_copy(w_loc, w_grp + ms_base * $2, $3, 0);
    wait_group_events(1, &wev);
    for (int cs = 0; cs < $1; ++cs) {
      int ms = ms_base + cs;
      __local const Type* w = w_loc + cs * $2;
)",
        d.mid_slices, w_chunk, L.slice_stride, chunk_elems);
  }
  c += R"(      Type dv_00 = w[0];
      Type dv_01 = dv_00, dv_10 = dv_00, dv_11 = dv_00;
      Type kp0, kp1, kp2;
      Type ph0, ph1, ph2, ph3;
      {
)";
  c += EmitLoadSrcRow3("v_m", "ms", "a", "b", "cv", "Type", "      ");
  c += EmitBilinearHoriz4(bil, pre_scaled_16, "ph", "      ");
  c += "      }\n";
  c += EmitBilinearRows12DW2x2(
      gpu_info, m.relu1_attr, rspec, "      ", "      ",
      EmitLoadSrcRow3("v_0", "ms", "a", "b", "cv", "Type", "      "),
      EmitLoadSrcRow3("v_p", "ms", "a", "b", "cv", "Type", "      "),
      /*declare_ch_inline=*/false, /*declare_ch_before_load=*/true, exact_tile,
      1, 4, 7);
  c += EmitRelu2x2(gpu_info, m.relu2_attr, "dv", ActivationStyle::kTypeCast,
                   "      ");
  for (int sb = 0; sb < s_block; ++sb) {
    const int off = L.dw_stride + sb * 4;
    for (const char* tag : kTags2x2) {
      c += EmitMatMul4x4PowerVR(absl::StrCat("acc_", tag, "_", sb),
                                absl::StrCat("dv_", tag), "w", off,
                                use_img_matmul, "      ");
    }
  }
  if (single_chunk) {
    c += "  }\n";
  } else {
    absl::SubstituteAndAppend(&c, R"(    }
    if (ms_base + $0 < $1) {
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }
)",
                              w_chunk, d.mid_slices);
  }

  if (!exact_tile) {
    c += "  if (ox0 >= args.dst_tensor.Width() || oy0 >= "
         "args.dst_tensor.Height()) return;\n";
  }
  for (int sb = 0; sb < s_block; ++sb) {
    absl::SubstituteAndAppend(&c, R"(  {
    int DST_S = gz * $0 + $1;
)",
                              s_block, sb);
    if (!exact_z) {
      c += "    if (DST_S < args.dst_tensor.Slices()) {\n";
    }
    if (m.has_self_skip) {
      c += R"(    Type r0_e, r0_o, r1_e75, r1_o75;
    {
)";
      c += EmitLoadSrcRow3("v_m", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      c += R"(      Type b75 = (Type)(0.75f) * s1;
      r0_e = (Type)(0.25f) * s0 + b75;
      r0_o = (Type)(0.25f) * s2 + b75;
    }
    {
)";
      c += EmitLoadSrcRow3("v_0", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      absl::SubstituteAndAppend(&c, R"(      Type b75 = (Type)(0.75f) * s1;
      r1_e75 = (Type)(0.75f) * ((Type)(0.25f) * s0 + b75);
      r1_o75 = (Type)(0.75f) * ((Type)(0.25f) * s2 + b75);
    }
    acc_00_$0 += (Type)(0.25f) * r0_e + r1_e75;
    acc_01_$0 += (Type)(0.25f) * r0_o + r1_o75;
    {
)",
                                sb);
      c += EmitLoadSrcRow3("v_p", "DST_S", "s0", "s1", "s2", "Type", "      ",
                           "skip_tensor");
      absl::SubstituteAndAppend(&c, R"(      Type b75 = (Type)(0.75f) * s1;
      acc_10_$0 += (Type)(0.25f) * ((Type)(0.25f) * s0 + b75) + r1_e75;
      acc_11_$0 += (Type)(0.25f) * ((Type)(0.25f) * s2 + b75) + r1_o75;
    }
)",
                                sb);
    }
    if (exact_tile) {
      absl::SubstituteAndAppend(
          &c, R"(    args.dst_tensor.Write(acc_00_$0, ox0, oy0, DST_S);
    args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, DST_S);
    args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, DST_S);
    args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, DST_S);
)",
          sb);
    } else {
      absl::SubstituteAndAppend(
          &c, R"(    args.dst_tensor.Write(acc_00_$0, ox0, oy0, DST_S);
    if (ox0 + 1 < args.dst_tensor.Width()) args.dst_tensor.Write(acc_01_$0, ox0 + 1, oy0, DST_S);
    if (oy0 + 1 < args.dst_tensor.Height()) {
      args.dst_tensor.Write(acc_10_$0, ox0, oy0 + 1, DST_S);
      if (ox0 + 1 < args.dst_tensor.Width()) args.dst_tensor.Write(acc_11_$0, ox0 + 1, oy0 + 1, DST_S);
    }
)",
          sb);
    }
    if (!exact_z) c += "    }\n";
    c += "  }\n";
  }
  c += "}\n";

  std::vector<ValueId> srcs = {small_mid.id};
  if (m.has_self_skip) srcs.push_back(m.external_input.id);
  return FinalizeFusedSpatialOp(
      m, &operation, std::move(c), data_type, /*finalize_type_aliases=*/true,
      int3(wg_x, wg_y, 1), int2(tile_w, tile_h), s_block,
      GetDepthwiseConvolutionFlops(m.conv2_input.shape, d.dw_w_shape) +
          GetConvolutionFlops(d.dst_shape, d.c2_w_shape),
      {CompilerOptions::kClFastRelaxedMath}, std::move(srcs), m.final_output.id,
      absl::Substitute("res2x_dw3x3_c1x1($0->c$1$2", d.c_mid, d.c_out,
                       m.has_self_skip ? "+skip)" : ")"),
      matched_ops, model_builder);
}

absl::Status TryResizeCommutedMBConvFuserImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  if (!IsResizeCommutedGpuSupported(gpu_info)) {
    return absl::NotFoundError("ResizeCommutedMBConv unsupported GPU.");
  }
  if (view.OpType(first_op_id) != OperationType::kResize) {
    return absl::NotFoundError("ResizeCommutedMBConv not resize.");
  }

  MatchedMBConv m;
  ABSL_RETURN_IF_ERROR(MatchMBConv(view, first_op_id, is_consumed,
                                   AllowsExtraSkip(gpu_info), &m));

  if (m.resize_attr == nullptr ||
      !IsBilinearResize2x(m.resize_attr, m.external_input.shape,
                          m.conv1_input.shape)) {
    return absl::NotFoundError("ResizeCommutedMBConv not 2x bilinear.");
  }
  const OHWI& dw_w = m.dw_attr->GetWeightsShape();
  if (m.dw_attr->strides != HW(1, 1) || dw_w.w != 3 || dw_w.h != 3 ||
      m.dw_attr->padding.prepended != HW(1, 1) ||
      m.dw_attr->padding.appended != HW(1, 1)) {
    return absl::NotFoundError("ResizeCommutedMBConv requires 3x3 s1 p1 DW.");
  }

  ABSL_ASSIGN_OR_RETURN(auto src_handle,
                        model_builder->GetTensor(m.external_input.id));
  ABSL_ASSIGN_OR_RETURN(auto dst_handle,
                        model_builder->GetTensor(m.final_output.id));
  const TensorDescriptor& src_td = src_handle.tensor_desc;
  const TensorDescriptor& dst_td = dst_handle.tensor_desc;
  const DataType data_type = src_td.GetDataType();
  if ((data_type != DataType::kFloat16 && data_type != DataType::kFloat32) ||
      src_td.HasAxis(Axis::kBatch) || dst_td.HasAxis(Axis::kBatch)) {
    return absl::NotFoundError("ResizeCommutedMBConv dtype/batch.");
  }
  TensorDescriptor ext_skip_td;
  if (m.extra_skip_input.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto ext_handle,
                          model_builder->GetTensor(m.extra_skip_input->id));
    if (ext_handle.tensor_desc.HasAxis(Axis::kBatch)) {
      return absl::NotFoundError("ResizeCommutedMBConv ext_skip batch.");
    }
    ext_skip_td = ext_handle.tensor_desc;
  }

  const ResizeCommutedMBConvConfig cfg =
      SelectResizeCommutedMBConvConfig(gpu_info, m, data_type);

  switch (cfg.regime) {
    case ResizeCommutedRegime::kNone:
      return absl::NotFoundError("ResizeCommutedMBConv no matching regime.");

    case ResizeCommutedRegime::kSingleKernelLocalMem:
      switch (cfg.single_kernel_backend) {
        case SingleKernelBackend::kMaliSingleKernel:
          return EmitMaliSingleKernel(gpu_info, m, cfg.mali_single, src_td,
                                      dst_td, matched_ops, model_builder);
        case SingleKernelBackend::kLocalMem2x2:
          return EmitLocalMemSingleKernel(gpu_info, m, cfg.local_mem_single,
                                          src_td, dst_td, matched_ops,
                                          model_builder);
      }
      return absl::NotFoundError("ResizeCommutedMBConv unknown 3A backend.");

    case ResizeCommutedRegime::kTwoStageZeroLmem: {
      const HalfResScaledConvResult conv1_res =
          EmitHalfResScaledConv1(src_handle, *m.conv1_attr, model_builder);
      switch (cfg.two_stage_backend) {
        case TwoStageBackend::kMaliValhall:
          return EmitMaliValhallTwoStage(
              gpu_info, m, cfg.mali_two_stage, src_handle, dst_td,
              conv1_res.small_mid, conv1_res.pre_scaled_16, matched_ops,
              model_builder);
        case TwoStageBackend::kMaliG2WaveMatrix:
          return EmitMaliG2WaveMatrixTwoStage(
              gpu_info, m, src_handle, dst_td, conv1_res.small_mid,
              conv1_res.pre_scaled_16, matched_ops, model_builder);
        case TwoStageBackend::kAdrenoWave:
          return EmitAdrenoWaveTwoStage(
              gpu_info, m, cfg.adreno_wave, src_td, dst_td, ext_skip_td,
              conv1_res.small_mid, conv1_res.pre_scaled_16, matched_ops,
              model_builder);
        case TwoStageBackend::kAppleNaxReg:
          return EmitAppleNaxRegTwoStageDWConv2(
              gpu_info, m, src_td, dst_td, ext_skip_td, conv1_res.small_mid,
              conv1_res.pre_scaled_16, matched_ops, model_builder);
        case TwoStageBackend::kAppleSimd8x8:
          return EmitAppleSimd8x8TwoStageDWConv2(
              gpu_info, m, src_td, dst_td, ext_skip_td, conv1_res.small_mid,
              conv1_res.pre_scaled_16, matched_ops, model_builder);
        case TwoStageBackend::kZeroLmemScalar:
          return EmitZeroLmemScalarTwoStage(
              gpu_info, m, cfg.zero_lmem, src_td, dst_td, ext_skip_td,
              conv1_res.small_mid, conv1_res.pre_scaled_16, matched_ops,
              model_builder);
        case TwoStageBackend::kPowerVRCxtImgMatMul:
          return EmitPowerVRCxtImgMatMulTwoStage(
              gpu_info, m, src_td, dst_td, conv1_res.small_mid,
              conv1_res.pre_scaled_16, matched_ops, model_builder);
      }
      return absl::NotFoundError("ResizeCommutedMBConv unknown 3B backend.");
    }

    case ResizeCommutedRegime::kThreeStageRes2xDW:
      return EmitRes2xDW3x3(gpu_info, m, src_handle, data_type, cfg.res2x_dw3x3,
                            matched_ops, model_builder);
  }
  return absl::NotFoundError("ResizeCommutedMBConv unhandled regime.");
}

}  // namespace

absl::Status TryResizeCommutedMBConvFuser(
    const GpuInfo& gpu_info, const GraphFloat32& graph, NodeId first_node_id,
    const std::set<NodeId>& consumed_nodes,
    std::set<NodeId>* new_consumed_nodes, GpuModelBuilder* model_builder) {
  return RunGraphViewFuser(gpu_info, graph, first_node_id, consumed_nodes,
                           new_consumed_nodes, model_builder,
                           TryResizeCommutedMBConvFuserImpl);
}

absl::Status TryResizeCommutedMBConvFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  return RunGraphViewFuser(gpu_info, ir_model, first_op_id, consumed_ops,
                           new_consumed_ops, model_builder,
                           TryResizeCommutedMBConvFuserImpl);
}

}  // namespace ml_drift
