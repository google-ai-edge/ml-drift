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

#include "ml_drift/common/kernels/conv_wave_matrix_apple.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/kernels/fully_connected_util.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

inline bool IsConvKernelXis1(const Convolution2DAttributes& conv_attr) {
  return conv_attr.GetWeightsShape().w == 1 && conv_attr.dilations.w == 1 &&
         conv_attr.strides.w == 1 && conv_attr.padding.prepended.w == 0 &&
         conv_attr.padding.appended.w == 0;
}

inline bool IsConvKernelYis1(const Convolution2DAttributes& conv_attr) {
  return conv_attr.GetWeightsShape().h == 1 && conv_attr.dilations.h == 1 &&
         conv_attr.strides.h == 1 && conv_attr.padding.prepended.h == 0 &&
         conv_attr.padding.appended.h == 0;
}

int GetQuantRangeShift(DataType weights_type) {
  switch (weights_type) {
    case DataType::kUint8:
      return 128;
    case DataType::kUint4:
      return 8;
    case DataType::kUint2:
      return 2;
    default:
      return 0;
  }
}

ConvWaveMatrixApple::KernelParams PickKernelParams(
    const GpuInfo& gpu_info, const ConvWaveMatrixApple::ConvParams& conv_params,
    const BHWC* dst_shape = nullptr) {
  ConvWaveMatrixApple::KernelParams params;
  const bool is_int8 = conv_params.weights_data_type == DataType::kInt8;
  const bool has_weights_conv = conv_params.HasBuiltInWeightsConversion();
  const int src_ch = conv_params.weights_shape.i;
  const int dst_ch = conv_params.weights_shape.o;
  const int src_slices = DivideRoundUp(src_ch, 4);
  const int dst_slices = DivideRoundUp(dst_ch, 4);

  if (src_slices <= 4) {
    params.k_tiles = 1;
  }
  if ((!is_int8 || has_weights_conv) && dst_slices <= 4) {
    params.n_tiles = 1;
  }

  if (has_weights_conv) {
    if (is_int8) {
      params.wg_m = 2;
      params.wg_n = 1;
      params.double_buffer_weights = true;
      if (src_slices <= 4) {
        params.k_tiles = 1;
        params.stage_k_steps = 1;
      } else if (src_slices <= 8) {
        params.k_tiles = 2;
        params.stage_k_steps = 1;
      } else if (src_slices <= 16) {
        params.k_tiles = 4;
        params.stage_k_steps = 1;
      } else {
        params.k_tiles = 4;
        params.stage_k_steps = 2;
      }
      return params;
    }
    const bool is_quantized = SizeInBitsOf(conv_params.weights_desc.type) <= 8;
    params.wg_m = 2;
    params.wg_n = dst_slices <= 8 ? 1 : 2;
    params.stage_k_steps = src_slices >= 16 ? 2 : 1;
    params.double_buffer_weights = true;
    if (conv_params.runtime_check.packed_groups.has_value()) {
      if (dst_shape != nullptr) {
        const int average_task_size = DivideRoundUp(
            dst_shape->w, conv_params.runtime_check.packed_groups->num_groups);
        if (average_task_size <= 32) {
          params.wg_m = 1;
          params.stage_k_steps = 1;
        }
      }
      return params;
    }

    int total_m = 0;
    int groups_z = 1;
    int tgs_2x2 = 0;
    if (dst_shape != nullptr) {
      total_m = conv_params.different_weights_for_height
                    ? dst_shape->w * dst_shape->b
                    : dst_shape->w * dst_shape->h * dst_shape->b;
      groups_z = conv_params.different_weights_for_height ? dst_shape->h : 1;
      tgs_2x2 = DivideRoundUp(total_m, params.sg_m() * 2) *
                DivideRoundUp(dst_ch, params.sg_n() * 2) * groups_z;
    }
    const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
    if (!is_quantized) {
      // Float weights (FP16/FP32) are bandwidth-heavier and have no dequant
      // ALU; keeping threadgroup staging at 8 KB (`wg_n = 1`) preserves higher
      // residency. Use `4x1` for moderate non-batched grids to amortize weight
      // reads across 128 M rows per threadgroup.
      if (params.stage_k_steps == 2) {
        params.wg_n = 1;
        if (dst_shape != nullptr && total_m >= 256 && groups_z == 1 &&
            tgs_2x2 <= 16 * cu_count) {
          params.wg_m = 4;
        }
      }
    } else if (dst_shape != nullptr) {
      if (tgs_2x2 <= 4 * cu_count) {
        // Small grid (e.g., short prefill M <= 128): narrow N doubles grid
        // parallelism and halves threadgroup memory.
        params.wg_n = 1;
      } else if (params.stage_k_steps == 2 && params.wg_n == 2 &&
                 tgs_2x2 <= 16 * cu_count) {
        // Moderate grid: single-buffered 8 KB staging avoids wave-tail
        // under-occupancy on wide GPUs.
        params.double_buffer_weights = false;
      }
    }
    return params;
  }

  const bool is_1x1 = conv_params.x_kernel_is_1 && conv_params.y_kernel_is_1;
  const bool has_runtime_k =
      conv_params.runtime_check.src_end_ch_index.has_value();
  if (is_1x1 && !has_runtime_k && dst_slices > 8) {
    const bool is_a20_pro = gpu_info.apple_info.gpu_type == AppleGpu::kA20Pro;
    if (src_ch >= 4096 && (dst_ch % 256) == 0 && (src_ch % 256) == 0) {
      params.barrier_k = (is_a20_pro && (src_ch % 512) == 0) ? 512 : 256;
    } else if (src_ch >= 2048 && (src_ch % 256) == 0) {
      params.barrier_k = (src_ch % 512) == 0 ? 512 : 256;
    }
  }
  return params;
}

// Emits MSL declaring spatial coordinates (`<prefix>_x`, `<prefix>_y`, and
// optionally `<prefix>_b`) from linear spatial index `linear_m` matching
// MLDrift's `TensorDescriptor` linearization.
std::string EmitSpatialCoords(
    const TensorDescriptor& desc,
    const ConvWaveMatrixApple::ConvParams& conv_params,
    absl::string_view tensor_name, absl::string_view prefix,
    absl::string_view linear_m, absl::string_view indent) {
  std::string c;
  if (conv_params.runtime_check.packed_groups.has_value()) {
    absl::SubstituteAndAppend(&c,
                              R"($0const int $1_x = w_group_offset + $2;
$0const int $1_y = 0;
)",
                              indent, prefix, linear_m);
    return c;
  }
  if (conv_params.different_weights_for_height) {
    if (desc.HasAxis(Axis::kBatch)) {
      absl::SubstituteAndAppend(&c,
                                R"($0const int $1_b = $2 % args.$3.Batch();
$0const int $1_x = $2 / args.$3.Batch();
$0const int $1_y = w_batch_id;
)",
                                indent, prefix, linear_m, tensor_name);
    } else {
      absl::SubstituteAndAppend(&c,
                                R"($0const int $1_x = $2;
$0const int $1_y = w_batch_id;
)",
                                indent, prefix, linear_m);
    }
    return c;
  }
  if (desc.HasAxis(Axis::kBatch)) {
    absl::SubstituteAndAppend(&c,
                              R"($0int $1_rem = $2;
$0const int $1_b = $1_rem % args.$3.Batch();
$0$1_rem /= args.$3.Batch();
$0const int $1_x = $1_rem % args.$3.Width();
$0const int $1_y = $1_rem / args.$3.Width();
)",
                              indent, prefix, linear_m, tensor_name);
  } else {
    absl::SubstituteAndAppend(&c,
                              R"($0const int $1_x = $2 % args.$3.Width();
$0const int $1_y = $2 / args.$3.Width();
)",
                              indent, prefix, linear_m, tensor_name);
  }
  return c;
}

std::string FormatCoordArgs(const TensorDescriptor& desc,
                            absl::string_view prefix,
                            absl::string_view slice_expr) {
  std::string coord_args =
      absl::StrCat(prefix, "_x, ", prefix, "_y, ", slice_expr);
  if (desc.HasAxis(Axis::kBatch)) {
    absl::StrAppend(&coord_args, ", ", prefix, "_b");
  }
  return coord_args;
}

struct CodeGenContext {
  const GpuInfo& gpu_info;
  const ConvWaveMatrixApple::ConvParams& conv_params;
  const ConvWaveMatrixApple::KernelParams& params;
  const TensorDescriptor& src_desc;
  const TensorDescriptor& dst_desc;

  bool is_int8;
  bool has_weights_conv;
  bool quantized_weights;
  bool is_grouped_quant;
  bool is_linear_quant;
  bool is_scalar_quant;
  bool batched_scale_zp;
  bool has_fixed_wg;
  bool has_batch;
  bool is_1x1;
  bool has_packed_groups;
  bool has_src_end_ch;
  bool has_dst_end_ch;
  bool has_softmax_mask;

  int sg_m;
  int sg_n;
  int sg_k;
  int sg_n_slices;
  int sg_k_slices;
  int stage_k_steps;
  int stage_k_slices;
  int bn_slices;
  int wg_size;
  int i_threads;
  int load_iters;
  bool need_load_guard;
  bool hoist_stage_scale;
  bool always_new_group_per_stage;
  int tg_stage_elems;
  int tg_stage_x4;
  int num_rows;
  int num_b_frags;
  int num_c_elems;

  bool linear_src;
  bool src_slices_aligned;
  bool use_fast_linear_step;
  bool need_w_i_bounds;

  bool need_mask_x;
  bool need_mask_y;
  bool need_mask;
  bool clamp_src_x;
  bool clamp_src_y;

  absl::string_view src_end_expr;
  absl::string_view dst_end_expr;
};

CodeGenContext MakeCodeGenContext(
    const GpuInfo& gpu_info, const ConvWaveMatrixApple::ConvParams& conv_params,
    const ConvWaveMatrixApple::KernelParams& params,
    const TensorDescriptor& src_desc, const TensorDescriptor& dst_desc) {
  const bool is_int8 = conv_params.weights_data_type == DataType::kInt8;
  const bool has_weights_conv = conv_params.HasBuiltInWeightsConversion();
  const bool quantized_weights =
      has_weights_conv && !is_int8 &&
      SizeInBitsOf(conv_params.weights_desc.type) <= 8;
  const bool is_grouped_quant =
      quantized_weights && conv_params.scale_zp_shape.i != 1;
  const bool is_linear_quant = quantized_weights && !is_grouped_quant &&
                               conv_params.scale_zp_shape.o != 1;
  const bool is_scalar_quant =
      quantized_weights && !is_grouped_quant && !is_linear_quant;
  const bool batched_scale_zp = conv_params.different_weights_for_height &&
                                conv_params.scale_zp_shape.h != 1;
  const bool has_fixed_wg = params.wg_m > 0 && params.wg_n > 0;
  const bool has_batch = src_desc.HasAxis(Axis::kBatch);
  const bool is_1x1 = conv_params.x_kernel_is_1 && conv_params.y_kernel_is_1;
  const bool has_packed_groups =
      conv_params.runtime_check.packed_groups.has_value();
  const bool has_src_end_ch =
      conv_params.runtime_check.src_end_ch_index.has_value();
  const bool has_dst_end_ch =
      conv_params.runtime_check.dst_end_ch_index.has_value();
  const bool has_softmax_mask =
      conv_params.softmax_input_activation && has_src_end_ch &&
      conv_params.runtime_check.softmax_mask_value.has_value();

  const int sg_m = params.sg_m();
  const int sg_n = params.sg_n();
  const int sg_k = params.sg_k();
  const int sg_n_slices = sg_n / 4;
  const int sg_k_slices = sg_k / 4;
  const int stage_k_steps = has_weights_conv ? params.stage_k_steps : 1;
  const int stage_k_slices = stage_k_steps * sg_k_slices;
  const int bn_slices = has_fixed_wg ? params.wg_n * sg_n_slices : 0;
  const int wg_size = has_fixed_wg ? 32 * params.wg_m * params.wg_n : 0;
  const int i_threads = has_weights_conv ? wg_size / bn_slices : 0;
  const int load_iters =
      has_weights_conv
          ? (i_threads < stage_k_slices ? stage_k_slices / i_threads : 1)
          : 0;
  const bool need_load_guard = has_weights_conv && i_threads > stage_k_slices;
  const bool hoist_stage_scale =
      is_grouped_quant && conv_params.src_group_slices > 0 &&
      (conv_params.src_group_slices % load_iters) == 0;
  const bool always_new_group_per_stage =
      hoist_stage_scale && stage_k_slices >= conv_params.src_group_slices;
  const int tg_stage_elems = stage_k_slices * 4 * bn_slices * 4;
  const int tg_stage_x4 = stage_k_slices * 4 * bn_slices;

  const bool linear_src = src_desc.IsLinear();
  const int compile_src_slices = DivideRoundUp(conv_params.weights_shape.i, 4);
  const bool src_slices_aligned = (compile_src_slices % stage_k_slices) == 0;
  const bool need_w_i_bounds =
      has_weights_conv && (!src_slices_aligned || has_src_end_ch);
  const bool need_mask_x = !conv_params.x_kernel_is_1 &&
                           !src_desc.SupportsZeroClamp(Axis::kWidth, gpu_info);
  const bool need_mask_y = !conv_params.y_kernel_is_1 &&
                           !src_desc.SupportsZeroClamp(Axis::kHeight, gpu_info);
  const bool clamp_src_x =
      need_mask_x && (!src_desc.CanReadOutOfBorder(Axis::kWidth, gpu_info) ||
                      linear_src || conv_params.softmax_input_activation);
  const bool clamp_src_y =
      need_mask_y && (!src_desc.CanReadOutOfBorder(Axis::kHeight, gpu_info) ||
                      linear_src || conv_params.softmax_input_activation);

  return CodeGenContext{
      .gpu_info = gpu_info,
      .conv_params = conv_params,
      .params = params,
      .src_desc = src_desc,
      .dst_desc = dst_desc,
      .is_int8 = is_int8,
      .has_weights_conv = has_weights_conv,
      .quantized_weights = quantized_weights,
      .is_grouped_quant = is_grouped_quant,
      .is_linear_quant = is_linear_quant,
      .is_scalar_quant = is_scalar_quant,
      .batched_scale_zp = batched_scale_zp,
      .has_fixed_wg = has_fixed_wg,
      .has_batch = has_batch,
      .is_1x1 = is_1x1,
      .has_packed_groups = has_packed_groups,
      .has_src_end_ch = has_src_end_ch,
      .has_dst_end_ch = has_dst_end_ch,
      .has_softmax_mask = has_softmax_mask,
      .sg_m = sg_m,
      .sg_n = sg_n,
      .sg_k = sg_k,
      .sg_n_slices = sg_n_slices,
      .sg_k_slices = sg_k_slices,
      .stage_k_steps = stage_k_steps,
      .stage_k_slices = stage_k_slices,
      .bn_slices = bn_slices,
      .wg_size = wg_size,
      .i_threads = i_threads,
      .load_iters = load_iters,
      .need_load_guard = need_load_guard,
      .hoist_stage_scale = hoist_stage_scale,
      .always_new_group_per_stage = always_new_group_per_stage,
      .tg_stage_elems = tg_stage_elems,
      .tg_stage_x4 = tg_stage_x4,
      .num_rows = params.m_tiles * 2,
      .num_b_frags =
          is_int8 ? params.k_tiles : (params.k_tiles * params.n_tiles),
      .num_c_elems = params.m_tiles * params.n_tiles * 8,
      .linear_src = linear_src,
      .src_slices_aligned = src_slices_aligned,
      .use_fast_linear_step = linear_src && src_slices_aligned,
      .need_w_i_bounds = need_w_i_bounds,
      .need_mask_x = need_mask_x,
      .need_mask_y = need_mask_y,
      .need_mask = need_mask_x || need_mask_y,
      .clamp_src_x = clamp_src_x,
      .clamp_src_y = clamp_src_y,
      .src_end_expr = has_src_end_ch ? "src_end_slice" : "src_slices",
      .dst_end_expr = has_dst_end_ch ? "dst_end_slice" : "dst_slices",
  };
}

// Emits linear storage strides, spatial coordinates, 2D conv `ky`/`kx` loops,
// and per-row source addresses, boundary masks, and softmax `exp_val` reads.
void EmitSrcSetup(const CodeGenContext& ctx, std::string* code) {
  if (ctx.linear_src) {
    if (ctx.use_fast_linear_step) {
      if (ctx.params.k_tiles > 1) {
        absl::StrAppend(code,
                        "  const int a_s4 = 4 * args.src.SliceStride();\n");
      }
      absl::SubstituteAndAppend(
          code, "  const int a_step = $0 * args.src.SliceStride();\n",
          ctx.sg_k_slices);
    } else {
      absl::StrAppend(code, "  const int a_s1 = args.src.SliceStride();\n");
    }
  }

  if (ctx.is_1x1) {
    if (ctx.linear_src) {
      for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
        for (int sub = 0; sub < 2; ++sub) {
          const int r = mt * 2 + sub;
          const int row_offset = mt * 16 + sub * 8;
          const absl::string_view addr_var =
              ctx.use_fast_linear_step ? "a_addr" : "a_base";
          const absl::string_view init_slice =
              ctx.use_fast_linear_step ? "slice_sub_id" : "0";
          std::string exp_decl;
          std::string exp_assign;
          if (ctx.conv_params.softmax_input_activation) {
            exp_decl = absl::Substitute("  half2 exp_val_$0;\n", r);
            exp_assign =
                absl::Substitute("    exp_val_$0 = args.src_exp.Read($1).xy;\n",
                                 r, FormatCoordArgs(ctx.src_desc, "r", "0"));
          }
          absl::SubstituteAndAppend(
              code,
              R"(  int $0_$1;
$2  {
    const int cm = min(m_base + $3, total_m - 1);
$4    $0_$1 = args.src.GetAddress($5);
$6  }
)",
              addr_var, r, exp_decl, row_offset,
              EmitSpatialCoords(ctx.dst_desc, ctx.conv_params, "dst", "r", "cm",
                                "    "),
              FormatCoordArgs(ctx.src_desc, "r", init_slice), exp_assign);
        }
      }
    } else {
      for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
        for (int sub = 0; sub < 2; ++sub) {
          const int r = mt * 2 + sub;
          const int row_offset = mt * 16 + sub * 8;
          const std::string pfx = absl::StrCat("r", r);
          absl::SubstituteAndAppend(
              code,
              R"(  const int cm_$0 = min(m_base + $1, total_m - 1);
$2)",
              r, row_offset,
              EmitSpatialCoords(ctx.dst_desc, ctx.conv_params, "dst", pfx,
                                absl::StrCat("cm_", r), "  "));
          if (ctx.conv_params.softmax_input_activation) {
            absl::SubstituteAndAppend(
                code, "  const half2 exp_val_$0 = args.src_exp.Read($1).xy;\n",
                r, FormatCoordArgs(ctx.src_desc, pfx, "0"));
          }
        }
      }
    }
    return;
  }

  // 2D convolution: compute base dst coordinates per row once before ky/kx.
  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int sub = 0; sub < 2; ++sub) {
      const int r = mt * 2 + sub;
      const int row_offset = mt * 16 + sub * 8;
      const std::string dst_pfx = absl::StrCat("d", r);
      absl::SubstituteAndAppend(
          code,
          R"(  const int cm_$0 = min(m_base + $1, total_m - 1);
$2)",
          r, row_offset,
          EmitSpatialCoords(ctx.dst_desc, ctx.conv_params, "dst", dst_pfx,
                            absl::StrCat("cm_", r), "  "));
      if (!ctx.conv_params.x_kernel_is_1) {
        absl::SubstituteAndAppend(
            code,
            "  const int base_x_$0 = d$0_x * args.stride_x + "
            "args.padding_x;\n",
            r);
      } else {
        absl::SubstituteAndAppend(
            code, "  const int r$0_x = min(d$0_x, args.src.Width() - 1);\n", r);
      }
      if (!ctx.conv_params.y_kernel_is_1) {
        absl::SubstituteAndAppend(
            code,
            "  const int base_y_$0 = d$0_y * args.stride_y + "
            "args.padding_y;\n",
            r);
      } else {
        absl::SubstituteAndAppend(
            code, "  const int r$0_y = min(d$0_y, args.src.Height() - 1);\n",
            r);
      }
      if (ctx.has_batch) {
        absl::SubstituteAndAppend(code, "  const int r$0_b = d$0_b;\n", r);
      }
    }
  }

  if (!ctx.conv_params.y_kernel_is_1) {
    absl::StrAppend(code,
                    "  for (int ky = 0; ky < args.kernel_size_y; ++ky) {\n");
    for (int r = 0; r < ctx.num_rows; ++r) {
      absl::SubstituteAndAppend(
          code, "    int r$0_y = ky * args.dilation_y + base_y_$0;\n", r);
      if (ctx.need_mask_y) {
        absl::SubstituteAndAppend(
            code,
            "    const bool in_y_$0 = r$0_y >= 0 && r$0_y < "
            "args.src.Height();\n",
            r);
        if (ctx.clamp_src_y) {
          absl::SubstituteAndAppend(
              code, "    r$0_y = clamp(r$0_y, 0, args.src.Height() - 1);\n", r);
        }
      }
    }
  }
  if (!ctx.conv_params.x_kernel_is_1) {
    absl::StrAppend(code,
                    "  for (int kx = 0; kx < args.kernel_size_x; ++kx) {\n");
    for (int r = 0; r < ctx.num_rows; ++r) {
      absl::SubstituteAndAppend(
          code, "    int r$0_x = kx * args.dilation_x + base_x_$0;\n", r);
      if (ctx.need_mask_x) {
        absl::SubstituteAndAppend(
            code,
            "    const bool in_x_$0 = r$0_x >= 0 && r$0_x < "
            "args.src.Width();\n",
            r);
        if (ctx.clamp_src_x) {
          absl::SubstituteAndAppend(
              code, "    r$0_x = clamp(r$0_x, 0, args.src.Width() - 1);\n", r);
        }
      }
    }
  }

  // Per-(ky, kx) A masks, linear addresses, and softmax exp_val.
  for (int r = 0; r < ctx.num_rows; ++r) {
    const std::string pfx = absl::StrCat("r", r);
    if (ctx.need_mask) {
      std::string check;
      if (ctx.need_mask_x) {
        absl::StrAppend(&check, "in_x_", r);
      }
      if (ctx.need_mask_y) {
        if (!check.empty()) absl::StrAppend(&check, " && ");
        absl::StrAppend(&check, "in_y_", r);
      }
      if (ctx.is_int8) {
        absl::SubstituteAndAppend(code, "    const bool mask_$0 = $1;\n", r,
                                  check);
      } else {
        absl::SubstituteAndAppend(
            code, "    const half mask_$0 = ucl::Convert<half>($1);\n", r,
            check);
      }
    }
    if (ctx.linear_src) {
      if (ctx.use_fast_linear_step) {
        absl::SubstituteAndAppend(
            code, "    int a_addr_$0 = args.src.GetAddress($1);\n", r,
            FormatCoordArgs(ctx.src_desc, pfx, "slice_sub_id"));
      } else {
        absl::SubstituteAndAppend(
            code, "    const int a_base_$0 = args.src.GetAddress($1);\n", r,
            FormatCoordArgs(ctx.src_desc, pfx, "0"));
      }
    }
    if (ctx.conv_params.softmax_input_activation) {
      absl::SubstituteAndAppend(
          code, "    const half2 exp_val_$0 = args.src_exp.Read($1).xy;\n", r,
          FormatCoordArgs(ctx.src_desc, pfx, "0"));
    }
  }
}

// Emits setup for built-in on-the-fly weights conversion
// (`kOSpatialIOGroupI4O4` into threadgroup memory).
void EmitBuiltInWeightsSetup(const CodeGenContext& ctx, std::string* code) {
  const int num_bufs = ctx.params.double_buffer_weights ? 2 : 1;
  if (ctx.is_int8) {
    absl::SubstituteAndAppend(code,
                              R"(  threadgroup uint w_loc_u32[$0];
  threadgroup int8_t* w_loc = reinterpret_cast<threadgroup int8_t*>(w_loc_u32);
  threadgroup uint* w_loc_x4 = w_loc_u32;
  const int sg_n_id = sg_id % wn;
)",
                              ctx.tg_stage_x4 * num_bufs);
  } else {
    absl::SubstituteAndAppend(code,
                              R"(  threadgroup half w_loc[$0];
  threadgroup half4* w_loc_x4 = reinterpret_cast<threadgroup half4*>(w_loc);
  const int sg_n_id = sg_id % wn;
)",
                              ctx.tg_stage_elems * num_bufs);
  }

  const std::string w_batch_base = ctx.conv_params.different_weights_for_height
                                       ? "w_batch_id * src_slices"
                                       : "0";
  const std::string sub_i_base =
      ctx.load_iters > 1 ? absl::Substitute("(sub_i0 * $0)", ctx.load_iters)
                         : "sub_i0";
  absl::SubstituteAndAppend(code,
                            R"(  const int loc_id = sg_id * 32 + lane;
  const int sub_o = loc_id % $0;
  const int sub_i0 = loc_id / $0;
  const int w_o_slice = min(tid_x * $0 + sub_o, dst_slices - 1);
  int w_wg_offset = ($1 + $3) * dst_slices + w_o_slice;
  const int w_stage_stride = $2 * dst_slices;
)",
                            ctx.bn_slices, w_batch_base, ctx.stage_k_slices,
                            sub_i_base);
  for (int it = 0; it < ctx.load_iters; ++it) {
    const std::string sub_i_expr =
        ctx.load_iters == 1
            ? "sub_i0"
            : (it == 0 ? sub_i_base
                       : absl::Substitute("($0 + $1)", sub_i_base, it));
    absl::SubstituteAndAppend(
        code, "  const int w_loc_off_$0 = ($1 * 4) * $2 + sub_o;\n", it,
        sub_i_expr, ctx.bn_slices);
  }

  if (ctx.quantized_weights) {
    const int range_shift =
        GetQuantRangeShift(ctx.conv_params.weights_desc.type);
    if (ctx.is_grouped_quant) {
      absl::StrAppend(code,
                      "  half4 w_scale = half4(0.0h), w_bias = half4(0.0h);\n");
      if (!ctx.always_new_group_per_stage) {
        absl::StrAppend(code, "  int last_src_group_id = -1;\n");
      }
    } else if (ctx.is_linear_quant) {
      absl::StrAppend(code, "  half4 w_scale, w_bias;\n");
      const std::string coords =
          ctx.batched_scale_zp ? "w_o_slice, w_batch_id, 0" : "w_o_slice";
      if (ctx.need_load_guard) {
        absl::SubstituteAndAppend(code, "  if (sub_i0 < $0) {\n",
                                  ctx.stage_k_slices);
      }
      absl::SubstituteAndAppend(
          code, "    w_scale = args.weights_scale.Read<half>($0);\n", coords);
      if (ctx.conv_params.has_zero_point) {
        absl::SubstituteAndAppend(
            code,
            "    half4 w_zp = args.weights_zero_point.Read<half>($0);\n"
            "    w_bias = -w_scale * (half4($1.0h) + w_zp);\n",
            coords, range_shift);
      } else {
        absl::SubstituteAndAppend(
            code, "    w_bias = -w_scale * half4($0.0h);\n", range_shift);
      }
      if (ctx.need_load_guard) {
        absl::StrAppend(code, "  }\n");
      }
    } else if (ctx.is_scalar_quant) {
      const std::string coords =
          ctx.batched_scale_zp ? "0, w_batch_id, 0" : "0";
      if (ctx.conv_params.has_scalar_scale) {
        absl::StrAppend(code,
                        "  const half4 w_scale = half4(float4(args.scale));\n");
      } else {
        absl::SubstituteAndAppend(
            code,
            "  const half4 w_scale = "
            "half4(args.weights_scale.Read<half>($0).x);\n",
            coords);
      }
      if (ctx.conv_params.has_zero_point) {
        if (ctx.conv_params.has_scalar_zero_point) {
          absl::SubstituteAndAppend(
              code,
              "  const half4 w_bias = -w_scale * (half4($0.0h) + "
              "half4(float4(args.zero_point)));\n",
              range_shift);
        } else {
          absl::SubstituteAndAppend(
              code,
              "  const half4 w_bias = -w_scale * (half4($0.0h) + "
              "half4(args.weights_zero_point.Read<half>($1).x));\n",
              range_shift, coords);
        }
      } else {
        absl::SubstituteAndAppend(
            code, "  const half4 w_bias = -w_scale * half4($0.0h);\n",
            range_shift);
      }
    }
  }
}

void EmitGroupedScaleUpdate(const CodeGenContext& ctx,
                            absl::string_view w_i_slice_expr,
                            absl::string_view indent, std::string* code) {
  if (!ctx.is_grouped_quant) return;
  const int range_shift = GetQuantRangeShift(ctx.conv_params.weights_desc.type);
  const int group_slices = ctx.conv_params.src_group_slices;
  std::string group_id_expr;
  if (group_slices == 1) {
    group_id_expr = std::string(w_i_slice_expr);
  } else if ((group_slices & (group_slices - 1)) == 0) {
    int shift = 0;
    while ((1 << shift) < group_slices) ++shift;
    group_id_expr = absl::Substitute("($0 >> $1)", w_i_slice_expr, shift);
  } else {
    group_id_expr = absl::Substitute("($0 / $1)", w_i_slice_expr, group_slices);
  }
  const std::string coords = ctx.batched_scale_zp
                                 ? "w_o_slice, w_batch_id, src_group_id"
                                 : "w_o_slice, 0, src_group_id";
  absl::SubstituteAndAppend(code, "$0const int src_group_id = $1;\n", indent,
                            group_id_expr);
  std::string load_indent(indent);
  if (!ctx.always_new_group_per_stage) {
    absl::SubstituteAndAppend(code,
                              "$0if (last_src_group_id != src_group_id) {\n"
                              "$0  last_src_group_id = src_group_id;\n",
                              indent);
    load_indent += "  ";
  }
  absl::SubstituteAndAppend(code,
                            "$0w_scale = args.weights_scale.Read<half>($1);\n",
                            load_indent, coords);
  if (ctx.conv_params.has_zero_point) {
    absl::SubstituteAndAppend(
        code,
        "$0half4 w_zp = args.weights_zero_point.Read<half>($1);\n"
        "$0w_bias = -w_scale * (half4($2.0h) + w_zp);\n",
        load_indent, coords, range_shift);
  } else {
    absl::SubstituteAndAppend(code, "$0w_bias = -w_scale * half4($1.0h);\n",
                              load_indent, range_shift);
  }
  if (!ctx.always_new_group_per_stage) {
    absl::SubstituteAndAppend(code, "$0}\n", indent);
  }
}

void EmitStoreW0To3(const CodeGenContext& ctx, int it,
                    absl::string_view buf_off_expr, absl::string_view indent,
                    std::string* code) {
  const std::string off_prefix =
      buf_off_expr.empty() ? "" : absl::StrCat(buf_off_expr, " + ");
  absl::SubstituteAndAppend(code,
                            R"($0w_loc_x4[$1w_loc_off_$2 + 0] = w0;
$0w_loc_x4[$1w_loc_off_$2 + $3] = w1;
$0w_loc_x4[$1w_loc_off_$2 + $4] = w2;
$0w_loc_x4[$1w_loc_off_$2 + $5] = w3;
)",
                            indent, off_prefix, it, ctx.bn_slices,
                            ctx.bn_slices * 2, ctx.bn_slices * 3);
}

void EmitUnpackAndDequantW0To3(const CodeGenContext& ctx,
                               absl::string_view raw_var,
                               absl::string_view scale_var,
                               absl::string_view bias_var,
                               absl::string_view indent, std::string* code) {
  const DataType wtype = ctx.conv_params.weights_desc.type;
  if (wtype == DataType::kUint8) {
    absl::SubstituteAndAppend(
        code, "$0ucl::U32x4ToU8x16AsVec4x4<half>($1, w0, w1, w2, w3);\n",
        indent, raw_var);
  } else if (wtype == DataType::kUint4) {
    absl::SubstituteAndAppend(
        code, "$0ucl::U32x2ToU4x16AsVec4x4<half>($1, w0, w1, w2, w3);\n",
        indent, raw_var);
  } else if (wtype == DataType::kUint2) {
    absl::SubstituteAndAppend(
        code, "$0ucl::U32x1ToU2x16AsVec4x4<half>($1, w0, w1, w2, w3);\n",
        indent, raw_var);
  }
  if (ctx.quantized_weights) {
    absl::SubstituteAndAppend(code,
                              R"($0w0 = fma(w0, $1, $2);
$0w1 = fma(w1, $1, $2);
$0w2 = fma(w2, $1, $2);
$0w3 = fma(w3, $1, $2);
)",
                              indent, scale_var, bias_var);
  }
}

void EmitReadAndUnpackInt8W0To3(DataType wtype, absl::string_view off_expr,
                                absl::string_view indent, std::string* code) {
  if (wtype == DataType::kUint8) {
    absl::SubstituteAndAppend(
        code,
        "$0uint4 raw = args.weights.Read($1) ^ uint4(0x80808080u);\n"
        "$0w0 = raw.x; w1 = raw.y; w2 = raw.z; w3 = raw.w;\n",
        indent, off_expr);
  } else if (wtype == DataType::kInt8) {
    absl::SubstituteAndAppend(
        code,
        "$0uint4 raw = args.weights.Read($1);\n"
        "$0w0 = raw.x; w1 = raw.y; w2 = raw.z; w3 = raw.w;\n",
        indent, off_expr);
  } else if (wtype == DataType::kUint4) {
    absl::SubstituteAndAppend(code,
                              "$0uint2 raw = args.weights.Read($1);\n"
                              "$0w0 = ExpandU4ToI8x4(raw.x);\n"
                              "$0w1 = ExpandU4ToI8x4(raw.x >> 16);\n"
                              "$0w2 = ExpandU4ToI8x4(raw.y);\n"
                              "$0w3 = ExpandU4ToI8x4(raw.y >> 16);\n",
                              indent, off_expr);
  } else if (wtype == DataType::kUint2) {
    absl::SubstituteAndAppend(code,
                              "$0uint raw = args.weights.Read($1);\n"
                              "$0w0 = ExpandU2ToI8x4(raw);\n"
                              "$0w1 = ExpandU2ToI8x4(raw >> 8);\n"
                              "$0w2 = ExpandU2ToI8x4(raw >> 16);\n"
                              "$0w3 = ExpandU2ToI8x4(raw >> 24);\n",
                              indent, off_expr);
  }
}

// Emits one complete cooperative threadgroup weight load + dequant + store.
void EmitBuiltInWeightsStageLoad(const CodeGenContext& ctx,
                                 absl::string_view ks_expr,
                                 absl::string_view buf_off_expr,
                                 absl::string_view indent, std::string* code) {
  std::string cur_indent(indent);
  if (ctx.need_load_guard) {
    absl::SubstituteAndAppend(code, "$0if (sub_i0 < $1) {\n", cur_indent,
                              ctx.stage_k_slices);
    cur_indent += "  ";
  }
  const DataType wtype = ctx.conv_params.weights_desc.type;
  const std::string sub_i_base =
      ctx.load_iters > 1 ? absl::Substitute("(sub_i0 * $0)", ctx.load_iters)
                         : "sub_i0";
  if (ctx.hoist_stage_scale) {
    const std::string w_i_base =
        absl::Substitute("($0 + $1)", ks_expr, sub_i_base);
    if (ctx.need_w_i_bounds) {
      absl::SubstituteAndAppend(code, "$0if ($1 < $2) {\n", cur_indent,
                                w_i_base, ctx.src_end_expr);
      EmitGroupedScaleUpdate(ctx, w_i_base, cur_indent + "  ", code);
      absl::SubstituteAndAppend(code, "$0}\n", cur_indent);
    } else {
      absl::SubstituteAndAppend(code, "$0{\n", cur_indent);
      EmitGroupedScaleUpdate(ctx, w_i_base, cur_indent + "  ", code);
      absl::SubstituteAndAppend(code, "$0}\n", cur_indent);
    }
  }
  for (int it = 0; it < ctx.load_iters; ++it) {
    const std::string sub_i_expr =
        ctx.load_iters == 1
            ? "sub_i0"
            : (it == 0 ? sub_i_base
                       : absl::Substitute("($0 + $1)", sub_i_base, it));
    const std::string w_i_expr =
        absl::Substitute("($0 + $1)", ks_expr, sub_i_expr);
    const std::string off_expr =
        it == 0 ? "w_wg_offset"
                : absl::Substitute("(w_wg_offset + $0 * dst_slices)", it);
    absl::SubstituteAndAppend(code, "$0{\n", cur_indent);
    const std::string b_indent = cur_indent + "  ";
    if (ctx.need_w_i_bounds) {
      if (ctx.is_int8) {
        absl::SubstituteAndAppend(code,
                                  "$0uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;\n"
                                  "$0if ($1 < $2) {\n",
                                  b_indent, w_i_expr, ctx.src_end_expr);
        EmitReadAndUnpackInt8W0To3(wtype, off_expr, b_indent + "  ", code);
        absl::SubstituteAndAppend(code, "$0}\n", b_indent);
      } else {
        absl::SubstituteAndAppend(
            code,
            "$0half4 w0 = half4(0.0h), w1 = half4(0.0h), w2 = half4(0.0h), "
            "w3 = half4(0.0h);\n"
            "$0if ($1 < $2) {\n",
            b_indent, w_i_expr, ctx.src_end_expr);
        const std::string in_indent = b_indent + "  ";
        if (!ctx.hoist_stage_scale) {
          EmitGroupedScaleUpdate(ctx, w_i_expr, in_indent, code);
        }
        if (wtype == DataType::kUint8) {
          absl::SubstituteAndAppend(code,
                                    "$0uint4 raw = args.weights.Read($1);\n",
                                    in_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", in_indent,
                                    code);
        } else if (wtype == DataType::kUint4) {
          absl::SubstituteAndAppend(code,
                                    "$0uint2 raw = args.weights.Read($1);\n",
                                    in_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", in_indent,
                                    code);
        } else if (wtype == DataType::kUint2) {
          absl::SubstituteAndAppend(code,
                                    "$0uint raw = args.weights.Read($1);\n",
                                    in_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", in_indent,
                                    code);
        } else {
          absl::SubstituteAndAppend(
              code,
              "$0args.weights.ReadVec16AsVec4x4<half>(w0, w1, w2, w3, $1);\n",
              in_indent, off_expr);
        }
        absl::SubstituteAndAppend(code, "$0}\n", b_indent);
      }
    } else {
      if (ctx.is_int8) {
        absl::SubstituteAndAppend(code, "$0uint w0, w1, w2, w3;\n", b_indent);
        EmitReadAndUnpackInt8W0To3(wtype, off_expr, b_indent, code);
      } else {
        absl::SubstituteAndAppend(code, "$0half4 w0, w1, w2, w3;\n", b_indent);
        if (!ctx.hoist_stage_scale) {
          EmitGroupedScaleUpdate(ctx, w_i_expr, b_indent, code);
        }
        if (wtype == DataType::kUint8) {
          absl::SubstituteAndAppend(code,
                                    "$0uint4 raw = args.weights.Read($1);\n",
                                    b_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", b_indent,
                                    code);
        } else if (wtype == DataType::kUint4) {
          absl::SubstituteAndAppend(code,
                                    "$0uint2 raw = args.weights.Read($1);\n",
                                    b_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", b_indent,
                                    code);
        } else if (wtype == DataType::kUint2) {
          absl::SubstituteAndAppend(code,
                                    "$0uint raw = args.weights.Read($1);\n",
                                    b_indent, off_expr);
          EmitUnpackAndDequantW0To3(ctx, "raw", "w_scale", "w_bias", b_indent,
                                    code);
        } else {
          absl::SubstituteAndAppend(
              code,
              "$0args.weights.ReadVec16AsVec4x4<half>(w0, w1, w2, w3, $1);\n",
              b_indent, off_expr);
        }
      }
    }
    EmitStoreW0To3(ctx, it, buf_off_expr, b_indent, code);
    absl::SubstituteAndAppend(code, "$0}\n", cur_indent);
  }
  absl::SubstituteAndAppend(code, "$0w_wg_offset += w_stage_stride;\n",
                            cur_indent);
  if (ctx.need_load_guard) {
    absl::SubstituteAndAppend(code, "$0}\n", indent);
  }
}

// Emits one K-step body (`loads_first`: load A + load B, unpack A + unpack B,
// `op.run(a0, b0, c)`).
std::string EmitKStepBody(const CodeGenContext& ctx, int step_in_stage = 0,
                          absl::string_view tg_buf_expr = "") {
  std::string ks_var;
  if (ctx.params.barrier_k > 0) {
    ks_var = "(ko + ki)";
  } else if (step_in_stage > 0) {
    ks_var = absl::Substitute("(ks + $0)", step_in_stage * ctx.sg_k_slices);
  } else {
    ks_var = "ks";
  }
  std::string k_step;
  if (ctx.stage_k_steps > 1) {
    absl::StrAppend(&k_step, "    {\n");
  }

  // 1. Load A via `args.src.Read(...)`.
  if (!ctx.use_fast_linear_step || ctx.has_softmax_mask) {
    for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
      const std::string raw_slice =
          kt > 0 ? absl::Substitute("$0 + $1 + slice_sub_id", ks_var, kt * 4)
                 : absl::Substitute("$0 + slice_sub_id", ks_var);
      if (ctx.has_softmax_mask) {
        absl::SubstituteAndAppend(&k_step, "    const int raw_s_$0 = $1;\n", kt,
                                  raw_slice);
      }
      if (!ctx.use_fast_linear_step) {
        const std::string s_in =
            ctx.has_softmax_mask ? absl::StrCat("raw_s_", kt) : raw_slice;
        const std::string clamped =
            ctx.src_slices_aligned
                ? s_in
                : absl::Substitute("min($0, src_slices - 1)", s_in);
        absl::SubstituteAndAppend(&k_step, "    const int ks_t$0 = $1;\n", kt,
                                  clamped);
        if (ctx.linear_src) {
          absl::SubstituteAndAppend(
              &k_step, "    const int a_off_$0 = ks_t$0 * a_s1;\n", kt);
        }
      }
    }
  }

  const absl::string_view vec4_type = ctx.is_int8 ? "char4" : "half4";
  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
      for (int sub = 0; sub < 2; ++sub) {
        const int r = mt * 2 + sub;
        std::string read_expr;
        if (ctx.use_fast_linear_step) {
          const std::string addr_expr =
              kt == 0
                  ? absl::Substitute("a_addr_$0", r)
                  : (kt == 1
                         ? absl::Substitute("a_addr_$0 + a_s4", r)
                         : absl::Substitute("a_addr_$0 + $1 * a_s4", r, kt));
          read_expr = absl::Substitute("args.src.Read($0)", addr_expr);
        } else if (ctx.linear_src) {
          read_expr =
              absl::Substitute("args.src.Read(a_base_$0 + a_off_$1)", r, kt);
        } else {
          read_expr = absl::Substitute(
              "args.src.Read($0)",
              FormatCoordArgs(ctx.src_desc, absl::StrCat("r", r),
                              absl::StrCat("ks_t", kt)));
        }
        const std::string a_var =
            absl::Substitute("a_m$0_k$1_p$2", mt, kt, sub);
        absl::SubstituteAndAppend(&k_step, "    $0 $1 = $2;\n", vec4_type,
                                  a_var, read_expr);
        if (ctx.need_mask) {
          if (ctx.is_int8) {
            absl::SubstituteAndAppend(
                &k_step, "    $0 = mask_$1 ? $0 : char4(0);\n", a_var, r);
          } else {
            absl::SubstituteAndAppend(&k_step, "    $0 *= mask_$1;\n", a_var,
                                      r);
          }
        }
        if (ctx.conv_params.softmax_input_activation) {
          absl::SubstituteAndAppend(
              &k_step,
              "    $0 = ucl::Exp<half4>($0 - exp_val_$1.y) * exp_val_$1.x;\n",
              a_var, r);
          if (ctx.has_softmax_mask) {
            absl::SubstituteAndAppend(
                &k_step,
                R"(    if (raw_s_$1 * 4 + 3 >= src_end_ch) {
      if (raw_s_$1 * 4 + 0 >= src_end_ch) $0.x = args.softmax_mask_value;
      if (raw_s_$1 * 4 + 1 >= src_end_ch) $0.y = args.softmax_mask_value;
      if (raw_s_$1 * 4 + 2 >= src_end_ch) $0.z = args.softmax_mask_value;
      if (raw_s_$1 * 4 + 3 >= src_end_ch) $0.w = args.softmax_mask_value;
    }
)",
                a_var, kt);
          }
        }
      }
    }
  }
  if (ctx.use_fast_linear_step) {
    for (int r = 0; r < ctx.num_rows; ++r) {
      absl::SubstituteAndAppend(&k_step, "    a_addr_$0 += a_step;\n", r);
    }
  }

  // 2. Load B (unless passing threadgroup `b_tile` directly to MPP).
  if (!ctx.has_weights_conv) {
    if (ctx.is_int8) {
      for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
        absl::SubstituteAndAppend(&k_step, "    uint4 b_k$0 = b_ptr[$1];\n", kt,
                                  kt * 32);
      }
    } else {
      for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
        for (int nt = 0; nt < ctx.params.n_tiles; ++nt) {
          const int idx = kt * ctx.params.n_tiles + nt;
          absl::SubstituteAndAppend(
              &k_step, "    uint4 b_k$0_n$1 = b_ptr[$2];\n", kt, nt, idx * 32);
        }
      }
    }
    absl::SubstituteAndAppend(&k_step, "    b_ptr += $0;\n",
                              ctx.num_b_frags * 32);
  }

  // 3. Unpack A into `a0` (row-major over `(mt, kt)`).
  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
      const int off = (mt * ctx.params.k_tiles + kt) * 8;
      absl::SubstituteAndAppend(
          &k_step, "    RegsToMatrix(a0, $0, a_m$1_k$2_p0, a_m$1_k$2_p1);\n",
          off, mt, kt);
    }
  }

  // 4. Unpack B into `b0` (row-major over logical `(kt, nt)`) and execute MMA.
  if (ctx.has_weights_conv) {
    const std::string ptr_expr =
        tg_buf_expr.empty() ? "w_loc" : absl::StrCat("w_loc + ", tg_buf_expr);
    absl::SubstituteAndAppend(
        &k_step,
        R"(    auto b_tile = tensor($0, dextents<int, 2>($1, $2))
        .slice(sg_n_id * $3, $4);
    op.run(a0, b_tile, c);
)",
        ptr_expr, ctx.bn_slices * 4, ctx.stage_k_slices * 4, ctx.sg_n,
        step_in_stage * ctx.sg_k);
  } else {
    if (ctx.is_int8) {
      for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
        const int off = kt * 16;
        absl::SubstituteAndAppend(
            &k_step,
            R"(    RegsToMatrix(b0, $1, as_type<char4>(b_k$0.x), as_type<char4>(b_k$0.y));
    RegsToMatrix(b0, $2, as_type<char4>(b_k$0.z), as_type<char4>(b_k$0.w));
)",
            kt, off, off + 8);
      }
    } else {
      for (int kt = 0; kt < ctx.params.k_tiles; ++kt) {
        for (int nt = 0; nt < ctx.params.n_tiles; ++nt) {
          const int off = (kt * ctx.params.n_tiles + nt) * 8;
          absl::SubstituteAndAppend(
              &k_step,
              R"(    half4 b_k$0_n$1_p0 = as_type<half4>(b_k$0_n$1.xy);
    half4 b_k$0_n$1_p1 = as_type<half4>(b_k$0_n$1.zw);
    RegsToMatrix(b0, $2, b_k$0_n$1_p0, b_k$0_n$1_p1);
)",
              kt, nt, off);
        }
      }
    }
    absl::StrAppend(&k_step, "    op.run(a0, b0, c);\n");
  }
  if (ctx.stage_k_steps > 1) {
    absl::StrAppend(&k_step, "    }\n");
  }
  return k_step;
}

// Emits epilogue: de-interleaves the ordered-O `kCustomGroups` accumulator
// columns back into contiguous 4-channel slices via `simd_shuffle_xor(..., 8)`,
// adds optional bias, and writes via `args.dst.Write(res, ...)`.
void EmitEpilogue(const CodeGenContext& ctx, std::string* code) {
  if (ctx.is_int8 && !ctx.has_weights_conv) {
    // Under INT8 `{I4, O4, I4, O8}`, loading `u.xyzw` puts true output channel
    // `4 * fm + o0` into MPP column `8 * o0 + fm`. Thus `(lane, lane ^ 8)`
    // hold all 4 interleaved channels across `(nt=0, nt=1)` for two adjacent
    // output slices `out_slice_base + {0, 1}` where
    // `out_slice_base = ((slice_sub_id & 1) << 2) | (slice_sub_id & 2)`
    // (`0, 4, 2, 6` for `slice_sub_id = 0, 1, 2, 3`).
    absl::StrAppend(code,
                    "  const short out_slice_base = "
                    "((slice_sub_id & 1) << 2) | (slice_sub_id & 2);\n"
                    "  const int dst_s_0 = n0_slice + out_slice_base;\n"
                    "  const int dst_s_1 = dst_s_0 + 1;\n");
    for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
      for (int sub = 0; sub < 2; ++sub) {
        const int row_offset = mt * 16 + sub * 8;
        const int c_base0 = (mt * 2 + 0) * 8 + sub * 4;
        const int c_base1 = (mt * 2 + 1) * 8 + sub * 4;
        // Run `simd_shuffle_xor` before the per-slice `dst_s < dst_end`
        // guards so partner lanes `(lane, lane ^ 8)` are both active on
        // unaligned N boundaries.
        absl::SubstituteAndAppend(
            code,
            R"(  {
    const int m_r = m_base + $0;
    if (m_r < total_m) {
$1      {
        int4 mine0 = int4(c[$2], c[$3], c[$4], c[$5]);
        int4 mine1 = int4(c[$6], c[$7], c[$8], c[$9]);
        int4 other0 = simd_shuffle_xor(mine0, 8);
        int4 other1 = simd_shuffle_xor(mine1, 8);
)",
            row_offset,
            EmitSpatialCoords(ctx.dst_desc, ctx.conv_params, "dst", "d", "m_r",
                              "      "),
            c_base0 + 0, c_base0 + 1, c_base0 + 2, c_base0 + 3, c_base1 + 0,
            c_base1 + 1, c_base1 + 2, c_base1 + 3);
        absl::SubstituteAndAppend(
            code,
            R"(        if (dst_s_0 < $0) {
          int4 res0 = (slice_sub_id & 2)
              ? int4(other0.z, mine0.z, other1.z, mine1.z)
              : int4(mine0.x, other0.x, mine1.x, other1.x);
          args.dst.Write(res0, $1);
        }
        if (dst_s_1 < $0) {
          int4 res1 = (slice_sub_id & 2)
              ? int4(other0.w, mine0.w, other1.w, mine1.w)
              : int4(mine0.y, other0.y, mine1.y, other1.y);
          args.dst.Write(res1, $2);
        }
      }
    }
  }
)",
            ctx.dst_end_expr, FormatCoordArgs(ctx.dst_desc, "d", "dst_s_0"),
            FormatCoordArgs(ctx.dst_desc, "d", "dst_s_1"));
      }
    }
    return;
  }

  const bool direct_out_cols = ctx.has_weights_conv;
  if (direct_out_cols) {
    absl::StrAppend(code, "  const short out_slice_sub_id = slice_sub_id;\n");
  } else {
    absl::StrAppend(code,
                    "  const short out_slice_sub_id = "
                    "((slice_sub_id & 1) << 1) | (slice_sub_id >> 1);\n");
  }
  for (int nt = 0; nt < ctx.params.n_tiles; ++nt) {
    absl::SubstituteAndAppend(
        code, "  const int dst_s_$0 = n0_slice + $1 + out_slice_sub_id;\n", nt,
        nt * 4);
    if (ctx.conv_params.has_bias) {
      absl::SubstituteAndAppend(
          code,
          "  const args.dst::type bias_$0 = dst_s_$0 < $1 ? "
          "args.dst::type(args.biases.Read(dst_s_$0)) : args.dst::type(0);\n",
          nt, ctx.dst_end_expr);
    }
  }
  for (int mt = 0; mt < ctx.params.m_tiles; ++mt) {
    for (int sub = 0; sub < 2; ++sub) {
      const int row_offset = mt * 16 + sub * 8;
      absl::SubstituteAndAppend(code,
                                R"(  {
    const int m_r = m_base + $0;
    if (m_r < total_m) {
$1)",
                                row_offset,
                                EmitSpatialCoords(ctx.dst_desc, ctx.conv_params,
                                                  "dst", "d", "m_r", "      "));
      for (int nt = 0; nt < ctx.params.n_tiles; ++nt) {
        const int c_base = (mt * ctx.params.n_tiles + nt) * 8 + sub * 4;
        const std::string bias_add =
            ctx.conv_params.has_bias
                ? absl::Substitute("          res += bias_$0;\n", nt)
                : "";
        if (direct_out_cols) {
          absl::SubstituteAndAppend(
              code,
              R"(      if (dst_s_$4 < $5) {
          args.dst::type res = args.dst::type(
              args.dst::scalar_type(c[$0]), args.dst::scalar_type(c[$1]),
              args.dst::scalar_type(c[$2]), args.dst::scalar_type(c[$3]));
$6          args.dst.Write(res, $7);
      }
)",
              c_base + 0, c_base + 1, c_base + 2, c_base + 3, nt,
              ctx.dst_end_expr, bias_add,
              FormatCoordArgs(ctx.dst_desc, "d", absl::StrCat("dst_s_", nt)));
        } else {
          // Run `simd_shuffle_xor` before the per-slice `dst_s_nt < dst_end`
          // guard so partner lanes `(lane, lane ^ 8)` are both active on
          // unaligned N boundaries.
          absl::SubstituteAndAppend(
              code,
              R"(      {
        args.dst::type mine = args.dst::type(
            args.dst::scalar_type(c[$0]), args.dst::scalar_type(c[$1]),
            args.dst::scalar_type(c[$2]), args.dst::scalar_type(c[$3]));
        args.dst::type other = simd_shuffle_xor(mine, 8);
        if (dst_s_$4 < $5) {
          args.dst::type res = (slice_sub_id & 2)
              ? args.dst::type(other.z, mine.z, other.w, mine.w)
              : args.dst::type(mine.x, other.x, mine.y, other.y);
$6          args.dst.Write(res, $7);
        }
      }
)",
              c_base + 0, c_base + 1, c_base + 2, c_base + 3, nt,
              ctx.dst_end_expr, bias_add,
              FormatCoordArgs(ctx.dst_desc, "d", absl::StrCat("dst_s_", nt)));
        }
      }
      absl::StrAppend(code, "    }\n  }\n");
    }
  }
}

std::string GetCode(const GpuInfo& gpu_info,
                    const ConvWaveMatrixApple::ConvParams& conv_params,
                    const ConvWaveMatrixApple::KernelParams& params,
                    const TensorDescriptor& src_desc,
                    const TensorDescriptor& dst_desc) {
  const bool is_int8 = conv_params.weights_data_type == DataType::kInt8;
  const bool has_weights_conv = conv_params.HasBuiltInWeightsConversion();
  if (is_int8) {
    ABSL_CHECK(src_desc.GetDataType() == DataType::kInt8)
        << "INT8 weights require DataType::kInt8 src_desc";
    ABSL_CHECK(dst_desc.GetDataType() == DataType::kInt32)
        << "INT8 weights require DataType::kInt32 dst_desc";
    ABSL_CHECK(!conv_params.has_bias)
        << "Bias is not supported for INT8 ConvWaveMatrixApple";
    ABSL_CHECK(!conv_params.softmax_input_activation)
        << "softmax_input_activation is not supported for INT8 "
           "ConvWaveMatrixApple";
    if (!has_weights_conv) {
      ABSL_CHECK_EQ(params.n_tiles, 2)
          << "INT8 kCustomGroups layout requires n_tiles == 2";
    }
  } else {
    ABSL_CHECK(src_desc.GetDataType() == DataType::kFloat16)
        << "Only FP16 src_desc is supported";
  }
  ABSL_CHECK(!src_desc.HasAxis(Axis::kDepth))
      << "Axis::kDepth is not supported for src_desc";
  ABSL_CHECK(!dst_desc.HasAxis(Axis::kDepth))
      << "Axis::kDepth is not supported for dst_desc";
  ABSL_CHECK_EQ(src_desc.HasAxis(Axis::kBatch), dst_desc.HasAxis(Axis::kBatch));
  if (conv_params.runtime_check.packed_groups.has_value()) {
    ABSL_CHECK(!src_desc.HasAxis(Axis::kBatch))
        << "Axis::kBatch is not supported with packed_groups";
  }
  ABSL_CHECK_GE(params.barrier_k, 0);
  ABSL_CHECK(params.m_tiles == 1 || params.m_tiles == 2)
      << "Public MPP register matmul2d requires m_tiles in {1, 2}, got "
      << params.m_tiles;
  ABSL_CHECK(params.n_tiles == 1 || params.n_tiles == 2)
      << "Public MPP register matmul2d requires n_tiles in {1, 2}, got "
      << params.n_tiles;
  ABSL_CHECK(params.k_tiles == 1 || params.k_tiles == 2 ||
             (is_int8 && has_weights_conv && params.k_tiles == 4))
      << "Public MPP register matmul2d requires k_tiles in {1, 2}, got "
      << params.k_tiles;
  ABSL_CHECK(params.sg_m() == 32 || params.sg_n() == 32 || params.sg_k() >= 32)
      << "Public MPP API requires at least one of M, N, or K to be >= 32 (got "
      << params.sg_m() << "x" << params.sg_n() << "x" << params.sg_k() << ")";
  if (params.barrier_k > 0) {
    ABSL_CHECK_EQ(params.barrier_k % params.sg_k(), 0)
        << "barrier_k (" << params.barrier_k << ") must be a multiple of sg_k ("
        << params.sg_k() << ")";
  }
  if (has_weights_conv) {
    ABSL_CHECK(conv_params.x_kernel_is_1 && conv_params.y_kernel_is_1)
        << "Built-in weights conversion requires 1x1 convolution";
    ABSL_CHECK(params.wg_m > 0 && params.wg_n > 0)
        << "Built-in weights conversion requires fixed wg_m and wg_n";
    ABSL_CHECK_GE(params.stage_k_steps, 1);
    ABSL_CHECK_EQ(params.barrier_k, 0)
        << "barrier_k is not used with built-in weights conversion";
  }

  const CodeGenContext ctx =
      MakeCodeGenContext(gpu_info, conv_params, params, src_desc, dst_desc);
  if (ctx.has_weights_conv) {
    ABSL_CHECK_EQ(ctx.wg_size % ctx.bn_slices, 0);
    if (ctx.i_threads < ctx.stage_k_slices) {
      ABSL_CHECK_EQ(ctx.stage_k_slices % ctx.i_threads, 0);
    }
  }
  const absl::string_view input_type = ctx.is_int8 ? "int8_t" : "half";
  const absl::string_view acc_type =
      ctx.is_int8 ? "int32_t" : (params.f32_accum ? "float" : "half");
  const absl::string_view acc_zero =
      ctx.is_int8 ? "0" : (params.f32_accum ? "0.0f" : "half(0.0h)");
  const absl::string_view relaxed_prec = ctx.is_int8 ? "false" : "true";

  std::string batch_header;
  std::string total_m_expr;
  if (ctx.has_packed_groups) {
    absl::SubstituteAndAppend(
        &batch_header,
        R"(  const int w_batch_id = ucl::GetGroupId<2>();
  const int w_group_size = args.params.Read(args.packed_params_offset + w_batch_id);
  const int w_group_offset = args.params.Read(args.packed_params_offset + w_batch_id + $0);
)",
        conv_params.runtime_check.packed_groups->num_groups);
    total_m_expr = "w_group_size";
  } else if (conv_params.different_weights_for_height) {
    batch_header = "  const int w_batch_id = ucl::GetGroupId<2>();\n";
    total_m_expr = ctx.has_batch ? "args.dst.Width() * args.dst.Batch()"
                                 : "args.dst.Width()";
  } else {
    total_m_expr =
        ctx.has_batch
            ? "args.dst.Width() * args.dst.Height() * args.dst.Batch()"
            : "args.dst.Width() * args.dst.Height()";
  }

  std::string dst_end_decl;
  if (ctx.has_dst_end_ch) {
    absl::SubstituteAndAppend(
        &dst_end_decl, "  const int dst_end_slice = $0;\n",
        conv_params.runtime_check.GetRuntimeEndSlice(
            "args.params.Read(args.dst_end_ch_index)", "dst_slices"));
  }

  const std::string sg_early_exit =
      (params.barrier_k == 0 && !ctx.has_weights_conv)
          ? absl::Substitute("  if (m0 >= total_m || n0_slice >= $0) return;\n",
                             ctx.dst_end_expr)
          : "";
  const std::string wg_dims_decl =
      ctx.has_fixed_wg
          ? absl::Substitute(
                "  constexpr int wm = $0;\n  constexpr int wn = $1;\n",
                params.wg_m, params.wg_n)
          : "  const int wm = ucl::GetGroupSize<0>() >> 5;\n"
            "  const int wn = ucl::GetGroupSize<1>();\n";

  std::string int8_unpack_helper;
  if (ctx.is_int8 && ctx.has_weights_conv) {
    if (conv_params.weights_desc.type == DataType::kUint4) {
      int8_unpack_helper = R"(inline uint ExpandU4ToI8x4(uint val) {
  uint x = val & 0xFFFFu;
  x = (x | (x << 8)) & 0x00FF00FFu;
  x = (x | (x << 4)) & 0x0F0F0F0Fu;
  return (x + 0x78787878u) ^ 0x80808080u;
}
)";
    } else if (conv_params.weights_desc.type == DataType::kUint2) {
      int8_unpack_helper = R"(inline uint ExpandU2ToI8x4(uint val) {
  uint x = val & 0xFFu;
  x = (x | (x << 12)) & 0x000F000Fu;
  x = (x | (x << 6)) & 0x03030303u;
  return (x + 0x7E7E7E7Eu) ^ 0x80808080u;
}
)";
    }
  }

  std::string code;
  absl::SubstituteAndAppend(
      &code,
      R"(#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
template <typename T, typename Vec4>
inline void RegsToMatrix(thread T& mat, int off, Vec4 p0, Vec4 p1) {
  mat[off + 0] = p0.x;
  mat[off + 1] = p0.y;
  mat[off + 2] = p0.z;
  mat[off + 3] = p0.w;
  mat[off + 4] = p1.x;
  mat[off + 5] = p1.y;
  mat[off + 6] = p1.z;
  mat[off + 7] = p1.w;
}
$8MAIN_FUNCTION($$0) {
  const int tid_y = ucl::GetGroupId<0>();
  const int tid_x = ucl::GetGroupId<1>();
$7  const int bm = wm * $0;
  const int bn_slices = wn * $1;
$2  const int total_m = $3;
  const int src_slices = args.src.Slices();
  const int dst_slices = args.dst.Slices();
$4  if (tid_y * bm >= total_m || tid_x * bn_slices >= $5) return;
  const int sg_id = ucl::GetSubGroupId();
  const int m0 = tid_y * bm + (sg_id / wn) * $0;
  const int n0_tile = tid_x * wn + (sg_id % wn);
  const int n0_slice = n0_tile * $1;
$6  const int lane = ucl::GetSubGroupLocalId();
  const short quad_id = lane >> 2;
  const short fm = ((quad_id & 4) | ((lane >> 1) & 3));
  const short slice_sub_id = ((quad_id & 2) | (lane & 1));
  const int m_base = m0 + fm;
)",
      ctx.sg_m, ctx.sg_n_slices, batch_header, total_m_expr, dst_end_decl,
      ctx.dst_end_expr, sg_early_exit, wg_dims_decl, int8_unpack_helper);

  // Runtime K bound (`src_end_slice`) if `src_end_ch_index` is present.
  if (ctx.has_src_end_ch) {
    if (ctx.has_softmax_mask) {
      absl::StrAppend(&code,
                      "  const int src_end_ch = "
                      "args.params.Read(args.src_end_ch_index);\n");
      absl::SubstituteAndAppend(&code, "  const int src_end_slice = $0;\n",
                                conv_params.runtime_check.GetRuntimeEndSlice(
                                    "src_end_ch", "src_slices"));
    } else {
      absl::SubstituteAndAppend(
          &code, "  const int src_end_slice = $0;\n",
          conv_params.runtime_check.GetRuntimeEndSlice(
              "args.params.Read(args.src_end_ch_index)", "src_slices"));
    }
  }

  // Initialize B source (`kCustomGroups` pointer or built-in threadgroup
  // conversion setup).
  if (ctx.has_weights_conv) {
    EmitBuiltInWeightsSetup(ctx, &code);
  } else {
    if (ctx.src_slices_aligned) {
      absl::SubstituteAndAppend(&code,
                                "  const int b_k_stride = src_slices * $0;\n",
                                ctx.is_int8 ? 8 : (params.n_tiles * 8));
    } else {
      absl::SubstituteAndAppend(
          &code,
          R"(  const int num_k_steps = (src_slices + $0) / $1;
  const int b_k_stride = num_k_steps * $2;
)",
          ctx.sg_k_slices - 1, ctx.sg_k_slices, ctx.num_b_frags * 32);
    }
    std::string b_tile_stride_expr = "b_k_stride";
    if (!conv_params.x_kernel_is_1) {
      absl::StrAppend(&b_tile_stride_expr, " * args.kernel_size_x");
    }
    if (!conv_params.y_kernel_is_1) {
      absl::StrAppend(&b_tile_stride_expr, " * args.kernel_size_y");
    }
    absl::SubstituteAndAppend(&code, "  const int b_tile_stride = $0;\n",
                              b_tile_stride_expr);

    std::string n_tile_var = "n0_tile";
    if (params.barrier_k > 0) {
      absl::SubstituteAndAppend(
          &code,
          R"(  const int max_n_tile = (dst_slices + $0) / $1 - 1;
  const int cn0_tile = min(n0_tile, max_n_tile);
)",
          ctx.sg_n_slices - 1, ctx.sg_n_slices);
      n_tile_var = "cn0_tile";
    }

    std::string b_block_idx = n_tile_var;
    if (conv_params.different_weights_for_height) {
      if (ctx.has_packed_groups) {
        b_block_idx = absl::Substitute(
            "($0 * $1 + w_batch_id)", n_tile_var,
            conv_params.runtime_check.packed_groups->num_groups);
      } else {
        b_block_idx = absl::Substitute("($0 * args.src.Height() + w_batch_id)",
                                       n_tile_var);
      }
    }
    const absl::string_view b_lane_offset =
        ctx.is_int8 ? "(fm * 4 + slice_sub_id)"
                    : "(((fm >> 1) * 4 + slice_sub_id) * 2 + (fm & 1))";
    absl::SubstituteAndAppend(&code,
                              R"(  const device uint4* b_ptr =
      reinterpret_cast<const device uint4*>(args.weights.GetPtr()) +
      $0 * b_tile_stride + $1;
)",
                              b_block_idx, b_lane_offset);
  }

  // Declare MPP descriptor and persistent cooperative tensors.
  if (ctx.has_weights_conv) {
    absl::SubstituteAndAppend(
        &code,
        R"(  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      $0, $1, $2, false, false, $9,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a0 = op.get_left_input_cooperative_tensor<$8, $8, $3>();
  auto b_tile_probe = tensor(w_loc, dextents<int, 2>($6, $7)).slice(0, 0);
  auto c = op.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, decltype(b_tile_probe), $3>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < $4; ++i) c[i] = $5;
)",
        ctx.sg_m, ctx.sg_n, ctx.sg_k, acc_type, ctx.num_c_elems, acc_zero,
        ctx.bn_slices * 4, ctx.stage_k_slices * 4, input_type, relaxed_prec);
  } else {
    absl::SubstituteAndAppend(
        &code,
        R"(  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      $0, $1, $2, false, true, $7,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a0 = op.get_left_input_cooperative_tensor<$6, $6, $3>();
  auto b0 = op.get_right_input_cooperative_tensor<$6, $6, $3>();
  auto c = op.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, $3>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < $4; ++i) c[i] = $5;
)",
        ctx.sg_m, ctx.sg_n, ctx.sg_k, acc_type, ctx.num_c_elems, acc_zero,
        input_type, relaxed_prec);
  }

  EmitSrcSetup(ctx, &code);

  // Hot K loop.
  if (ctx.has_weights_conv) {
    if (params.double_buffer_weights) {
      absl::StrAppend(&code, "  int buf = 0;\n");
      absl::SubstituteAndAppend(&code,
                                "  #pragma clang loop unroll(disable)\n"
                                "  for (int ks = 0; ks < $0; ks += $1) {\n",
                                ctx.src_end_expr, ctx.stage_k_slices);
      const std::string store_buf_expr =
          absl::Substitute("(buf * $0)", ctx.tg_stage_x4);
      const std::string read_buf_expr =
          absl::Substitute("(buf * $0)", ctx.tg_stage_elems);
      EmitBuiltInWeightsStageLoad(ctx, "ks", store_buf_expr, "    ", &code);
      absl::StrAppend(&code,
                      "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
      for (int step = 0; step < ctx.stage_k_steps; ++step) {
        if (step > 0 && ctx.has_src_end_ch) {
          absl::SubstituteAndAppend(&code, "    if (ks + $0 < $1) {\n",
                                    step * ctx.sg_k_slices, ctx.src_end_expr);
        }
        absl::StrAppend(&code, EmitKStepBody(ctx, step, read_buf_expr));
        if (step > 0 && ctx.has_src_end_ch) {
          absl::StrAppend(&code, "    }\n");
        }
      }
      absl::StrAppend(&code, "    buf ^= 1;\n  }\n");
    } else {
      absl::SubstituteAndAppend(
          &code,
          "  #pragma clang loop unroll(disable)\n"
          "  for (int ks = 0; ks < $0; ks += $1) {\n"
          "    if (ks > 0) threadgroup_barrier(mem_flags::mem_threadgroup);\n",
          ctx.src_end_expr, ctx.stage_k_slices);
      EmitBuiltInWeightsStageLoad(ctx, "ks", "", "    ", &code);
      absl::StrAppend(&code,
                      "    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
      for (int step = 0; step < ctx.stage_k_steps; ++step) {
        if (step > 0 && ctx.has_src_end_ch) {
          absl::SubstituteAndAppend(&code, "    if (ks + $0 < $1) {\n",
                                    step * ctx.sg_k_slices, ctx.src_end_expr);
        }
        absl::StrAppend(&code, EmitKStepBody(ctx, step, ""));
        if (step > 0 && ctx.has_src_end_ch) {
          absl::StrAppend(&code, "    }\n");
        }
      }
      absl::StrAppend(&code, "  }\n");
    }
  } else {
    const std::string k_step = EmitKStepBody(ctx);
    if (params.barrier_k > 0) {
      const int barrier_slices = params.barrier_k / 4;
      absl::SubstituteAndAppend(&code,
                                R"(  #pragma clang loop unroll(disable)
  for (int ko = 0; ko < $0; ko += $1) {
    threadgroup_barrier(mem_flags::mem_none);
    #pragma clang loop unroll(disable)
    for (int ki = 0; ki < $1; ki += $2) {
$3    }
  }
)",
                                ctx.src_end_expr, barrier_slices,
                                ctx.sg_k_slices, k_step);
    } else {
      absl::SubstituteAndAppend(&code,
                                R"(  #pragma clang loop unroll(disable)
  for (int ks = 0; ks < $0; ks += $1) {
$2  }
)",
                                ctx.src_end_expr, ctx.sg_k_slices, k_step);
    }
  }

  if (!ctx.has_weights_conv && !ctx.is_1x1 && ctx.has_src_end_ch) {
    absl::SubstituteAndAppend(
        &code,
        "  b_ptr += (((src_slices + $0) / $1) - (($2 + $0) / $1)) * $3;\n",
        ctx.sg_k_slices - 1, ctx.sg_k_slices, ctx.src_end_expr,
        ctx.num_b_frags * 32);
  }
  if (!conv_params.x_kernel_is_1) {
    absl::StrAppend(&code, "  }\n");
  }
  if (!conv_params.y_kernel_is_1) {
    absl::StrAppend(&code, "  }\n");
  }

  EmitEpilogue(ctx, &code);
  absl::StrAppend(&code, "}\n");
  return code;
}

void AddRuntimeParams(const ConvRuntimeCheckDesc& runtime_check,
                      bool softmax_input_activation, GPUOperation* op) {
  bool has_runtime_check = false;
  if (runtime_check.src_end_ch_index.has_value()) {
    op->args_.AddInt("src_end_ch_index", *runtime_check.src_end_ch_index);
    has_runtime_check = true;
    if (softmax_input_activation &&
        runtime_check.softmax_mask_value.has_value()) {
      op->args_.AddFloat("softmax_mask_value",
                         *runtime_check.softmax_mask_value, DataType::kFloat16);
    }
  }
  if (runtime_check.dst_end_ch_index.has_value()) {
    op->args_.AddInt("dst_end_ch_index", *runtime_check.dst_end_ch_index);
    has_runtime_check = true;
  }
  if (runtime_check.packed_groups.has_value()) {
    op->args_.AddInt("packed_params_offset",
                     runtime_check.packed_groups->params_offset);
    has_runtime_check = true;
  }
  if (has_runtime_check) {
    BufferDescriptor params_desc;
    params_desc.element_type = DataType::kInt32;
    params_desc.element_size = 1;
    params_desc.memory_type = MemoryType::kConstant;
    op->AddSrcBuffer("params", params_desc);
  }
}

void AddXKernelParams(const Convolution2DAttributes& attr, GPUOperation* op) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  op->args_.AddInt("stride_x", attr.strides.w);
  op->args_.AddInt("padding_x", -attr.padding.prepended.w);
  op->args_.AddInt("kernel_size_x", weights_shape.w);
  op->args_.AddInt("dilation_x", attr.dilations.w);
}

void AddYKernelParams(const Convolution2DAttributes& attr, GPUOperation* op) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  op->args_.AddInt("stride_y", attr.strides.h);
  op->args_.AddInt("padding_y", -attr.padding.prepended.h);
  op->args_.AddInt("kernel_size_y", weights_shape.h);
  op->args_.AddInt("dilation_y", attr.dilations.h);
}

}  // namespace

ConvWaveMatrixApple::ConvWaveMatrixApple(const GpuInfo& gpu_info,
                                         const ConvParams& conv_params,
                                         const TensorDescriptor& src_desc,
                                         const TensorDescriptor& dst_desc,
                                         const BHWC* dst_shape)
    : conv_params_(conv_params),
      kernel_params_(PickKernelParams(gpu_info, conv_params, dst_shape)) {
  if (kernel_params_.wg_m > 0 && kernel_params_.wg_n > 0) {
    work_group_size_ = int3(32 * kernel_params_.wg_m, kernel_params_.wg_n, 1);
  } else {
    work_group_size_ = int3(32 * 2, 2, 1);
  }
  work_group_launch_order_ = int3(0, 1, 2);
  code_ = GetCode(gpu_info, conv_params_, kernel_params_, src_desc, dst_desc);
  AddSrcTensor("src", src_desc);
  AddDstTensor("dst", dst_desc);
}

std::vector<int3> ConvWaveMatrixApple::GetPossibleKernelWorkGroups(
    TuningType tuning_type, const GpuInfo& gpu_info,
    const KernelInfo& kernel_info) const {
  if (kernel_params_.wg_m > 0 && kernel_params_.wg_n > 0) {
    return {work_group_size_};
  }
  const int src_ch =
      !src_.empty() ? src_[0]->Channels() : conv_params_.weights_shape.i;
  const int dst_ch =
      !dst_.empty() ? dst_[0]->Channels() : conv_params_.weights_shape.o;
  const int dst_slices = DivideRoundUp(dst_ch, 4);
  const bool is_1x1 = conv_params_.x_kernel_is_1 && conv_params_.y_kernel_is_1;
  const bool has_runtime_k =
      conv_params_.runtime_check.src_end_ch_index.has_value();

  int wm = 2;
  int wn = 2;
  if (dst_slices <= 8) {
    wn = 1;
  } else if (is_1x1 && !has_runtime_k) {
    const bool is_a20_pro = gpu_info.apple_info.gpu_type == AppleGpu::kA20Pro;
    const bool is_m5_series = gpu_info.apple_info.IsM5Series();
    if (src_ch >= 4096 && (dst_ch % 256) == 0 && (src_ch % 256) == 0) {
      if (32 * 2 * 8 <= kernel_info.max_work_group_size) {
        wm = 2;
        wn = 8;
      }
    } else if (src_ch >= 2048 && (src_ch % 256) == 0 &&
               (is_m5_series || is_a20_pro) && (dst_ch % 128) == 0) {
      if (32 * 2 * 4 <= kernel_info.max_work_group_size) {
        wm = 2;
        wn = 4;
      }
    }
  }
  if (32 * wm * wn > kernel_info.max_work_group_size) {
    return {int3(32, 1, 1)};
  }
  return {int3(32 * wm, wn, 1)};
}

int3 ConvWaveMatrixApple::GetGridSize() const {
  int total_m = dst_[0]->Width() * dst_[0]->Batch();
  int groups_z = 1;
  if (conv_params_.runtime_check.packed_groups.has_value()) {
    total_m = conv_params_.runtime_check.packed_groups->max_group_size;
    groups_z = conv_params_.runtime_check.packed_groups->num_groups;
  } else if (conv_params_.different_weights_for_height) {
    groups_z = dst_[0]->Height();
  } else {
    total_m *= dst_[0]->Height();
  }
  const int sg_tiles_m = DivideRoundUp(total_m, kernel_params_.sg_m());
  const int sg_tiles_n =
      DivideRoundUp(dst_[0]->Channels(), kernel_params_.sg_n());
  return int3(sg_tiles_m * 32, sg_tiles_n, groups_z);
}

void ConvWaveMatrixApple::AddWeights(
    const Tensor<OHWI, DataType::kFloat32>& weights) {
  const WeightsDescription weights_desc = GetWeightsDescription();
  const int elements_count =
      GetTotalElementsCountForLayout(weights_desc, weights.shape);
  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  buffer_desc.size = elements_count * SizeOf(weights_desc.type);
  buffer_desc.data.resize(buffer_desc.size);
  RearrangeWeights(weights, weights_desc, absl::MakeSpan(buffer_desc.data));
  args_.AddObject("weights",
                  std::make_unique<BufferDescriptor>(std::move(buffer_desc)));
}

void ConvWaveMatrixApple::AddWeights(
    const Tensor<OHWI, DataType::kInt8>& weights) {
  const WeightsDescription weights_desc = GetWeightsDescription();
  const int elements_count =
      GetTotalElementsCountForLayout(weights_desc, weights.shape);
  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  buffer_desc.size = elements_count * SizeOf(weights_desc.type);
  buffer_desc.data.resize(buffer_desc.size);
  RearrangeWeights(weights, weights_desc, absl::MakeSpan(buffer_desc.data));
  args_.AddObject("weights",
                  std::make_unique<BufferDescriptor>(std::move(buffer_desc)));
}

namespace {

bool SupportsConvWaveMatrixAppleGpu(const GpuInfo& gpu_info) {
  return gpu_info.IsApiMetal() && gpu_info.IsApple() &&
         gpu_info.apple_info.gpu_family >= AppleInfo::Family::kApple10 &&
         gpu_info.metal_info.IsMslVersionEqualOrHigher(4, 0) &&
         gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs &&
         !gpu_info.metal_info.has_bugs_with_mpp;
}

}  // namespace

bool SupportsConvWaveMatrixApple(const GpuInfo& gpu_info,
                                 const TensorDescriptor& src_desc,
                                 const TensorDescriptor& dst_desc,
                                 CalculationsPrecision precision) {
  return SupportsConvWaveMatrixAppleGpu(gpu_info) &&
         precision == CalculationsPrecision::kF16 &&
         src_desc.GetDataType() == DataType::kFloat16 &&
         (dst_desc.GetDataType() == DataType::kFloat16 ||
          dst_desc.GetDataType() == DataType::kFloat32) &&
         !src_desc.HasAxis(Axis::kDepth) && !dst_desc.HasAxis(Axis::kDepth) &&
         src_desc.HasAxis(Axis::kBatch) == dst_desc.HasAxis(Axis::kBatch);
}

bool SupportsConvWaveMatrixApple(const GpuInfo& gpu_info,
                                 const TensorDescriptor& src_desc,
                                 const TensorDescriptor& dst_desc,
                                 CalculationsPrecision precision,
                                 const ExternalWeights& weights) {
  if (!SupportsConvWaveMatrixApple(gpu_info, src_desc, dst_desc, precision) ||
      weights.shape.w != 1) {
    return false;
  }
  const bool supported_type = weights.desc.type == DataType::kFloat32 ||
                              weights.desc.type == DataType::kFloat16 ||
                              weights.desc.type == DataType::kUint8 ||
                              weights.desc.type == DataType::kUint4 ||
                              weights.desc.type == DataType::kUint2;
  const int dst_slices = DivideRoundUp(weights.shape.o, 4);
  if (weights.desc.layout != WeightsLayout::kOSpatialIOGroupI4O4 ||
      weights.desc.output_group_size != dst_slices || !supported_type) {
    return false;
  }
  if (SizeInBitsOf(weights.desc.type) <= 8 && weights.scale_zp_shape.i > 1) {
    const int src_slices = DivideRoundUp(weights.shape.i, 4);
    if (src_slices % weights.scale_zp_shape.i != 0) {
      return false;
    }
  }
  return true;
}

bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info) {
  return SupportsConvWaveMatrixAppleGpu(gpu_info);
}

bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info,
                                     const TensorDescriptor& src_desc,
                                     const TensorDescriptor& dst_desc) {
  return SupportsConvWaveMatrixAppleGpu(gpu_info) &&
         src_desc.GetDataType() == DataType::kInt8 &&
         dst_desc.GetDataType() == DataType::kInt32 &&
         !src_desc.HasAxis(Axis::kDepth) && !dst_desc.HasAxis(Axis::kDepth) &&
         src_desc.HasAxis(Axis::kBatch) == dst_desc.HasAxis(Axis::kBatch);
}

bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info,
                                     const TensorDescriptor& src_desc,
                                     const TensorDescriptor& dst_desc,
                                     const ExternalWeights& weights) {
  if (!SupportsConvWaveMatrixAppleInt8(gpu_info, src_desc, dst_desc) ||
      weights.shape.w != 1) {
    return false;
  }
  const bool supported_type = weights.desc.type == DataType::kUint8 ||
                              weights.desc.type == DataType::kUint4 ||
                              weights.desc.type == DataType::kUint2 ||
                              weights.desc.type == DataType::kInt8;
  const int dst_slices = DivideRoundUp(weights.shape.o, 4);
  return weights.desc.layout == WeightsLayout::kOSpatialIOGroupI4O4 &&
         weights.desc.output_group_size == dst_slices && supported_type;
}

ConvWaveMatrixApple CreateConvWaveMatrixApple(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr) {
  ABSL_CHECK_EQ(attr.groups, 1);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_shape = attr.GetWeightsShape();
  conv_params.x_kernel_is_1 = IsConvKernelXis1(attr);
  conv_params.y_kernel_is_1 = IsConvKernelYis1(attr);
  conv_params.has_bias = !attr.bias.empty();
  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc);
  result.AddWeights(GetFloatWeights(attr));
  if (conv_params.has_bias) {
    TensorDescriptor bias_tensor_desc = CreateConstantLinearTensorDescriptor(
        gpu_info, DataType::kFloat16, attr.bias);
    result.args_.AddObject("biases", std::make_unique<TensorDescriptor>(
                                         std::move(bias_tensor_desc)));
  }
  if (!conv_params.x_kernel_is_1) {
    AddXKernelParams(attr, &result);
  }
  if (!conv_params.y_kernel_is_1) {
    AddYKernelParams(attr, &result);
  }
  return result;
}

ConvWaveMatrixApple CreateConvWaveMatrixAppleExternalWeights(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr,
    const TensorDescriptor* bias, const TensorDescriptor* src_exp,
    bool different_weights_for_height,
    const ConvRuntimeCheckDesc& runtime_check) {
  ABSL_CHECK_EQ(attr.groups, 1);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_shape = attr.GetWeightsShape();
  conv_params.x_kernel_is_1 = IsConvKernelXis1(attr);
  conv_params.y_kernel_is_1 = IsConvKernelYis1(attr);
  conv_params.different_weights_for_height = different_weights_for_height;
  if (different_weights_for_height) {
    conv_params.x_kernel_is_1 = true;
    conv_params.y_kernel_is_1 = true;
  }
  conv_params.has_bias = bias != nullptr;
  conv_params.softmax_input_activation = src_exp != nullptr;
  conv_params.runtime_check = runtime_check;
  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc);

  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  result.AddSrcBuffer("weights", buffer_desc);
  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }
  if (src_exp) {
    result.AddSrcTensor("src_exp", *src_exp);
  }
  AddRuntimeParams(runtime_check, conv_params.softmax_input_activation,
                   &result);
  if (!conv_params.x_kernel_is_1) {
    AddXKernelParams(attr, &result);
  }
  if (!conv_params.y_kernel_is_1) {
    AddYKernelParams(attr, &result);
  }
  return result;
}

ConvWaveMatrixApple CreateConvWaveMatrixAppleExternalWeights(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const ExternalWeights& weights,
    const TensorDescriptor* bias, const TensorDescriptor* src_exp,
    bool different_weights_for_height,
    const ConvRuntimeCheckDesc& runtime_check, const BHWC* dst_shape) {
  ABSL_CHECK_EQ(weights.shape.w, 1);
  ABSL_CHECK(weights.desc.layout == WeightsLayout::kOSpatialIOGroupI4O4);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_desc = weights.desc;
  conv_params.scale_zp_shape = weights.scale_zp_shape;
  conv_params.has_zero_point =
      weights.zero_point != nullptr || weights.scalar_zero_point.has_value();
  conv_params.has_scalar_scale =
      weights.scale == nullptr && weights.scalar_scale.has_value();
  conv_params.has_scalar_zero_point =
      weights.zero_point == nullptr && weights.scalar_zero_point.has_value();
  conv_params.src_group_slices =
      weights.scale_zp_shape.i > 0
          ? DivideRoundUp(weights.shape.i, 4) / weights.scale_zp_shape.i
          : 0;
  conv_params.weights_data_type = DataType::kFloat16;
  conv_params.x_kernel_is_1 = true;
  conv_params.y_kernel_is_1 = true;
  conv_params.different_weights_for_height = different_weights_for_height;
  conv_params.has_bias = bias != nullptr;
  conv_params.softmax_input_activation = src_exp != nullptr;
  conv_params.weights_shape = weights.shape;
  conv_params.runtime_check = runtime_check;

  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc,
                             dst_shape);

  BufferDescriptor buffer_desc;
  if (SizeInBitsOf(weights.desc.type) >= 16) {
    buffer_desc.element_type = weights.desc.type;
    buffer_desc.element_size = 16;
  } else {
    buffer_desc.element_type = DataType::kUint32;
    buffer_desc.element_size = SizeInBitsOf(weights.desc.type) / 2;
  }
  buffer_desc.memory_type = MemoryType::kGlobal;
  result.AddSrcBuffer("weights", buffer_desc);

  fc::AddWeightsScaleZeroPointArguments(weights, &result);

  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }
  if (src_exp) {
    result.AddSrcTensor("src_exp", *src_exp);
  }
  AddRuntimeParams(runtime_check, conv_params.softmax_input_activation,
                   &result);
  return result;
}

ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc,
    const Tensor<OHWI, DataType::kInt8>& weights) {
  ABSL_CHECK_EQ(weights.shape.w, 1);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_data_type = DataType::kInt8;
  conv_params.weights_shape = weights.shape;
  conv_params.x_kernel_is_1 = true;
  conv_params.y_kernel_is_1 = true;
  conv_params.different_weights_for_height = weights.shape.h != 1;
  conv_params.has_bias = false;
  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc);
  result.AddWeights(weights);
  return result;
}

ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const OHWI& weights_shape) {
  ABSL_CHECK_EQ(weights_shape.w, 1);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_data_type = DataType::kInt8;
  conv_params.weights_shape = weights_shape;
  conv_params.x_kernel_is_1 = true;
  conv_params.y_kernel_is_1 = true;
  conv_params.different_weights_for_height = weights_shape.h != 1;
  conv_params.has_bias = false;
  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc);

  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  result.AddSrcBuffer("weights", buffer_desc);
  return result;
}

ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const ExternalWeights& weights) {
  ABSL_CHECK_EQ(weights.shape.w, 1);
  ABSL_CHECK(weights.desc.layout == WeightsLayout::kOSpatialIOGroupI4O4);
  ABSL_CHECK(weights.desc.type == DataType::kUint8 ||
             weights.desc.type == DataType::kUint4 ||
             weights.desc.type == DataType::kUint2 ||
             weights.desc.type == DataType::kInt8)
      << "Unsupported INT8 external weights type: "
      << ToString(weights.desc.type);
  ConvWaveMatrixApple::ConvParams conv_params;
  conv_params.weights_desc = weights.desc;
  conv_params.weights_data_type = DataType::kInt8;
  conv_params.weights_shape = weights.shape;
  conv_params.x_kernel_is_1 = true;
  conv_params.y_kernel_is_1 = true;
  conv_params.different_weights_for_height = weights.shape.h != 1;
  conv_params.has_bias = false;
  ConvWaveMatrixApple result(gpu_info, conv_params, src_desc, dst_desc);

  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kUint32;
  buffer_desc.element_size = SizeInBitsOf(weights.desc.type) / 2;
  buffer_desc.memory_type = MemoryType::kGlobal;
  result.AddSrcBuffer("weights", buffer_desc);
  return result;
}

}  // namespace ml_drift
