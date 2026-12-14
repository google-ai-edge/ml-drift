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

#include "ml_drift/common/kernels/conv_wave_matrix_mali_f16.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/task/work_group_picking.h"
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

bool UseSubgroupShuffleWrite(
    const GpuInfo& gpu_info,
    const ConvWaveMatrixMaliF16::KernelParams& kernel_params,
    const TensorDescriptor& src_desc, const TensorDescriptor& dst_desc) {
  if (!gpu_info.IsApiOpenCl() || !gpu_info.IsCL30OrHigher() ||
      !gpu_info.SupportsExtension("cl_khr_subgroup_shuffle") ||
      kernel_params.x_block_size % 2 != 0) {
    return false;
  }
  if (dst_desc.GetStorageType() == TensorStorageType::kBuffer) {
    return true;
  }
  const uint64_t total_bytes =
      src_desc.GetMemorySizeInBytes() + dst_desc.GetMemorySizeInBytes();
  // When texture shapes are known, enable coalesced writes only when src + dst
  // exceeds Mali-G2 L2 (~4 MB); smaller textures benefit from L2 write-allocate
  // rather than full-line write-no-allocate.
  return total_bytes == 0 || total_bytes > (4ULL << 20);
}

std::string GetCode(const GpuInfo& gpu_info,
                    const ConvWaveMatrixMaliF16::ConvParams& conv_params,
                    const ConvWaveMatrixMaliF16::KernelParams& kernel_params,
                    const TensorDescriptor& src_desc) {
  const bool has_batch = src_desc.HasAxis(Axis::kBatch);
  auto GetGlobalID = [&](int id) {
    int3 wg_order = kernel_params.slices_first ? int3(1, 0, 2) : int3(0, 1, 2);
    int3 launch_remap;
    launch_remap[wg_order.x] = 0;
    launch_remap[wg_order.y] = 1;
    launch_remap[wg_order.z] = 2;
    const std::string sid = std::to_string(id);
    if (wg_order[id] == id) {
      return "ucl::GetGlobalId<" + sid + ">()";
    } else {
      return "(ucl::GetGroupId<" + std::to_string(launch_remap[id]) +
             ">() * ucl::GetGroupSize<" + sid + ">() + ucl::GetLocalId<" + sid +
             ">())";
    }
  };
  std::string c = R"(
half4 arm_simd16_mmul8x4x8(half2 a, half2 b, half4 acc) {
  acc.xy = arm_matrix_multiply_af0(a, b, acc.xy);
  acc.zw = arm_matrix_multiply_af1(a, b, acc.zw);
  return acc;
}

MAIN_FUNCTION($0) {
  // WG must be [M*16, N, K]
)";
  c += "  int subgroup_id = " + GetGlobalID(0) + " / 16;\n";
  c += "  int subgroup_local_id = " + GetGlobalID(0) + " % 16;\n";
  c += "  int slices_sub_id = subgroup_local_id % 2;\n";
  c += "  int x_sub_id = subgroup_local_id / 2;\n";
  c += "  int subgroup_base_x = subgroup_id * " +
       std::to_string(kernel_params.x_block_size * 8) + ";\n";
  c += "  int subgroup_dst_s_base = " + GetGlobalID(1) + ";\n";
  c += "  int dst_y = " + GetGlobalID(2) + ";\n";
  if (conv_params.runtime_check.packed_groups.has_value()) {
    ABSL_CHECK(!has_batch);
    // Axis::kBatch should not be used here.
    c += "  int w_batch_id = dst_y;\n";
    c += "  dst_y = 0;\n";
    c += "  int w_group_size = args.params.Read(args.packed_params_offset + "
         "w_batch_id);\n";
    c += "  int w_group_offset = args.params.Read(args.packed_params_offset + "
         "w_batch_id + " +
         std::to_string(conv_params.runtime_check.packed_groups->num_groups) +
         ");\n";
    c += "  if (subgroup_base_x >= w_group_size) return;\n";
    c += "  subgroup_base_x += w_group_offset;\n";
  }
  const std::string dst_xb_size =
      has_batch ? "args.dst.Width() * args.dst.Batch()" : "args.dst.Width()";
  c += "  if (subgroup_base_x >= " + dst_xb_size +
       " || dst_y >= args.dst.Height()) {\n";
  c += "    return;\n";
  c += "  }\n";
  std::string dst_end_slice = "args.dst.Slices()";
  if (conv_params.runtime_check.dst_end_ch_index.has_value()) {
    c += "  int dst_end_slice_runtime = " +
         conv_params.runtime_check.GetRuntimeEndSlice(
             "args.params.Read(args.dst_end_ch_index)", "args.dst.Slices()") +
         ";\n";
    dst_end_slice = "dst_end_slice_runtime";
  }
  std::string weights_offset = "subgroup_dst_s_base";
  if (conv_params.different_weights_for_height) {
    if (conv_params.runtime_check.packed_groups.has_value()) {
      weights_offset =
          "(subgroup_dst_s_base * " +
          std::to_string(conv_params.runtime_check.packed_groups->num_groups) +
          " + w_batch_id)";
    } else {
      weights_offset = "(subgroup_dst_s_base * args.src.Height() + dst_y)";
    }
  }
  weights_offset += " * 4 * ((args.src.Slices() + 1) & ~1)";
  weights_offset += " * " + std::to_string(kernel_params.s_block_size * 4);
  if (!conv_params.x_kernel_is_1) {
    weights_offset += " * args.kernel_size_x";
  }
  if (!conv_params.y_kernel_is_1) {
    weights_offset += " * args.kernel_size_y";
  }
  c += "  __global half8* w_base = (__global half8*)(args.weights.GetPtr() + " +
       weights_offset + ");\n";
  c += "  subgroup_dst_s_base *= " +
       std::to_string(kernel_params.s_block_size * 4) + ";\n";
  c += "  if (subgroup_dst_s_base >= " + dst_end_slice + ") return;\n";
  for (int s = 0; s < kernel_params.s_block_size; s++) {
    for (int x = 0; x < kernel_params.x_block_size; x++) {
      std::string patch = R"(
  half4 r_w$0_s$1 = (half4)(0.0f);
  half4 r_w$0_s$2 = (half4)(0.0f);
)";
      c += absl::Substitute(patch, x, s * 2 + 0, s * 2 + 1);
    }
  }
  if (!conv_params.y_kernel_is_1) {
    c += "  for (int ky = 0; ky < args.kernel_size_y; ++ky) {\n";
    c += "  int src_y = ky * args.dilation_y + dst_y * args.stride_y + "
         "args.padding_y;\n";
    if (!src_desc.SupportsZeroClamp(Axis::kHeight, gpu_info)) {
      c += "  bool in_y = src_y >= 0 && src_y < args.src.Height();\n";
      if (!src_desc.CanReadOutOfBorder(Axis::kHeight, gpu_info)) {
        c += "  src_y = clamp(src_y, 0, args.src.Height() - 1);\n";
      }
    }
  } else {
    c += "  int src_y = min(dst_y, args.src.Height() - 1);\n";
  }
  if (!conv_params.x_kernel_is_1) {
    c += "  for (int kx = 0; kx < args.kernel_size_x; ++kx) {\n";
  }
  for (int x = 0; x < kernel_params.x_block_size; x++) {
    std::string p;
    if (has_batch) {
      p += "  int dst_xb$0 = subgroup_base_x + x_sub_id + $1;\n";
      p += "  int dst_x$0 = dst_xb$0 / args.src.Batch();\n";
      p += "  int src_b$0 = dst_xb$0 % args.src.Batch();\n";
    } else {
      p += "  int dst_x$0 = subgroup_base_x + x_sub_id + $1;\n";
    }
    if (conv_params.x_kernel_is_1) {
      p += "  int src_x$0 = min(dst_x$0, args.src.Width() - 1);\n";
    } else {
      p += "  int src_x$0 = kx * args.dilation_x + dst_x" + std::to_string(x) +
           " * args.stride_x + args.padding_x;\n";
      if (!src_desc.SupportsZeroClamp(Axis::kWidth, gpu_info)) {
        p += "  bool in_x$0 = src_x$0 >= 0 && src_x$0 < args.src.Width();\n";
        if (!src_desc.CanReadOutOfBorder(Axis::kWidth, gpu_info)) {
          p += "  src_x$0 = clamp(src_x$0, 0, args.src.Width() - 1);\n";
        }
      }
    }
    c += absl::Substitute(p, x, x * 8);
  }
  if (conv_params.softmax_input_activation) {
    for (int x = 0; x < kernel_params.x_block_size; x++) {
      std::string coords = "src_x$0, src_y, 0";
      if (has_batch) {
        coords += ", src_b$0";
      }
      c += absl::Substitute(
          "  half2 exp_val$0 = args.src_exp.Read(" + coords + ").xy;\n", x);
    }
  }
  std::string src_end_slice = "args.src.Slices()";
  if (conv_params.runtime_check.src_end_ch_index.has_value()) {
    c += "  int src_slices_dynamic = " +
         conv_params.runtime_check.GetRuntimeEndSlice(
             "args.params.Read(args.src_end_ch_index)", "args.src.Slices()") +
         ";\n";
    src_end_slice = "src_slices_dynamic";
  }
  c += "  for (int src_s = 0; src_s < " + src_end_slice + "; src_s += 2) {\n";
  const int src_slices = DivideRoundUp(conv_params.weights_shape.i, 4);
  std::string src_slice = "src_s + slices_sub_id";
  if (src_slices % 2 != 0) {
    src_slice = "min(" + src_slice + ", args.src.Slices() - 1)";
  }
  for (int x = 0; x < kernel_params.x_block_size; x++) {
    std::string patch;
    std::string coords = "src_x$0, src_y, $1";
    if (has_batch) {
      coords += ", src_b$0";
    }
    patch += "    half4 s$0 = args.src.Read(" + coords + ");\n";
    std::string check;
    if (!conv_params.x_kernel_is_1 &&
        !src_desc.SupportsZeroClamp(Axis::kWidth, gpu_info)) {
      check += "in_x" + std::to_string(x);
    }
    if (!conv_params.y_kernel_is_1 &&
        !src_desc.SupportsZeroClamp(Axis::kHeight, gpu_info)) {
      if (!check.empty()) {
        check += " && ";
      }
      check += "in_y";
    }
    if (!check.empty()) {
      patch += "    s$0 *= ucl::Convert<half>(" + check + ");\n";
    }
    if (conv_params.softmax_input_activation) {
      patch += "    s$0 = ucl::Exp<half4>(s$0 - exp_val$0.y) * exp_val$0.x;\n";
    }
    c += absl::Substitute(patch, x, src_slice);
  }
  for (int s = 0; s < kernel_params.s_block_size; s++) {
    c += R"(
    {
    half8 W = w_base[subgroup_local_id];
    w_base += 16;
)";
    for (int x = 0; x < kernel_params.x_block_size; x++) {
      std::string patch = R"(
    r_w$0_s$1 = arm_simd16_mmul8x4x8(s$0.xy, W.s01, r_w$0_s$1);
    r_w$0_s$1 = arm_simd16_mmul8x4x8(s$0.zw, W.s23, r_w$0_s$1);
    r_w$0_s$2 = arm_simd16_mmul8x4x8(s$0.xy, W.s45, r_w$0_s$2);
    r_w$0_s$2 = arm_simd16_mmul8x4x8(s$0.zw, W.s67, r_w$0_s$2);
)";
      c += absl::Substitute(patch, x, s * 2 + 0, s * 2 + 1);
    }
    c += "    }\n";
  }
  c += "  }\n";
  if (!conv_params.x_kernel_is_1) {
    c += "  }\n";
  }
  if (!conv_params.y_kernel_is_1) {
    c += "  }\n";
  }
  const std::string dst_x_bound =
      conv_params.runtime_check.packed_groups.has_value()
          ? "w_group_offset + w_group_size"
          : dst_xb_size;
  if (kernel_params.use_subgroup_shuffle_write) {
    // Transpose the wave-matrix output layout (4 slices x 4 stride-2 x-pairs
    // per write) into 16 contiguous x pixels on a single uniform slice row per
    // write using a 2-step subgroup XOR butterfly (xor 1, then xor 2).
    // Shuffles run unconditionally before bounds checks to stay
    // subgroup-uniform.
    c += R"(
  int lane_b0 = subgroup_local_id & 1;
  int lane_b1 = (subgroup_local_id >> 1) & 1;
  int x_coalesced_offset = ((subgroup_local_id >> 2) * 2 + lane_b0) + lane_b1 * 8;
  int dst_s_final = 0;
)";
    for (int x = 0; x < kernel_params.x_block_size; x += 2) {
      c += "  {\n";
      c += "    int dst_xb_final = subgroup_base_x + " + std::to_string(x * 8) +
           " + x_coalesced_offset;\n";
      c += "    bool in_x = dst_xb_final < " + dst_x_bound + ";\n";
      if (has_batch) {
        c += "    int dst_x = dst_xb_final / args.dst.Batch();\n";
        c += "    int dst_b = dst_xb_final % args.dst.Batch();\n";
      }
      for (int s = 0; s < kernel_params.s_block_size; s++) {
        std::string patch = R"(
    {
      ulong u00 = as_ulong((half4)(r_w$0_s$2.x, r_w$0_s$2.y, r_w$0_s$3.x, r_w$0_s$3.y));
      ulong u01 = as_ulong((half4)(r_w$0_s$2.z, r_w$0_s$2.w, r_w$0_s$3.z, r_w$0_s$3.w));
      ulong u10 = as_ulong((half4)(r_w$1_s$2.x, r_w$1_s$2.y, r_w$1_s$3.x, r_w$1_s$3.y));
      ulong u11 = as_ulong((half4)(r_w$1_s$2.z, r_w$1_s$2.w, r_w$1_s$3.z, r_w$1_s$3.w));
      ulong t0 = sub_group_shuffle_xor(lane_b0 ? u00 : u01, 1u);
      ulong a0_even_s = lane_b0 ? t0 : u00;
      ulong a0_odd_s = lane_b0 ? u01 : t0;
      ulong t1 = sub_group_shuffle_xor(lane_b0 ? u10 : u11, 1u);
      ulong a1_even_s = lane_b0 ? t1 : u10;
      ulong a1_odd_s = lane_b0 ? u11 : t1;
      ulong te = sub_group_shuffle_xor(lane_b1 ? a0_even_s : a1_even_s, 2u);
      ulong to = sub_group_shuffle_xor(lane_b1 ? a0_odd_s : a1_odd_s, 2u);
      half4 v0 = as_half4(lane_b1 ? te : a0_even_s);
      half4 v1 = as_half4(lane_b1 ? to : a0_odd_s);
      half4 v2 = as_half4(lane_b1 ? a1_even_s : te);
      half4 v3 = as_half4(lane_b1 ? a1_odd_s : to);
)";
        c += absl::Substitute(patch, x, x + 1, s * 2 + 0, s * 2 + 1);
        for (int s_off = 0; s_off < 4; ++s_off) {
          c += "      dst_s_final = subgroup_dst_s_base + " +
               std::to_string(s * 4 + s_off) + ";\n";
          c += "      if (dst_s_final < args.dst.Slices()) {\n";
          if (conv_params.has_bias) {
            c += "        half4 bias_val = args.biases.Read(dst_s_final);\n";
          }
          c += "        if (in_x) {\n";
          c += "          half4 R = v" + std::to_string(s_off) + ";\n";
          if (conv_params.has_bias) {
            c += "          R += bias_val;\n";
          }
          if (has_batch) {
            c += "          args.dst.Write(R, dst_x, dst_y, dst_s_final, "
                 "dst_b);\n";
          } else {
            c += "          args.dst.Write(R, dst_xb_final, dst_y, "
                 "dst_s_final);\n";
          }
          c += "        }\n";
          c += "      }\n";
        }
        c += "    }\n";
      }
      c += "  }\n";
    }
  } else {
    c += R"(
  int DST_S = subgroup_dst_s_base + subgroup_local_id % 4;
  int dst_s_final = 0;
)";
    c += "  int DST_X = subgroup_base_x + x_sub_id / 2 * 2;\n";

    auto write_result = [](bool has_batch) {
      std::string c;
      if (has_batch) {
        c += "      int dst_x = dst_xb_final / args.dst.Batch();\n";
        c += "      int dst_b = dst_xb_final % args.dst.Batch();\n";
        c += "      args.dst.Write(R, dst_x, dst_y, dst_s_final, dst_b);\n";
      } else {
        c += "      args.dst.Write(R, dst_xb_final, dst_y, dst_s_final);\n";
      }
      return c;
    };

    for (int s = 0; s < kernel_params.s_block_size; s++) {
      c += "  dst_s_final = DST_S + " + std::to_string(s * 4) + ";\n";
      c += "  if (dst_s_final < args.dst.Slices()) {\n";
      if (conv_params.has_bias) {
        c += "    half4 bias_val = args.biases.Read(dst_s_final);\n";
      }
      c += "    int dst_xb_final;\n";
      for (int x = 0; x < kernel_params.x_block_size; x++) {
        std::string patch = R"(
    dst_xb_final = DST_X + $0 * 8 + 0;
    if (dst_xb_final < $3) {
      half4 R = (half4)(r_w$0_s$1.x, r_w$0_s$1.y, r_w$0_s$2.x, r_w$0_s$2.y);
)";
        if (conv_params.has_bias) {
          patch += "      R += bias_val;\n";
        }
        patch += write_result(has_batch);
        patch += R"(    }
    dst_xb_final = DST_X + $0 * 8 + 1;
    if (dst_xb_final < $3) {
      half4 R = (half4)(r_w$0_s$1.z, r_w$0_s$1.w, r_w$0_s$2.z, r_w$0_s$2.w);
)";
        if (conv_params.has_bias) {
          patch += "      R += bias_val;\n";
        }
        patch += write_result(has_batch);
        patch += "    }\n";
        c += absl::Substitute(patch, x, s * 2 + 0, s * 2 + 1, dst_x_bound);
      }
      c += "  }\n";
    }
  }
  c += "}\n";
  return c;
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

ConvWaveMatrixMaliF16::ConvWaveMatrixMaliF16(const GpuInfo& gpu_info,
                                             const ConvParams& conv_params,
                                             const TensorDescriptor& src_desc,
                                             const TensorDescriptor& dst_desc)
    : conv_params_(conv_params) {
  ABSL_CHECK_EQ(src_desc.HasAxis(Axis::kBatch), dst_desc.HasAxis(Axis::kBatch));
  kernel_params_.x_block_size = 2;
  kernel_params_.s_block_size = conv_params.weights_shape.o <= 16 ? 1 : 2;
  kernel_params_.slices_first = false;
  kernel_params_.use_subgroup_shuffle_write =
      UseSubgroupShuffleWrite(gpu_info, kernel_params_, src_desc, dst_desc);
  work_group_size_ = int3(16, 1, 1);
  code_ = GetCode(gpu_info, conv_params_, kernel_params_, src_desc);
  work_group_launch_order_ =
      kernel_params_.slices_first ? int3(1, 0, 2) : int3(0, 1, 2);
  compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  if (kernel_params_.use_subgroup_shuffle_write) {
    compiler_options_.push_back(CompilerOptions::kCl30);
  }

  AddSrcTensor("src", src_desc);
  AddDstTensor("dst", dst_desc);
}

std::vector<int3> ConvWaveMatrixMaliF16::GetPossibleKernelWorkGroups(
    TuningType tuning_type, const GpuInfo& gpu_info,
    const KernelInfo& kernel_info) const {
  if (conv_params_.runtime_check.HasValues()) {
    tuning_type = TuningType::kFast;
  }
  switch (tuning_type) {
    case TuningType::kExhaustive:
      // faster tuning vs GetWorkGroupsXMultipleOf
      return GetCompactWorkGroupsXMultipleOf(
          /*multiplier=*/16, gpu_info, kernel_info, grid_size_,
          /*min_total_size=*/32, /*max_total_size=*/256,
          /*max_wg_size=*/int3(256, 8, 16));
    case TuningType::kFast:
    default:
      return {{32, 2, 1}};
  }
}

int3 ConvWaveMatrixMaliF16::GetGridSize() const {
  int dst_width = dst_[0]->Width() * dst_[0]->Batch();
  int dst_height = dst_[0]->Height();
  if (conv_params_.runtime_check.packed_groups.has_value()) {
    dst_width = conv_params_.runtime_check.packed_groups->max_group_size;
    dst_height = conv_params_.runtime_check.packed_groups->num_groups;
  }
  int x_tiles = DivideRoundUp(dst_width, 8 * kernel_params_.x_block_size);
  const int grid_x = x_tiles * /*wave_size=*/16;
  const int grid_y =
      DivideRoundUp(dst_[0]->Slices(), 4 * kernel_params_.s_block_size);
  const int grid_z = dst_height;
  return int3(grid_x, grid_y, grid_z);
}

void ConvWaveMatrixMaliF16::AddWeights(
    const Tensor<OHWI, DataType::kFloat32>& weights) {
  const WeightsDescription weights_desc = GetWeightsDescription();
  const int elements_count =
      GetTotalElementsCountForLayout(weights_desc, weights.shape);
  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kFloat16;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  buffer_desc.size = elements_count * SizeOf(weights_desc.type);
  buffer_desc.data.resize(buffer_desc.size);
  RearrangeWeights(weights, weights_desc, absl::MakeSpan(buffer_desc.data));
  args_.AddObject("weights",
                  std::make_unique<BufferDescriptor>(std::move(buffer_desc)));
}

bool SupportsConvWaveMatrixMaliF16(const GpuInfo& gpu_info) {
  if (!gpu_info.SupportsExtension("cl_arm_matrix_multiply")) {
    return false;
  }
  if (!gpu_info.mali_info.IsMaliG2()) {
    return false;
  }
  return true;
}

ConvWaveMatrixMaliF16 CreateConvWaveMatrixMaliF16(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr) {
  ConvWaveMatrixMaliF16::ConvParams conv_params;
  conv_params.weights_shape = attr.GetWeightsShape();
  conv_params.x_kernel_is_1 = IsConvKernelXis1(attr);
  conv_params.y_kernel_is_1 = IsConvKernelYis1(attr);
  conv_params.has_bias = !attr.bias.empty();
  ConvWaveMatrixMaliF16 result =
      ConvWaveMatrixMaliF16(gpu_info, conv_params, src_desc, dst_desc);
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

ConvWaveMatrixMaliF16 CreateConvWaveMatrixMaliF16ExternalWeights(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr,
    const TensorDescriptor* bias, const TensorDescriptor* src_exp,
    bool different_weights_for_height,
    const ConvRuntimeCheckDesc& runtime_check) {
  ConvWaveMatrixMaliF16::ConvParams conv_params;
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
  ConvWaveMatrixMaliF16 result =
      ConvWaveMatrixMaliF16(gpu_info, conv_params, src_desc, dst_desc);
  BufferDescriptor buffer_desc;
  buffer_desc.element_type = DataType::kFloat16;
  buffer_desc.element_size = 4;
  buffer_desc.memory_type = MemoryType::kGlobal;
  result.AddSrcBuffer("weights", buffer_desc);
  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }
  if (src_exp) {
    result.AddSrcTensor("src_exp", *src_exp);
  }
  bool has_runtime_check = false;
  if (runtime_check.src_end_ch_index.has_value()) {
    result.args_.AddInt("src_end_ch_index", *runtime_check.src_end_ch_index);
    has_runtime_check = true;
  }
  if (runtime_check.dst_end_ch_index.has_value()) {
    result.args_.AddInt("dst_end_ch_index", *runtime_check.dst_end_ch_index);
    has_runtime_check = true;
  }
  if (runtime_check.packed_groups.has_value()) {
    result.args_.AddInt("packed_params_offset",
                        runtime_check.packed_groups->params_offset);
    has_runtime_check = true;
  }
  if (has_runtime_check) {
    BufferDescriptor params_desc;
    params_desc.element_type = DataType::kInt32;
    params_desc.element_size = 1;
    params_desc.memory_type = MemoryType::kConstant;
    result.AddSrcBuffer("params", params_desc);
  }
  if (!conv_params.x_kernel_is_1) {
    AddXKernelParams(attr, &result);
  }
  if (!conv_params.y_kernel_is_1) {
    AddYKernelParams(attr, &result);
  }
  return result;
}

}  // namespace ml_drift
