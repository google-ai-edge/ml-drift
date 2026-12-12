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

#include "ml_drift/common/kernels/fully_connected.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernels/fully_connected_util.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/util.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {

namespace {
inline bool UseBufferForWeights(const GpuInfo& gpu_info,
                                const OHWI& weights_shape) {
  if (gpu_info.IsAdreno() || gpu_info.IsAMD() || gpu_info.IsMali() ||
      gpu_info.IsBroadcom() || gpu_info.IsApple() || gpu_info.IsApiWebGpu()) {
    return true;
  }
  if (gpu_info.IsIntel() && gpu_info.IsApiOpenCl()) {
    return true;
  }
  WeightsDescription texture_weights_desc;
  texture_weights_desc.layout =
      WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4;
  texture_weights_desc.output_group_size = 1;
  const uint2 tex_size = Get2dResourceSize(texture_weights_desc, weights_shape);
  const bool can_use_textures = gpu_info.SupportsImages() &&
                                tex_size.x <= gpu_info.GetMaxImage2DWidth() &&
                                tex_size.y <= gpu_info.GetMaxImage2DHeight();
  return !can_use_textures;
}

inline bool UseBufferForIntWeights(const GpuInfo& gpu_info, int int_bit_size,
                                   const OHWI& weights_shape,
                                   bool prefer_textures) {
  if (gpu_info.IsIntel() && gpu_info.IsApiOpenCl()) {
    return true;
  }
  if (int_bit_size == 2 && gpu_info.IsApiOpenCl() && gpu_info.IsMali()) {
    return true;
  }
  WeightsDescription weights_desc;
  weights_desc.type = DataType::kUint8;
  weights_desc.layout = WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  weights_desc.output_group_size = DivideRoundUp(weights_shape.o, 4);
  uint2 tex_size = Get2dResourceSize(weights_desc, weights_shape);
  tex_size.x /= 4;  // because we store 4 uint2/4/8 as one uint8/16/32
  const bool can_use_textures = gpu_info.SupportsImages() &&
                                tex_size.x <= gpu_info.GetMaxImage2DWidth() &&
                                tex_size.y <= gpu_info.GetMaxImage2DHeight();
  const bool is_textures_on_adreno_recommended =
      gpu_info.IsAdreno() &&
      gpu_info.adreno_info.adreno_gpu != AdrenoGpu::kAdreno740 &&
      gpu_info.adreno_info.adreno_gpu != AdrenoGpu::kAdreno750 &&
      !(gpu_info.adreno_info.generation >= AdrenoInfo::Generation::kGen8);
  const bool is_textures_recommended =
      (gpu_info.IsApiWebGpu() && prefer_textures) ||
      (!gpu_info.IsApiWebGpu() &&
       (is_textures_on_adreno_recommended || gpu_info.IsAMD() ||
        gpu_info.IsMali() || gpu_info.IsBroadcom() || gpu_info.IsIntel() ||
        gpu_info.IsPowerVR() || gpu_info.IsMaleoon()));
  return !(can_use_textures && is_textures_recommended);
}

// Rebalances initial (x_size, y_size) workgroup dimensions by trading factors
// of 2 within wg_total_size to respect input reduction bounds (max_y_size),
// output slice bounds (dst_slices), coalescing floor (min_x_size), and
// workgroup occupancy target (target_wgs).
// Intended to be called as the final step of GetWorkGroupSize after selecting
// device-specific initial dimensions.
int3 RebalanceWorkGroupSize(int x_size, int y_size, int wg_total_size,
                            int max_y_size, int dst_slices, int total_task_size,
                            int target_wgs, int min_x_size = 1) {
  while (y_size > max_y_size && y_size > 1 && x_size < dst_slices) {
    y_size /= 2;
    x_size *= 2;
  }
  const int effective_min_x = dst_slices >= min_x_size ? min_x_size : 1;
  while ((x_size > dst_slices ||
          (total_task_size / x_size < target_wgs &&
           x_size / 2 >= effective_min_x && y_size * 2 <= max_y_size)) &&
         x_size > 1 && y_size * 2 <= wg_total_size) {
    x_size /= 2;
    y_size *= 2;
  }
  while (x_size < effective_min_x && y_size > 1) {
    x_size *= 2;
    y_size /= 2;
  }
  return int3(x_size, y_size, 1);
}

int GetSpatialGroupsCount(const BHWC& dst_shape, const BHWC& block_size,
                          bool batched_weights) {
  const int b_groups = DivideRoundUp(dst_shape.b, block_size.b);
  const int w_groups = DivideRoundUp(dst_shape.w, block_size.w);
  // if batched_weights, H mapped to dim2, see w_batch_size in GetGridSize
  const int h_groups =
      batched_weights ? 1 : DivideRoundUp(dst_shape.h, block_size.h);
  return b_groups * h_groups * w_groups;
}

bool HasSpatialGroups(const BHWC* dst_shape_ptr, const BHWC& block_size,
                      bool batched_weights) {
  if (!dst_shape_ptr) {
    return false;
  }
  return block_size.b < dst_shape_ptr->b || block_size.w < dst_shape_ptr->w ||
         (!batched_weights && block_size.h < dst_shape_ptr->h);
}

int3 GetWorkGroupSize(const FullyConnected::ConvParams& params,
                      const GpuInfo& gpu_info, const OHWI& weights_shape,
                      const WeightsDescription& weights_desc) {
  const bool is_quantized = fc::IsQuantized(params.weights_type);
  const bool is_block_quantized =
      fc::IsBlockQuantized(params.weights_type, params.scale_zp_shape);
  const int dst_slices = DivideRoundUp(weights_shape.o, 4);
  const int src_slices = DivideRoundUp(weights_shape.i, 4);
  // For block-quantized weights, the outer reduction loop iterates over
  // scale_zp_shape.i groups rather than src_slices.
  int max_y_size =
      is_block_quantized
          ? params.scale_zp_shape.i
          : (is_quantized ? src_slices : DivideRoundUp(src_slices, 4));
  if (params.split_k > 1) {
    max_y_size = std::max(1, DivideRoundUp(max_y_size, params.split_k));
  }
  int groups_count = 1;
  if (params.runtime_check.packed_groups.has_value()) {
    const int w_groups =
        DivideRoundUp(params.runtime_check.packed_groups->max_group_size,
                      params.block_size.w);
    groups_count = w_groups * params.runtime_check.packed_groups->num_groups;
  } else if (params.batched_weights) {
    groups_count =
        params.runtime_batch_ids ? params.runtime_batch_ids : weights_shape.h;
  }
  if (params.spatial_groups && params.dst_shape.has_value()) {
    groups_count *= GetSpatialGroupsCount(*params.dst_shape, params.block_size,
                                          params.batched_weights);
  }
  if (params.split_k > 1) {
    groups_count *= params.split_k;
  }
  const int total_task_size = dst_slices * groups_count;
  if (gpu_info.IsApple() && gpu_info.IsApiMetal()) {
    const int cu_count = gpu_info.GetComputeUnitsCount();
    double task_size_per_cu = static_cast<double>(total_task_size) / cu_count;
    float multiplier = 1.0;
    if (SizeInBitsOf(params.weights_type) <= 8) {
      multiplier = 16.0 / SizeInBitsOf(params.weights_type);
    }
    int x_size = 1;
    int y_size = 1;
    if (task_size_per_cu <= 2 * multiplier) {
      y_size = 128;
    } else if (task_size_per_cu <= 4 * multiplier) {
      y_size = 64;
    } else if (task_size_per_cu <= 8 * multiplier) {
      y_size = 32;
    } else if (task_size_per_cu <= 16 * multiplier) {
      y_size = 16;
    } else if (task_size_per_cu <= 32 * multiplier) {
      y_size = 8;
    } else if (task_size_per_cu <= 64 * multiplier) {
      y_size = 4;
    } else if (task_size_per_cu <= 128 * multiplier) {
      y_size = 2;
    } else {
      y_size = 1;
    }
    if (dst_slices >= 1024 * 16) {
      y_size = 1;
    }
    int wg_total_size = cu_count >= 16 ? 256 : 128;
    y_size = std::min(y_size, wg_total_size);
    x_size = wg_total_size / y_size;
    return RebalanceWorkGroupSize(x_size, y_size, wg_total_size, max_y_size,
                                  dst_slices, total_task_size, cu_count);
  }
  if (gpu_info.IsIntel() && gpu_info.IsApiOpenCl()) {
    const int cu_count = gpu_info.GetComputeUnitsCount();
    double task_size_per_cu = static_cast<double>(total_task_size) / cu_count;
    float multiplier = 1.0;
    if (SizeInBitsOf(params.weights_type) <= 8) {
      multiplier = 16.0 / SizeInBitsOf(params.weights_type);
    }
    int x_size = 1;
    int y_size = 1;
    if (task_size_per_cu <= 1 * multiplier) {
      y_size = 64;
    } else if (task_size_per_cu <= 2 * multiplier) {
      y_size = 32;
    } else if (task_size_per_cu <= 4 * multiplier) {
      y_size = 16;
    } else if (task_size_per_cu <= 8 * multiplier) {
      y_size = 8;
    } else if (task_size_per_cu <= 16 * multiplier) {
      y_size = 4;
    } else if (task_size_per_cu <= 32 * multiplier) {
      y_size = 2;
    } else {
      y_size = 2;
    }
    int wg_total_size = cu_count >= 64 ? 256 : 128;
    y_size = std::min(y_size, wg_total_size);
    x_size = wg_total_size / y_size;
    return RebalanceWorkGroupSize(x_size, y_size, wg_total_size, max_y_size,
                                  dst_slices, total_task_size, cu_count);
  }
  const int block_spatial =
      params.block_size.b * params.block_size.w * params.block_size.h;
  int wg_total_size = 32;
  float y_size_multiplier = 1;
  if (gpu_info.IsMobileGpu()) {
    // Default mobile baseline: 64 work items per work group.
    wg_total_size = 64;
    if (gpu_info.IsMali() && gpu_info.mali_info.gpu_version == MaliGpu::kG925) {
      wg_total_size = 128;
      y_size_multiplier = 2;
    } else if (gpu_info.IsPowerVR()) {
      wg_total_size = 128;
    } else if (gpu_info.IsApple()) {
      const int cu_count = gpu_info.GetComputeUnitsCount();
      if (cu_count >= 24) {
        wg_total_size = 256;
        y_size_multiplier = 4;
      } else if (cu_count >= 12) {
        wg_total_size = 128;
        y_size_multiplier = 2;
      }
    } else if (gpu_info.IsAdreno()) {
      if (!gpu_info.adreno_info.IsAdreno3xx() &&
          !gpu_info.adreno_info.IsAdreno4xx() &&
          !gpu_info.adreno_info.IsAdreno5xx()) {
        wg_total_size = 128;
      }
      if (is_quantized &&
          gpu_info.adreno_info.generation >= AdrenoInfo::Generation::kGen7) {
        wg_total_size = 256;
      }
      if (gpu_info.adreno_info.IsLowEnd()) {
        wg_total_size = std::min(wg_total_size, 32);
      }
    }
  } else if (gpu_info.IsDesktopGpu()) {
    // Default desktop baseline: 128 work items per work group.
    wg_total_size = 128;
    const int cu_count = gpu_info.GetComputeUnitsCount();
    if (gpu_info.IsApple() && cu_count < 12) {
      wg_total_size = 64;
    }
    if (gpu_info.IsIntel()) {
      y_size_multiplier = block_spatial > 1 ? 2 : 4;
    } else if (cu_count >= (gpu_info.IsApple() ? 24 : 32)) {
      if (!gpu_info.IsAMD()) {
        wg_total_size = 256;
      }
      y_size_multiplier = 4;
    } else if (cu_count >= (gpu_info.IsApple() ? 12 : 16)) {
      y_size_multiplier = 2;
    }
  } else if (is_quantized && gpu_info.IsApiWebGpu() &&
             gpu_info.GetMaxWorkGroupTotalSize() >= 128) {
    if (gpu_info.GetMaxWorkGroupTotalSize() >= 512 &&
        gpu_info.webgpu_info.max_compute_workgroup_storage_size >= 32768) {
      wg_total_size = 256;
      y_size_multiplier = 4;
    } else {
      wg_total_size = 128;
      y_size_multiplier = 2;
    }
  }
  int y_size = 8;
  if (is_quantized) {
    if (params.weights_type == DataType::kInt2) {
      y_size = 32;
    } else {
      if (gpu_info.IsPowerVR() && params.weights_type == DataType::kInt4) {
        y_size = 32;
      } else {
        y_size = 16;
      }
    }
  }
  if (dst_slices >= 512 ||
      (total_task_size >= 512 && dst_slices >= src_slices)) {
    if (is_quantized) {
      if (params.weights_type == DataType::kInt4 ||
          params.weights_type == DataType::kInt2) {
        y_size = 16;
      } else {
        y_size = 8;
      }
    } else {
      y_size = 4;
    }
  }
  if (dst_slices >= 768) {
    y_size = is_quantized ? 8 : 4;
  }
  if (dst_slices >= 1024) {
    y_size = is_quantized ? 4 : 2;
  }
  if (dst_slices >= 1024 * 2) {
    if (is_quantized) {
      if (params.weights_type == DataType::kInt4 ||
          params.weights_type == DataType::kInt2) {
        y_size = 4;
      } else {
        y_size = 2;
      }
    } else {
      y_size = 1;
    }
  }
  if (dst_slices >= 1024 * 4) {
    y_size = std::min(2, y_size);
    if (is_quantized && params.weights_type == DataType::kInt2) {
      y_size = 4;
    }
  }
  if (dst_slices >= 1024 * 8) {
    y_size = 1;
  }
  y_size *= y_size_multiplier;
  int x_size = wg_total_size / y_size;
  if (total_task_size <= 64 && x_size >= 8) {
    if (is_quantized) {
      x_size /= 2;
      y_size *= 2;
    } else {
      x_size = 2;
      y_size = std::min(32, wg_total_size / x_size);
    }
  }
  if (total_task_size <= 64 && gpu_info.IsApple()) {
    x_size = 1;
    y_size = 64;
  }
  int min_x_size = 1;
  int target_wgs = gpu_info.GetComputeUnitsCount();
  if (!gpu_info.IsMobileGpu() && weights_desc.IsLinearLayout() &&
      is_quantized && block_spatial == 1) {
    // In kOSpatialIOGroupI4O4, adjacent tid.x threads read contiguous weight
    // elements (8B per uint2 for INT4, 16B per uint4 for INT8). Keep x_size
    // wide enough for 32-byte DRAM sector coalescing while targeting multi-wave
    // occupancy (with a conservative floor when cu_count is unknown/masked).
    if (params.weights_type == DataType::kInt4 ||
        params.weights_type == DataType::kInt8 ||
        (params.weights_type == DataType::kInt2 && params.split_k > 1)) {
      if (params.split_k > 1) {
        // Split-K already provides multi-wave occupancy; keep x_size wide
        // enough for a full 128-byte cache line per warp (16 for INT4/INT2,
        // 8 for INT8/16B).
        const int bytes_per_thread = 16 * SizeInBitsOf(params.weights_type) / 8;
        const int coalesce_x = std::clamp(128 / bytes_per_thread, 8, 16);
        min_x_size = dst_slices >= coalesce_x ? coalesce_x : 4;
      } else {
        min_x_size = dst_slices >= 512 ? 8 : 4;
      }
    }
    if (fc::GetFixedSubgroupSizeForShuffleDown(gpu_info) > 1) {
      target_wgs = std::max(gpu_info.GetComputeUnitsCount() * 4, 256);
    }
  }
  return RebalanceWorkGroupSize(x_size, y_size, wg_total_size, max_y_size,
                                dst_slices, total_task_size, target_wgs,
                                min_x_size);
}
}  // namespace

FullyConnected::FullyConnected(const TensorDescriptor& src,
                               const TensorDescriptor& dst,
                               CalculationsPrecision precision,
                               const GpuInfo& gpu_info,
                               const OHWI& weights_shape,
                               const WeightsDescription& weights_desc,
                               const ConvParams& conv_params) {
  conv_params_ = conv_params;
  precision_ = precision;
  weights_shape_ = weights_shape;
  weights_desc_ = weights_desc;
  AddSrcTensor("src_tensor", src);
  AddDstTensor("dst_tensor", dst);
  args_.AddInt("o_group_size", weights_desc.GetOutputGroupSize());
  const int dst_slices = DivideRoundUp(weights_shape.o, 4);
  args_.AddInt("o_groups",
               DivideRoundUp(dst_slices, weights_desc.GetOutputGroupSize()));
  if (conv_params.scale_zp_shape.i != 1) {
    const int src_slices = DivideRoundUp(weights_shape.i, 4);
    const int src_groups = conv_params.scale_zp_shape.i;
    args_.AddInt("src_groups", src_groups);
    args_.AddInt("src_group_size", src_slices / src_groups);
  }

  if (conv_params.spatial_groups) {
    args_.AddInt("groups_count_b");
    args_.AddInt("groups_count_x");
    args_.AddInt("groups_count_y");
  }

  work_group_size_ =
      conv_params_.wg_size.x != 0
          ? conv_params_.wg_size
          : GetWorkGroupSize(conv_params_, gpu_info, weights_shape,
                             weights_desc);
  wg_reduction_ = work_group_size_.y != 1;
  const int scale_zp_group_size =
      DivideRoundUp(weights_shape.i / conv_params.scale_zp_shape.i, 4);
  code_ = GetFullyConnectedKernelCode(src, dst, precision, gpu_info,
                                      weights_desc, scale_zp_group_size);
  if (gpu_info.IsMali()) {
    compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsAdreno()) {
    compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (precision == CalculationsPrecision::kF16 && gpu_info.IsIntel()) {
    compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsMaleoon()) {
    compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsPowerVR()) {
    compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (src.GetDataType() == DataType::kInt8) {
    if (gpu_info.SupportsExtension("cl_qcom_dot_product8")) {
      compiler_options_.push_back(CompilerOptions::kCl20);
    } else if (gpu_info.SupportsExtension("cl_khr_integer_dot_product")) {
      compiler_options_.push_back(CompilerOptions::kCl30);
    }
  }
}

std::string GetRingedOAddresses() {
  std::string c;
  // kOSpatialIOGroupO4I4 -> kBIOI4
  c += R"(
    int src_offset = src_s * ring_size;
    int a0 = src_offset + o0;
    int a1 = src_offset + o1;
    int a2 = src_offset + o2;
    int a3 = src_offset + o3;
)";
  return c;
}

std::string GetRingedIAddresses() {
  std::string c;
  // kOSpatialIOGroupI4O4 -> kBIOI4O4
  c += R"(
    int i0 = (src_s * 4 + ring_i_offset) % ring_size;
    int i1 = i0 + 1;
    int i2 = i0 + 2;
    int i3 = i0 + 3;
    i1 = i1 >= ring_size ? i1 - ring_size : i1;
    i2 = i2 >= ring_size ? i2 - ring_size : i2;
    i3 = i3 >= ring_size ? i3 - ring_size : i3;
    int a0 = (i0 >> 2) * dst_stride + (i0 & 3) + ring_i_base;
    int a1 = (i1 >> 2) * dst_stride + (i1 & 3) + ring_i_base;
    int a2 = (i2 >> 2) * dst_stride + (i2 & 3) + ring_i_base;
    int a3 = (i3 >> 2) * dst_stride + (i3 & 3) + ring_i_base;
)";
  return c;
}

// We are reading ringed weights as 4 vec4 elements with individual addresses.
std::string ReadRingedWeightsAsFloat(
    const FullyConnected::ConvParams& conv_params,
    const WeightsDescription& weights_desc) {
  std::string c;
  if (conv_params.runtime_check.ring_o_offset_index.has_value()) {
    c += GetRingedOAddresses();
  } else if (conv_params.runtime_check.ring_i_offset_index.has_value()) {
    c += GetRingedIAddresses();
  }
  if (conv_params.weights_type == DataType::kInt8) {
    c += R"(
    uint4 w;
    w.x = args.weights.Read(a0);
    w.y = args.weights.Read(a1);
    w.z = args.weights.Read(a2);
    w.w = args.weights.Read(a3);
    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);
  )";
  } else {
    c += R"(
    w0 = args.weights.Read(a0);
    w1 = args.weights.Read(a1);
    w2 = args.weights.Read(a2);
    w3 = args.weights.Read(a3);
  )";
  }
  return c;
}

std::string ReadWeightsAsFloat(const FullyConnected::ConvParams& conv_params,
                               const WeightsDescription& weights_desc) {
  if (conv_params.runtime_check.ring_o_offset_index.has_value() ||
      conv_params.runtime_check.ring_i_offset_index.has_value()) {
    return ReadRingedWeightsAsFloat(conv_params, weights_desc);
  }
  std::string c;
  if (weights_desc.layout == WeightsLayout::kUnknown) {
    const std::string h_coord =
        conv_params.batched_weights ? "w_batch_id" : "0";
    c += "    w0 = args.weights.Read<SType>(0, " + h_coord +
         ", src_s, dst_s * 4 + 0);\n";
    c += "    w1 = args.weights.Read<SType>(0, " + h_coord +
         ", src_s, dst_s * 4 + 1);\n";
    c += "    w2 = args.weights.Read<SType>(0, " + h_coord +
         ", src_s, dst_s * 4 + 2);\n";
    c += "    w3 = args.weights.Read<SType>(0, " + h_coord +
         ", src_s, dst_s * 4 + 3);\n";
  } else if (weights_desc.IsLinearLayout()) {
    c += "    int linear_i4o4 = src_s * args.dst_tensor.Slices() + dst_s;\n";
    if (conv_params.batched_weights) {
      c += "    linear_i4o4 += w_batch_id * args.src_tensor.Slices() * "
           "args.dst_tensor.Slices();\n";
    }
    if (conv_params.sparse_2x4) {
      c += "    uint weights = args.weights.Read(linear_i4o4);\n";
      c += "    uint indexes = args.weights_indices.ReadAsU16(linear_i4o4);\n";
      c += "    ucl::U32Sparse2x4ToU4x16AsVec4x4<SType>(weights, indexes, "
           "w0, w1, w2, w3);\n";
    } else if (fc::IsQuantized(conv_params.weights_type)) {
      if (conv_params.weights_type == DataType::kInt2) {
        c += "    uint w = args.weights.Read(linear_i4o4);\n";
        c += "    ucl::U32x1ToU2x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      } else if (conv_params.weights_type == DataType::kInt4) {
        c += "    uint2 w = args.weights.Read(linear_i4o4);\n";
        c += "    ucl::U32x2ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      } else {
        c += "    uint4 w = args.weights.Read(linear_i4o4);\n";
        c += "    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      }
    } else {
      c += "    args.weights.ReadVec16AsVec4x4(w0, w1, w2, w3, "
           "linear_i4o4);\n";
    }
  } else {
    std::string x_c = "dst_s";
    std::string y_c = "src_s";
    if (conv_params.batched_weights) {
      y_c = "w_batch_id * args.src_tensor.Slices() + src_s";
    }
    if (weights_desc.layout ==
        WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4) {
      c += "    w0 = args.weights0.Read<SType>(" + x_c + ", " + y_c + ");\n";
      c += "    w1 = args.weights1.Read<SType>(" + x_c + ", " + y_c + ");\n";
      c += "    w2 = args.weights2.Read<SType>(" + x_c + ", " + y_c + ");\n";
      c += "    w3 = args.weights3.Read<SType>(" + x_c + ", " + y_c + ");\n";
    } else if (conv_params.weights_type == DataType::kInt8) {
      c += "    uint4 w = args.weights.Read(" + x_c + ", " + y_c + ");\n";
      c += "    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else if (conv_params.weights_type == DataType::kInt4) {
      c += "    ushort4 w = args.weights.Read(" + x_c + ", " + y_c + ");\n";
      c += "    ucl::U16x4ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else if (conv_params.weights_type == DataType::kInt2) {
      c += "    uchar4 w = args.weights.Read(" + x_c + ", " + y_c + ");\n";
      c += "    ucl::U8x4ToU2x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    }
  }
  return c;
}

std::string ReadWeightsAs4Uint8x4(const FullyConnected::ConvParams& conv_params,
                                  const WeightsDescription& weights_desc) {
  std::string c;
  std::string coords_2d;
  if (weights_desc.IsLinearLayout()) {
    c += "    int linear_i4o4 = src_s * args.dst_tensor.Slices() + dst_s;\n";
    if (conv_params.batched_weights) {
      c += "    linear_i4o4 += w_batch_id * args.src_tensor.Slices() * "
           "args.dst_tensor.Slices();\n";
    }
  } else {
    std::string x_c = "dst_s";
    std::string y_c = "src_s";
    if (conv_params.batched_weights) {
      y_c = "w_batch_id * args.src_tensor.Slices() + src_s";
    }
    coords_2d = x_c + ", " + y_c;
  }
  if (fc::IsQuantized(conv_params.weights_type)) {
    if (conv_params.weights_type == DataType::kInt2) {
      if (weights_desc.IsLinearLayout()) {
        c += "    uint w = args.weights.Read(linear_i4o4);\n";
      } else {
        c += "    uchar4 wt = args.weights.Read(" + coords_2d + ");\n";
        c += "    uint w = ucl::Reinterpret<uchar4, uint>(wt);\n";
      }
      c += "    w0 = w & 50529027u;\n";
      c += "    w1 = (w >> 2u) & 50529027u;\n";
      c += "    w2 = (w >> 4u) & 50529027u;\n";
      c += "    w3 = (w >> 6u) & 50529027u;\n";
    } else if (conv_params.weights_type == DataType::kInt4) {
      if (weights_desc.IsLinearLayout()) {
        c += "    uint2 w = args.weights.Read(linear_i4o4);\n";
      } else {
        c += "    ushort4 wt = args.weights.Read(" + coords_2d + ");\n";
        c += "    uint2 w = ucl::Reinterpret<ushort4, uint2>(wt);\n";
      }
      c += R"(
  uint t = (w.y ^ (w.x >> 16u)) & 0x0000FFFFu;

  uint t0 = w.x ^ (t << 16u);
  uint t1 = w.y ^ t;

  t = (t1 ^ (t0 >> 8u)) & 0x00FF00FFu;
  t1 ^= t;
  t0 ^= (t << 8u);

  w0 = t0 & 0x0F0F0F0Fu;
  w1 = (t0 >> 4u) & 0x0F0F0F0Fu;
  w2 = t1 & 0x0F0F0F0Fu;
  w3 = (t1 >> 4u) & 0x0F0F0F0Fu;
)";
    } else if (conv_params.weights_type == DataType::kInt8) {
      if (weights_desc.IsLinearLayout()) {
        c += "    uint4 w = args.weights.Read(linear_i4o4);\n";
      } else {
        c += "    uint4 w = args.weights.Read(" + coords_2d + ");\n";
      }
      c += R"(
  uint t = (w.z ^ (w.x >> 16u)) & 0x0000FFFFu;
  w2 = w.z ^ t;
  w0 = w.x ^ (t << 16u);

  t = (w.w ^ (w.y >> 16u)) & 0x0000FFFFu;
  w3 = w.w ^ t;
  w1 = w.y ^ (t << 16u);

  t = (w1 ^ (w0 >> 8u)) & 0x00FF00FFu;
  w1 ^= t;
  w0 ^= (t << 8u);

  t = (w3 ^ (w2 >> 8u)) & 0x00FF00FFu;
  w3 ^= t;
  w2 ^= (t << 8u);
)";
    }
  }
  return c;
}

std::string FullyConnected::GetFullyConnectedKernelCode(
    const TensorDescriptor& src, const TensorDescriptor& dst,
    CalculationsPrecision precision, const GpuInfo& gpu_info,
    const WeightsDescription& weights_desc, int scale_zp_group_size) {
  const int block_spatial = conv_params_.block_size.b *
                            conv_params_.block_size.w *
                            conv_params_.block_size.h;
  const bool int8_math = src.GetDataType() == DataType::kInt8;
  const bool is_quantized = fc::IsQuantized(conv_params_.weights_type);

  const int wave_size =
      wg_reduction_ && is_quantized && !int8_math
          ? fc::GetFixedSubgroupSizeForShuffleDown(gpu_info)
          : 0;
  const int wg_total_size = work_group_size_.x * work_group_size_.y;
  const bool use_subgroup_reduce =
      wave_size > 1 && (wave_size & (wave_size - 1)) == 0 &&
      work_group_size_.x < wave_size &&
      (work_group_size_.x & (work_group_size_.x - 1)) == 0 &&
      (wg_total_size & (wg_total_size - 1)) == 0 &&
      (wave_size % work_group_size_.x) == 0 &&
      (wg_total_size % wave_size) == 0;

  std::string c;
  if (use_subgroup_reduce) {
    if (gpu_info.IsApiWebGpu()) {
      c += "enable subgroups;\n";
    } else if (gpu_info.IsApiOpenCl()) {
      c += "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
      c += "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle_relative : enable\n";
      if (gpu_info.SupportsExtension("cl_khr_subgroup_extended_types")) {
        c += "#pragma OPENCL EXTENSION cl_khr_subgroup_extended_types : enable\n";
      }
    }
  }
  if (int8_math) {
    if (gpu_info.SupportsExtension("cl_qcom_dot_product8")) {
      c += "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n";
    } else if (gpu_info.SupportsExtension("cl_khr_integer_dot_product")) {
      c += "#pragma OPENCL EXTENSION "
           "cl_khr_integer_dot_product : enable\n";
    }
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (use_subgroup_reduce) {
    c += "  int sg_linear_tid = ucl::GetSubGroupId() * " +
         std::to_string(wave_size) + " + ucl::GetSubGroupLocalId();\n";
    c += "  int2 tid;\n";
    c += "  tid.x = sg_linear_tid % WG_SIZE_X;\n";
    c += "  tid.y = sg_linear_tid / WG_SIZE_X;\n";
    c += "  int dst_s = ucl::GetGroupId<0>() * WG_SIZE_X + tid.x;\n";
  } else {
    c += "  int dst_s = ucl::GetGlobalId<0>();\n";
  }
  c += fc::GetActiveDstSlices(conv_params_.runtime_check);
  if (wg_reduction_) {
    // We require uniform execution for the entire workgroup since we use a
    // memory barrier below.
    c += "  int dst_s_wg_offset = ucl::GetGroupId<0>() * "
         "ucl::GetGroupSize<0>();\n";
    c += "  if (dst_s_wg_offset >= dst_end_slice) return;\n";
  } else {
    c += "  if (dst_s >= dst_end_slice) return;\n";
  }
  if (conv_params_.batched_weights) {
    c += fc::GetWeightsBatchId(conv_params_.runtime_batch_ids);
  }
  if (conv_params_.split_k > 1) {
    c += "  int split_id = ucl::GetGroupId<2>();\n";
  }
  if (conv_params_.spatial_groups) {
    c += "  int spatial_groups = ucl::GetGroupId<1>();\n";
    if (src.HasAxis(Axis::kBatch)) {
      c += "  int dst_b = spatial_groups % args.groups_count_b;\n";
      c += "  spatial_groups /= args.groups_count_b;\n";
    } else {
      c += "  int dst_b = 0;\n";
    }
    if (conv_params_.batched_weights) {
      // Initializing dst_h in GetWeightsBatchId from dim2
      c += "  int dst_w = spatial_groups;\n";
    } else {
      c += "  int dst_w = spatial_groups % args.groups_count_x;\n";
      c += "  int dst_h = spatial_groups / args.groups_count_x;\n";
      c += "  dst_h *= " + std::to_string(conv_params_.block_size.h) + ";\n";
    }
    c += "  dst_b *= " + std::to_string(conv_params_.block_size.b) + ";\n";
    c += "  dst_w *= " + std::to_string(conv_params_.block_size.w) + ";\n";
  }
  if (conv_params_.runtime_check.ring_o_offset_index.has_value()) {
    c += fc::GetRingOOffset(conv_params_.runtime_check);
    c += "  ring_o_offset = ((ring_o_offset % ring_size) + ring_size) % "
         "ring_size;\n";
    c += "  int o0 = (dst_s * 4 + ring_o_offset) % ring_size;\n";
    c += "  int o1 = o0 + 1;\n";
    c += "  int o2 = o0 + 2;\n";
    c += "  int o3 = o0 + 3;\n";
    c += "  o1 = o1 >= ring_size ? o1 - ring_size : o1;\n";
    c += "  o2 = o2 >= ring_size ? o2 - ring_size : o2;\n";
    c += "  o3 = o3 >= ring_size ? o3 - ring_size : o3;\n";
    if (conv_params_.batched_weights) {
      c += "  int ring_batch_offset = w_batch_id * ring_size * "
           "args.src_tensor.Slices();\n";
      c += "  o0 += ring_batch_offset;\n";
      c += "  o1 += ring_batch_offset;\n";
      c += "  o2 += ring_batch_offset;\n";
      c += "  o3 += ring_batch_offset;\n";
    }
  }
  if (conv_params_.runtime_check.ring_i_offset_index.has_value()) {
    c += fc::GetRingIOffset(conv_params_.runtime_check);
    c += "  ring_i_offset = ((ring_i_offset % ring_size) + ring_size) % "
         "ring_size;\n";
    c += "  int dst_stride = args.dst_tensor.Slices() * 4;\n";
    c += "  int ring_i_base = dst_s * 4;\n";
    if (conv_params_.batched_weights) {
      c += "  ring_i_base += w_batch_id * ring_size * "
           "args.dst_tensor.Slices();\n";
    }
  }
  if (conv_params_.runtime_check.packed_groups.has_value()) {
    c += fc::GetPackedGroupsParams(conv_params_.runtime_check, /*dim_id=*/1,
                                   conv_params_.block_size.w);
  }
  const CalculationsPrecision accum_precision =
      (is_quantized && !int8_math &&
       precision == CalculationsPrecision::kF16)
          ? CalculationsPrecision::kF32F16
          : precision;
  DataType acc_type = accum_precision == CalculationsPrecision::kF16
                          ? DataType::kFloat16
                          : DataType::kFloat32;
  if (src.GetDataType() == DataType::kInt8) {
    acc_type = DataType::kInt32;
  }
  const std::string zero_value = GetZeroValue(acc_type);
  for (int sp_id = 0; sp_id < block_spatial; ++sp_id) {
    const std::string r_name = "r_sp" + std::to_string(sp_id);
    c += "  AccType " + r_name + " = ucl::Init<AccType>(" + zero_value + ");\n";
    if (int8_math) {
      c += "  int " + r_name + "_sum = 0;\n";
    }
  }
  if (conv_params_.softmax_input_activation) {
    for (int i = 0; i < block_spatial; ++i) {
      const int3 bhw = fc::GetBlockSpatialCoords(i, conv_params_.block_size);
      std::string b_coord = std::to_string(bhw.x);
      std::string x_coord = std::to_string(bhw.z);
      std::string y_coord = std::to_string(bhw.y);
      if (conv_params_.batched_weights) {
        y_coord = "dst_h";
        if (conv_params_.runtime_batch_ids) {
          y_coord = "0";
        }
      }
      if (conv_params_.spatial_groups) {
        if (src.HasAxis(Axis::kBatch)) {
          b_coord = "min(dst_b + " + b_coord + ", args.src_exp.Batch() - 1)";
        }
        x_coord = "min(dst_w + " + x_coord + ", args.src_exp.Width() - 1)";
        if (!conv_params_.batched_weights) {
          y_coord = "min(dst_h + " + y_coord + ", args.src_exp.Height() - 1)";
        }
      }
      c += "  SType2 exp_val" + std::to_string(i) + " = args.src_exp.Read(" +
           x_coord + ", " + y_coord + ", 0, " + b_coord + ").xy;\n";
    }
  }
  std::string src_end_slices = "args.src_tensor.Slices()";
  if (conv_params_.runtime_check.src_end_ch_index.has_value()) {
    c += "  int src_end_ch = min(args.params.Read(args.src_end_ch_index), "
         "args.src_tensor.Channels());\n";
    c += "  int src_end_slices = (src_end_ch + 3) / 4;\n";
    src_end_slices = "src_end_slices";
  }
  if (wg_reduction_) {
    if (!use_subgroup_reduce) {
      c += "  int2 tid;\n";
      c += "  tid.x = ucl::GetLocalId<0>();\n";
      c += "  tid.y = ucl::GetLocalId<1>();\n";
    }
    c += "  if (dst_s < args.dst_tensor.Slices()) {\n";
  }
  const bool is_block_quantized = fc::IsBlockQuantized(
      conv_params_.weights_type, conv_params_.scale_zp_shape);
  // Defer scale/bias application until the end of each quantization group
  // (once per group instead of once per src_s slice). Restricted to sub-byte
  // weights (kInt4/kInt2) with FP32 accumulation to avoid FP16 range overflow
  // and offset cancellation.
  const bool late_weights_scaling =
      is_block_quantized && block_spatial == 1 && !int8_math &&
      accum_precision != CalculationsPrecision::kF16 &&
      (conv_params_.weights_type == DataType::kInt4 ||
       conv_params_.weights_type == DataType::kInt2);
  const std::string o_slice = "dst_s";
  if (is_quantized && !int8_math) {
    c += "  Type w_scale;\n";
    if (!late_weights_scaling) {
      c += "  Type w_bias;\n";
    }
    if (is_block_quantized) {
      // block-wise quantization handled later
    } else if (fc::IsLinearQuantized(conv_params_.weights_type,
                                     conv_params_.scale_zp_shape)) {
      c += fc::ReadScaleZeroPointLinear(o_slice, conv_params_.scale_zp_shape,
                                        conv_params_.has_zero_point,
                                        conv_params_.weights_type);
    } else if (fc::IsScalarQuantized(conv_params_.weights_type,
                                     conv_params_.scale_zp_shape)) {
      c += fc::ReadScaleZeroPointScalar(
          conv_params_.has_zero_point, conv_params_.weights_type,
          conv_params_.has_scalar_scale, conv_params_.has_scalar_zero_point);
    }
  }
  const std::string start_slice = wg_reduction_ ? "tid.y" : "0";
  const std::string slice_stride = wg_reduction_ ? "WG_SIZE_Y" : "1";
  if (is_block_quantized) {
    if (conv_params_.split_k > 1) {
      const std::string split_k_str = std::to_string(conv_params_.split_k);
      c += "  int k_start = (split_id * args.src_groups) / " + split_k_str +
           ";\n";
      c += "  int k_end = ((split_id + 1) * args.src_groups) / " + split_k_str +
           ";\n";
      c += "  for (int src_group_id = k_start + " + start_slice +
           "; src_group_id < k_end; src_group_id += " + slice_stride + ") {\n";
    } else {
      c += "  for (int src_group_id = " + start_slice +
           "; src_group_id < args.src_groups; src_group_id += " + slice_stride +
           ") {\n";
    }
    if (late_weights_scaling) {
      c += fc::ReadScaleOffsetBlock(o_slice, conv_params_.scale_zp_shape,
                                    conv_params_.has_zero_point,
                                    conv_params_.weights_type);
      c += "    AccType rl = ucl::Init<AccType>(0.0f);\n";
    } else {
      c += fc::ReadScaleZeroPointBlock(o_slice, conv_params_.scale_zp_shape,
                                       conv_params_.has_zero_point,
                                       conv_params_.weights_type);
    }
    c += "  for (int src_sub_id = 0; src_sub_id < args.src_group_size; "
         "src_sub_id += 1) {\n";
    c += "    int src_s = src_group_id * args.src_group_size + src_sub_id;\n";
  } else {
    if (conv_params_.split_k > 1) {
      const std::string split_k_str = std::to_string(conv_params_.split_k);
      c += "  int k_start = (split_id * " + src_end_slices + ") / " +
           split_k_str + ";\n";
      c += "  int k_end = ((split_id + 1) * " + src_end_slices + ") / " +
           split_k_str + ";\n";
      c += "  for (int src_s = k_start + " + start_slice +
           "; src_s < k_end; src_s += " + slice_stride + ") {\n";
    } else {
      c += "  for (int src_s = " + start_slice + "; src_s < " + src_end_slices +
           "; src_s += " + slice_stride + ") {\n";
    }
  }
  for (int i = 0; i < block_spatial; ++i) {
    const int3 bhw = fc::GetBlockSpatialCoords(i, conv_params_.block_size);
    const std::string val_name = "v" + std::to_string(i);
    std::string b_coord = std::to_string(bhw.x);
    std::string x_coord = std::to_string(bhw.z);
    std::string y_coord = std::to_string(bhw.y);
    if (conv_params_.batched_weights) {
      y_coord = "dst_h";
      if (conv_params_.runtime_batch_ids) {
        y_coord = "min(dst_h, args.src_tensor.Height() - 1)";
      }
    }
    if (conv_params_.runtime_check.packed_groups.has_value()) {
      x_coord = "dst_w + " + x_coord;
      if (!src.CanReadOutOfBorder(Axis::kWidth, gpu_info)) {
        x_coord = "min(" + x_coord + ", args.src_tensor.Width() - 1)";
      }
      y_coord = "0";
    }
    if (conv_params_.spatial_groups) {
      if (src.HasAxis(Axis::kBatch)) {
        b_coord = "min(dst_b + " + b_coord + ", args.src_tensor.Batch() - 1)";
      }
      x_coord = "min(dst_w + " + x_coord + ", args.src_tensor.Width() - 1)";
      if (!conv_params_.batched_weights) {
        y_coord = "min(dst_h + " + y_coord + ", args.src_tensor.Height() - 1)";
      }
    }
    const std::string read_expression = "args.src_tensor.Read(" + x_coord +
                                        ", " + y_coord + ", src_s, " + b_coord +
                                        ")";
    if (int8_math) {
      c += "    uint " + val_name + ";\n";
      c += "    { char4 t = " + read_expression + "; " + val_name +
           " = ucl::Reinterpret<char4, uint>(t);}\n";
    } else {
      c += "    Type " + val_name + " = " + read_expression + ";\n";
    }
    if (conv_params_.softmax_input_activation) {
      const std::string id = std::to_string(i);
      c += "  " + val_name + " = ucl::Exp<Type>(" + val_name + " - exp_val" +
           id + ".y) * exp_val" + id + ".x;\n";
      if (conv_params_.runtime_check.src_end_ch_index.has_value() &&
          conv_params_.runtime_check.softmax_mask_value.has_value()) {
        args_.AddFloat("softmax_mask_value",
                       *conv_params_.runtime_check.softmax_mask_value,
                       dst.GetDataType());
        c += "  if (src_s >= src_end_slices - 1) {\n";
        c += "    if (src_s * 4 + 0 >= src_end_ch) " + val_name +
             ".x = args.softmax_mask_value;\n";
        c += "    if (src_s * 4 + 1 >= src_end_ch) " + val_name +
             ".y = args.softmax_mask_value;\n";
        c += "    if (src_s * 4 + 2 >= src_end_ch) " + val_name +
             ".z = args.softmax_mask_value;\n";
        c += "    if (src_s * 4 + 3 >= src_end_ch) " + val_name +
             ".w = args.softmax_mask_value;\n";
        c += "  }\n";
      }
    }
  }

  if (!int8_math) {
    c += "    Type w0, w1, w2, w3;\n";
    c += ReadWeightsAsFloat(conv_params_, weights_desc);
    const bool isI4O4 = weights_desc.IsI4O4() || conv_params_.sparse_2x4;
    const bool use_fma = fc::UseFMA(gpu_info);
    if (is_quantized && !late_weights_scaling) {
      const std::string w_scale = "w_scale";
      const std::string w_bias = "w_bias";
      c += fc::WeightsScaleAddBias(w_scale, w_bias, isI4O4, use_fma);
    }
    for (int i = 0; i < block_spatial; ++i) {
      const std::string src_name = "v" + std::to_string(i);
      if (late_weights_scaling) {
        c += fc::AccumulateCenteredFloat("rl", src_name, "w_offset",
                                         accum_precision, isI4O4,
                                         conv_params_.has_zero_point, use_fma);
      } else {
        const std::string r_name = "r_sp" + std::to_string(i);
        c += fc::AccumulateFloat(r_name, src_name, accum_precision, isI4O4,
                                 use_fma, /*widen_operands=*/is_quantized);
      }
    }
  } else {
    c += "    uint w0, w1, w2, w3;\n";
    c += ReadWeightsAs4Uint8x4(conv_params_, weights_desc);
    for (int i = 0; i < block_spatial; ++i) {
      const std::string acc_name = "r_sp" + std::to_string(i);
      const std::string src_name = "v" + std::to_string(i);
      c += fc::AccumulateUint(acc_name, src_name, gpu_info);
    }
  }
  if (gpu_info.IsApple() && gpu_info.IsApiMetal() &&
      gpu_info.apple_info.IsMSeries() && is_quantized) {
    // In some cases, on Metal with Apple GPUs, kernel with big dst channels
    // size shows unexpected slowdown. This workaround helps to restore
    // performance.
    const int dst_slices = DivideRoundUp(conv_params_.scale_zp_shape.o, 4);
    if (dst_slices >= 1024 * 16 && dst_slices % work_group_size_.x == 0 &&
        work_group_size_.y == 1) {
      c += "    ucl::SyncThreads<WorkGroup, None>();\n";
    }
  }
  if (is_block_quantized) {
    c += "  } // end for block loop\n";
    if (late_weights_scaling) {
      const bool use_fma = fc::UseFMA(gpu_info);
      const std::string scale_expr =
          accum_precision == CalculationsPrecision::kF32F16
              ? "ucl::Convert<AccType>(w_scale)"
              : "w_scale";
      if (use_fma) {
        c += "    r_sp0 = fma(rl, " + scale_expr + ", r_sp0);\n";
      } else {
        c += "    r_sp0 += rl * " + scale_expr + ";\n";
      }
    }
  }
  c += "  } // end for loop\n";
  if (int8_math) {
    for (int i = 0; i < block_spatial; ++i) {
      const std::string r_name = "r_sp" + std::to_string(i);
      c += fc::AdjustUintSum(r_name, conv_params_.weights_type);
    }
  }
  if (wg_reduction_) {
    c += "  } // end if condition\n";
    if (use_subgroup_reduce) {
      c += fc::GetSubgroupReductionCode(gpu_info, accum_precision,
                                        block_spatial, work_group_size_,
                                        wave_size);
    } else {
      const int local_batch_size = fc::GetLocalBatchSize(
          gpu_info, accum_precision, block_spatial, work_group_size_);
      c += "  __local AccType temp";
      if (local_batch_size != 1) {
        c += "[" + std::to_string(local_batch_size) + "]";
      }
      c += "[" + std::to_string(work_group_size_.x * work_group_size_.y) +
           "];\n";

      const int upload_groups = DivideRoundUp(block_spatial, local_batch_size);
      for (int group = 0; group < upload_groups; ++group) {
        const int first = group * local_batch_size;
        const int last =
            std::min(block_spatial - 1, first + local_batch_size - 1);
        c += fc::GetReductionCode(first, last, local_batch_size, "tid.x",
                                  "tid.y", "WG_SIZE_Y", "temp");
        if (group != upload_groups - 1) {
          c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
        }
      }
    }
    c += "  if (dst_s >= dst_end_slice) return;\n";
    c += "  if (tid.y != 0) return;\n";
  }
  if (conv_params_.split_k > 1) {
    c += "  args.dst_tensor::type res_value = "
         "ucl::Convert<args.dst_tensor::type>(r_sp0);\n";
    c += "  args.dst_tensor.Write(res_value, split_id, 0, dst_s, 0);\n";
  } else {
    c += fc::GenerateDstWrite(conv_params_.block_size,
                              conv_params_.runtime_check, conv_params_.has_bias,
                              conv_params_.batched_weights,
                              conv_params_.runtime_batch_ids,
                              conv_params_.spatial_groups,
                              /*widen_bias_add=*/!int8_math &&
                                  acc_type == DataType::kFloat32);
  }
  c += "}\n";

  const DataType io_type = int8_math ? dst.GetDataType() : src.GetDataType();
  absl::StrReplaceAll({{"SType", ToUclDataType(io_type, 1)},
                       {"Type", ToUclDataType(io_type, 4)},
                       {"AccSType", ToUclDataType(acc_type, 1)},
                       {"AccType", ToUclDataType(acc_type, 4)},
                       {"WG_SIZE_X", std::to_string(work_group_size_.x)},
                       {"WG_SIZE_Y", std::to_string(work_group_size_.y)}},
                      &c);
  return c;
}

absl::Status FullyConnected::BindArguments(ArgumentsBinder* args) {
  if (!conv_params_.spatial_groups) {
    return absl::OkStatus();
  }
  const int b_groups =
      DivideRoundUp(dst_[0]->Batch(), conv_params_.block_size.b);
  const int w_groups =
      DivideRoundUp(dst_[0]->Width(), conv_params_.block_size.w);
  // if batched_weights, H mapped to dim2, see w_batch_size above
  const int h_groups =
      conv_params_.batched_weights
          ? 1
          : DivideRoundUp(dst_[0]->Height(), conv_params_.block_size.h);
  ABSL_RETURN_IF_ERROR(args->SetInt("groups_count_b", b_groups));
  ABSL_RETURN_IF_ERROR(args->SetInt("groups_count_x", w_groups));
  ABSL_RETURN_IF_ERROR(args->SetInt("groups_count_y", h_groups));
  return absl::OkStatus();
}

int3 FullyConnected::GetGridSize() const {
  if (dst_.size() > 1) {
    int total_wg_x = 0;
    for (const auto* dst : dst_) {
      total_wg_x += DivideRoundUp(dst->Slices(), work_group_size_.x);
    }
    return int3(total_wg_x * work_group_size_.x, work_group_size_.y, 1);
  }
  if (conv_params_.split_k > 1) {
    return int3(dst_[0]->Slices(), work_group_size_.y, conv_params_.split_k);
  }
  int w_batch_size = conv_params_.batched_weights ? dst_[0]->Height() : 1;
  int spatial_groups = 1;
  if (conv_params_.runtime_check.packed_groups.has_value()) {
    spatial_groups =
        DivideRoundUp(conv_params_.runtime_check.packed_groups->max_group_size,
                      conv_params_.block_size.w);
    w_batch_size = conv_params_.runtime_check.packed_groups->num_groups;
  } else if (conv_params_.spatial_groups) {
    spatial_groups = GetSpatialGroupsCount(
        BHWC(dst_[0]->Batch(), dst_[0]->Height(), dst_[0]->Width(),
             dst_[0]->Channels()),
        conv_params_.block_size, conv_params_.batched_weights);
  }
  return int3(dst_[0]->Slices(), work_group_size_.y * spatial_groups,
              w_batch_size);
}

int GetRecommendedMaxTotalSpatialSize(const GpuInfo& gpu_info,
                                      CalculationsPrecision precision) {
  int base_max_size = 4;
  if (precision == CalculationsPrecision::kF16) {
    base_max_size *= 2;
  }
  if (!gpu_info.IsMali()) {
    base_max_size *= 2;
  }
  if (gpu_info.IsAdreno() &&
      gpu_info.adreno_info.generation >= AdrenoInfo::Generation::kGen7) {
    base_max_size *= 2;
  }
  base_max_size = std::min(base_max_size, 16);
  return base_max_size;
}

bool IsFullyConnectedRecommended(const GpuInfo& gpu_info,
                                 CalculationsPrecision precision,
                                 const OHWI& weights_shape,
                                 const BHWC& dst_shape) {
  int total_spatial_size = dst_shape.b * dst_shape.w;
  if (weights_shape.h == 1) {
    total_spatial_size *= dst_shape.h;
  }
  const int max_spatial_size =
      GetRecommendedMaxTotalSpatialSize(gpu_info, precision);
  const int max_spatial_groups =
      (gpu_info.IsAMD() && dst_shape.b > 1 && weights_shape.i >= 64) ? 40 : 1;
  return total_spatial_size <= max_spatial_size * max_spatial_groups;
}

absl::StatusOr<FullyConnected> CreateFullyConnectedWeightsAreSpatialTensor(
    const GpuInfo& gpu_info, const OperationDef& definition,
    CalculationsPrecision precision, const OHWI& weights_shape,
    const TensorDescriptor* bias, const BHWC* dst_shape_ptr,
    const int3* wg_size, const ConvRuntimeCheckDesc& runtime_check) {
  if (!IsFullyConnectedWeightsAreSpatialTensorSupported(weights_shape)) {
    return absl::InvalidArgumentError("Unsupported weights shape.");
  }
  FullyConnected::ConvParams conv_params;
  conv_params.weights_type = definition.src_tensors[1].GetDataType();
  if (wg_size) {
    conv_params.wg_size = *wg_size;
  }
  conv_params.batched_weights = weights_shape.h != 1;
  conv_params.has_bias = bias != nullptr;
  conv_params.runtime_check = runtime_check;
  if (dst_shape_ptr) {
    conv_params.dst_shape = *dst_shape_ptr;
  }
  ABSL_CHECK(!runtime_check.packed_groups.has_value());
  conv_params.block_size =
      fc::GetBlockSize(dst_shape_ptr, conv_params.batched_weights,
                       GetRecommendedMaxTotalSpatialSize(gpu_info, precision));
  conv_params.spatial_groups = HasSpatialGroups(
      dst_shape_ptr, conv_params.block_size, conv_params.batched_weights);
  WeightsDescription weights_desc;
  weights_desc.type = definition.src_tensors[1].GetDataType();
  weights_desc.layout = WeightsLayout::kUnknown;  // Using Spatial tensor as
                                                  // weights.
  FullyConnected result(definition.src_tensors[0], definition.dst_tensors[0],
                        precision, gpu_info, weights_shape, weights_desc,
                        conv_params);
  result.AddSrcTensor("weights", definition.src_tensors[1]);
  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }
  fc::AddRuntimeParam(runtime_check, &result);

  return result;
}

WeightsDescription GetFullyConnectedWeightsDesc(DataType weights_type,
                                                const OHWI& weights_shape) {
  const int dst_depth = DivideRoundUp(weights_shape.o, 4);
  WeightsDescription weights_desc;
  weights_desc.type = weights_type;
  weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  weights_desc.output_group_size = dst_depth;
  return weights_desc;
}

WeightsDescription GetFullyConnectedWeightsDesc(const GpuInfo& gpu_info,
                                                DataType weights_type,
                                                const OHWI& weights_shape) {
  WeightsDescription weights_desc;
  weights_desc.type = weights_type;
  weights_desc.output_group_size = DivideRoundUp(weights_shape.o, 4);
  if (UseBufferForWeights(gpu_info, weights_shape)) {
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  } else {
    weights_desc.layout = WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4;
  }
  return weights_desc;
}

namespace {
bool HasRuntimeCheck(const ConvRuntimeCheckDesc& runtime_check) {
  return runtime_check.HasValues() ||
         runtime_check.softmax_mask_value.has_value() ||
         runtime_check.packed_groups.has_value() ||
         runtime_check.ring_o_offset_index.has_value() ||
         runtime_check.ring_i_offset_index.has_value() ||
         runtime_check.ring_size.has_value();
}

class FullyConnectedSplitKReduce : public GPUOperation {
 public:
  FullyConnectedSplitKReduce(const TensorDescriptor& partial_src,
                             const TensorDescriptor& dst,
                             const TensorDescriptor* bias, int split_k) {
    AddSrcTensor("src_tensor", partial_src);
    if (bias) {
      AddSrcTensor("biases", *bias);
    }
    AddDstTensor("dst_tensor", dst);
    work_group_size_ = int3(64, 1, 1);

    std::string c;
    c += "MAIN_FUNCTION($0) {\n";
    c += "  int dst_s = ucl::GetGlobalId<0>();\n";
    c += "  if (dst_s >= args.dst_tensor.Slices()) return;\n";
    c += "  float4 acc = ucl::Convert<float4>(args.src_tensor.Read(0, 0, "
         "dst_s, 0));\n";
    c += "  for (int i = 1; i < " + std::to_string(split_k) + "; ++i) {\n";
    c += "    acc += ucl::Convert<float4>(args.src_tensor.Read(i, 0, dst_s, "
         "0));\n";
    c += "  }\n";
    if (bias) {
      c += "  acc += ucl::Convert<float4>(args.biases.Read(dst_s));\n";
    }
    c += "  args.dst_tensor::type res_value = "
         "ucl::Convert<args.dst_tensor::type>(acc);\n";
    c += "  args.dst_tensor.Write(res_value, 0, 0, dst_s, 0);\n";
    c += "}\n";
    code_ = std::move(c);
  }

  int3 GetGridSize() const override { return int3(dst_[0]->Slices(), 1, 1); }

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }
};
}  // namespace

int GetRecommendedFullyConnectedSplitK(
    const GpuInfo& gpu_info, const ExternalWeights& weights,
    const BHWC& dst_shape, const TensorDescriptor& src,
    const TensorDescriptor* src_exp,
    const ConvRuntimeCheckDesc& runtime_check) {
  if (gpu_info.IsMobileGpu() || !weights.desc.IsLinearLayout()) {
    return 1;
  }
  int cu_count = gpu_info.GetComputeUnitsCount();
  if (!gpu_info.IsDesktopGpu() && gpu_info.IsApiWebGpu() &&
      !gpu_info.webgpu_info.is_integrated_gpu &&
      gpu_info.GetMaxWorkGroupTotalSize() >= 512 &&
      gpu_info.webgpu_info.max_compute_workgroup_storage_size >= 32768) {
    // Conservative desktop-class CU floor when WebGPU adapterInfo is masked.
    cu_count = std::max(cu_count, 32);
  }
  if (cu_count < 16) {
    return 1;
  }
  const DataType weights_type = fc::GetDataTypeForWeights(weights.desc.type);
  if (!fc::IsQuantized(weights_type) || src.GetDataType() == DataType::kInt8) {
    return 1;
  }
  if (dst_shape.b != 1 || dst_shape.h != 1 || dst_shape.w != 1 ||
      weights.shape.h != 1 || src_exp != nullptr ||
      HasRuntimeCheck(runtime_check)) {
    return 1;
  }
  // Compute the x_size needed for a full 128-byte cache line per warp
  // (16 for INT4/8B and INT2/4B clamped, 8 for INT8/16B).
  const int bytes_per_thread = 16 * SizeInBitsOf(weights.desc.type) / 8;
  const int coalesce_x = std::clamp(128 / bytes_per_thread, 8, 16);
  const int dst_slices = DivideRoundUp(weights.shape.o, 4);
  if (dst_slices < coalesce_x) {
    return 1;
  }
  // Only split when the full-coalescing grid under-occupies the device's
  // compute units (< 1 full wave).
  const int base_wgs = DivideRoundUp(dst_slices, coalesce_x);
  if (base_wgs >= cu_count) {
    return 1;
  }

  // Small-model guard: DRAM bandwidth savings must exceed Pass-2 dispatch
  // overhead. Severely under-occupied shapes (< 50% of CUs) gain ~2x and break
  // even around 6 MB; moderately under-occupied shapes (50-99% of CUs) gain
  // ~1.5x and break even around 12 MB.
  const int64_t weight_bytes = static_cast<int64_t>(weights.shape.o) *
                               weights.shape.i *
                               SizeInBitsOf(weights.desc.type) / 8;
  const int64_t min_weight_bytes =
      (base_wgs * 2 < cu_count) ? (6LL * 1024 * 1024) : (12LL * 1024 * 1024);
  if (weight_bytes < min_weight_bytes) {
    return 1;
  }

  const bool is_block_quantized =
      weights.scale != nullptr &&
      fc::IsBlockQuantized(weights_type, weights.scale_zp_shape);
  const int total_k = is_block_quantized ? weights.scale_zp_shape.i
                                         : DivideRoundUp(weights.shape.i, 4);
  // Keep at least 16 groups/slices per split so every tid.y lane in a
  // (16, 16, 1) workgroup performs at least one iteration.
  const int max_split_by_k = total_k / 16;
  if (max_split_by_k < 2) {
    return 1;
  }

  const int target_wgs = 3 * cu_count;
  const int desired_split = DivideRoundUp(target_wgs, base_wgs);
  const int split_k = std::min({desired_split, max_split_by_k, 8});
  return split_k >= 2 ? split_k : 1;
}

std::unique_ptr<GPUOperation> CreateFullyConnectedSplitKReduce(
    const GpuInfo& gpu_info, const TensorDescriptor& partial_src,
    const TensorDescriptor& dst, const TensorDescriptor* bias, int split_k) {
  return std::make_unique<FullyConnectedSplitKReduce>(partial_src, dst, bias,
                                                      split_k);
}

namespace {
std::string ReadQuantizedWeightsAsFloat(DataType weights_type,
                                        const WeightsDescription& weights_desc,
                                        const std::string& arg_suffix) {
  std::string c;
  if (weights_desc.IsLinearLayout()) {
    c += "    int linear_i4o4 = src_s * args.dst_tensor" + arg_suffix +
         ".Slices() + dst_s;\n";
    if (weights_type == DataType::kInt2) {
      c += "    uint w = args.weights" + arg_suffix + ".Read(linear_i4o4);\n";
      c += "    ucl::U32x1ToU2x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else if (weights_type == DataType::kInt4) {
      c += "    uint2 w = args.weights" + arg_suffix + ".Read(linear_i4o4);\n";
      c += "    ucl::U32x2ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else {
      c += "    uint4 w = args.weights" + arg_suffix + ".Read(linear_i4o4);\n";
      c += "    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    }
  } else {
    if (weights_type == DataType::kInt8) {
      c += "    uint4 w = args.weights" + arg_suffix + ".Read(dst_s, src_s);\n";
      c += "    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else if (weights_type == DataType::kInt4) {
      c += "    ushort4 w = args.weights" + arg_suffix +
           ".Read(dst_s, src_s);\n";
      c += "    ucl::U16x4ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    } else if (weights_type == DataType::kInt2) {
      c += "    uchar4 w = args.weights" + arg_suffix +
           ".Read(dst_s, src_s);\n";
      c += "    ucl::U8x4ToU2x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
    }
  }
  return c;
}
}  // namespace

bool FullyConnected::CanFuseHorizontally() const {
  if (HasLinkedOperations()) {
    return false;
  }
  if (GetDstTensorsNames().size() != 1) {
    return false;
  }
  if (!fc::IsQuantized(conv_params_.weights_type)) {
    return false;
  }
  if (conv_params_.weights_type != DataType::kInt8 &&
      conv_params_.weights_type != DataType::kInt4 &&
      conv_params_.weights_type != DataType::kInt2) {
    return false;
  }
  if (conv_params_.block_size.b != 1 || conv_params_.block_size.h != 1 ||
      conv_params_.block_size.w != 1 || conv_params_.block_size.c != 1) {
    return false;
  }
  if (conv_params_.spatial_groups || conv_params_.batched_weights ||
      conv_params_.softmax_input_activation || conv_params_.sparse_2x4 ||
      conv_params_.runtime_batch_ids != 0 ||
      HasRuntimeCheck(conv_params_.runtime_check) ||
      conv_params_.split_k != 1) {
    return false;
  }
  if (conv_params_.has_scalar_scale || conv_params_.has_scalar_zero_point) {
    return false;
  }
  if (conv_params_.scale_zp_shape.h != 1 ||
      !(fc::IsBlockQuantized(conv_params_.weights_type,
                             conv_params_.scale_zp_shape) ||
        fc::IsLinearQuantized(conv_params_.weights_type,
                              conv_params_.scale_zp_shape))) {
    return false;
  }
  if (weights_desc_.layout != WeightsLayout::kOSpatialIOGroupI4O4 &&
      weights_desc_.layout != WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4) {
    return false;
  }
  TensorDescriptor src_desc;
  if (!GetTensorDescriptor("src_tensor", &src_desc).ok() ||
      src_desc.GetDataType() == DataType::kInt8) {
    return false;
  }
  std::vector<std::string> expected_src = {"src_tensor", "weights",
                                           "weights_scale"};
  if (conv_params_.has_zero_point) {
    expected_src.push_back("weights_zero_point");
  }
  if (conv_params_.has_bias) {
    expected_src.push_back("biases");
  }
  if (GetSrcTensorsNames() != expected_src ||
      GetDstTensorsNames() != std::vector<std::string>{"dst_tensor"}) {
    return false;
  }
  return true;
}

bool FullyConnected::IsHorizontallyCompatibleWith(
    const FullyConnected& other) const {
  if (precision_ != other.precision_ ||
      conv_params_.weights_type != other.conv_params_.weights_type ||
      weights_desc_.layout != other.weights_desc_.layout ||
      weights_desc_.type != other.weights_desc_.type ||
      weights_shape_.i != other.weights_shape_.i ||
      conv_params_.scale_zp_shape.i != other.conv_params_.scale_zp_shape.i ||
      conv_params_.has_zero_point != other.conv_params_.has_zero_point ||
      conv_params_.has_bias != other.conv_params_.has_bias ||
      conv_params_.wg_size != other.conv_params_.wg_size) {
    return false;
  }
  TensorDescriptor src_a, src_b, dst_a, dst_b;
  if (!GetTensorDescriptor("src_tensor", &src_a).ok() ||
      !other.GetTensorDescriptor("src_tensor", &src_b).ok() ||
      !GetTensorDescriptor("dst_tensor", &dst_a).ok() ||
      !other.GetTensorDescriptor("dst_tensor", &dst_b).ok()) {
    return false;
  }
  return src_a.GetDataType() == src_b.GetDataType() &&
         src_a.GetStorageType() == src_b.GetStorageType() &&
         src_a.GetLayout() == src_b.GetLayout() &&
         dst_a.GetDataType() == dst_b.GetDataType() &&
         dst_a.GetStorageType() == dst_b.GetStorageType();
}

std::string FullyConnected::GetFusedSiblingKernelCode(
    const TensorDescriptor& src, const TensorDescriptor& dst,
    const GpuInfo& gpu_info, const std::vector<int>& wg_offsets,
    const std::vector<int>& wg_ends) {
  const int num_siblings = static_cast<int>(wg_offsets.size());
  const int wave_size =
      wg_reduction_ ? fc::GetFixedSubgroupSizeForShuffleDown(gpu_info) : 0;
  const int wg_total_size = work_group_size_.x * work_group_size_.y;
  const bool use_subgroup_reduce =
      wave_size > 1 && (wave_size & (wave_size - 1)) == 0 &&
      work_group_size_.x < wave_size &&
      (work_group_size_.x & (work_group_size_.x - 1)) == 0 &&
      (wg_total_size & (wg_total_size - 1)) == 0 &&
      (wave_size % work_group_size_.x) == 0 &&
      (wg_total_size % wave_size) == 0;

  std::string c;
  if (use_subgroup_reduce) {
    if (gpu_info.IsApiWebGpu()) {
      c += "enable subgroups;\n";
    } else if (gpu_info.IsApiOpenCl()) {
      c += "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n";
      c += "#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle_relative : enable\n";
      if (gpu_info.SupportsExtension("cl_khr_subgroup_extended_types")) {
        c += "#pragma OPENCL EXTENSION cl_khr_subgroup_extended_types : enable\n";
      }
    }
  }

  const CalculationsPrecision accum_precision =
      precision_ == CalculationsPrecision::kF16
          ? CalculationsPrecision::kF32F16
          : precision_;
  const DataType acc_type = DataType::kFloat32;
  const std::string zero_value = GetZeroValue(acc_type);
  const bool is_block_quantized = fc::IsBlockQuantized(
      conv_params_.weights_type, conv_params_.scale_zp_shape);
  const bool late_weights_scaling =
      is_block_quantized && accum_precision != CalculationsPrecision::kF16 &&
      (conv_params_.weights_type == DataType::kInt4 ||
       conv_params_.weights_type == DataType::kInt2);
  const bool isI4O4 = weights_desc_.IsI4O4();
  const bool use_fma = fc::UseFMA(gpu_info);
  const std::string start_slice = wg_reduction_ ? "tid.y" : "0";
  const std::string slice_stride = wg_reduction_ ? "WG_SIZE_Y" : "1";

  c += "MAIN_FUNCTION($0) {\n";
  c += "  int wg_x = ucl::GetGroupId<0>();\n";
  c += "  int2 tid;\n";
  if (use_subgroup_reduce) {
    c += "  int sg_linear_tid = ucl::GetSubGroupId() * " +
         std::to_string(wave_size) + " + ucl::GetSubGroupLocalId();\n";
    c += "  tid.x = sg_linear_tid % WG_SIZE_X;\n";
    c += "  tid.y = sg_linear_tid / WG_SIZE_X;\n";
  } else {
    c += "  tid.x = ucl::GetLocalId<0>();\n";
    c += "  tid.y = ucl::GetLocalId<1>();\n";
  }
  c += "  AccType r_sp0 = ucl::Init<AccType>(" + zero_value + ");\n";

  for (int k = 0; k < num_siblings; ++k) {
    const std::string suffix = absl::StrCat("_", k);
    if (k == 0) {
      c += "  if (wg_x < " + std::to_string(wg_ends[k]) + ") {\n";
    } else if (k + 1 < num_siblings) {
      c += "  } else if (wg_x < " + std::to_string(wg_ends[k]) + ") {\n";
    } else {
      c += "  } else {\n";
    }
    if (wg_offsets[k] == 0) {
      c += "    int dst_s = wg_x * WG_SIZE_X + tid.x;\n";
    } else {
      c += "    int dst_s = (wg_x - " + std::to_string(wg_offsets[k]) +
           ") * WG_SIZE_X + tid.x;\n";
    }
    c += "    if (dst_s < args.dst_tensor" + suffix + ".Slices()) {\n";
    c += "      Type w_scale;\n";
    if (!late_weights_scaling) {
      c += "      Type w_bias;\n";
    }
    if (!is_block_quantized) {
      c += fc::ReadScaleZeroPointLinear("dst_s", conv_params_.scale_zp_shape,
                                        conv_params_.has_zero_point,
                                        conv_params_.weights_type, suffix);
    }
    if (is_block_quantized) {
      c += "      for (int src_group_id = " + start_slice +
           "; src_group_id < args.src_groups; src_group_id += " + slice_stride +
           ") {\n";
      if (late_weights_scaling) {
        c += fc::ReadScaleOffsetBlock("dst_s", conv_params_.scale_zp_shape,
                                      conv_params_.has_zero_point,
                                      conv_params_.weights_type, suffix);
        c += "        AccType rl = ucl::Init<AccType>(0.0f);\n";
      } else {
        c += fc::ReadScaleZeroPointBlock("dst_s", conv_params_.scale_zp_shape,
                                         conv_params_.has_zero_point,
                                         conv_params_.weights_type, suffix);
      }
      c += "        for (int src_sub_id = 0; src_sub_id < args.src_group_size; "
           "src_sub_id += 1) {\n";
      c += "          int src_s = src_group_id * args.src_group_size + "
           "src_sub_id;\n";
    } else {
      c += "      for (int src_s = " + start_slice +
           "; src_s < args.src_tensor.Slices(); src_s += " + slice_stride +
           ") {\n";
    }
    c += "          Type v0 = args.src_tensor.Read(0, 0, src_s, 0);\n";
    c += "          Type w0, w1, w2, w3;\n";
    c += ReadQuantizedWeightsAsFloat(conv_params_.weights_type, weights_desc_,
                                     suffix);
    if (!late_weights_scaling) {
      c += fc::WeightsScaleAddBias("w_scale", "w_bias", isI4O4, use_fma);
    }
    if (late_weights_scaling) {
      c += fc::AccumulateCenteredFloat("rl", "v0", "w_offset", accum_precision,
                                       isI4O4, conv_params_.has_zero_point,
                                       use_fma);
    } else {
      c += fc::AccumulateFloat("r_sp0", "v0", accum_precision, isI4O4, use_fma,
                               /*widen_operands=*/true);
    }
    if (is_block_quantized) {
      c += "        }\n";
      if (late_weights_scaling) {
        const std::string scale_expr =
            accum_precision == CalculationsPrecision::kF32F16
                ? "ucl::Convert<AccType>(w_scale)"
                : "w_scale";
        if (use_fma) {
          c += "        r_sp0 = fma(rl, " + scale_expr + ", r_sp0);\n";
        } else {
          c += "        r_sp0 += rl * " + scale_expr + ";\n";
        }
      }
    }
    c += "      }\n";
    c += "    }\n";
  }
  c += "  }\n";

  if (wg_reduction_) {
    if (use_subgroup_reduce) {
      c += fc::GetSubgroupReductionCode(gpu_info, accum_precision,
                                        /*block_spatial=*/1, work_group_size_,
                                        wave_size);
    } else {
      c += "  __local AccType temp[" +
           std::to_string(work_group_size_.x * work_group_size_.y) + "];\n";
      c += fc::GetReductionCode(0, 0, /*local_batch_size=*/1, "tid.x", "tid.y",
                                "WG_SIZE_Y", "temp");
    }
    c += "  if (tid.y != 0) return;\n";
  }

  for (int k = 0; k < num_siblings; ++k) {
    const std::string suffix = absl::StrCat("_", k);
    if (k == 0) {
      c += "  if (wg_x < " + std::to_string(wg_ends[k]) + ") {\n";
    } else if (k + 1 < num_siblings) {
      c += "  } else if (wg_x < " + std::to_string(wg_ends[k]) + ") {\n";
    } else {
      c += "  } else {\n";
    }
    if (wg_offsets[k] == 0) {
      c += "    int dst_s = wg_x * WG_SIZE_X + tid.x;\n";
    } else {
      c += "    int dst_s = (wg_x - " + std::to_string(wg_offsets[k]) +
           ") * WG_SIZE_X + tid.x;\n";
    }
    c += "    if (dst_s < args.dst_tensor" + suffix + ".Slices()) {\n";
    if (conv_params_.has_bias) {
      c += "      Type bias_value = args.biases" + suffix + ".Read(dst_s);\n";
      c += "      args.dst_tensor" + suffix +
           "::type res_value = ucl::Convert<args.dst_tensor" + suffix +
           "::type>(r_sp0 + ucl::Convert<AccType>(bias_value));\n";
    } else {
      c += "      args.dst_tensor" + suffix +
           "::type res_value = ucl::Convert<args.dst_tensor" + suffix +
           "::type>(r_sp0);\n";
    }
    c += "      args.dst_tensor" + suffix + ".Write(res_value, 0, 0, dst_s, 0);\n";
    c += "    }\n";
  }
  c += "  }\n";
  c += "}\n";

  const DataType io_type = src.GetDataType();
  absl::StrReplaceAll({{"SType", ToUclDataType(io_type, 1)},
                       {"Type", ToUclDataType(io_type, 4)},
                       {"AccSType", ToUclDataType(acc_type, 1)},
                       {"AccType", ToUclDataType(acc_type, 4)},
                       {"WG_SIZE_X", std::to_string(work_group_size_.x)},
                       {"WG_SIZE_Y", std::to_string(work_group_size_.y)}},
                      &c);
  return c;
}

absl::StatusOr<FullyConnected> CreateFusedSiblingFullyConnected(
    const GpuInfo& gpu_info,
    const std::vector<const FullyConnected*>& siblings) {
  if (siblings.size() < 2) {
    return absl::InvalidArgumentError(
        "CreateFusedSiblingFullyConnected requires at least 2 siblings.");
  }
  const FullyConnected* s0 = siblings[0];
  if (!s0 || !s0->CanFuseHorizontally()) {
    return absl::InvalidArgumentError(
        "First sibling is not eligible for horizontal FullyConnected fusion.");
  }
  for (size_t k = 1; k < siblings.size(); ++k) {
    if (!siblings[k] || !siblings[k]->CanFuseHorizontally() ||
        !s0->IsHorizontallyCompatibleWith(*siblings[k])) {
      return absl::InvalidArgumentError(
          "Incompatible sibling for horizontal FullyConnected fusion.");
    }
  }

  TensorDescriptor src_desc;
  ABSL_RETURN_IF_ERROR(s0->GetTensorDescriptor("src_tensor", &src_desc));
  TensorDescriptor dst0_desc;
  ABSL_RETURN_IF_ERROR(s0->GetTensorDescriptor("dst_tensor", &dst0_desc));

  int total_dst_slices = 0;
  std::vector<int> dst_slices(siblings.size());
  for (size_t k = 0; k < siblings.size(); ++k) {
    dst_slices[k] = DivideRoundUp(siblings[k]->weights_shape_.o, 4);
    total_dst_slices += dst_slices[k];
  }
  const OHWI combined_weights_shape(total_dst_slices * 4, 1, 1,
                                    s0->weights_shape_.i);

  FullyConnected result;
  result.conv_params_ = s0->conv_params_;
  result.precision_ = s0->precision_;
  result.weights_shape_ = combined_weights_shape;
  result.weights_desc_ = s0->weights_desc_;
  result.work_group_size_ =
      result.conv_params_.wg_size.x != 0
          ? result.conv_params_.wg_size
          : GetWorkGroupSize(result.conv_params_, gpu_info,
                             combined_weights_shape, result.weights_desc_);
  result.wg_reduction_ = result.work_group_size_.y != 1;

  if (result.conv_params_.scale_zp_shape.i != 1) {
    const int src_slices = DivideRoundUp(s0->weights_shape_.i, 4);
    const int src_groups = result.conv_params_.scale_zp_shape.i;
    result.args_.AddInt("src_groups", src_groups);
    result.args_.AddInt("src_group_size", src_slices / src_groups);
  }

  result.AddSrcTensor("src_tensor", src_desc);
  std::vector<int> wg_offsets(siblings.size());
  std::vector<int> wg_ends(siblings.size());
  int wg_acc = 0;
  for (size_t k = 0; k < siblings.size(); ++k) {
    const std::string suffix = absl::StrCat("_", k);
    wg_offsets[k] = wg_acc;
    wg_acc += DivideRoundUp(dst_slices[k], result.work_group_size_.x);
    wg_ends[k] = wg_acc;

    GPUObjectDescriptor* w_desc = nullptr;
    ABSL_RETURN_IF_ERROR(siblings[k]->args_.GetDescriptor("weights", &w_desc));
    if (auto* buf_desc = AsBufferDescriptor(w_desc)) {
      result.AddSrcBuffer(absl::StrCat("weights", suffix), *buf_desc);
    } else if (auto* tex_desc = AsTensorDescriptor(w_desc)) {
      result.AddSrcTensor(absl::StrCat("weights", suffix), *tex_desc);
    } else {
      return absl::InternalError("Unsupported weights descriptor type.");
    }

    TensorDescriptor scale_desc;
    ABSL_RETURN_IF_ERROR(
        siblings[k]->GetTensorDescriptor("weights_scale", &scale_desc));
    result.AddSrcTensor(absl::StrCat("weights_scale", suffix), scale_desc);

    if (result.conv_params_.has_zero_point) {
      TensorDescriptor zp_desc;
      ABSL_RETURN_IF_ERROR(
          siblings[k]->GetTensorDescriptor("weights_zero_point", &zp_desc));
      result.AddSrcTensor(absl::StrCat("weights_zero_point", suffix), zp_desc);
    }
    if (result.conv_params_.has_bias) {
      TensorDescriptor bias_desc;
      ABSL_RETURN_IF_ERROR(
          siblings[k]->GetTensorDescriptor("biases", &bias_desc));
      result.AddSrcTensor(absl::StrCat("biases", suffix), bias_desc);
    }

    TensorDescriptor dst_desc;
    ABSL_RETURN_IF_ERROR(
        siblings[k]->GetTensorDescriptor("dst_tensor", &dst_desc));
    result.AddDstTensor(absl::StrCat("dst_tensor", suffix), dst_desc);
    result.flops_ += siblings[k]->flops_;
  }

  result.code_ = result.GetFusedSiblingKernelCode(src_desc, dst0_desc, gpu_info,
                                                  wg_offsets, wg_ends);
  if (gpu_info.IsMali()) {
    result.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsAdreno()) {
    result.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (result.precision_ == CalculationsPrecision::kF16 && gpu_info.IsIntel()) {
    result.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsMaleoon()) {
    result.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsPowerVR()) {
    result.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  return result;
}

absl::StatusOr<FullyConnected> CreateFullyConnectedExternalWeights(
    const GpuInfo& gpu_info, CalculationsPrecision precision,
    const TensorDescriptor& src, const TensorDescriptor& dst,
    const ExternalWeights& weights, const TensorDescriptor* bias,
    const BHWC* dst_shape_ptr, const TensorDescriptor* src_exp,
    const ConvRuntimeCheckDesc& runtime_check, const int3* wg_size,
    int split_k) {
  const auto& weights_desc = weights.desc;
  const auto& weights_shape = weights.shape;

  if (runtime_check.ring_i_offset_index.has_value() ||
      runtime_check.ring_o_offset_index.has_value()) {
    if (SizeInBitsOf(weights_desc.type) < 8) {
      return absl::InvalidArgumentError(
          "Unsupported WeightsDescription type for ringed weights.");
    }
    if (!weights_desc.IsLinearLayout()) {
      return absl::InvalidArgumentError(
          "Unsupported WeightsDescription layout for ringed weights.");
    }
  }
  if (weights_desc.type == DataType::kFloat32 ||
      weights_desc.type == DataType::kFloat16) {
    if (weights_desc.type != DeduceDataTypeFromPrecision(precision)) {
      return absl::InvalidArgumentError("Unsupported WeightsDescription type.");
    }
    if (weights_desc.layout == WeightsLayout::kOSpatialIOGroupI4O4 ||
        weights_desc.layout == WeightsLayout::kOSpatialIOGroupO4I4 ||
        weights_desc.layout ==
            WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4) {
      if (weights_desc.output_group_size != DivideRoundUp(weights_shape.o, 4)) {
        return absl::InvalidArgumentError(
            "Unsupported WeightsDescription output_group_size.");
      }
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported WeightsDescription layout: ",
                       ToString(weights_desc.layout)));
    }
  }

  FullyConnected::ConvParams conv_params;
  conv_params.weights_type = fc::GetDataTypeForWeights(weights_desc.type);
  if (weights.scale) {
    conv_params.scale_zp_shape = weights.scale_zp_shape;
  }
  conv_params.batched_weights = weights_shape.h != 1;
  conv_params.softmax_input_activation = src_exp != nullptr;
  conv_params.has_bias = bias != nullptr;
  conv_params.has_zero_point =
      weights.zero_point != nullptr || weights.scalar_zero_point.has_value();
  conv_params.has_scalar_scale =
      weights.scale == nullptr && weights.scalar_scale.has_value();
  conv_params.has_scalar_zero_point =
      weights.zero_point == nullptr && weights.scalar_zero_point.has_value();
  conv_params.runtime_check = runtime_check;
  if (dst_shape_ptr) {
    conv_params.dst_shape = *dst_shape_ptr;
  }
  if (runtime_check.packed_groups.has_value()) {
    conv_params.block_size = BHWC(1, 1, 1, 1);
    conv_params.block_size.w = 4;
    if (dst_shape_ptr) {
      const int average_task_size = DivideRoundUp(
          dst_shape_ptr->w, runtime_check.packed_groups->num_groups);
      const int max_tile =
          GetRecommendedMaxTotalSpatialSize(gpu_info, precision);
      conv_params.block_size.w = std::min(max_tile, average_task_size);
    }
    conv_params.wg_size = int3(64, 1, 1);
  } else {
    conv_params.block_size = fc::GetBlockSize(
        dst_shape_ptr, conv_params.batched_weights,
        GetRecommendedMaxTotalSpatialSize(gpu_info, precision));
    conv_params.spatial_groups = HasSpatialGroups(
        dst_shape_ptr, conv_params.block_size, conv_params.batched_weights);
  }
  if (split_k < 1) {
    return absl::InvalidArgumentError("split_k must be >= 1.");
  }
  conv_params.split_k = split_k;
  if (split_k > 1) {
    const int block_spatial = conv_params.block_size.b *
                              conv_params.block_size.w *
                              conv_params.block_size.h;
    if (block_spatial != 1 || conv_params.spatial_groups ||
        conv_params.batched_weights || HasRuntimeCheck(runtime_check) ||
        conv_params.softmax_input_activation ||
        src.GetDataType() == DataType::kInt8) {
      return absl::InvalidArgumentError(
          "Split-K is only supported for single-spatial, non-batched, "
          "floating-point-activation FullyConnected without runtime checks.");
    }
    if (bias != nullptr) {
      return absl::InvalidArgumentError(
          "Split-K Pass 1 does not support bias; apply bias in "
          "CreateFullyConnectedSplitKReduce.");
    }
    if (dst.GetDataType() != DataType::kFloat32) {
      return absl::InvalidArgumentError(
          "Split-K Pass 1 requires a Float32 partial destination tensor.");
    }
    if (precision == CalculationsPrecision::kF16) {
      precision = CalculationsPrecision::kF32F16;
    }
  }
  if (wg_size) {
    conv_params.wg_size = *wg_size;
  }
  FullyConnected result(src, dst, precision, gpu_info, weights_shape,
                        weights_desc, conv_params);

  const bool vec4_elements =
      conv_params.runtime_check.ring_o_offset_index.has_value() ||
      conv_params.runtime_check.ring_i_offset_index.has_value();
  const int vec_size = vec4_elements ? 4 : 16;
  fc::AddWeightsArguments(weights, vec_size, &result);

  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }

  if (src_exp) {
    result.AddSrcTensor("src_exp", *src_exp);
  }

  fc::AddRuntimeParam(runtime_check, &result);
  return result;
}

absl::StatusOr<FullyConnected> CreateFullyConnectedWeightsBatchIds(
    const GpuInfo& gpu_info, CalculationsPrecision precision,
    const TensorDescriptor& src, const TensorDescriptor& batch_ids,
    const TensorDescriptor& dst, const ExternalWeights& weights,
    const TensorDescriptor* bias, const BHWC* dst_shape_ptr) {
  const auto& weights_desc = weights.desc;
  const auto& weights_shape = weights.shape;

  FullyConnected::ConvParams conv_params;
  conv_params.weights_type = fc::GetDataTypeForWeights(weights_desc.type);
  if (weights.scale) {
    conv_params.scale_zp_shape = weights.scale_zp_shape;
  }
  conv_params.batched_weights = weights_shape.h != 1;
  conv_params.has_bias = bias != nullptr;
  conv_params.has_zero_point =
      weights.zero_point != nullptr || weights.scalar_zero_point.has_value();
  conv_params.has_scalar_scale =
      weights.scale == nullptr && weights.scalar_scale.has_value();
  conv_params.has_scalar_zero_point =
      weights.zero_point == nullptr && weights.scalar_zero_point.has_value();
  conv_params.runtime_batch_ids = dst_shape_ptr ? dst_shape_ptr->h : 1;
  if (dst_shape_ptr) {
    conv_params.dst_shape = *dst_shape_ptr;
  }
  conv_params.block_size =
      fc::GetBlockSize(dst_shape_ptr, conv_params.batched_weights,
                       GetRecommendedMaxTotalSpatialSize(gpu_info, precision));
  conv_params.spatial_groups = HasSpatialGroups(
      dst_shape_ptr, conv_params.block_size, conv_params.batched_weights);

  FullyConnected result(src, dst, precision, gpu_info, weights_shape,
                        weights_desc, conv_params);

  result.AddSrcTensor("batch_ids", batch_ids);
  const bool vec4_elements =
      conv_params.runtime_check.ring_o_offset_index.has_value() ||
      conv_params.runtime_check.ring_i_offset_index.has_value();
  const int vec_size = vec4_elements ? 4 : 16;
  fc::AddWeightsArguments(weights, vec_size, &result);

  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }

  return result;
}

WeightsDescription GetFullyConnectedInt8WeightsDesc(const GpuInfo& gpu_info,
                                                    const OHWI& weights_shape,
                                                    bool prefer_textures) {
  WeightsDescription weights_desc;
  weights_desc.type = DataType::kUint8;
  if (UseBufferForIntWeights(gpu_info, /*int_bit_size=*/8, weights_shape,
                             prefer_textures)) {
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  } else {
    weights_desc.layout = WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  }
  weights_desc.output_group_size = DivideRoundUp(weights_shape.o, 4);
  return weights_desc;
}

WeightsDescription GetFullyConnectedInt4WeightsDesc(const GpuInfo& gpu_info,
                                                    const OHWI& weights_shape,
                                                    bool prefer_textures) {
  WeightsDescription weights_desc;
  weights_desc.type = DataType::kUint4;
  if (UseBufferForIntWeights(gpu_info, /*int_bit_size=*/4, weights_shape,
                             prefer_textures)) {
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  } else {
    weights_desc.layout = WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  }
  weights_desc.output_group_size = DivideRoundUp(weights_shape.o, 4);
  return weights_desc;
}

WeightsDescription GetFullyConnectedInt2WeightsDesc(const GpuInfo& gpu_info,
                                                    const OHWI& weights_shape,
                                                    bool prefer_textures) {
  WeightsDescription weights_desc;
  weights_desc.type = DataType::kUint2;
  if (UseBufferForIntWeights(gpu_info, /*int_bit_size=*/2, weights_shape,
                             prefer_textures)) {
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  } else {
    weights_desc.layout = WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  }
  weights_desc.output_group_size = DivideRoundUp(weights_shape.o, 4);
  return weights_desc;
}

bool SupportsFullyConnectedUint8Math(const GpuInfo& gpu_info) {
  return gpu_info.SupportsExtension("cl_qcom_dot_product8") ||
         gpu_info.SupportsExtension("cl_khr_integer_dot_product");
}

FullyConnected CreateFullyConnectedInt4Sparse2x4(
    const GpuInfo& gpu_info, CalculationsPrecision precision,
    const TensorDescriptor& src, const TensorDescriptor& dst,
    const ExternalWeights& weights, const TensorDescriptor* bias,
    const BHWC* dst_shape_ptr, const int3* wg_size) {
  FullyConnected::ConvParams conv_params;
  conv_params.weights_type = fc::GetDataTypeForWeights(weights.desc.type);
  if (weights.scale) {
    conv_params.scale_zp_shape = weights.scale_zp_shape;
  }
  conv_params.batched_weights = weights.shape.h != 1;
  conv_params.has_bias = bias != nullptr;
  conv_params.has_zero_point =
      weights.zero_point != nullptr || weights.scalar_zero_point.has_value();
  conv_params.has_scalar_scale =
      weights.scale == nullptr && weights.scalar_scale.has_value();
  conv_params.has_scalar_zero_point =
      weights.zero_point == nullptr && weights.scalar_zero_point.has_value();
  conv_params.sparse_2x4 = true;
  if (dst_shape_ptr) {
    conv_params.dst_shape = *dst_shape_ptr;
  }
  conv_params.block_size =
      fc::GetBlockSize(dst_shape_ptr, conv_params.batched_weights,
                       GetRecommendedMaxTotalSpatialSize(gpu_info, precision));
  conv_params.spatial_groups = HasSpatialGroups(
      dst_shape_ptr, conv_params.block_size, conv_params.batched_weights);
  if (wg_size) {
    conv_params.wg_size = *wg_size;
  }
  OHWI weights_shape = weights.shape;
  weights_shape.i *= 2;
  FullyConnected result(src, dst, precision, gpu_info, weights_shape,
                        weights.desc, conv_params);
  fc::AddSparseWeightsArguments(weights, /*vec_size=*/16, &result);
  if (bias) {
    result.AddSrcTensor("biases", *bias);
  }
  return result;
}

}  // namespace ml_drift
