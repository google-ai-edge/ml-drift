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
#include "ml_drift/common/task/compiler_options.h"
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
// output slice bounds (dst_slices), and compute unit occupancy (cu_count).
// Intended to be called as the final step of GetWorkGroupSize after selecting
// device-specific initial dimensions.
int3 RebalanceWorkGroupSize(int x_size, int y_size, int wg_total_size,
                            int max_y_size, int dst_slices, int total_task_size,
                            int cu_count) {
  while (y_size > max_y_size && y_size > 1 && x_size < dst_slices) {
    y_size /= 2;
    x_size *= 2;
  }
  while ((x_size > dst_slices ||
          (total_task_size / x_size < cu_count && y_size * 2 <= max_y_size)) &&
         x_size > 1 && y_size * 2 <= wg_total_size) {
    x_size /= 2;
    y_size *= 2;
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
                      const GpuInfo& gpu_info, const OHWI& weights_shape) {
  const bool is_quantized = fc::IsQuantized(params.weights_type);
  const int dst_slices = DivideRoundUp(weights_shape.o, 4);
  const int src_slices = DivideRoundUp(weights_shape.i, 4);
  const int max_y_size =
      is_quantized ? src_slices : DivideRoundUp(src_slices, 4);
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
    if (dst_slices < 1024 * 16) {
      // Raise y_size when per-thread reduction is deep and CU occupancy is not
      // yet saturated, keeping contiguous X loads at least 64 bytes wide.
      const int min_x_size = is_quantized ? 8 : 2;
      while (x_size / 2 >= min_x_size && y_size * 2 <= max_y_size &&
             DivideRoundUp(src_slices, y_size) > 24 &&
             total_task_size < 4 * cu_count * x_size) {
        x_size /= 2;
        y_size *= 2;
      }
    }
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
  return RebalanceWorkGroupSize(x_size, y_size, wg_total_size, max_y_size,
                                dst_slices, total_task_size,
                                gpu_info.GetComputeUnitsCount());
}

bool IsRinged(const ConvRuntimeCheckDesc& runtime_check) {
  return runtime_check.ring_o_offset_index.has_value() ||
         runtime_check.ring_i_offset_index.has_value();
}

inline bool IsPow2(int value) {
  return value > 0 && (value & (value - 1)) == 0;
}

DataType ResolveAccType(CalculationsPrecision precision, DataType src_type) {
  if (src_type == DataType::kInt8) {
    return DataType::kInt32;
  }
  return precision == CalculationsPrecision::kF16 ? DataType::kFloat16
                                                  : DataType::kFloat32;
}

int GetMaxLocalBytesPerWorkGroup(const GpuInfo& gpu_info) {
  int max_bytes = 4096;
  if (gpu_info.IsPowerVR()) {
    max_bytes = 2048;  // Keep Common Store occupancy high.
  } else if (gpu_info.IsAdreno() && gpu_info.adreno_info.IsLowEnd()) {
    max_bytes = 1024;
  }
  if (gpu_info.IsApiWebGpu()) {
    max_bytes = std::min(
        max_bytes, gpu_info.webgpu_info.max_compute_workgroup_storage_size);
  }
  return max_bytes;
}

// Emits bank-conflict-free workgroup reduction across `tid_y` for accumulators
// `r_sp0 .. r_sp{block_spatial - 1}`. Uses a 1-barrier sum for `wg_y <= 8`, an
// unrolled radix-4 tree for power-of-two `wg_y > 8`, and a 2-stage reduction
// for non-power-of-two `wg_y > 8`.
std::string EmitReduction(const FullyConnected::Config& config,
                          int block_spatial) {
  const int ry = config.wg_y;
  if (ry <= 1) {
    return "";
  }
  const bool one_stage = ry <= 8;
  const int rows = one_stage ? (ry - 1) : ry;
  const int lb = config.local_batch_size;
  auto slot = [&](int b, const std::string& r_expr) {
    if (b == 0) {
      return absl::StrCat("temp[(", r_expr, ") * WG_SIZE_X + tid_x]");
    }
    return absl::StrCat("temp[(", b * rows, " + ", r_expr,
                        ") * WG_SIZE_X + tid_x]");
  };

  std::string c =
      absl::StrCat("  __local AccType temp[", lb * rows * config.wg_x, "];\n");
  const int groups = DivideRoundUp(block_spatial, lb);
  for (int g = 0; g < groups; ++g) {
    const int first = g * lb;
    const int count = std::min(lb, block_spatial - first);
    if (one_stage) {
      // Single barrier, (ry - 1) rows, zero tail store.
      c += "  if (tid_y > 0) {\n";
      for (int b = 0; b < count; ++b) {
        absl::StrAppend(&c, "    ", slot(b, "tid_y - 1"), " = r_sp", first + b,
                        ";\n");
      }
      c += "  }\n";
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
      c += "  if (tid_y == 0) {\n";
      for (int k = 0; k < rows; ++k) {
        const std::string k_str = std::to_string(k);
        for (int b = 0; b < count; ++b) {
          absl::StrAppend(&c, "    r_sp", first + b, " += ", slot(b, k_str),
                          ";\n");
        }
      }
      c += "  }\n";
    } else {
      for (int b = 0; b < count; ++b) {
        absl::StrAppend(&c, "  ", slot(b, "tid_y"), " = r_sp", first + b,
                        ";\n");
      }
      if (IsPow2(ry)) {
        // Unrolled radix-4 halves barriers vs binary tree and skips the final
        // store.
        int cur = ry;
        while (cur > 1) {
          const int step = (cur >= 4 && cur % 4 == 0) ? (cur / 4) : (cur / 2);
          const int ways = cur / step;
          c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
          if (step == 1) {
            c += "  if (tid_y == 0) {\n";
          } else {
            absl::StrAppend(&c, "  if (tid_y < ", step, ") {\n");
          }
          for (int b = 0; b < count; ++b) {
            const std::string r = absl::StrCat("r_sp", first + b);
            for (int w = 1; w < ways; ++w) {
              const std::string idx = step == 1
                                          ? std::to_string(w)
                                          : absl::StrCat("tid_y + ", w * step);
              absl::StrAppend(&c, "    ", r, " += ", slot(b, idx), ";\n");
            }
            if (step > 1) {
              absl::StrAppend(&c, "    ", slot(b, "tid_y"), " = ", r, ";\n");
            }
          }
          c += "  }\n";
          cur = step;
        }
      } else {
        // Generic 2-stage reduction for non-power-of-two manual overrides.
        const int s1 = ry <= 64 ? 8 : 16;
        c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
        absl::StrAppend(&c, "  if (tid_y < ", s1, ") {\n");
        for (int off = s1; off < ry; off += s1) {
          const bool guard = (off + s1 > ry);
          if (guard) {
            absl::StrAppend(&c, "    if (tid_y + ", off, " < ", ry, ") {\n");
          }
          const std::string idx = absl::StrCat("tid_y + ", off);
          for (int b = 0; b < count; ++b) {
            absl::StrAppend(&c, "      r_sp", first + b, " += ", slot(b, idx),
                            ";\n");
          }
          if (guard) {
            c += "    }\n";
          }
        }
        for (int b = 0; b < count; ++b) {
          absl::StrAppend(&c, "    ", slot(b, "tid_y"), " = r_sp", first + b,
                          ";\n");
        }
        c += "  }\n";
        c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
        c += "  if (tid_y == 0) {\n";
        for (int k = 1; k < s1; ++k) {
          const std::string k_str = std::to_string(k);
          for (int b = 0; b < count; ++b) {
            absl::StrAppend(&c, "    r_sp", first + b, " += ", slot(b, k_str),
                            ";\n");
          }
        }
        c += "  }\n";
      }
    }
    if (g + 1 < groups) {
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }
  }
  return c;
}

FullyConnected::Config SelectConfig(const FullyConnected::ConvParams& params,
                                    const GpuInfo& gpu_info,
                                    const OHWI& weights_shape,
                                    CalculationsPrecision precision,
                                    DataType src_type) {
  const int3 logical_wg =
      params.wg_size.x != 0 ? params.wg_size
                            : GetWorkGroupSize(params, gpu_info, weights_shape);
  ABSL_CHECK_GE(logical_wg.x, 1);
  ABSL_CHECK_GE(logical_wg.y, 1);
  ABSL_CHECK_EQ(logical_wg.z, 1);
  FullyConnected::Config config;
  config.wg_x = logical_wg.x;
  config.wg_y = logical_wg.y;
  if (config.wg_y > 1) {
    const int block_spatial =
        params.block_size.b * params.block_size.w * params.block_size.h;
    const DataType acc_type = ResolveAccType(precision, src_type);
    const int elem_acc_bytes =
        (acc_type == DataType::kFloat16 && gpu_info.SupportsFP16()) ? 8 : 16;
    const int rows = config.wg_y <= 8 ? (config.wg_y - 1) : config.wg_y;
    const int bytes_per_acc = std::max(1, rows * config.wg_x * elem_acc_bytes);
    const int max_local_bytes = GetMaxLocalBytesPerWorkGroup(gpu_info);
    config.local_batch_size = std::clamp(max_local_bytes / bytes_per_acc, 1,
                                         std::min(8, block_spatial));
  }
  return config;
}

absl::Status ValidateExternalWeights(
    const WeightsDescription& weights_desc, const OHWI& weights_shape,
    CalculationsPrecision precision,
    const ConvRuntimeCheckDesc& runtime_check) {
  if (IsRinged(runtime_check)) {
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
  return absl::OkStatus();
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

  config_ = SelectConfig(conv_params_, gpu_info, weights_shape, precision,
                         src.GetDataType());
  // Keep 2D (wg_x, wg_y, 1) until external callers reading work_group_size_
  // migrate to GetConfig(), after which this can flatten to 1D.
  work_group_size_ = int3(config_.wg_x, config_.wg_y, 1);
  code_ =
      GetFullyConnectedKernelCode(src, dst, precision, gpu_info, weights_desc);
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
  if (IsRinged(conv_params.runtime_check)) {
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
    if (conv_params.sparse_2x4) {
      c += "    uint weights = args.weights.Read(w_idx);\n";
      c += "    uint indexes = args.weights_indices.ReadAsU16(w_idx);\n";
      c += "    ucl::U32Sparse2x4ToU4x16AsVec4x4<SType>(weights, indexes, "
           "w0, w1, w2, w3);\n";
    } else if (fc::IsQuantized(conv_params.weights_type)) {
      if (conv_params.weights_type == DataType::kInt2) {
        c += "    uint w = args.weights.Read(w_idx);\n";
        c += "    ucl::U32x1ToU2x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      } else if (conv_params.weights_type == DataType::kInt4) {
        c += "    uint2 w = args.weights.Read(w_idx);\n";
        c += "    ucl::U32x2ToU4x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      } else {
        c += "    uint4 w = args.weights.Read(w_idx);\n";
        c += "    ucl::U32x4ToU8x16AsVec4x4<SType>(w, w0, w1, w2, w3);\n";
      }
    } else {
      c += "    args.weights.ReadVec16AsVec4x4(w0, w1, w2, w3, w_idx);\n";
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
  if (!weights_desc.IsLinearLayout()) {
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
        c += "    uint w = args.weights.Read(w_idx);\n";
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
        c += "    uint2 w = args.weights.Read(w_idx);\n";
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
        c += "    uint4 w = args.weights.Read(w_idx);\n";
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
    const WeightsDescription& weights_desc) {
  const int block_spatial = conv_params_.block_size.b *
                            conv_params_.block_size.w *
                            conv_params_.block_size.h;
  const bool int8_math = src.GetDataType() == DataType::kInt8;
  const bool is_quantized = fc::IsQuantized(conv_params_.weights_type);
  const bool wg_reduction = config_.wg_y > 1;
  const bool use_linear_idx =
      weights_desc.IsLinearLayout() &&
      (int8_math || !IsRinged(conv_params_.runtime_check));

  std::string c;
  if (int8_math) {
    if (gpu_info.SupportsExtension("cl_qcom_dot_product8")) {
      c += "#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable\n";
    } else if (gpu_info.SupportsExtension("cl_khr_integer_dot_product")) {
      c += "#pragma OPENCL EXTENSION "
           "cl_khr_integer_dot_product : enable\n";
    }
  }
  c += "MAIN_FUNCTION($0) {\n";
  c += "  int tid_x = ucl::GetLocalId<0>();\n";
  if (wg_reduction) {
    c += "  int tid_y = ucl::GetLocalId<1>();\n";
  }
  c += "  int dst_s_wg_offset = ucl::GetGroupId<0>() * WG_SIZE_X;\n";
  c += "  int dst_s = dst_s_wg_offset + tid_x;\n";
  c += fc::GetActiveDstSlices(conv_params_.runtime_check);
  if (wg_reduction) {
    // We require uniform execution for the entire workgroup since we use a
    // memory barrier below.
    c += "  if (dst_s_wg_offset >= dst_end_slice) return;\n";
  } else {
    c += "  if (dst_s >= dst_end_slice) return;\n";
  }
  if (conv_params_.batched_weights) {
    c += fc::GetWeightsBatchId(conv_params_.runtime_batch_ids);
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
  const DataType acc_type = ResolveAccType(precision, src.GetDataType());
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
  if (wg_reduction) {
    c += "  if (dst_s < args.dst_tensor.Slices()) {\n";
  }
  const bool is_block_quantized = fc::IsBlockQuantized(
      conv_params_.weights_type, conv_params_.scale_zp_shape);
  if (use_linear_idx) {
    c += "  int w_row_stride = args.dst_tensor.Slices();\n";
    c += "  int w_idx = dst_s;\n";
    if (conv_params_.batched_weights) {
      c += "  w_idx += w_batch_id * args.src_tensor.Slices() * "
           "w_row_stride;\n";
    }
    if (is_block_quantized) {
      if (wg_reduction) {
        c += "  w_idx += tid_y * args.src_group_size * w_row_stride;\n";
        c += "  int w_group_stride = (WG_SIZE_Y - 1) * args.src_group_size * "
             "w_row_stride;\n";
      }
    } else if (wg_reduction) {
      c += "  w_idx += tid_y * w_row_stride;\n";
      c += "  int w_stride = WG_SIZE_Y * w_row_stride;\n";
    } else {
      c += "  int w_stride = w_row_stride;\n";
    }
  }
  const std::string o_slice = "dst_s";
  if (is_quantized && !int8_math) {
    c += "  Type w_scale;\n";
    c += "  Type w_bias;\n";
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
  const std::string start_slice = wg_reduction ? "tid_y" : "0";
  const std::string slice_stride = wg_reduction ? "WG_SIZE_Y" : "1";
  if (is_block_quantized) {
    c += "  for (int src_group_id = " + start_slice +
         "; src_group_id < args.src_groups; src_group_id += " + slice_stride +
         ") {\n";
    c += fc::ReadScaleZeroPointBlock(o_slice, conv_params_.scale_zp_shape,
                                     conv_params_.has_zero_point,
                                     conv_params_.weights_type);
    c += "  for (int src_sub_id = 0; src_sub_id < args.src_group_size; "
         "src_sub_id += 1) {\n";
    c += "    int src_s = src_group_id * args.src_group_size + src_sub_id;\n";
  } else {
    c += "  for (int src_s = " + start_slice + "; src_s < " + src_end_slices +
         "; src_s += " + slice_stride + ") {\n";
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
    if (is_quantized) {
      const std::string w_scale = "w_scale";
      const std::string w_bias = "w_bias";
      c += fc::WeightsScaleAddBias(w_scale, w_bias, isI4O4, use_fma);
    }
    for (int i = 0; i < block_spatial; ++i) {
      const std::string r_name = "r_sp" + std::to_string(i);
      const std::string src_name = "v" + std::to_string(i);
      c += fc::AccumulateFloat(r_name, src_name, precision, isI4O4, use_fma);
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
    if (dst_slices >= 1024 * 16 && dst_slices % config_.wg_x == 0 &&
        config_.wg_y == 1) {
      c += "    ucl::SyncThreads<WorkGroup, None>();\n";
    }
  }
  if (is_block_quantized) {
    if (use_linear_idx) {
      c += "    w_idx += w_row_stride;\n";
    }
    c += "  } // end for block loop\n";
    if (use_linear_idx && wg_reduction) {
      c += "  w_idx += w_group_stride;\n";
    }
  } else if (use_linear_idx) {
    c += "    w_idx += w_stride;\n";
  }
  c += "  } // end for loop\n";
  if (int8_math) {
    for (int i = 0; i < block_spatial; ++i) {
      const std::string r_name = "r_sp" + std::to_string(i);
      c += fc::AdjustUintSum(r_name, conv_params_.weights_type);
    }
  }
  if (wg_reduction) {
    c += "  } // end if condition\n";
    c += EmitReduction(config_, block_spatial);
    c += "  if (dst_s >= dst_end_slice) return;\n";
    c += "  if (tid_y != 0) return;\n";
  }
  c += fc::GenerateDstWrite(conv_params_.block_size, conv_params_.runtime_check,
                            conv_params_.has_bias, conv_params_.batched_weights,
                            conv_params_.runtime_batch_ids,
                            conv_params_.spatial_groups);
  c += "}\n";

  absl::StrReplaceAll({{"SType", ToUclDataType(dst.GetDataType(), 1)},
                       {"Type", ToUclDataType(dst.GetDataType(), 4)},
                       {"AccSType", ToUclDataType(acc_type, 1)},
                       {"AccType", ToUclDataType(acc_type, 4)},
                       {"WG_SIZE_X", std::to_string(config_.wg_x)},
                       {"WG_SIZE_Y", std::to_string(config_.wg_y)}},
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
  return int3(dst_[0]->Slices(), config_.wg_y * spatial_groups, w_batch_size);
}

FullyConnected FullyConnected::Build(const GpuInfo& gpu_info,
                                     CalculationsPrecision precision,
                                     const TensorDescriptor& src,
                                     const TensorDescriptor& dst,
                                     const OHWI& weights_shape,
                                     const WeightsDescription& weights_desc,
                                     const BuildOptions& options) {
  ConvParams conv_params;
  conv_params.weights_type = options.external_weights
                                 ? fc::GetDataTypeForWeights(weights_desc.type)
                                 : weights_desc.type;
  if (options.external_weights) {
    if (options.external_weights->scale) {
      conv_params.scale_zp_shape = options.external_weights->scale_zp_shape;
    }
    conv_params.has_zero_point =
        options.external_weights->zero_point != nullptr ||
        options.external_weights->scalar_zero_point.has_value();
    conv_params.has_scalar_scale =
        options.external_weights->scale == nullptr &&
        options.external_weights->scalar_scale.has_value();
    conv_params.has_scalar_zero_point =
        options.external_weights->zero_point == nullptr &&
        options.external_weights->scalar_zero_point.has_value();
  }
  conv_params.batched_weights = weights_shape.h != 1;
  conv_params.softmax_input_activation = options.src_exp != nullptr;
  conv_params.has_bias = options.bias != nullptr;
  conv_params.sparse_2x4 = options.sparse_2x4;
  if (options.batch_ids) {
    conv_params.runtime_batch_ids =
        options.dst_shape_ptr ? options.dst_shape_ptr->h : 1;
  }
  conv_params.runtime_check = options.runtime_check;
  if (options.dst_shape_ptr) {
    conv_params.dst_shape = *options.dst_shape_ptr;
  }
  const int max_tile = GetRecommendedMaxTotalSpatialSize(gpu_info, precision);
  if (options.runtime_check.packed_groups.has_value()) {
    conv_params.block_size = BHWC(1, 1, 4, 1);
    if (options.dst_shape_ptr) {
      const int average_task_size =
          DivideRoundUp(options.dst_shape_ptr->w,
                        options.runtime_check.packed_groups->num_groups);
      conv_params.block_size.w = std::min(max_tile, average_task_size);
    }
    conv_params.wg_size = int3(64, 1, 1);
  } else {
    conv_params.block_size = fc::GetBlockSize(
        options.dst_shape_ptr, conv_params.batched_weights, max_tile);
    conv_params.spatial_groups =
        HasSpatialGroups(options.dst_shape_ptr, conv_params.block_size,
                         conv_params.batched_weights);
  }
  if (options.wg_size) {
    conv_params.wg_size = *options.wg_size;
  }
  OHWI effective_weights_shape = weights_shape;
  if (options.sparse_2x4) {
    effective_weights_shape.i *= 2;
  }
  FullyConnected result(src, dst, precision, gpu_info, effective_weights_shape,
                        weights_desc, conv_params);
  if (options.batch_ids) {
    result.AddSrcTensor("batch_ids", *options.batch_ids);
  }
  if (options.spatial_weights) {
    result.AddSrcTensor("weights", *options.spatial_weights);
  } else if (options.external_weights) {
    if (options.sparse_2x4) {
      fc::AddSparseWeightsArguments(*options.external_weights, /*vec_size=*/16,
                                    &result);
    } else {
      const int vec_size = IsRinged(conv_params.runtime_check) ? 4 : 16;
      fc::AddWeightsArguments(*options.external_weights, vec_size, &result);
    }
  }
  if (options.bias) {
    result.AddSrcTensor("biases", *options.bias);
  }
  if (options.src_exp) {
    result.AddSrcTensor("src_exp", *options.src_exp);
  }
  if (!options.batch_ids && !options.sparse_2x4) {
    fc::AddRuntimeParam(options.runtime_check, &result);
  }
  return result;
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
  ABSL_CHECK(!runtime_check.packed_groups.has_value());
  WeightsDescription weights_desc;
  weights_desc.type = definition.src_tensors[1].GetDataType();
  weights_desc.layout = WeightsLayout::kUnknown;  // Using Spatial tensor as
                                                  // weights.
  FullyConnected::BuildOptions options;
  options.spatial_weights = &definition.src_tensors[1];
  options.bias = bias;
  options.dst_shape_ptr = dst_shape_ptr;
  options.runtime_check = runtime_check;
  options.wg_size = wg_size;
  return FullyConnected::Build(gpu_info, precision, definition.src_tensors[0],
                               definition.dst_tensors[0], weights_shape,
                               weights_desc, options);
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

absl::StatusOr<FullyConnected> CreateFullyConnectedExternalWeights(
    const GpuInfo& gpu_info, CalculationsPrecision precision,
    const TensorDescriptor& src, const TensorDescriptor& dst,
    const ExternalWeights& weights, const TensorDescriptor* bias,
    const BHWC* dst_shape_ptr, const TensorDescriptor* src_exp,
    const ConvRuntimeCheckDesc& runtime_check, const int3* wg_size) {
  ABSL_RETURN_IF_ERROR(ValidateExternalWeights(weights.desc, weights.shape,
                                               precision, runtime_check));
  FullyConnected::BuildOptions options;
  options.external_weights = &weights;
  options.bias = bias;
  options.dst_shape_ptr = dst_shape_ptr;
  options.src_exp = src_exp;
  options.runtime_check = runtime_check;
  options.wg_size = wg_size;
  return FullyConnected::Build(gpu_info, precision, src, dst, weights.shape,
                               weights.desc, options);
}

absl::StatusOr<FullyConnected> CreateFullyConnectedWeightsBatchIds(
    const GpuInfo& gpu_info, CalculationsPrecision precision,
    const TensorDescriptor& src, const TensorDescriptor& batch_ids,
    const TensorDescriptor& dst, const ExternalWeights& weights,
    const TensorDescriptor* bias, const BHWC* dst_shape_ptr) {
  FullyConnected::BuildOptions options;
  options.external_weights = &weights;
  options.batch_ids = &batch_ids;
  options.bias = bias;
  options.dst_shape_ptr = dst_shape_ptr;
  return FullyConnected::Build(gpu_info, precision, src, dst, weights.shape,
                               weights.desc, options);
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
  FullyConnected::BuildOptions options;
  options.external_weights = &weights;
  options.bias = bias;
  options.dst_shape_ptr = dst_shape_ptr;
  options.sparse_2x4 = true;
  options.wg_size = wg_size;
  return FullyConnected::Build(gpu_info, precision, src, dst, weights.shape,
                               weights.desc, options);
}

}  // namespace ml_drift
