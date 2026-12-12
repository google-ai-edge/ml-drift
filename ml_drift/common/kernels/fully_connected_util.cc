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

#include "ml_drift/common/kernels/fully_connected_util.h"

#include <algorithm>
#include <string>

#include "absl/strings/str_replace.h"
#include "absl/strings/substitute.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace fc {
namespace {
inline int GetRangeShift(DataType type) {
  if (type == DataType::kInt8) {
    return 128;
  } else if (type == DataType::kInt4) {
    return 8;
  } else if (type == DataType::kInt2) {
    return 2;
  } else {
    return 0;
  }
}
}  // namespace

void AddRuntimeParam(const ConvRuntimeCheckDesc& runtime_check,
                     GPUOperation* op) {
  bool has_runtime_check = false;
  if (runtime_check.src_end_ch_index.has_value()) {
    op->args_.AddInt("src_end_ch_index", *runtime_check.src_end_ch_index);
    has_runtime_check = true;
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
  if (runtime_check.ring_o_offset_index.has_value()) {
    op->args_.AddInt("ring_o_offset_index", *runtime_check.ring_o_offset_index);
    has_runtime_check = true;
  }
  if (runtime_check.ring_i_offset_index.has_value()) {
    op->args_.AddInt("ring_i_offset_index", *runtime_check.ring_i_offset_index);
    has_runtime_check = true;
  }
  if (has_runtime_check) {
    BufferDescriptor desc;
    desc.element_type = DataType::kInt32;
    desc.element_size = 1;
    op->AddSrcBuffer("params", desc);
  }
}

std::string ReadScaleZeroPointBlock(const std::string& o_slice,
                                    const OHWI& scale_zp_shape,
                                    bool has_zero_point, DataType weights_type,
                                    const std::string& arg_suffix) {
  std::string c;
  const int range_shift = GetRangeShift(weights_type);
  std::string coords = o_slice + ", 0, src_group_id";
  if (scale_zp_shape.h != 1) {
    coords = o_slice + ", w_batch_id, src_group_id";
  }
  c += "    w_scale = args.weights_scale" + arg_suffix + ".Read(" + coords +
       ");\n";
  if (has_zero_point) {
    c += "    Type w_zp = args.weights_zero_point" + arg_suffix + ".Read(" +
         coords + ");\n";
    c += "    w_bias = -w_scale * (ucl::Init<Type>(" +
         std::to_string(range_shift) + ") + w_zp);\n";
  } else {
    c += "    w_bias = -w_scale * ucl::Init<Type>(" +
         std::to_string(range_shift) + ".0f);\n";
  }
  return c;
}

std::string ReadScaleOffsetBlock(const std::string& o_slice,
                                 const OHWI& scale_zp_shape,
                                 bool has_zero_point, DataType weights_type,
                                 const std::string& arg_suffix) {
  std::string c;
  const int range_shift = GetRangeShift(weights_type);
  std::string coords = o_slice + ", 0, src_group_id";
  if (scale_zp_shape.h != 1) {
    coords = o_slice + ", w_batch_id, src_group_id";
  }
  c += "    w_scale = args.weights_scale" + arg_suffix + ".Read(" + coords +
       ");\n";
  if (has_zero_point) {
    c += "    Type w_zp = args.weights_zero_point" + arg_suffix + ".Read(" +
         coords + ");\n";
    c += "    AccType w_offset = ucl::Init<AccType>(" +
         std::to_string(range_shift) +
         ".0f) + ucl::Convert<AccType>(w_zp);\n";
  } else {
    c += "    AccType w_offset = ucl::Init<AccType>(" +
         std::to_string(range_shift) + ".0f);\n";
  }
  return c;
}

std::string ReadScaleZeroPointLinear(const std::string& o_slice,
                                     const OHWI& scale_zp_shape,
                                     bool has_zero_point, DataType weights_type,
                                     const std::string& arg_suffix) {
  std::string c;
  const int range_shift = GetRangeShift(weights_type);
  std::string coords = o_slice;
  if (scale_zp_shape.h != 1) {
    coords += ", w_batch_id, 0";
  }
  c += "  w_scale = args.weights_scale" + arg_suffix + ".Read(" + coords +
       ");\n";
  if (has_zero_point) {
    c += "  Type w_zp = args.weights_zero_point" + arg_suffix + ".Read(" +
         coords + ");\n";
    c += "  w_bias = -w_scale * (ucl::Init<Type>(" +
         std::to_string(range_shift) + ") + w_zp);\n";
  } else {
    c += "  w_bias = -w_scale * (ucl::Init<Type>(" +
         std::to_string(range_shift) + ".0f));\n";
  }
  return c;
}

std::string ReadScaleZeroPointScalar(bool has_zero_point,
                                     DataType weights_type,
                                     bool has_scalar_scale,
                                     bool has_scalar_zero_point) {
  std::string c;
  const int range_shift = GetRangeShift(weights_type);
  if (has_scalar_scale) {
    c += "  w_scale = "
         "ucl::Convert<Type>(ucl::Init<float4>(args.scale));\n";
  } else {
    c += "  w_scale = args.weights_scale.Read(0);\n";
    c += "  w_scale = ucl::Init<Type>(w_scale.x);\n";
  }
  if (has_zero_point) {
    if (has_scalar_zero_point) {
      c += "  Type w_zp = "
           "ucl::Convert<Type>(ucl::Init<float4>(args.zero_point));\n";
    } else {
      c += "  Type w_zp = args.weights_zero_point.Read(0);\n";
      c += "  w_zp = ucl::Init<Type>(w_zp.x);\n";
    }
    c += "  w_bias = -w_scale * (ucl::Init<Type>(" +
         std::to_string(range_shift) + ") + w_zp);\n";
  } else {
    c += "  w_bias = -w_scale * (ucl::Init<Type>(" +
         std::to_string(range_shift) + ".0f));\n";
  }
  return c;
}

std::string WeightsScaleAddBias(const std::string& w_scale,
                                const std::string& w_bias, bool isI4O4,
                                bool use_fma) {
  std::string c;
  if (isI4O4) {
    if (use_fma) {
      c += "    w0 = fma(w0, " + w_scale + ", " + w_bias + ");\n";
      c += "    w1 = fma(w1, " + w_scale + ", " + w_bias + ");\n";
      c += "    w2 = fma(w2, " + w_scale + ", " + w_bias + ");\n";
      c += "    w3 = fma(w3, " + w_scale + ", " + w_bias + ");\n";
    } else {
      c += "    w0 = w0 * " + w_scale + " + " + w_bias + ";\n";
      c += "    w1 = w1 * " + w_scale + " + " + w_bias + ";\n";
      c += "    w2 = w2 * " + w_scale + " + " + w_bias + ";\n";
      c += "    w3 = w3 * " + w_scale + " + " + w_bias + ";\n";
    }
  } else {
    c += "    w0 = w0 * " + w_scale + ".x + " + w_bias + ".x;\n";
    c += "    w1 = w1 * " + w_scale + ".y + " + w_bias + ".y;\n";
    c += "    w2 = w2 * " + w_scale + ".z + " + w_bias + ".z;\n";
    c += "    w3 = w3 * " + w_scale + ".w + " + w_bias + ".w;\n";
  }
  return c;
}

std::string AccumulateFloat(const std::string& r_name,
                            const std::string& src_name,
                            CalculationsPrecision precision, bool isI4O4,
                            bool use_fma, bool widen_operands) {
  std::string c;
  if (precision != CalculationsPrecision::kF32F16) {
    if (isI4O4) {
      if (use_fma) {
        c += "    $0 = fma(ucl::Init<Type>($1.x), w0, $0);\n";
        c += "    $0 = fma(ucl::Init<Type>($1.y), w1, $0);\n";
        c += "    $0 = fma(ucl::Init<Type>($1.z), w2, $0);\n";
        c += "    $0 = fma(ucl::Init<Type>($1.w), w3, $0);\n";
      } else {
        c += "    $0 += $1.x * w0;\n";
        c += "    $0 += $1.y * w1;\n";
        c += "    $0 += $1.z * w2;\n";
        c += "    $0 += $1.w * w3;\n";
      }
    } else {
      c += "    $0.x += dot($1, w0);\n";
      c += "    $0.y += dot($1, w1);\n";
      c += "    $0.z += dot($1, w2);\n";
      c += "    $0.w += dot($1, w3);\n";
    }
  } else if (widen_operands) {
    c += "    {\n";
    c += "      AccType vc = ucl::Convert<AccType>($1);\n";
    c += "      AccType wc0 = ucl::Convert<AccType>(w0);\n";
    c += "      AccType wc1 = ucl::Convert<AccType>(w1);\n";
    c += "      AccType wc2 = ucl::Convert<AccType>(w2);\n";
    c += "      AccType wc3 = ucl::Convert<AccType>(w3);\n";
    if (isI4O4) {
      if (use_fma) {
        c += "      $0 = fma(ucl::Init<AccType>(vc.x), wc0, $0);\n";
        c += "      $0 = fma(ucl::Init<AccType>(vc.y), wc1, $0);\n";
        c += "      $0 = fma(ucl::Init<AccType>(vc.z), wc2, $0);\n";
        c += "      $0 = fma(ucl::Init<AccType>(vc.w), wc3, $0);\n";
      } else {
        c += "      $0 += vc.x * wc0;\n";
        c += "      $0 += vc.y * wc1;\n";
        c += "      $0 += vc.z * wc2;\n";
        c += "      $0 += vc.w * wc3;\n";
      }
    } else {
      c += "      $0.x += dot(vc, wc0);\n";
      c += "      $0.y += dot(vc, wc1);\n";
      c += "      $0.z += dot(vc, wc2);\n";
      c += "      $0.w += dot(vc, wc3);\n";
    }
    c += "    }\n";
  } else {
    if (isI4O4) {
      c += "    $0 += ucl::Convert<AccType>($1.x * w0 + $1.y * w1 + $1.z * w2 "
           "+ $1.w * w3);\n";
    } else {
      c += "    $0.x += ucl::Convert<AccSType>(dot($1, w0));\n";
      c += "    $0.y += ucl::Convert<AccSType>(dot($1, w1));\n";
      c += "    $0.z += ucl::Convert<AccSType>(dot($1, w2));\n";
      c += "    $0.w += ucl::Convert<AccSType>(dot($1, w3));\n";
    }
  }
  return absl::Substitute(c, r_name, src_name);
}

std::string AccumulateCenteredFloat(const std::string& r_name,
                                    const std::string& src_name,
                                    const std::string& offset_name,
                                    CalculationsPrecision precision,
                                    bool isI4O4, bool has_zero_point,
                                    bool use_fma) {
  std::string c = "    {\n";
  const bool widen = precision == CalculationsPrecision::kF32F16;
  std::string vc_name = src_name;
  if (widen) {
    c += "      AccType vc = ucl::Convert<AccType>(" + src_name + ");\n";
    vc_name = "vc";
  }
  const std::string w_expr[4] = {
      widen ? "ucl::Convert<AccType>(w0)" : "w0",
      widen ? "ucl::Convert<AccType>(w1)" : "w1",
      widen ? "ucl::Convert<AccType>(w2)" : "w2",
      widen ? "ucl::Convert<AccType>(w3)" : "w3",
  };
  if (isI4O4 || !has_zero_point) {
    for (int i = 0; i < 4; ++i) {
      c += "      AccType wc" + std::to_string(i) + " = " + w_expr[i] + " - " +
           offset_name + ";\n";
    }
  } else {
    const char comps[4] = {'x', 'y', 'z', 'w'};
    for (int i = 0; i < 4; ++i) {
      c += "      AccType wc" + std::to_string(i) + " = " + w_expr[i] +
           " - ucl::Init<AccType>(" + offset_name + "." + comps[i] + ");\n";
    }
  }
  if (isI4O4) {
    if (use_fma) {
      c += "      " + r_name + " = fma(ucl::Init<AccType>(" + vc_name +
           ".x), wc0, " + r_name + ");\n";
      c += "      " + r_name + " = fma(ucl::Init<AccType>(" + vc_name +
           ".y), wc1, " + r_name + ");\n";
      c += "      " + r_name + " = fma(ucl::Init<AccType>(" + vc_name +
           ".z), wc2, " + r_name + ");\n";
      c += "      " + r_name + " = fma(ucl::Init<AccType>(" + vc_name +
           ".w), wc3, " + r_name + ");\n";
    } else {
      c += "      " + r_name + " += " + vc_name + ".x * wc0;\n";
      c += "      " + r_name + " += " + vc_name + ".y * wc1;\n";
      c += "      " + r_name + " += " + vc_name + ".z * wc2;\n";
      c += "      " + r_name + " += " + vc_name + ".w * wc3;\n";
    }
  } else {
    c += "      " + r_name + ".x += dot(" + vc_name + ", wc0);\n";
    c += "      " + r_name + ".y += dot(" + vc_name + ", wc1);\n";
    c += "      " + r_name + ".z += dot(" + vc_name + ", wc2);\n";
    c += "      " + r_name + ".w += dot(" + vc_name + ", wc3);\n";
  }
  c += "    }\n";
  return c;
}

std::string AccumulateUint(const std::string& r_name,
                           const std::string& src_name,
                           const GpuInfo& gpu_info) {
  std::string c = R"(
  $0.x = $2($1, w0, $0.x);
  $0.y = $2($1, w1, $0.y);
  $0.z = $2($1, w2, $0.z);
  $0.w = $2($1, w3, $0.w);
  $3 = $2($1, 16843009u, $3);
  )";
  std::string acc_func;
  if (gpu_info.SupportsExtension("cl_qcom_dot_product8")) {
    acc_func = "qcom_dot8_acc";
  } else if (gpu_info.SupportsExtension("cl_khr_integer_dot_product")) {
    acc_func = "dot_acc_sat_4x8packed_su_int";
  }
  const std::string sum_name = r_name + "_sum";
  return absl::Substitute(c, r_name, src_name, acc_func, sum_name);
}

std::string AdjustUintSum(const std::string& r_name, DataType weights_type) {
  return absl::Substitute(
      "  $0 -= $0_sum * " + std::to_string(GetRangeShift(weights_type)) + ";\n",
      r_name);
}

std::string GetActiveDstSlices(const ConvRuntimeCheckDesc& runtime_check) {
  std::string c;
  if (runtime_check.dst_end_ch_index.has_value()) {
    c += "  int dst_end_slice = " +
         runtime_check.GetRuntimeEndSlice(
             "args.params.Read(args.dst_end_ch_index)",
             "args.dst_tensor.Slices()") +
         ";\n";
  } else {
    c += "  int dst_end_slice = args.dst_tensor.Slices();\n";
  }
  return c;
}

std::string GetRingOOffset(const ConvRuntimeCheckDesc& runtime_check) {
  std::string c;
  c += "  int ring_o_offset = args.params.Read(" +
       std::to_string(runtime_check.ring_o_offset_index.value()) + ");\n";
  c += "  int ring_size = " + std::to_string(runtime_check.ring_size.value()) +
       ";\n";
  return c;
}

std::string GetRingIOffset(const ConvRuntimeCheckDesc& runtime_check) {
  std::string c;
  c += "  int ring_i_offset = args.params.Read(" +
       std::to_string(runtime_check.ring_i_offset_index.value()) + ");\n";
  c += "  int ring_size = " + std::to_string(runtime_check.ring_size.value()) +
       ";\n";
  return c;
}

std::string GetPackedGroupsParams(const ConvRuntimeCheckDesc& runtime_check,
                                  int dim_id, int block_size) {
  std::string c;
  c += "  int dst_w = ucl::GetGroupId<" + std::to_string(dim_id) + ">();\n";
  c += "  int w_group_size = args.params.Read(args.packed_params_offset + "
       "w_batch_id);\n";
  c += "  int w_group_offset = args.params.Read(args.packed_params_offset + "
       "w_batch_id + " +
       std::to_string(runtime_check.packed_groups->num_groups) + ");\n";
  c += "  int wg_first_w = dst_w * " + std::to_string(block_size) + ";\n";
  c += "  if (wg_first_w >= w_group_size) return;\n";
  c += "  dst_w = w_group_offset + dst_w * " + std::to_string(block_size) +
       ";\n";
  return c;
}

std::string GetWeightsBatchId(int runtime_batch_ids) {
  std::string c;
  c += "  int dst_h = ucl::GetGroupId<2>();\n";
  if (runtime_batch_ids) {
    c += "  int w_batch_id;\n";
    c += "  args.batch_ids.ReadPerChannel<int>(w_batch_id, 0, 0, "
         "dst_h);\n";
  } else {
    c += "  int w_batch_id = dst_h;\n";
  }
  return c;
}

int GetLocalBatchSize(const GpuInfo& gpu_info, CalculationsPrecision precision,
                      int block_spatial, const int3& work_group_size) {
  int local_batch_size = block_spatial;
  if (local_batch_size > 8) {
    for (int i = 8; i > 0; i--) {
      if (block_spatial % i == 0) {
        local_batch_size = i;
        break;
      }
    }
  }
  if (gpu_info.IsAdreno() && gpu_info.adreno_info.IsLowEnd()) {
    local_batch_size = 1;
  }

  const int data_type_size =
      precision == CalculationsPrecision::kF16 && gpu_info.SupportsFP16() ? 2
                                                                          : 4;
  const int wg_storage_size_per_flt4 =
      work_group_size.x * work_group_size.y * data_type_size * 4;
  const int max_wg_storage =
      gpu_info.IsApiWebGpu()
          ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
          : 16384;
  while (local_batch_size > 1 &&
         (wg_storage_size_per_flt4 * local_batch_size > max_wg_storage ||
          block_spatial % local_batch_size != 0)) {
    --local_batch_size;
  }
  return local_batch_size;
}

int GetFixedSubgroupSizeForShuffleDown(const GpuInfo& gpu_info) {
  if (gpu_info.IsApiWebGpu()) {
    if (!gpu_info.webgpu_info.supports_subgroups ||
        !gpu_info.webgpu_info.supports_subgroup_id) {
      return 0;
    }
    if (gpu_info.webgpu_info.min_subgroup_size ==
            gpu_info.webgpu_info.max_subgroup_size &&
        gpu_info.webgpu_info.min_subgroup_size > 1) {
      return static_cast<int>(gpu_info.webgpu_info.min_subgroup_size);
    }
    return 0;
  }
  if (gpu_info.IsApiMetal()) {
    if (gpu_info.metal_info.IsMslVersionEqualOrHigher(2) &&
        gpu_info.supported_wave_sizes.size() == 1 &&
        gpu_info.supported_wave_sizes[0] > 1) {
      return gpu_info.supported_wave_sizes[0];
    }
    return 0;
  }
  if (gpu_info.IsApiOpenCl()) {
    if (gpu_info.SupportsExtension("cl_khr_subgroups") &&
        gpu_info.SupportsExtension("cl_khr_subgroup_shuffle_relative") &&
        gpu_info.supported_wave_sizes.size() == 1 &&
        gpu_info.supported_wave_sizes[0] > 1) {
      return gpu_info.supported_wave_sizes[0];
    }
    return 0;
  }
  return 0;
}

std::string GetSubgroupReductionCode(const GpuInfo& gpu_info,
                                     CalculationsPrecision precision,
                                     int block_spatial,
                                     const int3& work_group_size,
                                     int wave_size) {
  std::string c;
  // linear_tid = tid.y * WG_SIZE_X + tid.x, so lanes with the same tid.x inside
  // a subgroup of size wave_size are separated by multiples of WG_SIZE_X.
  const bool shuffle_vec4 =
      gpu_info.IsApiMetal() || gpu_info.IsApiWebGpu() || gpu_info.IsGlsl() ||
      (gpu_info.IsApiOpenCl() &&
       gpu_info.SupportsExtension("cl_khr_subgroup_extended_types"));
  for (int delta = wave_size / 2; delta >= work_group_size.x; delta /= 2) {
    const std::string delta_str = std::to_string(delta) + "u";
    for (int sp_id = 0; sp_id < block_spatial; ++sp_id) {
      const std::string r_name = "r_sp" + std::to_string(sp_id);
      if (shuffle_vec4) {
        c += "  " + r_name + " += ucl::SubGroupShuffleDown(" + r_name + ", " +
             delta_str + ");\n";
      } else {
        c += "  " + r_name + ".x += ucl::SubGroupShuffleDown(" + r_name +
             ".x, " + delta_str + ");\n";
        c += "  " + r_name + ".y += ucl::SubGroupShuffleDown(" + r_name +
             ".y, " + delta_str + ");\n";
        c += "  " + r_name + ".z += ucl::SubGroupShuffleDown(" + r_name +
             ".z, " + delta_str + ");\n";
        c += "  " + r_name + ".w += ucl::SubGroupShuffleDown(" + r_name +
             ".w, " + delta_str + ");\n";
      }
    }
  }
  const int y_per_wave = wave_size / work_group_size.x;
  const int num_waves = work_group_size.y / y_per_wave;
  if (num_waves <= 1) {
    return c;
  }
  const int3 reduced_wg_size(work_group_size.x, num_waves, 1);
  const int local_batch_size =
      GetLocalBatchSize(gpu_info, precision, block_spatial, reduced_wg_size);
  c += "  __local AccType temp";
  if (local_batch_size != 1) {
    c += "[" + std::to_string(local_batch_size) + "]";
  }
  c += "[" + std::to_string(work_group_size.x * num_waves) + "];\n";
  c += "  int wave_id = tid.y / " + std::to_string(y_per_wave) + ";\n";
  const std::string is_wave_leader =
      "(tid.y % " + std::to_string(y_per_wave) + ") == 0";
  const int upload_groups = DivideRoundUp(block_spatial, local_batch_size);
  for (int group = 0; group < upload_groups; ++group) {
    const int first = group * local_batch_size;
    const int last =
        std::min(block_spatial - 1, first + local_batch_size - 1);
    if (num_waves <= 16) {
      // Single-barrier linear combine across waves with contiguous tid.x
      // layout to avoid shared-memory bank conflicts.
      c += "  if (" + is_wave_leader + ") {\n";
      for (int sp_id = first; sp_id <= last; ++sp_id) {
        const std::string local_mem =
            local_batch_size == 1
                ? "temp"
                : "temp[" + std::to_string(sp_id - first) + "]";
        c += "    " + local_mem + "[wave_id * WG_SIZE_X + tid.x] = r_sp" +
             std::to_string(sp_id) + ";\n";
      }
      c += "  }\n";
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
      c += "  if (tid.y == 0) {\n";
      for (int w = 1; w < num_waves; ++w) {
        for (int sp_id = first; sp_id <= last; ++sp_id) {
          const std::string local_mem =
              local_batch_size == 1
                  ? "temp"
                  : "temp[" + std::to_string(sp_id - first) + "]";
          c += "    r_sp" + std::to_string(sp_id) + " += " + local_mem + "[" +
               std::to_string(w) + " * WG_SIZE_X + tid.x];\n";
        }
      }
      c += "  }\n";
    } else {
      c += GetReductionCode(first, last, local_batch_size, "tid.x", "wave_id",
                            std::to_string(num_waves), "temp", is_wave_leader);
    }
    if (group != upload_groups - 1) {
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }
  }
  return c;
}

std::string GetReductionCode(int first, int last, int local_batch_size,
                             const std::string& thread_id,
                             const std::string& reduction_local_id,
                             const std::string& reduction_size,
                             const std::string& mem_name,
                             const std::string& load_check) {
  std::string c;
  for (int sp_id = first; sp_id <= last; ++sp_id) {
    const std::string local_mem =
        local_batch_size == 1
            ? "MEM_NAME"
            : "MEM_NAME[" + std::to_string(sp_id - first) + "]";
    if (!load_check.empty()) {
      c += "  if (" + load_check + ") {\n";
    }
    c += "  " + local_mem + "[T_ID * R_SIZE + R_ID] = r_sp" +
         std::to_string(sp_id) + ";\n";
    if (!load_check.empty()) {
      c += "  }\n";
    }
  }
  c += "  for (int stride = R_SIZE / 2; stride > 0; stride /= 2) {\n";
  c += "    ucl::SyncThreads<WorkGroup, Local>();\n";
  if (!load_check.empty()) {
    c += "    if ((" + load_check + ") && R_ID < stride) {\n";
  } else {
    c += "    if (R_ID < stride) {\n";
  }
  for (int sp_id = first; sp_id <= last; ++sp_id) {
    const std::string local_mem =
        local_batch_size == 1
            ? "MEM_NAME"
            : "MEM_NAME[" + std::to_string(sp_id - first) + "]";
    c += "      r_sp" + std::to_string(sp_id) + " += " + local_mem +
         "[T_ID * R_SIZE + R_ID + stride];\n";
    c += "      " + local_mem + "[T_ID * R_SIZE + R_ID] = r_sp" +
         std::to_string(sp_id) + ";\n";
  }
  c += "    }\n";
  c += "  }\n";
  return absl::StrReplaceAll(c, {{"MEM_NAME", mem_name},
                                 {"R_SIZE", reduction_size},
                                 {"T_ID", thread_id},
                                 {"R_ID", reduction_local_id}});
}

std::string GenerateDstWrite(const BHWC& block_size,
                             const ConvRuntimeCheckDesc& runtime_check,
                             bool has_bias, bool batched_weights,
                             int runtime_batch_ids, bool spatial_groups,
                             bool widen_bias_add) {
  std::string c;
  if (has_bias) {
    c += "  Type bias_value = args.biases.Read(dst_s);\n";
  }
  const int block_spatial = block_size.b * block_size.w * block_size.h;
  for (int sp_id = 0; sp_id < block_spatial; ++sp_id) {
    const int3 bhw = GetBlockSpatialCoords(sp_id, block_size);
    std::string b_coord = std::to_string(bhw.x);
    std::string x_coord = std::to_string(bhw.z);
    std::string y_coord = std::to_string(bhw.y);
    if (batched_weights) {
      y_coord = "dst_h";
    }
    if (spatial_groups) {
      b_coord = "dst_b + " + std::to_string(bhw.x);
      x_coord = "dst_w + " + std::to_string(bhw.z);
      if (!batched_weights) {
        y_coord = "dst_h + " + std::to_string(bhw.y);
      }
      c += "  if (" + x_coord + " < args.dst_tensor.Width() && " + y_coord +
           " < args.dst_tensor.Height() && " + b_coord +
           " < args.dst_tensor.Batch()) {\n";
    } else if (runtime_check.packed_groups.has_value()) {
      x_coord = "dst_w + " + x_coord;
      y_coord = "0";
      c += "  if (" + x_coord + " < w_group_offset + w_group_size) {\n";
    } else if (block_spatial != 1) {
      // without this fake if causing(Adreno 830, OpenCL):
      // Failed to clEnqueueNDRangeKernel - Invalid work group size: {64, 4, 1}
      c +=
          "  if (" + std::to_string(-sp_id) + " < args.dst_tensor.Width()) {\n";
    }
    const std::string r_name = "r_sp" + std::to_string(sp_id);
    if (has_bias && widen_bias_add) {
      c += "  args.dst_tensor::type res_value = "
           "ucl::Convert<args.dst_tensor::type>(" +
           r_name + " + ucl::Convert<AccType>(bias_value));\n";
    } else {
      c += "  args.dst_tensor::type res_value = "
           "ucl::Convert<args.dst_tensor::type>(" +
           r_name + ");\n";
      if (has_bias) {
        c += "  res_value += bias_value;\n";
      }
    }
    c += "  args.dst_tensor.Write(res_value, " + x_coord + ", " + y_coord +
         ", dst_s, " + b_coord + ");\n";
    if (runtime_check.packed_groups.has_value() || block_spatial != 1 ||
        spatial_groups) {
      c += "  }\n";
    }
  }
  return c;
}

void AddWeightsScaleZeroPointArguments(const ExternalWeights& weights,
                                       GPUOperation* op) {
  if (weights.scale) {
    op->AddSrcTensor("weights_scale", *weights.scale);
  } else if (weights.scalar_scale.has_value()) {
    op->args_.AddFloat("scale", *weights.scalar_scale);
  }
  if (weights.zero_point) {
    op->AddSrcTensor("weights_zero_point", *weights.zero_point);
  } else if (weights.scalar_zero_point.has_value()) {
    op->args_.AddFloat("zero_point", *weights.scalar_zero_point);
  }
}

void AddWeightsArguments(const ExternalWeights& weights, int vec_size,
                         GPUOperation* op) {
  if (weights.desc.type == DataType::kFloat32 ||
      weights.desc.type == DataType::kFloat16) {
    if (weights.desc.IsLinearLayout()) {
      BufferDescriptor desc;
      desc.element_type = weights.desc.type;
      desc.element_size = vec_size;
      op->AddSrcBuffer("weights", desc);
    } else {
      // Texture based weights, stored as 4 separate 2D textures.
      TensorDescriptor desc{weights.desc.type, TensorStorageType::kTexture2D,
                            Layout::kHW};
      for (int i = 0; i < 4; ++i) {
        const std::string name = "weights" + std::to_string(i);
        op->AddSrcTensor(name, desc);
      }
    }
  } else if (weights.desc.type == DataType::kUint8) {
    if (weights.desc.IsLinearLayout()) {
      BufferDescriptor desc;
      desc.element_type = DataType::kUint32;
      desc.element_size = vec_size / 4;
      op->AddSrcBuffer("weights", desc);
    } else {
      TensorDescriptor desc = TensorDescriptor(
          DataType::kUint32, TensorStorageType::kTexture2D, Layout::kHW);
      op->AddSrcTensor("weights", desc);
    }
  } else if (weights.desc.type == DataType::kUint4) {
    if (weights.desc.IsLinearLayout()) {
      BufferDescriptor desc;
      desc.element_type = DataType::kUint32;
      desc.element_size = vec_size / 8;
      op->AddSrcBuffer("weights", desc);
    } else {
      DataType texture_type = DataType::kUint16;
      if (vec_size == 32) {
        texture_type = DataType::kUint32;
      }
      TensorDescriptor desc = TensorDescriptor(
          texture_type, TensorStorageType::kTexture2D, Layout::kHW);
      op->AddSrcTensor("weights", desc);
    }
  } else if (weights.desc.type == DataType::kUint2) {
    if (weights.desc.IsLinearLayout()) {
      BufferDescriptor desc;
      desc.element_type = DataType::kUint32;
      desc.element_size = vec_size / 16;
      op->AddSrcBuffer("weights", desc);
    } else {
      DataType texture_type = DataType::kUint8;
      if (vec_size == 32) {
        texture_type = DataType::kUint16;
      } else if (vec_size == 64) {
        texture_type = DataType::kUint32;
      }
      TensorDescriptor desc = TensorDescriptor(
          texture_type, TensorStorageType::kTexture2D, Layout::kHW);
      op->AddSrcTensor("weights", desc);
    }
  }

  AddWeightsScaleZeroPointArguments(weights, op);
}

void AddSparseWeightsArguments(const ExternalWeights& weights, int vec_size,
                               GPUOperation* op) {
  BufferDescriptor desc;
  desc.element_type = DataType::kUint32;
  desc.element_size = vec_size / 16;
  op->AddSrcBuffer("weights", desc);

  BufferDescriptor desc_indices;
  desc_indices.element_type = DataType::kUint32;
  desc_indices.element_size = 1;
  op->AddSrcBuffer("weights_indices", desc_indices);

  AddWeightsScaleZeroPointArguments(weights, op);
}

bool IsQuantized(DataType weights_type) {
  return weights_type != DataType::kFloat32 &&
         weights_type != DataType::kFloat16;
}

bool IsScalarQuantized(DataType weights_type, const OHWI& scale_zp_shape) {
  return IsQuantized(weights_type) && scale_zp_shape.DimensionsProduct() == 1;
}

bool IsLinearQuantized(DataType weights_type, const OHWI& scale_zp_shape) {
  return IsQuantized(weights_type) && scale_zp_shape.o != 1 &&
         scale_zp_shape.i == 1;
}

bool IsBlockQuantized(DataType weights_type, const OHWI& scale_zp_shape) {
  return IsQuantized(weights_type) && scale_zp_shape.o != 1 &&
         scale_zp_shape.i != 1;
}

int3 GetBlockSpatialCoords(int linear_spatial, const BHWC& shape) {
  int b_coord = linear_spatial % shape.b;
  linear_spatial /= shape.b;
  int x_coord = linear_spatial % shape.w;
  linear_spatial /= shape.w;
  int y_coord = linear_spatial % shape.h;
  return int3(b_coord, y_coord, x_coord);
}

DataType GetDataTypeForWeights(DataType weights_type) {
  if (weights_type == DataType::kUint8) {
    return DataType::kInt8;
  }
  if (weights_type == DataType::kUint4) {
    return DataType::kInt4;
  }
  if (weights_type == DataType::kUint2) {
    return DataType::kInt2;
  }
  return weights_type;
}

bool UseFMA(const GpuInfo& gpu_info) {
  return gpu_info.IsApiWebGpu() ||
         (gpu_info.IsAMD() && gpu_info.IsApiOpenCl()) ||
         (gpu_info.IsMaleoon() && gpu_info.IsApiOpenCl());
}

BHWC GetBlockSize(const BHWC* dst_shape_ptr, bool batched_weights,
                  int max_total_spatial_size) {
  if (!dst_shape_ptr) {
    return BHWC(1, 1, 1, 1);
  }
  BHWC block_size = *dst_shape_ptr;
  block_size.c = 1;
  if (batched_weights) {
    block_size.h = 1;
  }
  if (max_total_spatial_size > 0) {
    if (block_size.w > max_total_spatial_size) {
      const int w_groups = DivideRoundUp(block_size.w, max_total_spatial_size);
      block_size.w = DivideRoundUp(block_size.w, w_groups);
    }
    const int max_hb = std::max(1, max_total_spatial_size / block_size.w);
    if (!batched_weights && block_size.h > max_hb) {
      const int h_groups = DivideRoundUp(block_size.h, max_hb);
      block_size.h = DivideRoundUp(block_size.h, h_groups);
    }
    const int max_b =
        std::max(1, max_total_spatial_size / (block_size.h * block_size.w));
    if (block_size.b > max_b) {
      const int b_groups = DivideRoundUp(block_size.b, max_b);
      block_size.b = DivideRoundUp(block_size.b, b_groups);
    }
  }
  return block_size;
}

}  // namespace fc
}  // namespace ml_drift
