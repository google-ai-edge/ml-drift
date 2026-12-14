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

#include "ml_drift/common/kernels/special/thin_local_memory_fuser.h"

#include <any>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/flops_util.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/kernels/resize.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {
std::string GetConvAccumulatorsInit(const GpuInfo& gpu_info,
                                    const int2& block_size, DataType type) {
  std::string c;
  for (int y = 0; y < block_size.y; ++y) {
    for (int x = 0; x < block_size.x; ++x) {
      c += "  Type dst_x" + std::to_string(x) + "_y" + std::to_string(y) +
           " = ucl::Init<Type>(0.0f);\n";
    }
  }
  for (int x = 0; x < block_size.x + 2; ++x) {
    c += "  Type src_x" + std::to_string(x) + ";\n";
  }
  const bool load_src_4half4_as_int8 =
      type == DataType::kFloat16 && gpu_info.IsAdreno() &&
      gpu_info.IsApiOpenCl() && (block_size.x + 2) % 4 == 0;
  const bool load_src_2half4_as_int4 =
      type == DataType::kFloat16 && gpu_info.IsAdreno() &&
      gpu_info.IsApiOpenCl() && (block_size.x + 2) % 2 == 0;
  if (load_src_4half4_as_int8) {
    c += "  __local int8* src_iptr;\n";
    c += "  int8 src_xi;\n";
  } else if (load_src_2half4_as_int4) {
    c += "  __local int4* src_iptr;\n";
    c += "  int4 src_xi;\n";
  }
  return c;
}

std::string GetConvSliceAccumulate(const GpuInfo& gpu_info,
                                   const OHWI& weights_shape,
                                   const int2& block_size, DataType type,
                                   int src_s, const std::string& local_mem) {
  const int conv_i_slices = DivideRoundUp(weights_shape.i, 4);
  const bool load_src_4half4_as_int8 =
      type == DataType::kFloat16 && gpu_info.IsAdreno() &&
      gpu_info.IsApiOpenCl() && (block_size.x + 2) % 4 == 0;
  const bool load_src_2half4_as_int4 =
      type == DataType::kFloat16 && gpu_info.IsAdreno() &&
      gpu_info.IsApiOpenCl() && (block_size.x + 2) % 2 == 0;
  std::string c;
  for (int by = 0; by < block_size.y + 2; ++by) {
    if (load_src_4half4_as_int8) {
      c += "  src_iptr = (__local int8*)&(" + local_mem +
           "[second_local_y * BLOCK_SIZE_Y + " + std::to_string(by) +
           "][second_local_x * BLOCK_SIZE_X]);\n";
      for (int x = 0; x < (block_size.x + 2) / 4; ++x) {
        c += "  src_xi = src_iptr[" + std::to_string(x) + "];\n";
        c += "  src_x" + std::to_string(x * 4) + " = as_half4(src_xi.s01);\n";
        c += "  src_x" + std::to_string(x * 4 + 1) +
             " = as_half4(src_xi.s23);\n";
        c += "  src_x" + std::to_string(x * 4 + 2) +
             " = as_half4(src_xi.s45);\n";
        c += "  src_x" + std::to_string(x * 4 + 3) +
             " = as_half4(src_xi.s67);\n";
      }
    } else if (load_src_2half4_as_int4) {
      c += "  src_iptr = (__local int4*)&(" + local_mem +
           "[second_local_y * BLOCK_SIZE_Y + " + std::to_string(by) +
           "][second_local_x * BLOCK_SIZE_X]);\n";
      for (int x = 0; x < (block_size.x + 2) / 2; ++x) {
        c += "  src_xi = src_iptr[" + std::to_string(x) + "];\n";
        c += "  src_x" + std::to_string(x * 2) + " = as_half4(src_xi.xy);\n";
        c +=
            "  src_x" + std::to_string(x * 2 + 1) + " = as_half4(src_xi.zw);\n";
      }
    } else {
      for (int bx = 0; bx < block_size.x + 2; ++bx) {
        const std::string src_idx = std::to_string(bx);
        c += "  src_x" + src_idx + " = " + local_mem +
             "[second_local_y * BLOCK_SIZE_Y + " + std::to_string(by) +
             "][second_local_x * BLOCK_SIZE_X + " + src_idx + "];\n";
      }
    }
    for (int bx = 0; bx < block_size.x; ++bx) {
      const std::string dst_idx = std::to_string(bx);
      for (int ky = 0; ky < 3; ++ky) {
        int dst_idy = by - ky;
        if (dst_idy < 0 || dst_idy >= block_size.y) {
          continue;
        }
        for (int kx = 0; kx < 3; ++kx) {
          if (weights_shape.o == 1) {
            c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                 ".x += dot(src_x" + std::to_string(bx + kx) +
                 ", args.weights.Read(" + std::to_string(ky * 3 + kx) + "));\n";
          } else {
            const int w_id = (ky * 3 + kx) * conv_i_slices + src_s;
            if (weights_shape.i == 3) {
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".x * args.weights.Read(" + std::to_string(w_id * 3 + 0) +
                   ");\n";
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".y * args.weights.Read(" + std::to_string(w_id * 3 + 1) +
                   ");\n";
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".z * args.weights.Read(" + std::to_string(w_id * 3 + 2) +
                   ");\n";
            } else {
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".x * args.weights.Read(" + std::to_string(w_id * 4 + 0) +
                   ");\n";
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".y * args.weights.Read(" + std::to_string(w_id * 4 + 1) +
                   ");\n";
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".z * args.weights.Read(" + std::to_string(w_id * 4 + 2) +
                   ");\n";
              c += "  dst_x" + dst_idx + "_y" + std::to_string(dst_idy) +
                   " += src_x" + std::to_string(bx + kx) +
                   ".w * args.weights.Read(" + std::to_string(w_id * 4 + 3) +
                   ");\n";
            }
          }
        }
      }
    }
  }
  return c;
}

std::string GetConvBiasAndWrite(const int2& block_size, bool need_write_check) {
  std::string c;
  c += "  Type bias_val = args.bias.Read(0);\n";
  for (int by = 0; by < block_size.y; ++by) {
    for (int bx = 0; bx < block_size.x; ++bx) {
      const std::string block_idx = std::to_string(bx);
      const std::string block_idy = std::to_string(by);
      const std::string dst_name = "dst_x" + block_idx + "_y" + block_idy;
      c += "  " + dst_name + " += bias_val;\n";
      if (need_write_check) {
        c += "  if (DST_X + " + block_idx +
             " < args.dst_tensor.Width() && DST_Y + " + block_idy +
             " < args.dst_tensor.Height()) {\n";
      }
      c += "    args.dst_tensor.Write(" + dst_name + ", DST_X + " + block_idx +
           ", DST_Y + " + block_idy + ", 0);\n";
      if (need_write_check) {
        c += "  }\n";
      }
    }
  }
  c += "}\n";
  return c;
}

std::string GetSecondPart(const GpuInfo& gpu_info, const OHWI& weights_shape,
                          const int2& block_size, DataType type,
                          bool need_write_check = true) {
  const int conv_i_slices = DivideRoundUp(weights_shape.i, 4);
  std::string c = GetConvAccumulatorsInit(gpu_info, block_size, type);
  for (int src_s = 0; src_s < conv_i_slices; ++src_s) {
    const std::string local_mem =
        conv_i_slices == 1 ? "interm_tensor"
                           : "interm_tensor[" + std::to_string(src_s) + "]";
    c += GetConvSliceAccumulate(gpu_info, weights_shape, block_size, type,
                                src_s, local_mem);
  }
  c += GetConvBiasAndWrite(block_size, need_write_check);
  return c;
}

std::string GetQuantizeAndDequantizeCode(
    const QuantizeAndDequantizeAttributes& attr, DataType type, int qdq_index,
    const std::string& value_name, Arguments* args) {
  QuantizeAndDequantizeAttributes adjusted_attr = attr;
  const bool is_fp16 = type == DataType::kFloat16;
  if (is_fp16 && attr.scale < 0.000062f) {
    adjusted_attr.scale = 0.000062f;
  }
  const std::string prefix = absl::StrCat("qdq", qdq_index, "_");
  const std::string min_name = prefix + "min";
  const std::string max_name = prefix + "max";
  const std::string scale_name = prefix + "scale";
  args->AddFloat(min_name, adjusted_attr.min, type);
  args->AddFloat(max_name, adjusted_attr.max, type);
  args->AddFloat(scale_name, adjusted_attr.scale, type);
  std::string c;
  c += "        {\n";
  c += "          Type clamped_val = min(ucl::Init<Type>(args." + max_name +
       "), max(ucl::Init<Type>(args." + min_name + "), " + value_name + "));\n";
  if (adjusted_attr.scale == 0.0f) {
    c += "          Type quant_val = round((clamped_val - "
         "ucl::Init<Type>(args." +
         min_name + ")) / ucl::Init<Type>(args." + scale_name + "));\n";
  } else {
    const std::string inv_scale_name = prefix + "inv_scale";
    args->AddFloat(inv_scale_name, 1.0f / adjusted_attr.scale, type);
    c += "          Type quant_val = round((clamped_val - "
         "ucl::Init<Type>(args." +
         min_name + ")) * ucl::Init<Type>(args." + inv_scale_name + "));\n";
  }
  c += "          " + value_name + " = quant_val * ucl::Init<Type>(args." +
       scale_name + ") + ucl::Init<Type>(args." + min_name + ");\n";
  c += "        }\n";
  return c;
}

struct NodeInfo {
  OperationType type;
  std::any attributes;
};

std::string GetCodeWGFirstTensorPrecise(const GpuInfo& gpu_info,
                                        const std::vector<NodeInfo>& nodes,
                                        const OHWI& weights_shape,
                                        const int3 wg_size, DataType type,
                                        const int2& block_size,
                                        bool need_write_check = true,
                                        Arguments* args = nullptr) {
  const int conv_i_slices = DivideRoundUp(weights_shape.i, 4);
  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  if (conv_i_slices == 1) {
    c += "  __local Type interm_tensor[WG_SIZE_Y][WG_SIZE_X];\n";
    c += "  int local_s = 0;\n";
  } else {
    c += "  __local Type interm_tensor[WG_SIZE_Z][WG_SIZE_Y][WG_SIZE_X];\n";
    c += "  int local_s = ucl::GetLocalId<2>();\n";
  }
  c += R"(
  int local_x = ucl::GetLocalId<0>();
  int local_y = ucl::GetLocalId<1>();

  int interm_x = (WG_SIZE_X - 2) * ucl::GetGroupId<0>() + local_x - 1;
  int interm_y = (WG_SIZE_Y - 2) * ucl::GetGroupId<1>() + local_y - 1;
  Type value = ucl::Init<Type>(0.0f);
  if (interm_x >= 0 && interm_x < args.dst_tensor.Width() && interm_y >= 0 && interm_y < args.dst_tensor.Height()) {
)";
  int qdq_index = 0;
  for (const auto& node : nodes) {
    if (node.type == OperationType::kResize) {
      auto resize_attr = std::any_cast<Resize2DAttributes>(node.attributes);
      c += GetResize2dCode(resize_attr, "src_tensor", "interm_x", "interm_y",
                           "local_s", "value");
    } else if (node.type == OperationType::kAdd) {
      c += "    value += args.add_tensor.Read(interm_x, interm_y, "
           "local_s);\n";
    } else if (node.type == OperationType::kQuantizeAndDequantize &&
               args != nullptr) {
      auto qdq_attr =
          std::any_cast<QuantizeAndDequantizeAttributes>(node.attributes);
      c += GetQuantizeAndDequantizeCode(qdq_attr, type, qdq_index++, "value",
                                        args);
    } else if (node.type == OperationType::kConcat) {
      c += "    value.x = args.src_tensor0.Read(interm_x, interm_y, 0).x;\n";
      c += "    value.y = args.src_tensor1.Read(interm_x, interm_y, 0).x;\n";
      c += "    value.z = args.src_tensor2.Read(interm_x, interm_y, 0).x;\n";
    }
  }
  c += "  }\n";
  if (conv_i_slices == 1) {
    c += "  interm_tensor[local_y][local_x] = value;\n";
  } else {
    c += "  interm_tensor[local_s][local_y][local_x] = value;\n";
  }
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  if (conv_i_slices != 1) {
    c += "  if (local_s != 0) { return; }\n";
  }
  if (block_size.x != 1 || block_size.y != 1) {
    // linear remapping:
    c += R"(
  int local_id = local_y * WG_SIZE_X + local_x;
  int second_local_id = local_id;
  if (second_local_id >= (WG_SIZE_X - 2) * (WG_SIZE_Y - 2) / BLOCK_SIZE_X / BLOCK_SIZE_Y) { return; }
  int second_local_x = second_local_id % ((WG_SIZE_X - 2) / BLOCK_SIZE_X);
  int second_local_y = second_local_id / ((WG_SIZE_X - 2) / BLOCK_SIZE_X);
)";
  } else {
    // 2d remapping:
    c += R"(
  // 2d remapping:
  int second_local_x = local_x;
  int second_local_y = local_y;
  if (second_local_x >= (WG_SIZE_X - 2) || second_local_y >= (WG_SIZE_Y - 2)) { return; }
)";
  }
  c += R"(
  int DST_X = (WG_SIZE_X - 2) * ucl::GetGroupId<0>() + second_local_x * BLOCK_SIZE_X;
  int DST_Y = (WG_SIZE_Y - 2) * ucl::GetGroupId<1>() + second_local_y * BLOCK_SIZE_Y;

  if (DST_X >= args.dst_tensor.Width() || DST_Y >= args.dst_tensor.Height()) { return; }
)";
  c += GetSecondPart(gpu_info, weights_shape, block_size, type,
                     need_write_check);
  return absl::StrReplaceAll(c,
                             {{"WG_SIZE_X", std::to_string(wg_size.x)},
                              {"WG_SIZE_Y", std::to_string(wg_size.y)},
                              {"WG_SIZE_Z", std::to_string(wg_size.z)},
                              {"Type", ToUclDataType(type, 4)},
                              {"BLOCK_SIZE_X", std::to_string(block_size.x)},
                              {"BLOCK_SIZE_Y", std::to_string(block_size.y)}});
}

std::string GetCodeWGSecondTensorPrecise(const GpuInfo& gpu_info,
                                         const std::vector<NodeInfo>& nodes,
                                         const OHWI& weights_shape,
                                         const int3 wg_size, DataType type,
                                         const int2& block_size,
                                         bool need_write_check = true,
                                         Arguments* args = nullptr) {
  const int conv_i_slices = DivideRoundUp(weights_shape.i, 4);
  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  if (conv_i_slices == 1) {
    c += "  __local Type interm_tensor[LOCAL_MEM_SIZE_Y][LOCAL_MEM_SIZE_X];\n";
  } else {
    c += "  __local Type "
         "interm_tensor[LOCAL_MEM_SIZE_S][LOCAL_MEM_SIZE_Y][LOCAL_MEM_SIZE_X];"
         "\n";
  }
  c += R"(
  int local_x = ucl::GetLocalId<0>();
  int local_y = ucl::GetLocalId<1>();
  int local_id = local_y * WG_SIZE_X + local_x;
  for (int tile_id = 0; tile_id < args.tiles_count; ++tile_id) {
    int interm_linear_id = local_id + tile_id * WG_SIZE_Y * WG_SIZE_X;
    if (interm_linear_id < LOCAL_MEM_SIZE_Y * LOCAL_MEM_SIZE_X * LOCAL_MEM_SIZE_S) {
      int interm_local_x = interm_linear_id % LOCAL_MEM_SIZE_X;
)";
  if (conv_i_slices == 1) {
    c += "      int interm_local_y = interm_linear_id / LOCAL_MEM_SIZE_X;\n";
    c += "      int local_s = 0;\n";
  } else {
    c += "      interm_linear_id /= LOCAL_MEM_SIZE_X;\n";
    c += "      int interm_local_y = interm_linear_id % LOCAL_MEM_SIZE_Y;\n";
    c += "      int local_s = interm_linear_id / LOCAL_MEM_SIZE_Y;\n";
  }
  c += R"(
      int interm_x = WG_SIZE_X * BLOCK_SIZE_X * ucl::GetGroupId<0>() + interm_local_x - 1;
      int interm_y = WG_SIZE_Y * BLOCK_SIZE_Y * ucl::GetGroupId<1>() + interm_local_y - 1;
      Type value = ucl::Init<Type>(0.0f);
      if (interm_x >= 0 && interm_x < args.dst_tensor.Width() && interm_y >= 0 && interm_y < args.dst_tensor.Height()) {
)";
  int qdq_index = 0;
  for (const auto& node : nodes) {
    if (node.type == OperationType::kResize) {
      auto resize_attr = std::any_cast<Resize2DAttributes>(node.attributes);
      c += GetResize2dCode(resize_attr, "src_tensor", "interm_x", "interm_y",
                           "local_s", "value");
    } else if (node.type == OperationType::kAdd) {
      c += "        value += args.add_tensor.Read(interm_x, interm_y, "
           "local_s);\n";
    } else if (node.type == OperationType::kQuantizeAndDequantize &&
               args != nullptr) {
      auto qdq_attr =
          std::any_cast<QuantizeAndDequantizeAttributes>(node.attributes);
      c += GetQuantizeAndDequantizeCode(qdq_attr, type, qdq_index++, "value",
                                        args);
    } else if (node.type == OperationType::kConcat) {
      c +=
          "        value.x = args.src_tensor0.Read(interm_x, interm_y, 0).x;\n";
      c +=
          "        value.y = args.src_tensor1.Read(interm_x, interm_y, 0).x;\n";
      c +=
          "        value.z = args.src_tensor2.Read(interm_x, interm_y, 0).x;\n";
    }
  }
  c += "  }\n";
  if (conv_i_slices == 1) {
    c += "      interm_tensor[interm_local_y][interm_local_x] = value;\n";
  } else {
    c += "      interm_tensor[local_s][interm_local_y][interm_local_x] = "
         "value;\n";
  }
  c += "    }\n";
  c += "  }\n";
  c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
  c += R"(
  int DST_X = ucl::GetGlobalId<0>() * BLOCK_SIZE_X;
  int DST_Y = ucl::GetGlobalId<1>() * BLOCK_SIZE_Y;
  if (DST_X >= args.dst_tensor.Width() || DST_Y >= args.dst_tensor.Height()) { return; }
  int second_local_x = local_x;
  int second_local_y = local_y;
)";
  c += GetSecondPart(gpu_info, weights_shape, block_size, type,
                     need_write_check);
  const int local_mem_size_x = wg_size.x * block_size.x + 2;
  const int local_mem_size_y = wg_size.y * block_size.y + 2;
  return absl::StrReplaceAll(
      c, {{"LOCAL_MEM_SIZE_X", std::to_string(local_mem_size_x)},
          {"LOCAL_MEM_SIZE_Y", std::to_string(local_mem_size_y)},
          {"LOCAL_MEM_SIZE_S", std::to_string(conv_i_slices)},
          {"WG_SIZE_X", std::to_string(wg_size.x)},
          {"WG_SIZE_Y", std::to_string(wg_size.y)},
          {"WG_SIZE_Z", std::to_string(wg_size.z)},
          {"Type", ToUclDataType(type, 4)},
          {"BLOCK_SIZE_X", std::to_string(block_size.x)},
          {"BLOCK_SIZE_Y", std::to_string(block_size.y)}});
}

std::string GetCodeWGFirstTensorPrecisePerSlice(
    const GpuInfo& gpu_info, const std::vector<NodeInfo>& nodes,
    const OHWI& weights_shape, const int3 wg_size, DataType type,
    const int2& block_size, bool need_write_check = true,
    Arguments* args = nullptr) {
  const int conv_i_slices = DivideRoundUp(weights_shape.i, 4);
  std::string c;
  c += "MAIN_FUNCTION($0) {\n";
  c += "  __local Type interm_tensor[WG_SIZE_Y][WG_SIZE_X];\n";
  c += R"(
  int local_x = ucl::GetLocalId<0>();
  int local_y = ucl::GetLocalId<1>();

  int interm_x = (WG_SIZE_X - 2) * ucl::GetGroupId<0>() + local_x - 1;
  int interm_y = (WG_SIZE_Y - 2) * ucl::GetGroupId<1>() + local_y - 1;
  bool valid_interm = (interm_x >= 0 && interm_x < args.dst_tensor.Width() &&
                       interm_y >= 0 && interm_y < args.dst_tensor.Height());
)";
  if (block_size.x != 1 || block_size.y != 1) {
    c += R"(
  int local_id = local_y * WG_SIZE_X + local_x;
  int second_local_id = local_id;
  bool active_compute = (second_local_id < (WG_SIZE_X - 2) * (WG_SIZE_Y - 2) / BLOCK_SIZE_X / BLOCK_SIZE_Y);
  int second_local_x = second_local_id % ((WG_SIZE_X - 2) / BLOCK_SIZE_X);
  int second_local_y = second_local_id / ((WG_SIZE_X - 2) / BLOCK_SIZE_X);
)";
  } else {
    c += R"(
  int second_local_x = local_x;
  int second_local_y = local_y;
  bool active_compute = (second_local_x < (WG_SIZE_X - 2) && second_local_y < (WG_SIZE_Y - 2));
)";
  }
  c += GetConvAccumulatorsInit(gpu_info, block_size, type);
  for (int src_s = 0; src_s < conv_i_slices; ++src_s) {
    c += "  {\n";
    c += "    int local_s = " + std::to_string(src_s) + ";\n";
    c += "    Type value = ucl::Init<Type>(0.0f);\n";
    c += "    if (valid_interm) {\n";
    int qdq_index = 0;
    for (const auto& node : nodes) {
      if (node.type == OperationType::kResize) {
        auto resize_attr = std::any_cast<Resize2DAttributes>(node.attributes);
        c += GetResize2dCode(resize_attr, "src_tensor", "interm_x", "interm_y",
                             "local_s", "value");
      } else if (node.type == OperationType::kAdd) {
        c += "      value += args.add_tensor.Read(interm_x, interm_y, "
             "local_s);\n";
      } else if (node.type == OperationType::kQuantizeAndDequantize &&
                 args != nullptr) {
        auto qdq_attr =
            std::any_cast<QuantizeAndDequantizeAttributes>(node.attributes);
        c += GetQuantizeAndDequantizeCode(qdq_attr, type, qdq_index++, "value",
                                          args);
      } else if (node.type == OperationType::kConcat) {
        c +=
            "      value.x = args.src_tensor0.Read(interm_x, interm_y, 0).x;\n";
        c +=
            "      value.y = args.src_tensor1.Read(interm_x, interm_y, 0).x;\n";
        c +=
            "      value.z = args.src_tensor2.Read(interm_x, interm_y, 0).x;\n";
      }
    }
    c += "    }\n";
    c += "    interm_tensor[local_y][local_x] = value;\n";
    c += "  }\n";
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    c += "  if (active_compute) {\n";
    c += GetConvSliceAccumulate(gpu_info, weights_shape, block_size, type,
                                src_s, "interm_tensor");
    c += "  }\n";
    if (src_s + 1 < conv_i_slices) {
      c += "  ucl::SyncThreads<WorkGroup, Local>();\n";
    }
  }
  c += R"(
  if (!active_compute) { return; }
  int DST_X = (WG_SIZE_X - 2) * ucl::GetGroupId<0>() + second_local_x * BLOCK_SIZE_X;
  int DST_Y = (WG_SIZE_Y - 2) * ucl::GetGroupId<1>() + second_local_y * BLOCK_SIZE_Y;
  if (DST_X >= args.dst_tensor.Width() || DST_Y >= args.dst_tensor.Height()) { return; }
)";
  c += GetConvBiasAndWrite(block_size, need_write_check);
  return absl::StrReplaceAll(c,
                             {{"WG_SIZE_X", std::to_string(wg_size.x)},
                              {"WG_SIZE_Y", std::to_string(wg_size.y)},
                              {"WG_SIZE_Z", std::to_string(wg_size.z)},
                              {"Type", ToUclDataType(type, 4)},
                              {"BLOCK_SIZE_X", std::to_string(block_size.x)},
                              {"BLOCK_SIZE_Y", std::to_string(block_size.y)}});
}

void AddConstantsGpuBuffer(const GpuInfo& gpu_info, DataType data_type,
                           const std::vector<float>& weights, Arguments* args) {
  BufferDescriptor desc;
  desc.element_type = data_type;
  desc.element_size = 4;
  desc.memory_type = gpu_info.IsMali() || gpu_info.IsBroadcom() ||
                             gpu_info.IsLlvmPipe() || gpu_info.IsAMD()
                         ? MemoryType::kGlobal
                         : MemoryType::kConstant;
  desc.size = SizeOf(data_type) * weights.size();
  desc.data.resize(desc.size);

  if (data_type == DataType::kFloat32) {
    memcpy(desc.data.data(), weights.data(), desc.size);
  } else {
    half* gpu_data_half = reinterpret_cast<half*>(desc.data.data());
    for (int i = 0; i < weights.size(); ++i) {
      gpu_data_half[i] = weights[i];
    }
  }
  args->AddObject("weights",
                  std::make_unique<BufferDescriptor>(std::move(desc)));
}

bool IsConcatConvLocalMemoryFuserRecommended(const GpuInfo& gpu_info) {
  return gpu_info.IsMali() && gpu_info.IsAdreno();
}

bool IsResizeAddConvLocalMemoryFuserRecommended(const GpuInfo& gpu_info) {
  const bool is_apple_recommended = gpu_info.IsApple();
  const bool is_adreno_recommended =
      gpu_info.IsAdreno() &&
      gpu_info.adreno_info.generation >= AdrenoInfo::Generation::kGen7;
  const bool is_amd_recommended = gpu_info.IsAMD();
  const bool is_mali_recommended =
      gpu_info.IsMali() &&
      gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV2;
  const bool is_powervr_recommended =
      gpu_info.IsPowerVR() && gpu_info.powervr_info.IsImgCxx();
  return is_apple_recommended || is_adreno_recommended || is_amd_recommended ||
         is_mali_recommended || is_powervr_recommended;
}

bool IsSupportedConcat(const GraphView& view, GraphView::OpId op_id) {
  const auto* attr = view.Attr<ConcatAttributes>(op_id);
  if (attr == nullptr || attr->axis != Axis::kChannels) {
    return false;
  }
  const std::vector<GraphView::TensorId> inputs = view.OpInputs(op_id);
  return inputs.size() == 3 && view.TensorShape(inputs[0]).c == 1 &&
         view.TensorShape(inputs[1]).c == 1 &&
         view.TensorShape(inputs[2]).c == 1;
}

bool IsSupportedConcatConv(const Convolution2DAttributes& attr) {
  return attr.groups == 1 && attr.GetWeightsShape() == OHWI(4, 3, 3, 3) &&
         attr.strides == HW(1, 1) && attr.dilations == HW(1, 1) &&
         attr.padding.prepended == HW(1, 1) &&
         attr.padding.appended == HW(1, 1);
}

bool IsSupportedResizeAddConvBase(const Convolution2DAttributes& attr) {
  const OHWI& shape = attr.GetWeightsShape();
  const bool maybe_supported_shape =
      shape == OHWI(1, 3, 3, 4) || shape == OHWI(3, 3, 3, 8) ||
      shape == OHWI(4, 3, 3, 8) || shape == OHWI(3, 3, 3, 16) ||
      shape == OHWI(4, 3, 3, 16);
  return attr.groups == 1 && maybe_supported_shape &&
         attr.strides == HW(1, 1) && attr.dilations == HW(1, 1) &&
         attr.padding.prepended == HW(1, 1) &&
         attr.padding.appended == HW(1, 1);
}

bool IsExternalInputReady(
    const GraphView& view, GraphView::TensorId tid,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) {
  const std::optional<GraphView::OpId> prod = view.Producer(tid);
  if (!prod.has_value() || view.OpType(*prod) == OperationType::kConstant) {
    return true;
  }
  return is_consumed(*prod);
}

struct ConcatConvLocalMemoryPattern {
  SubgraphPattern pattern;
  PatternTensor src0;
  PatternTensor src1;
  PatternTensor src2;
  PatternOp concat;
  PatternOp conv;
};

const ConcatConvLocalMemoryPattern& GetConcatConvLocalMemoryPattern() {
  static const ConcatConvLocalMemoryPattern* const kInstance = []() {
    auto* p = new ConcatConvLocalMemoryPattern();
    PatternBuilder b;
    p->src0 = b.Input("src0");
    p->src1 = b.Input("src1");
    p->src2 = b.Input("src2");
    p->concat = b.Op("concat", OperationType::kConcat,
                     {p->src0, p->src1, p->src2}, IsSupportedConcat);
    p->conv = b.Op("conv", OperationType::kConvolution2D, {p->concat.output},
                   MatchAttr<Convolution2DAttributes>(IsSupportedConcatConv));
    b.SetAnchor(p->concat);
    p->pattern = b.Build();
    return p;
  }();
  return *kInstance;
}

struct ResizeAddConvPattern {
  SubgraphPattern pattern;
  PatternTensor resize_in;
  PatternTensor add_other_in;
  PatternOp resize;
  PatternOp qdq_after_resize;
  PatternOp add;
  PatternOp qdq_after_add;
  PatternOp conv;
};

const ResizeAddConvPattern& GetResizeAddConvPattern() {
  static const ResizeAddConvPattern* const kInstance = []() {
    auto* p = new ResizeAddConvPattern();
    PatternBuilder b;
    p->resize_in = b.Input("resize_in");
    p->add_other_in = b.Input("add_other_in");
    p->resize = b.Op("resize", OperationType::kResize, {p->resize_in},
                     MatchAttr<Resize2DAttributes>(
                         [](const Resize2DAttributes&) { return true; }));
    p->qdq_after_resize = b.RepeatedOp(
        "qdq_after_resize", OperationType::kQuantizeAndDequantize,
        p->resize.output,
        MatchAttr<QuantizeAndDequantizeAttributes>(
            [](const QuantizeAndDequantizeAttributes&) { return true; }));
    // The fused kernel reads two runtime tensors; CommutativeOp enforces two
    // inputs (rejecting constant-folded single-input ADDs) in either order.
    p->add = b.CommutativeOp("add", OperationType::kAdd,
                             p->qdq_after_resize.output, p->add_other_in);
    p->qdq_after_add = b.RepeatedOp(
        "qdq_after_add", OperationType::kQuantizeAndDequantize, p->add.output,
        MatchAttr<QuantizeAndDequantizeAttributes>(
            [](const QuantizeAndDequantizeAttributes&) { return true; }));
    p->conv =
        b.Op("conv", OperationType::kConvolution2D, {p->qdq_after_add.output},
             MatchAttr<Convolution2DAttributes>(IsSupportedResizeAddConvBase));
    b.SetAnchor(p->resize);
    p->pattern = b.Build();
    return p;
  }();
  return *kInstance;
}

}  // namespace

class ThinLocalMemory : public GPUOperation {
 public:
  enum class TilingType {
    kWGFirstTensorPrecise = 0,
    kWGSecondTensorPrecise = 1,
  };
  ThinLocalMemory() = default;
  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }
  int3 GetGridSize() const override {
    int workgroups_x = 1;
    int workgroups_y = 1;
    switch (tiling_type_) {
      case TilingType::kWGFirstTensorPrecise: {
        workgroups_x = DivideRoundUp(dst_[0]->Width(), work_group_size_.x - 2);
        workgroups_y = DivideRoundUp(dst_[0]->Height(), work_group_size_.y - 2);
        break;
      }
      case TilingType::kWGSecondTensorPrecise: {
        const int grid_x = DivideRoundUp(dst_[0]->Width(), block_size_.x);
        const int grid_y = DivideRoundUp(dst_[0]->Height(), block_size_.y);
        workgroups_x = DivideRoundUp(grid_x, work_group_size_.x);
        workgroups_y = DivideRoundUp(grid_y, work_group_size_.y);
        break;
      }
    }
    return int3(workgroups_x * work_group_size_.x,
                workgroups_y * work_group_size_.y, 1);
  }

  // Move only
  ThinLocalMemory(ThinLocalMemory&& kernel) = default;
  ThinLocalMemory& operator=(ThinLocalMemory&& kernel) = default;
  ThinLocalMemory(const ThinLocalMemory&) = delete;
  ThinLocalMemory& operator=(const ThinLocalMemory&) = delete;

  TilingType tiling_type_ = TilingType::kWGSecondTensorPrecise;
  int2 block_size_ = int2(1, 1);
};

namespace {

absl::Status TryConcatConvLocalMemoryFuserImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  // experimental disabled version
  if (!IsConcatConvLocalMemoryFuserRecommended(gpu_info)) {
    // performance reason
    return absl::NotFoundError("ConcatConv not recommended.");
  }

  const ConcatConvLocalMemoryPattern& p = GetConcatConvLocalMemoryPattern();
  const std::optional<SubgraphMatch> match =
      p.pattern.Match(view, p.concat, first_op_id, is_consumed);
  if (!match.has_value()) {
    return absl::NotFoundError("ConcatConv not suitable.");
  }

  const GraphView::TensorId src0_id = *match->Tensor(p.src0);
  const GraphView::TensorId src1_id = *match->Tensor(p.src1);
  const GraphView::TensorId src2_id = *match->Tensor(p.src2);
  const GraphView::TensorId conv_out_id = *match->Tensor(p.conv.output);
  const GraphView::OpId concat_id = *match->Op(p.concat);
  const GraphView::OpId conv_id = *match->Op(p.conv);

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src0_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src0_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src1_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src1_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src2_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src2_id)));
  const auto& src0_td = src0_handle.tensor_desc;
  const auto& src1_td = src1_handle.tensor_desc;
  const auto& src2_td = src2_handle.tensor_desc;
  if (!src0_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src0_td.SupportsZeroClamp(Axis::kHeight, gpu_info) ||
      !src1_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src1_td.SupportsZeroClamp(Axis::kHeight, gpu_info) ||
      !src2_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src2_td.SupportsZeroClamp(Axis::kHeight, gpu_info)) {
    return absl::NotFoundError("ConcatConv not suitable.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle dst_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)));

  OperationDef op_def;
  op_def.src_tensors.push_back(src0_td);
  op_def.src_tensors.push_back(src1_td);
  op_def.src_tensors.push_back(src2_td);
  op_def.dst_tensors.push_back(dst_handle.tensor_desc);

  const auto* conv_attr = match->Attr<Convolution2DAttributes>(view, p.conv);
  const auto& conv_weights = GetFloatWeights(*conv_attr);

  const DataType data_type = op_def.src_tensors[0].GetDataType();

  ThinLocalMemory operation;
  std::vector<float> weights_reordered(4 * 3 * 3 * 3);
  for (int i = 0; i < 3; ++i) {
    for (int ky = 0; ky < 3; ++ky) {
      for (int kx = 0; kx < 3; ++kx) {
        for (int o = 0; o < 4; ++o) {
          int w_index = conv_weights.shape.LinearIndex({o, ky, kx, i});
          float w_val = conv_weights.data[w_index];
          weights_reordered[((ky * 3 + kx) * 3 + i) * 4 + o] = w_val;
        }
      }
    }
  }
  AddConstantsGpuBuffer(gpu_info, data_type, weights_reordered,
                        &operation.args_);
  TensorDescriptor bias_tensor_desc = CreateConstantLinearTensorDescriptor(
      gpu_info, data_type, conv_attr->bias);
  operation.args_.AddObject(
      "bias", std::make_unique<TensorDescriptor>(std::move(bias_tensor_desc)));
  operation.AddSrcTensor("src_tensor0", op_def.src_tensors[0]);
  operation.AddSrcTensor("src_tensor1", op_def.src_tensors[1]);
  operation.AddSrcTensor("src_tensor2", op_def.src_tensors[2]);
  operation.AddDstTensor("dst_tensor", op_def.dst_tensors[0]);

  const BHWC conv_out_shape = view.TensorShape(conv_out_id);
  const std::any* concat_raw_attr = view.RawAttr(concat_id);
  const std::any concat_attr_copy =
      concat_raw_attr != nullptr ? *concat_raw_attr : std::any();

  operation.tiling_type_ = ThinLocalMemory::TilingType::kWGSecondTensorPrecise;
  switch (operation.tiling_type_) {
    case ThinLocalMemory::TilingType::kWGFirstTensorPrecise: {
      // work_group_size_.x - 2 must be divisible by block_size.x
      // work_group_size_.y - 2 must be divisible by block_size.y
      operation.work_group_size_ = int3(16, 16, 1);
      operation.block_size_ = int2(2, 2);
      const bool x_div_by_block =
          conv_out_shape.w % operation.block_size_.x == 0;
      const bool y_div_by_block =
          conv_out_shape.h % operation.block_size_.y == 0;
      const bool need_write_check = !x_div_by_block || !y_div_by_block;
      operation.code_ = GetCodeWGFirstTensorPrecise(
          gpu_info, {{OperationType::kConcat, concat_attr_copy}},
          conv_weights.shape, operation.work_group_size_, data_type,
          operation.block_size_, need_write_check);
      break;
    }
    case ThinLocalMemory::TilingType::kWGSecondTensorPrecise: {
      operation.work_group_size_ = int3(16, 16, 1);
      operation.block_size_ = int2(2, 2);
      const int local_mem_size_x =
          operation.work_group_size_.x * operation.block_size_.x + 2;
      const int local_mem_size_y =
          operation.work_group_size_.y * operation.block_size_.y + 2;
      const int tiles_count = DivideRoundUp(
          local_mem_size_x * local_mem_size_y,
          operation.work_group_size_.x * operation.work_group_size_.y);
      operation.args_.AddFloat("tiles_count", tiles_count);
      const bool x_div_by_block =
          conv_out_shape.w % operation.block_size_.x == 0;
      const bool y_div_by_block =
          conv_out_shape.h % operation.block_size_.y == 0;
      const bool need_write_check = !x_div_by_block || !y_div_by_block;
      operation.code_ = GetCodeWGSecondTensorPrecise(
          gpu_info, {{OperationType::kConcat, concat_attr_copy}},
          conv_weights.shape, operation.work_group_size_, data_type,
          operation.block_size_, need_write_check);
      break;
    }
  }

  operation.flops_ = GetConvolutionFlops(conv_out_shape, conv_weights.shape);
  if (gpu_info.IsMali() || gpu_info.IsPowerVR()) {
    operation.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  const std::string op_name =
      absl::StrCat("convolution_2d (+ concat input) ", concat_id, " ", conv_id);
  model_builder->AddGpuOperation(
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(src0_id),
          static_cast<GpuModelBuilder::ValueId>(src1_id),
          static_cast<GpuModelBuilder::ValueId>(src2_id)},
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)},
      std::make_unique<ThinLocalMemory>(std::move(operation)), op_name);

  *matched_ops = match->matched_ops();
  return absl::OkStatus();
}

absl::Status TryResizeAddConvLocalMemoryFuserImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  if (!IsResizeAddConvLocalMemoryFuserRecommended(gpu_info)) {
    // performance reason
    return absl::NotFoundError("ThinLocalMemoryFuser not recommended.");
  }

  const ResizeAddConvPattern& p = GetResizeAddConvPattern();
  const std::optional<SubgraphMatch> match =
      p.pattern.Match(view, p.resize, first_op_id, is_consumed);
  if (!match.has_value()) {
    return absl::NotFoundError("ThinLocalMemoryFuser not suitable.");
  }

  const GraphView::TensorId resize_in_id = *match->Tensor(p.resize_in);
  const GraphView::TensorId resize_out_id = *match->Tensor(p.resize.output);
  const GraphView::TensorId add_other_in_id = *match->Tensor(p.add_other_in);
  const GraphView::TensorId conv_out_id = *match->Tensor(p.conv.output);
  const GraphView::OpId resize_id = *match->Op(p.resize);
  const GraphView::OpId add_id = *match->Op(p.add);
  const GraphView::OpId conv_id = *match->Op(p.conv);

  const BHWC resize_in_shape = view.TensorShape(resize_in_id);
  const BHWC resize_out_shape = view.TensorShape(resize_out_id);
  if (view.TensorShape(add_other_in_id) != resize_out_shape) {
    return absl::NotFoundError("ThinLocalMemoryFuser not suitable.");
  }
  if (!IsExternalInputReady(view, add_other_in_id, is_consumed)) {
    return absl::NotFoundError("ThinLocalMemoryFuser not suitable.");
  }

  const auto* resize_attr = match->Attr<Resize2DAttributes>(view, p.resize);
  const auto* conv_attr = match->Attr<Convolution2DAttributes>(view, p.conv);
  const BHWC conv_out_shape = view.TensorShape(conv_out_id);
  const OHWI& weights_shape = conv_attr->GetWeightsShape();

  bool supported_weights_shape = weights_shape == OHWI(1, 3, 3, 4);
  if (weights_shape == OHWI(3, 3, 3, 8) || weights_shape == OHWI(4, 3, 3, 8)) {
    if (gpu_info.IsAdreno()) {
      supported_weights_shape = true;
    } else if (gpu_info.IsMali()) {
      const bool supported_mali =
          gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV4;
      const bool x_div_by_2 = conv_out_shape.w % 2 == 0;
      const bool y_div_by_2 = conv_out_shape.h % 2 == 0;
      if (supported_mali && x_div_by_2 && y_div_by_2) {
        supported_weights_shape = true;
      }
    } else if (gpu_info.IsApple()) {
      supported_weights_shape = true;
    } else if (gpu_info.IsPowerVR()) {
      supported_weights_shape = true;
    }
  }
  if (weights_shape == OHWI(3, 3, 3, 16) ||
      weights_shape == OHWI(4, 3, 3, 16)) {
    if (gpu_info.IsMali() && gpu_info.mali_info.IsMaliG2()) {
      supported_weights_shape = true;
    }
  }
  if (!supported_weights_shape) {
    return absl::NotFoundError("ThinLocalMemoryFuser not suitable.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src0_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(resize_in_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src1_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(add_other_in_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle dst_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)));

  OperationDef op_def;
  op_def.src_tensors.push_back(src0_handle.tensor_desc);
  op_def.src_tensors.push_back(src1_handle.tensor_desc);
  op_def.dst_tensors.push_back(dst_handle.tensor_desc);

  const auto& conv_weights = GetFloatWeights(*conv_attr);
  const DataType data_type = op_def.src_tensors[0].GetDataType();
  ThinLocalMemory operation;
  if (conv_weights.shape.o != 1) {
    const int dst_ch_aligned = AlignByN(conv_weights.shape.o, 4);
    std::vector<float> weights_reordered(dst_ch_aligned * conv_weights.shape.h *
                                             conv_weights.shape.w *
                                             conv_weights.shape.i,
                                         0.0f);
    for (int i = 0; i < conv_weights.shape.i; ++i) {
      for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
          for (int o = 0; o < conv_weights.shape.o; ++o) {
            int w_index = conv_weights.shape.LinearIndex({o, ky, kx, i});
            float w_val = conv_weights.data[w_index];
            weights_reordered[((ky * 3 + kx) * conv_weights.shape.i + i) *
                                  dst_ch_aligned +
                              o] = w_val;
          }
        }
      }
    }
    AddConstantsGpuBuffer(gpu_info, data_type, weights_reordered,
                          &operation.args_);
  } else if (conv_weights.shape == OHWI(1, 3, 3, 4)) {
    AddConstantsGpuBuffer(gpu_info, data_type, conv_weights.data,
                          &operation.args_);
  }
  TensorDescriptor bias_tensor_desc = CreateConstantLinearTensorDescriptor(
      gpu_info, data_type, conv_attr->bias);
  operation.args_.AddObject(
      "bias", std::make_unique<TensorDescriptor>(std::move(bias_tensor_desc)));
  const float scale_factor_x =
      CalculateResizeScale(resize_in_shape.w, resize_out_shape.w, *resize_attr);
  const float scale_factor_y =
      CalculateResizeScale(resize_in_shape.h, resize_out_shape.h, *resize_attr);
  operation.args_.AddFloat("scale_factor_x", scale_factor_x);
  operation.args_.AddFloat("scale_factor_y", scale_factor_y);
  operation.tiling_type_ = ThinLocalMemory::TilingType::kWGFirstTensorPrecise;
  const int conv_i_slices = DivideRoundUp(conv_weights.shape.i, 4);
  if (gpu_info.IsMali()) {
    operation.tiling_type_ =
        conv_i_slices == 4
            ? ThinLocalMemory::TilingType::kWGFirstTensorPrecise
            : ThinLocalMemory::TilingType::kWGSecondTensorPrecise;
  }
  if (conv_i_slices == 2 && gpu_info.IsApple()) {
    operation.tiling_type_ =
        ThinLocalMemory::TilingType::kWGSecondTensorPrecise;
  }
  operation.AddSrcTensor("src_tensor", op_def.src_tensors[0]);
  operation.AddSrcTensor("add_tensor", op_def.src_tensors[1]);
  operation.AddDstTensor("dst_tensor", op_def.dst_tensors[0]);

  std::vector<NodeInfo> upload_nodes_info;
  auto append_upload_node = [&](GraphView::OpId op_id) {
    const std::any* raw_attr = view.RawAttr(op_id);
    upload_nodes_info.push_back(
        {view.OpType(op_id), raw_attr != nullptr ? *raw_attr : std::any()});
  };
  append_upload_node(resize_id);
  for (const GraphView::OpId qdq_id : match->Ops(p.qdq_after_resize)) {
    append_upload_node(qdq_id);
  }
  append_upload_node(add_id);
  for (const GraphView::OpId qdq_id : match->Ops(p.qdq_after_add)) {
    append_upload_node(qdq_id);
  }

  switch (operation.tiling_type_) {
    case ThinLocalMemory::TilingType::kWGFirstTensorPrecise: {
      // work_group_size_.x - 2 must be divisible by block_size.x
      // work_group_size_.y - 2 must be divisible by block_size.y
      operation.work_group_size_ = int3(32, 16, 1);
      operation.block_size_ = int2(1, 1);
      if (gpu_info.IsMali()) {
        if (conv_i_slices == 1) {
          operation.block_size_ = int2(2, 2);
          operation.work_group_size_ = int3(18, 18, 1);
        } else if (conv_i_slices == 2) {
          operation.block_size_ = int2(2, 1);
          operation.work_group_size_ = int3(18, 18, 2);
        } else if (conv_i_slices == 4) {
          operation.block_size_ = int2(1, 2);
          operation.work_group_size_ = int3(18, 14, 1);
        }
      }
      if (gpu_info.IsAdreno()) {
        if (conv_i_slices == 1) {
          operation.block_size_ = int2(2, 2);
          operation.work_group_size_ = data_type == DataType::kFloat16
                                           ? int3(32, 16, 1)
                                           : int3(16, 16, 1);
        } else if (conv_i_slices == 2) {
          operation.block_size_ = int2(2, 1);
          operation.work_group_size_ = data_type == DataType::kFloat16
                                           ? int3(18, 16, 2)
                                           : int3(18, 8, 2);
        }
      }
      if (gpu_info.IsPowerVR()) {
        if (conv_i_slices == 1) {
          operation.work_group_size_ = int3(18, 18, 1);
          operation.block_size_ = int2(2, 2);
        } else if (conv_i_slices == 2) {
          operation.work_group_size_ = int3(12, 10, 2);
          operation.block_size_ = int2(1, 1);
        }
      }
      const bool x_div_by_block =
          conv_out_shape.w % operation.block_size_.x == 0;
      const bool y_div_by_block =
          conv_out_shape.h % operation.block_size_.y == 0;
      const bool need_write_check = !x_div_by_block || !y_div_by_block;
      if (conv_i_slices > 1 && operation.work_group_size_.z == 1) {
        operation.code_ = GetCodeWGFirstTensorPrecisePerSlice(
            gpu_info, upload_nodes_info, conv_weights.shape,
            operation.work_group_size_, data_type, operation.block_size_,
            need_write_check, &operation.args_);
      } else {
        operation.code_ = GetCodeWGFirstTensorPrecise(
            gpu_info, upload_nodes_info, conv_weights.shape,
            operation.work_group_size_, data_type, operation.block_size_,
            need_write_check, &operation.args_);
      }
      break;
    }
    case ThinLocalMemory::TilingType::kWGSecondTensorPrecise: {
      operation.work_group_size_ = int3(32, 16, 1);
      operation.block_size_ = int2(1, 1);
      if (gpu_info.IsMali()) {
        if (gpu_info.mali_info.IsValhallGen2()) {
          operation.work_group_size_ = int3(16, 8, 1);
          operation.block_size_ = int2(2, 2);
        } else {
          if (conv_i_slices == 1) {
            operation.work_group_size_ = int3(16, 16, 1);
            operation.block_size_ = int2(2, 2);
          } else if (conv_i_slices == 2) {
            operation.block_size_ = int2(2, 2);
            operation.work_group_size_ = int3(16, 8, 1);
          } else if (conv_i_slices == 4) {
            operation.block_size_ = int2(1, 1);
            operation.work_group_size_ = int3(24, 16, 1);
          }
        }
      }
      if (gpu_info.IsApple()) {
        operation.work_group_size_ = int3(16, 8, 1);
        operation.block_size_ = int2(2, 2);
      }
      const int local_mem_size_x =
          operation.work_group_size_.x * operation.block_size_.x + 2;
      const int local_mem_size_y =
          operation.work_group_size_.y * operation.block_size_.y + 2;
      const int tiles_count = DivideRoundUp(
          local_mem_size_x * local_mem_size_y * conv_i_slices,
          operation.work_group_size_.x * operation.work_group_size_.y);
      operation.args_.AddFloat("tiles_count", tiles_count);
      const bool x_div_by_block =
          conv_out_shape.w % operation.block_size_.x == 0;
      const bool y_div_by_block =
          conv_out_shape.h % operation.block_size_.y == 0;
      const bool need_write_check = !x_div_by_block || !y_div_by_block;
      operation.code_ = GetCodeWGSecondTensorPrecise(
          gpu_info, upload_nodes_info, conv_weights.shape,
          operation.work_group_size_, data_type, operation.block_size_,
          need_write_check, &operation.args_);
      break;
    }
  }
  operation.flops_ = GetConvolutionFlops(conv_out_shape, conv_weights.shape);
  if (gpu_info.IsMali()) {
    operation.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  if (gpu_info.IsPowerVR()) {
    operation.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }

  const std::string op_name = absl::StrCat(
      "convolution_2d (+ resize input + add) ", resize_id, " ", add_id, " ",
      conv_id);
  model_builder->AddGpuOperation(
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(resize_in_id),
          static_cast<GpuModelBuilder::ValueId>(add_other_in_id)},
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)},
      std::make_unique<ThinLocalMemory>(std::move(operation)), op_name);

  *matched_ops = match->matched_ops();
  return absl::OkStatus();
}

absl::Status TryThinLocalMemoryFuserImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  if (TryConcatConvLocalMemoryFuserImpl(gpu_info, view, first_op_id,
                                        is_consumed, model_builder, matched_ops)
          .ok()) {
    return absl::OkStatus();
  }
  if (TryResizeAddConvLocalMemoryFuserImpl(
          gpu_info, view, first_op_id, is_consumed, model_builder, matched_ops)
          .ok()) {
    return absl::OkStatus();
  }
  return absl::NotFoundError("ThinLocalMemoryFuser not suitable.");
}

}  // namespace

bool IsThinLocalMemoryFuserRecommended(const GpuInfo& gpu_info) {
  return IsConcatConvLocalMemoryFuserRecommended(gpu_info) ||
         IsResizeAddConvLocalMemoryFuserRecommended(gpu_info);
}

absl::Status TryThinLocalMemoryFuser(const GpuInfo& gpu_info,
                                     const GraphFloat32& graph,
                                     NodeId first_node_id,
                                     const std::set<NodeId>& consumed_nodes,
                                     std::set<NodeId>* new_consumed_nodes,
                                     GpuModelBuilder* model_builder) {
  GraphFloat32View view(graph);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryThinLocalMemoryFuserImpl(
      gpu_info, view, first_node_id,
      [&](GraphView::OpId op_id) {
        return consumed_nodes.find(static_cast<NodeId>(op_id)) !=
               consumed_nodes.end();
      },
      model_builder, &matched_ops));
  for (const GraphView::OpId op_id : matched_ops) {
    new_consumed_nodes->insert(static_cast<NodeId>(op_id));
  }
  return absl::OkStatus();
}

absl::Status TryThinLocalMemoryFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  IrModelView view(ir_model);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryThinLocalMemoryFuserImpl(
      gpu_info, view, first_op_id,
      [&](GraphView::OpId op_id) {
        return consumed_ops.contains(static_cast<ir::IrOpId>(op_id));
      },
      model_builder, &matched_ops));
  for (const GraphView::OpId op_id : matched_ops) {
    new_consumed_ops->insert(static_cast<ir::IrOpId>(op_id));
  }
  return absl::OkStatus();
}

}  // namespace ml_drift
