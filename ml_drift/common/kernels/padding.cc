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

#include "ml_drift/common/kernels/padding.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"

namespace ml_drift {

namespace {

// Float bounds of int32; 2^31 - 1 is not a float, so use the largest one below.
constexpr float kMinIntAsFloat = -2147483648.0f;
constexpr float kMaxIntAsFloat = 2147483520.0f;

std::string GetPaddingCode(const GpuInfo& gpu_info, const OperationDef& op_def,
                           const PadAttributes& attr, int src_channels,
                           GPUOperation* op) {
  op->AddSrcTensor("src_tensor", op_def.src_tensors[0]);
  op->AddDstTensor("dst_tensor", op_def.dst_tensors[0]);
  op->args_.AddInt("prepended_x", attr.prepended.w);
  op->args_.AddInt("prepended_y", attr.prepended.h);
  op->args_.AddInt("prepended_z", attr.prepended.c);
  op->args_.AddInt("prepended_w", attr.prepended.b);

  const std::string dst_batch =
      op_def.dst_tensors[0].HasAxis(Axis::kBatch) ? "B" : "0";
  std::string c;
  const std::string channels[] = {".x", ".y", ".z", ".w"};

  if (attr.type == PaddingContentType::kReflect) {
    if (gpu_info.IsApiWebGpu()) {
      c += "fn reflect_coord(x : i32, size : i32) -> i32 {\n";
    } else {
      c += "int reflect_coord(int x, int size) {\n";
    }
    c += "  int t = abs(x) - size + 1;\n";
    c += "  return size - 1 - abs(t);\n";
    c += "}\n\n";
  }

  c += "MAIN_FUNCTION($0) {\n";
  if (op_def.dst_tensors[0].HasAxis(Axis::kBatch)) {
    c += "  int linear_id = ucl::GetGlobalId<0>();\n";
    c += "  int X = linear_id / args.dst_tensor.Batch();\n";
    c += "  int B = linear_id % args.dst_tensor.Batch();\n";
    c += "  args.dst_tensor.SetBatchRef(B);\n";
  } else {
    c += "  int X = ucl::GetGlobalId<0>();\n";
  }
  c += "  int Y = ucl::GetGlobalId<1>();\n";
  c += "  int Z = ucl::GetGlobalId<2>();\n";
  c += "  if (X >= args.dst_tensor.Width() || Y >= args.dst_tensor.Height() || "
       "Z >= args.dst_tensor.Slices()) { \n";
  c += "    return; \n";
  c += "  } \n";
  // Passed as an argument: "nan", "inf" and int "0.000000" are invalid WGSL.
  const DataType src_type = op_def.src_tensors[0].GetDataType();
  if (IsFloatType(src_type)) {
    op->args_.AddFloat("constant_value", attr.constant_values);
  } else {
    // Float to int conversion of NaN/out-of-range values is UB; saturate.
    const float value = attr.constant_values;
    const int int_value = std::isnan(value)
                              ? 0
                              : static_cast<int>(std::clamp(
                                    value, kMinIntAsFloat, kMaxIntAsFloat));
    op->args_.AddInt("constant_value", int_value);
  }
  c += "  args.src_tensor::type result = ucl::Init<" +
       ToUclDataType(src_type, /*vec_size*/ 4) + ">(ucl::Convert<" +
       ToUclDataType(src_type, /*vec_size*/ 1) + ">(args.constant_value));\n";
  c += "  int s_x = X - args.prepended_x;\n";
  c += "  int s_y = Y - args.prepended_y;\n";
  if (op_def.src_tensors[0].HasAxis(Axis::kBatch)) {
    c += "  int s_b = " + dst_batch + " - args.prepended_w;\n";
    c += "  args.src_tensor.SetBatchRef(s_b);\n";
  }
  if (attr.type == PaddingContentType::kReflect) {
    c += "  s_x = reflect_coord(s_x, args.src_tensor.Width());\n";
    c += "  s_y = reflect_coord(s_y, args.src_tensor.Height());\n";
    if (op_def.src_tensors[0].HasAxis(Axis::kBatch)) {
      c += "  s_b = reflect_coord(s_b, args.src_tensor.Batch());\n";
    }
    if (attr.prepended.c == 0 && attr.appended.c == 0) {
      // optimized case
      c += "  result = args.src_tensor.Read(s_x, s_y, Z);\n";
    } else {
      c += "  int start_channel = Z * 4;\n";
      for (int i = 0; i < 4; ++i) {
        const auto& s = channels[i];
        c += "  {\n";
        c += "    int channel = start_channel + " + std::to_string(i) + ";\n";
        c += "    int s_z = channel - args.prepended_z;\n";
        // We need additional clamp for z, so that we use alignment for channels
        // and can proceed extra channels that can lead to reading out of
        // resource.
        c += "    s_z = clamp(reflect_coord(s_z, args.src_tensor.Channels()), "
             "0, "
             "args.src_tensor.Channels() - "
             "1);\n";
        c += "    args.src_tensor.ReadPerChannel(result" + s +
             ", s_x, s_y, s_z);\n";
        c += "  }\n";
      }
    }
  } else {
    c += "  bool inside_x = s_x >= 0 && s_x < args.src_tensor.Width();\n";
    c += "  bool inside_y = s_y >= 0 && s_y < args.src_tensor.Height();\n";
    std::string inside_cond = "inside_x && inside_y";
    if (op_def.src_tensors[0].HasAxis(Axis::kBatch)) {
      c += "  bool inside_b = s_b >= 0 && s_b < args.src_tensor.Batch();\n";
      inside_cond += " && inside_b";
    } else if (op_def.dst_tensors[0].HasAxis(Axis::kBatch)) {
      c += "  bool inside_b = B == args.prepended_w;\n";
      inside_cond += " && inside_b";
    }
    c += "  if (" + inside_cond + ") {\n";
    if (attr.prepended.c == 0 && attr.appended.c == 0) {
      // optimized case
      c += "    result = args.src_tensor.Read(s_x, s_y, Z);\n";
    } else if (attr.prepended.c % 4 == 0 &&
               attr.prepended.b == attr.appended.b &&
               (src_channels % 4 == 0 || attr.appended.c == 0)) {
      // Whole-slice copy. Only valid when the source's last slice has no
      // undefined lanes that would land on real destination channels: reading
      // a full 4-component vector from a tensor whose channel count is not a
      // multiple of 4 yields implementation-defined values in the trailing
      // lanes (e.g. OpenCL read_imagef on a CL_R image returns alpha == 1.0),
      // and appending channels would promote those lanes into valid output.
      c += "    int s_z = Z - args.prepended_z / 4;\n";
      c += "    if (s_z >= 0 && s_z < args.src_tensor.Slices()) {\n";
      c += "      result = args.src_tensor.Read(s_x, s_y, s_z);\n";
      c += "    }\n";
    } else {
      c += "    int start_channel = Z * 4;\n";
      for (int i = 0; i < 4; ++i) {
        const auto& s = channels[i];
        c += "    {\n";
        c += "    int channel = start_channel + " + std::to_string(i) + ";\n";
        c += "    int s_z = channel - args.prepended_z;\n";
        c += "    if (s_z >= 0 && s_z < args.src_tensor.Channels()) {\n";
        c += "      args.src_tensor.ReadPerChannel(result" + s +
             ", s_x, s_y, s_z);\n";
        c += "    }\n";
        c += "    }\n";
      }
    }
    c += "  }\n";
  }
  c += "  args.dst_tensor.Write(result, X, Y, Z);\n";
  c += "}\n";

  return c;
}

}  // namespace

GPUOperation CreatePadding(const GpuInfo& gpu_info,
                           const OperationDef& definition,
                           const PadAttributes& attr, int src_channels) {
  GPUOperation op;
  op.code_ = GetPaddingCode(gpu_info, definition, attr, src_channels, &op);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  return op;
}

}  // namespace ml_drift
