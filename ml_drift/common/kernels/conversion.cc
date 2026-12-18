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

#include "ml_drift/common/kernels/conversion.h"

#include <string>

#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"

namespace ml_drift {
namespace {

// Kernels below use `x`, `y`, `z`, `d`, `b` for width, height, depth, slice
// and batch. Tensors with a Depth axis (rank-5 BHWDC) need the extra `z`
// coordinate; tensors without it keep the original 4D code.

// Coordinates for Read/Write on a tensor, with `d` being the slice.
std::string SliceCoords(bool has_depth) {
  return has_depth ? "x, y, z, d, b" : "x, y, d, b";
}

// Decodes x, b, y, (z), d from the global ids for a kWBToX_HDToY_SToZ grid
// built on `tensor_name`.
// `has_depth`: `tensor_name` has a Depth axis, so grid_y is Height * Depth and
//   is split with Depth(). Depth() is only used in this case.
// `need_z`: declare `z`, because some tensor in the kernel is accessed with
//   rank-5 coordinates. Without `has_depth`, z is 0.
std::string GetGridCoordsCode(const std::string& tensor_name, bool has_depth,
                              bool need_z) {
  std::string c;
  c += "  int linear_id = ucl::GetGlobalId<0>();\n";
  c += "  int x = linear_id / args." + tensor_name + ".Batch();\n";
  c += "  int b = linear_id % args." + tensor_name + ".Batch();\n";
  if (has_depth) {
    c += "  int linear_id_1 = ucl::GetGlobalId<1>();\n";
    c += "  int y = linear_id_1 / args." + tensor_name + ".Depth();\n";
    if (need_z) {
      c += "  int z = linear_id_1 % args." + tensor_name + ".Depth();\n";
    }
  } else {
    c += "  int y = ucl::GetGlobalId<1>();\n";
    if (need_z) {
      c += "  int z = 0;\n";
    }
  }
  c += "  int d = ucl::GetGlobalId<2>();\n";
  return c;
}

// Linear index of channel `c` in a dense BHWC / BHWDC buffer.
std::string GetBufferIndexCode(const std::string& tensor_name, bool has_depth) {
  const std::string t = "args." + tensor_name;
  if (has_depth) {
    return "  int index = (((b * " + t + ".Height() + y) * " + t +
           ".Width() + x) * " + t + ".Depth() + z) * " + t +
           ".Channels() + c;\n";
  }
  return "  int index = ((b * " + t + ".Height() + y) * " + t +
         ".Width() + x) * " + t + ".Channels() + c;\n";
}

}  // namespace

TensorToTensor CreateTensorToTensorOp(const GpuInfo& gpu_info,
                                      const TensorDescriptor& src_desc,
                                      const TensorDescriptor& dst_desc) {
  TensorToTensor op;
  op.AddSrcTensor("src_tensor", src_desc);
  op.AddDstTensor("dst_tensor", dst_desc);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  const bool src_depth = src_desc.HasAxis(Axis::kDepth);
  const bool dst_depth = dst_desc.HasAxis(Axis::kDepth);
  // The grid follows dst. If only src has a Depth axis, its depth must be 1
  // (same shape as dst), so it is read with z = 0.
  std::string c = "MAIN_FUNCTION($0) {\n";
  c += GetGridCoordsCode("dst_tensor", /*has_depth=*/dst_depth,
                         /*need_z=*/src_depth || dst_depth);
  c += "  if (x >= args.dst_tensor.Width() || y >= args.dst_tensor.Height() || "
       "d >= args.dst_tensor.Slices()) return;\n";
  c += "  args.src_tensor::type in_value = args.src_tensor.Read(" +
       SliceCoords(src_depth) + ");\n";
  c += "  args.dst_tensor::type out_value = "
       "ucl::Convert<args.dst_tensor::type>(in_value);\n";
  c += "  args.dst_tensor.Write(out_value, " + SliceCoords(dst_depth) + ");\n";
  c += "}\n";
  op.code_ += c;
  return op;
}

TensorToBhwcBuffer CreateTensorToBhwcBufferOp(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const BufferDescriptor& dst_desc) {
  TensorToBhwcBuffer op;
  op.AddSrcTensor("tensor", src_desc);
  op.AddDstBuffer("buffer", dst_desc);
  const bool has_depth = src_desc.HasAxis(Axis::kDepth);

  std::string c = "MAIN_FUNCTION($0) {\n";
  c += GetGridCoordsCode("tensor", has_depth, /*need_z=*/has_depth);
  c += "  if (x >= args.tensor.Width() || y >= args.tensor.Height() || d >= "
       "args.tensor.Slices()) return;\n";
  c += "  args.tensor::type in_value = args.tensor.Read(" +
       SliceCoords(has_depth) + ");\n";
  c += R"(  args.buffer::scalar_type out_x = ucl::Convert<args.buffer::scalar_type>(in_value.x);
  args.buffer::scalar_type out_y = ucl::Convert<args.buffer::scalar_type>(in_value.y);
  args.buffer::scalar_type out_z = ucl::Convert<args.buffer::scalar_type>(in_value.z);
  args.buffer::scalar_type out_w = ucl::Convert<args.buffer::scalar_type>(in_value.w);
  int c = d * 4;
)";
  c += GetBufferIndexCode("tensor", has_depth);
  c += R"(
  args.buffer.Write(out_x, index);
  if (c + 1 < args.tensor.Channels()) {
    args.buffer.Write(out_y, index + 1);
  }
  if (c + 2 < args.tensor.Channels()) {
    args.buffer.Write(out_z, index + 2);
  }
  if (c + 3 < args.tensor.Channels()) {
    args.buffer.Write(out_w, index + 3);
  }
})";
  op.code_ += c;
  return op;
}

TensorToBhwcBuffer CreateTensorToBhwcBufferAlignedOp(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const BufferDescriptor& dst_desc) {
  TensorToBhwcBuffer op;
  op.is_aligned_ = true;
  op.AddSrcTensor("tensor", src_desc);
  TensorDescriptor dst_tensor_desc(dst_desc.element_type,
                                   TensorStorageType::kBuffer, Layout::kLinear);
  op.AddDstTensor("buffer", dst_tensor_desc);
  const bool has_depth = src_desc.HasAxis(Axis::kDepth);

  std::string c = "MAIN_FUNCTION($0) {\n";
  c += "  int linear_id = ucl::GetGlobalId<0>();\n";
  c += "  int total_size = args.tensor.Batch() * args.tensor.Height() * "
       "args.tensor.Width() * ";
  c += has_depth ? "args.tensor.Depth() * args.tensor.Channels();\n"
                 : "args.tensor.Channels();\n";
  c += R"(  int total_size_x4 = (total_size + 3) / 4;
  if (linear_id >= total_size_x4) {
    return;
  }
  args.tensor::type result = args.tensor::zero_value;
)";
  const char* kComponents[] = {"x", "y", "z", "w"};
  for (int i = 0; i < 4; ++i) {
    c += "  {\n";
    c += "    int bhwc = linear_id * 4 + " + std::to_string(i) + ";\n";
    c += "    int c = bhwc % args.tensor.Channels();\n";
    c += "    int rem = bhwc / args.tensor.Channels();\n";
    if (has_depth) {
      c += "    int z = rem % args.tensor.Depth();\n";
      c += "    rem = rem / args.tensor.Depth();\n";
    }
    c += "    int w = rem % args.tensor.Width();\n";
    c += "    rem = rem / args.tensor.Width();\n";
    c += "    int h = rem % args.tensor.Height();\n";
    c += "    int b = rem / args.tensor.Height();\n";
    c += "    if (w < args.tensor.Width() && h < args.tensor.Height() && b < "
         "args.tensor.Batch() && c < args.tensor.Channels()) {\n";
    c += "      args.tensor.ReadPerChannel(result." +
         std::string(kComponents[i]) +
         (has_depth ? ", w, h, z, c, b);\n" : ", w, h, c, b);\n");
    c += "    }\n";
    c += "  }\n";
  }
  c += "  args.buffer.WriteLinear(ucl::Convert<args.buffer::type>(result), "
       "linear_id);\n";
  c += "}";
  op.code_ += c;
  return op;
}

BhwcBufferToTensor CreateBhwcBufferToTensorOp(
    const GpuInfo& gpu_info, const BufferDescriptor& src_desc,
    const TensorDescriptor& dst_desc) {
  BhwcBufferToTensor op;
  op.AddSrcBuffer("buffer", src_desc);
  op.AddDstTensor("tensor", dst_desc);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  const bool has_depth = dst_desc.HasAxis(Axis::kDepth);

  std::string c = "MAIN_FUNCTION($0) {\n";
  c += GetGridCoordsCode("tensor", has_depth, /*need_z=*/has_depth);
  c += R"(
  if (x >= args.tensor.Width() || y >= args.tensor.Height() || d >= args.tensor.Slices()) return;
  int c = d * 4;
)";
  c += GetBufferIndexCode("tensor", has_depth);
  c += R"(  args.tensor::type result = args.tensor::zero_value;
  result.x = ucl::Convert<args.tensor::scalar_type>(args.buffer.Read(index));
  if (c + 1 < args.tensor.Channels()) {
    result.y = ucl::Convert<args.tensor::scalar_type>(args.buffer.Read(index + 1));
  }
  if (c + 2 < args.tensor.Channels()) {
    result.z = ucl::Convert<args.tensor::scalar_type>(args.buffer.Read(index + 2));
  }
  if (c + 3 < args.tensor.Channels()) {
    result.w = ucl::Convert<args.tensor::scalar_type>(args.buffer.Read(index + 3));
  }
)";
  c += "  args.tensor.Write(result, " + SliceCoords(has_depth) + ");\n";
  c += "}";
  op.code_ += c;
  return op;
}

BhwcBufferToTensor CreateBhwcBufferAlignedToTensorOp(
    const GpuInfo& gpu_info, const BufferDescriptor& src_desc,
    const TensorDescriptor& dst_desc) {
  BhwcBufferToTensor op;
  TensorDescriptor src_tensor_desc(src_desc.element_type,
                                   TensorStorageType::kBuffer, Layout::kLinear);
  op.AddSrcTensor("buffer", src_tensor_desc);
  op.AddDstTensor("tensor", dst_desc);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;
  const bool has_depth = dst_desc.HasAxis(Axis::kDepth);

  std::string c = "MAIN_FUNCTION($0) {\n";
  c += GetGridCoordsCode("tensor", has_depth, /*need_z=*/has_depth);
  c += R"(
  if (x >= args.tensor.Width() || y >= args.tensor.Height() || d >= args.tensor.Slices()) return;
  int c = d * 4;
)";
  c += GetBufferIndexCode("tensor", has_depth);
  c += R"(  args.buffer::type result = args.buffer::zero_value;
  args.buffer.ReadPerChannel(result.x, index);
  if (c + 1 < args.tensor.Channels()) {
    args.buffer.ReadPerChannel(result.y, index + 1);
  }
  if (c + 2 < args.tensor.Channels()) {
    args.buffer.ReadPerChannel(result.z, index + 2);
  }
  if (c + 3 < args.tensor.Channels()) {
    args.buffer.ReadPerChannel(result.w, index + 3);
  }
)";
  c += "  args.tensor.Write(ucl::Convert<args.tensor::type>(result), " +
       SliceCoords(has_depth) + ");\n";
  c += "}";
  op.code_ += c;
  return op;
}

}  // namespace ml_drift
