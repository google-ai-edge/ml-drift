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

#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/substitute.h"
#include "ml_drift/common/op_api.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

class ClampedGeluTanhMul : public OpBase<ClampedGeluTanhMul> {
 public:
  // clang-format off
  MLD_OP_ATTRS(
      MLD_OP_ATTR(float, clamp_max, kMaxHalf);
      MLD_OP_ATTR(float, clamp_min, -kMaxHalf);
  )
  // clang-format on

  absl::Status Build(GpuModelBuilder& graph,
                     const std::vector<TensorHandle>& inputs, Attrs& attrs,
                     std::vector<TensorHandle>& outputs) const {
    if (inputs.size() != 2) {
      return absl::InvalidArgumentError("ClampedGeluTanhMul expects 2 inputs");
    }
    if (attrs.clamp_min > attrs.clamp_max) {
      return absl::InvalidArgumentError(
          "ClampedGeluTanhMul requires clamp_min <= clamp_max");
    }
    if (inputs[1].tensor_desc.GetBHWDCShape() !=
        inputs[0].tensor_desc.GetBHWDCShape()) {
      return absl::InvalidArgumentError(
          "ClampedGeluTanhMul expects inputs to have matching shapes");
    }
    const DataType gate_dt = inputs[0].tensor_desc.GetDataType();
    const DataType up_dt = inputs[1].tensor_desc.GetDataType();
    if ((gate_dt != DataType::kFloat16 && gate_dt != DataType::kFloat32) ||
        (up_dt != DataType::kFloat16 && up_dt != DataType::kFloat32)) {
      return absl::InvalidArgumentError(
          "ClampedGeluTanhMul requires float16 or float32 inputs");
    }
    outputs = graph.AddTensors({inputs[0].tensor_desc});

    const auto& dst_desc = outputs[0].tensor_desc;
    std::string code = absl::Substitute(
        R"(
      float4 gate_f32 = ucl::Convert<float4>(in_value);
      float4 up_f32 = ucl::Convert<float4>(in2_value);
      float4 gate_sq = gate_f32 * gate_f32;
      float4 tanh_in = gate_f32 * (0.7978845608f + 0.03567740813f * gate_sq);
      float4 clamped_in = clamp(tanh_in, ucl::Init<float4>(-10.0f), ucl::Init<float4>(10.0f));
      float4 tanh_val = tanh(clamped_in);
      float4 gate_up_half = 0.5f * gate_f32 * up_f32;
      float4 res_f32 = clamp(gate_up_half * (1.0f + tanh_val), ucl::Init<float4>(args.clamp_min), ucl::Init<float4>(args.clamp_max));
      out_value = ucl::Convert<$0>(res_f32);
    )",
        ToUclDataType(dst_desc.GetDataType(), 4));

    auto* op = AppendNewElementwiseOp(graph, attrs, inputs, outputs[0],
                                      std::move(code));
    // GELU tanh approx (8) + gate*up mul (1) = 9 FLOPs per element.
    op->flops_ = dst_desc.GetBHWDCShape().DimensionsProduct() * 9;
    return absl::OkStatus();
  }
};

MLD_REGISTER_OP(ClampedGeluTanhMul);

}  // namespace ml_drift
