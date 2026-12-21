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

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "ml_drift/common/op_api.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

class SelectMask : public OpBase<SelectMask> {
 public:
  // clang-format off
  MLD_OP_ATTRS(
      MLD_OP_ATTR_NO_BIND(float, min_float, -30000.0f);
  )
  // clang-format on

  absl::Status Build(GpuModelBuilder& graph,
                     const std::vector<TensorHandle>& inputs, Attrs& attrs,
                     std::vector<TensorHandle>& outputs) const {
    if (inputs.size() != 2) {
      return absl::InvalidArgumentError("SelectMask expects 2 inputs");
    }
    const DataType src_dt = inputs[0].tensor_desc.GetDataType();
    if (src_dt != DataType::kFloat32 && src_dt != DataType::kFloat16) {
      return absl::InvalidArgumentError(
          "SelectMask requires float16 or float32 first input");
    }
    if (inputs[1].tensor_desc.GetDataType() != DataType::kBool) {
      return absl::InvalidArgumentError(
          "SelectMask expects boolean mask as second input");
    }
    if (src_dt == DataType::kFloat16) {
      if (!(attrs.min_float >= -kMaxHalf && attrs.min_float <= kMaxHalf)) {
        return absl::InvalidArgumentError(
            "SelectMask min_float is out of float16 range");
      }
    } else if (std::isnan(attrs.min_float)) {
      return absl::InvalidArgumentError("SelectMask min_float must not be NaN");
    }
    const BHWDC& src_shape = inputs[0].tensor_desc.GetBHWDCShape();
    const BHWDC& mask_shape = inputs[1].tensor_desc.GetBHWDCShape();
    if (inputs[1].tensor_desc.GetLayout() == Layout::kLinear) {
      if (mask_shape.c != 1 && mask_shape.c != src_shape.c) {
        return absl::InvalidArgumentError(
            "SelectMask linear mask channels must be 1 or match src");
      }
    } else if (mask_shape.b <= 0 || mask_shape.h <= 0 || mask_shape.w <= 0 ||
               mask_shape.d <= 0 || mask_shape.c <= 0 ||
               (mask_shape.b != 1 && mask_shape.b != src_shape.b) ||
               src_shape.h % mask_shape.h != 0 ||
               src_shape.w % mask_shape.w != 0 ||
               src_shape.d % mask_shape.d != 0 ||
               (mask_shape.c != 1 && mask_shape.c != src_shape.c)) {
      return absl::InvalidArgumentError(
          "SelectMask mask shape is not broadcast-compatible with src");
    }
    outputs = graph.AddTensors({inputs[0].tensor_desc});

    std::string code = R"(
      out_value.x = in2_value.x ? args.min_float : in_value.x;
      out_value.y = in2_value.y ? args.min_float : in_value.y;
      out_value.z = in2_value.z ? args.min_float : in_value.z;
      out_value.w = in2_value.w ? args.min_float : in_value.w;
    )";
    auto* op = AppendNewElementwiseOp(graph, attrs, inputs, outputs[0],
                                      std::move(code));
    op->flops_ = outputs[0].tensor_desc.GetBHWDCShape().DimensionsProduct();

    if (src_dt == DataType::kFloat32) {
      op->args_.AddFloat("min_float", attrs.min_float);
    } else {
      op->args_.AddHalf("min_float", static_cast<half>(attrs.min_float));
    }
    return absl::OkStatus();
  }
};

MLD_REGISTER_OP(SelectMask);

}  // namespace ml_drift
