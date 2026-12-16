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
#include "ml_drift/common/op_api.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

class CapInfinity : public OpBase<CapInfinity> {
 public:
  // clang-format off
  MLD_OP_ATTRS(
      MLD_OP_ATTR(half, clamp_max, static_cast<half>(kMaxHalf));
      MLD_OP_ATTR(half, clamp_min, static_cast<half>(-kMaxHalf));
  )
  // clang-format on

  absl::Status Build(GpuModelBuilder& graph,
                     const std::vector<TensorHandle>& inputs, Attrs& attrs,
                     std::vector<TensorHandle>& outputs) const {
    if (inputs.size() != 1) {
      return absl::InvalidArgumentError("CapInfinity expects 1 input");
    }
    if (static_cast<float>(attrs.clamp_min) >
        static_cast<float>(attrs.clamp_max)) {
      return absl::InvalidArgumentError(
          "CapInfinity requires clamp_min <= clamp_max");
    }

    if (inputs[0].tensor_desc.GetDataType() != DataType::kFloat16) {
      outputs = {inputs[0]};
      return absl::OkStatus();
    }

    outputs = graph.AddTensors({inputs[0].tensor_desc});
    std::string code = R"(
      out_value.x = clamp(in_value.x, args.clamp_min, args.clamp_max);
      out_value.y = clamp(in_value.y, args.clamp_min, args.clamp_max);
      out_value.z = clamp(in_value.z, args.clamp_min, args.clamp_max);
      out_value.w = clamp(in_value.w, args.clamp_min, args.clamp_max);
    )";
    auto* op = AppendNewElementwiseOp(graph, attrs, inputs, outputs[0],
                                      std::move(code));
    op->flops_ = outputs[0].tensor_desc.GetBHWCShape().DimensionsProduct() * 2;
    return absl::OkStatus();
  }
};

MLD_REGISTER_OP(CapInfinity);

}  // namespace ml_drift
