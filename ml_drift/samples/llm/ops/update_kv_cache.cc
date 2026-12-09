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

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/substitute.h"
#include "ml_drift/common/op_api.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor_handle.h"

namespace ml_drift {

class UpdateKVCache : public OpBase<UpdateKVCache> {
 public:
  // clang-format off
  MLD_OP_ATTRS(
      MLD_OP_ATTR(int, cache_size, 1);
      MLD_OP_ATTR(int, global_cache_size, 1);
      MLD_OP_ATTR(int, batch_size, 1);
      MLD_OP_ATTR(int, head_size, 1);
      MLD_OP_ATTR_NO_BIND(int, token_offset_index, 0);
      MLD_OP_ATTR_NO_BIND(int, active_tokens_index, 1);
  )
  // clang-format on

  absl::Status Build(GpuModelBuilder& graph,
                     const std::vector<TensorHandle>& inputs, Attrs& attrs,
                     std::vector<TensorHandle>& outputs) const {
    if (inputs.size() != 5) {
      return absl::InvalidArgumentError("UpdateKVCache expects 5 inputs");
    }
    if (attrs.cache_size <= 0 || attrs.global_cache_size <= 0 ||
        attrs.batch_size <= 0 || attrs.head_size <= 0) {
      return absl::InvalidArgumentError(
          "UpdateKVCache requires cache_size > 0, global_cache_size > 0, "
          "batch_size > 0, and head_size > 0");
    }
    if (inputs[2].tensor_desc.GetDataType() != DataType::kInt32) {
      return absl::InvalidArgumentError(
          "UpdateKVCache requires int32 params buffer");
    }
    const int64_t params_count =
        inputs[2].tensor_desc.GetBHWCShape().DimensionsProduct();
    if (attrs.token_offset_index < 0 ||
        attrs.token_offset_index >= params_count ||
        attrs.active_tokens_index < 0 ||
        attrs.active_tokens_index >= params_count) {
      return absl::InvalidArgumentError(
          "UpdateKVCache param index is out of range for params");
    }

    const BHWC src_shape = inputs[0].tensor_desc.GetBHWCShape();
    if (src_shape.b != 1 || src_shape.w <= 0 || src_shape.c <= 0 ||
        src_shape.h < attrs.batch_size || src_shape.c > attrs.head_size) {
      return absl::InvalidArgumentError(
          "UpdateKVCache src_k shape is incompatible with batch_size or "
          "head_size");
    }
    if (inputs[1].tensor_desc.GetBHWCShape() != src_shape) {
      return absl::InvalidArgumentError(
          "UpdateKVCache expects src_k and src_v to have matching shapes");
    }
    if (inputs[3].tensor_desc.GetLayout() != Layout::kLinear ||
        !inputs[3].tensor_desc.IsLinear() ||
        inputs[4].tensor_desc.GetLayout() != Layout::kLinear ||
        !inputs[4].tensor_desc.IsLinear()) {
      return absl::InvalidArgumentError(
          "UpdateKVCache requires linear buffer storage for cache_k and "
          "cache_v");
    }

    const int64_t per_batch_elements =
        ((static_cast<int64_t>(attrs.head_size) + 3) / 4 * 4) *
        ((static_cast<int64_t>(attrs.cache_size) + 3) / 4 * 4);
    if (inputs[3].tensor_desc.GetBHWCShape().c / attrs.batch_size <
            per_batch_elements ||
        inputs[4].tensor_desc.GetBHWCShape().c / attrs.batch_size <
            per_batch_elements) {
      return absl::InvalidArgumentError(
          "UpdateKVCache cache_k or cache_v has insufficient capacity");
    }

    auto* op = AppendNewOp(graph, attrs);

    AddSrcTensor(graph, op, "src_k", inputs[0]);
    AddSrcTensor(graph, op, "src_v", inputs[1]);
    AddSrcBuffer(graph, op, "params", inputs[2]);
    AddDstTensor(graph, op, "cache_k", inputs[3]);
    AddDstTensor(graph, op, "cache_v", inputs[4]);
    outputs = {inputs[3], inputs[4]};

    op->SetGridSize(int3(src_shape.w, attrs.batch_size, (src_shape.c + 3) / 4));
    op->write_size_ = inputs[0].tensor_desc.GetMemorySizeInBytes() +
                      inputs[1].tensor_desc.GetMemorySizeInBytes();

    op->code_ =
        absl::Substitute(R"(MAIN_FUNCTION($$0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.src_k.Width() || Y >= args.batch_size || S >= args.src_k.Slices()) {
    return;
  }
  int token_index_offset = args.params.Read($0);
  int active_tokens = args.params.Read($1);
  int token_index = token_index_offset + X;
  if (token_index >= args.global_cache_size || token_index >= active_tokens) {
    return;
  }

  token_index %= args.cache_size;

  args.src_k::type value_k = args.src_k.Read(X, Y, S);
  args.src_v::type value_v = args.src_v.Read(X, Y, S);
  {
    // cache_k - kOSpatialIOGroupO4I4 layout, O - cache_size, I - head_size
    int k_o = token_index;
    int k_o_slice = k_o / 4;
    int k_o4_index = k_o % 4;
    int k_i = S * 4;
    int k_i_slice = k_i / 4;
    int k_sp = Y;
    int i_slices = (args.head_size + 3) / 4;
    int o_slices = (args.cache_size + 3) / 4;
    int k_index = ((k_sp * i_slices + k_i_slice) * o_slices + k_o_slice) * 4 + k_o4_index;
    args.cache_k.WriteLinear(value_k, k_index);
  }
  {
    // cache_v - kOSpatialIOGroupI4O4 layout, O - head_size, I - cache_size
    int v_o = S * 4;
    int v_o_slice = v_o / 4;
    int v_i = token_index;
    int v_i_slice = v_i / 4;
    int v_i4_index = v_i % 4;
    int v_sp = Y;
    int i_slices = (args.cache_size + 3) / 4;
    int o_slices = (args.head_size + 3) / 4;
    int v_index = ((v_sp * i_slices + v_i_slice) * o_slices + v_o_slice) * 4 + v_i4_index;
    args.cache_v.WriteLinear(value_v, v_index);
  }
})",
                         attrs.token_offset_index, attrs.active_tokens_index);
    return absl::OkStatus();
  }
};

MLD_REGISTER_OP(UpdateKVCache);

}  // namespace ml_drift
