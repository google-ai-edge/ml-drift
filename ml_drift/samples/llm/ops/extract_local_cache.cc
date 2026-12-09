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

class ExtractLocalCache : public OpBase<ExtractLocalCache> {
 public:
  // clang-format off
  MLD_OP_ATTRS(
      MLD_OP_ATTR(int, ringbuffer_size, 1);
      MLD_OP_ATTR(int, local_cache_size, 1);
      MLD_OP_ATTR(int, head_size, 1);
      MLD_OP_ATTR(int, kv_heads_count, 1);
      MLD_OP_ATTR_NO_BIND(int, ring_offset_index, 3);
  )
  // clang-format on

  absl::Status Build(GpuModelBuilder& graph,
                     const std::vector<TensorHandle>& inputs, Attrs& attrs,
                     std::vector<TensorHandle>& outputs) const {
    if (inputs.size() != 3) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache expects 3 inputs: K, V, params");
    }
    if (attrs.ringbuffer_size <= 0 || attrs.local_cache_size <= 0 ||
        attrs.head_size <= 0 || attrs.kv_heads_count <= 0) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache requires ringbuffer_size > 0, local_cache_size > "
          "0, head_size > 0, and kv_heads_count > 0");
    }
    if (inputs[2].tensor_desc.GetDataType() != DataType::kInt32) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache requires int32 params buffer");
    }
    if (attrs.ring_offset_index < 0 ||
        attrs.ring_offset_index >=
            inputs[2].tensor_desc.GetBHWCShape().DimensionsProduct()) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache ring_offset_index is out of range for params");
    }
    if (inputs[0].tensor_desc.GetLayout() != Layout::kLinear ||
        !inputs[0].tensor_desc.IsLinear() ||
        inputs[1].tensor_desc.GetLayout() != Layout::kLinear ||
        !inputs[1].tensor_desc.IsLinear()) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache requires linear buffer storage for src_k and "
          "src_v");
    }

    const int64_t head_aligned =
        (static_cast<int64_t>(attrs.head_size) + 3) / 4 * 4;
    const int64_t src_per_head =
        head_aligned *
        ((static_cast<int64_t>(attrs.ringbuffer_size) + 3) / 4 * 4);
    if (inputs[0].tensor_desc.GetBHWCShape().c / attrs.kv_heads_count <
            src_per_head ||
        inputs[1].tensor_desc.GetBHWCShape().c / attrs.kv_heads_count <
            src_per_head) {
      return absl::InvalidArgumentError(
          "ExtractLocalCache src_k or src_v has insufficient capacity");
    }

    // Create output tensors matching GetKCacheTensorDescriptor /
    // GetVCacheTensorDescriptor for local_cache_size.
    const int total_elements = static_cast<int>(
        head_aligned *
        ((static_cast<int64_t>(attrs.local_cache_size) + 3) / 4 * 4) *
        attrs.kv_heads_count);
    TensorDescriptor k_desc = inputs[0].tensor_desc;
    k_desc.SetBHWCShape(BHWC(1, 1, 1, total_elements));
    TensorDescriptor v_desc = inputs[1].tensor_desc;
    v_desc.SetBHWCShape(BHWC(1, 1, 1, total_elements));
    outputs = graph.AddTensors({k_desc, v_desc});

    auto* op = AppendNewOp(graph, attrs);
    AddSrcTensor(graph, op, "src_k", inputs[0]);
    AddSrcTensor(graph, op, "src_v", inputs[1]);
    AddSrcBuffer(graph, op, "params", inputs[2]);
    AddDstTensor(graph, op, "local_k", outputs[0]);
    AddDstTensor(graph, op, "local_v", outputs[1]);

    op->SetGridSize(int3(attrs.local_cache_size, attrs.kv_heads_count,
                         (attrs.head_size + 3) / 4));
    op->read_size_ = outputs[0].tensor_desc.GetMemorySizeInBytes() +
                     outputs[1].tensor_desc.GetMemorySizeInBytes() +
                     inputs[2].tensor_desc.GetMemorySizeInBytes();

    op->code_ = absl::Substitute(R"(MAIN_FUNCTION($$0) {
  int dst_cache_id = ucl::GetGlobalId<0>();
  int kv_id = ucl::GetGlobalId<1>();
  int head_dim_id = ucl::GetGlobalId<2>();
  int slices_count = (args.head_size + 3) / 4;
  if (dst_cache_id >= args.local_cache_size ||
      kv_id >= args.kv_heads_count ||
      head_dim_id >= slices_count) {
    return;
  }

  int ring_offset = args.params.Read($0);
  int src_cache_id = (dst_cache_id + ring_offset) % args.ringbuffer_size;
  {
    // K-cache: kOSpatialIOGroupO4I4 layout
    int dst_k_o = dst_cache_id;
    int dst_k_o_slice = dst_k_o / 4;
    int dst_k_o4_index = dst_k_o % 4;

    int src_k_o = src_cache_id;
    int src_k_o_slice = src_k_o / 4;
    int src_k_o4_index = src_k_o % 4;

    int k_i = head_dim_id * 4;
    int k_i_slice = k_i / 4;
    int k_sp = kv_id;
    int i_slices = (args.head_size + 3) / 4;
    int src_o_slices = (args.ringbuffer_size + 3) / 4;
    int dst_o_slices = (args.local_cache_size + 3) / 4;
    int src_index = ((k_sp * i_slices + k_i_slice) * src_o_slices + src_k_o_slice) * 4 + src_k_o4_index;
    int dst_index = ((k_sp * i_slices + k_i_slice) * dst_o_slices + dst_k_o_slice) * 4 + dst_k_o4_index;
    args.src_k::type value_k = args.src_k.Read(src_index);
    args.local_k.WriteLinear(value_k, dst_index);
  }
  {
    // V-cache: kOSpatialIOGroupI4O4 layout
    int v_o = head_dim_id * 4;
    int v_o_slice = v_o / 4;

    int dst_v_i = dst_cache_id;
    int dst_v_i_slice = dst_v_i / 4;
    int dst_v_i4_index = dst_v_i % 4;

    int src_v_i = src_cache_id;
    int src_v_i_slice = src_v_i / 4;
    int src_v_i4_index = src_v_i % 4;

    int v_sp = kv_id;
    int o_slices = (args.head_size + 3) / 4;
    int src_i_slices = (args.ringbuffer_size + 3) / 4;
    int dst_i_slices = (args.local_cache_size + 3) / 4;
    int src_index = ((v_sp * src_i_slices + src_v_i_slice) * o_slices + v_o_slice) * 4 + src_v_i4_index;
    int dst_index = ((v_sp * dst_i_slices + dst_v_i_slice) * o_slices + v_o_slice) * 4 + dst_v_i4_index;
    args.src_v::type value_v = args.src_v.Read(src_index);
    args.local_v.WriteLinear(value_v, dst_index);
  }
})",
                                 attrs.ring_offset_index);
    return absl::OkStatus();
  }
};

MLD_REGISTER_OP(ExtractLocalCache);

}  // namespace ml_drift
