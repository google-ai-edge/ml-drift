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

#include "ml_drift/common/kernels/special/conv_pointwise.h"

#include <cstdint>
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
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {
struct ConvPointwiseAttributes {
  // (Slice start width, slice start height)
  std::vector<int2> offsets;
  // True if we use mean as the reduce op, false to use reduce_sum.
  bool mean;
};

std::string GenerateCode(const ConvPointwiseAttributes& attr,
                         CalculationsPrecision precision) {
  std::string c = R"(
MAIN_FUNCTION($0) {
  int linear_id = ucl::GetGlobalId<0>();
  int X = linear_id / args.dst_tensor.Batch();
  int B = linear_id % args.dst_tensor.Batch();
  args.weights_tensor.SetBatchRef(B);
  args.src_tensor.SetBatchRef(B);
  args.dst_tensor.SetBatchRef(B);
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst_tensor.Width() ||
      Y >= args.dst_tensor.Height() ||
      S >= args.dst_tensor.Slices()) return;
  int4 offset0 = args.offsets.Read(S * 2 + 0, 0);
  int4 offset1 = args.offsets.Read(S * 2 + 1, 0);
  AccType res = ucl::Init<AccType>(0.0f);
  Type last_mask;
  int last_src_ch = (args.src_tensor.Slices() - 1) * 4;
  last_mask.x = ucl::Init<SType>(1.0f);
  last_mask.y = last_src_ch + 1 < args.src_tensor.Channels() ? ucl::Init<SType>(1.0f) : ucl::Init<SType>(0.0f);
  last_mask.z = last_src_ch + 2 < args.src_tensor.Channels() ? ucl::Init<SType>(1.0f) : ucl::Init<SType>(0.0f);
  last_mask.w = last_src_ch + 3 < args.src_tensor.Channels() ? ucl::Init<SType>(1.0f) : ucl::Init<SType>(0.0f);
  for (int s = 0; s < args.src_tensor.Slices(); ++s) {
    Type src = args.src_tensor.Read(X, Y, s);
    Type w0 = args.weights_tensor.Read(X + offset0.x, Y + offset0.y, s);
    Type w1 = args.weights_tensor.Read(X + offset0.z, Y + offset0.w, s);
    Type w2 = args.weights_tensor.Read(X + offset1.x, Y + offset1.y, s);
    Type w3 = args.weights_tensor.Read(X + offset1.z, Y + offset1.w, s);
    Type mask = ucl::Init<Type>(1.0f);
    if (s == (args.src_tensor.Slices() - 1)) {
      mask = last_mask;
    }
    src *= mask;
    res.x += dot(src, w0);
    res.y += dot(src, w1);
    res.z += dot(src, w2);
    res.w += dot(src, w3);
  }
  Type result = ucl::Convert<Type>(res);
)";
  if (attr.mean) {
    c += "  result /= ucl::Convert<SType>(args.src_tensor.Channels());\n";
  }
  c += "  args.dst_tensor.Write(result, X, Y, S);\n";
  c += "}\n";
  DataType acc_type = precision == CalculationsPrecision::kF16
                          ? DataType::kFloat16
                          : DataType::kFloat32;
  DataType type = DeduceDataTypeFromPrecision(precision);
  absl::StrReplaceAll({{"SType", ToUclDataType(type, 1)},
                       {"AccType", ToUclDataType(acc_type, 4)},
                       {"Type", ToUclDataType(type, 4)}},
                      &c);
  return c;
}

bool IsSupportedSlice(const SliceAttributes& attr) {
  return attr.strides == BHWC(1, 1, 1, 1);
}

bool HasEqualInputShapes(const GraphView& view, GraphView::OpId op_id) {
  const std::vector<GraphView::TensorId> inputs = view.OpInputs(op_id);
  return inputs.size() == 2 &&
         view.TensorShape(inputs[0]) == view.TensorShape(inputs[1]);
}

bool IsChannelReduction(const ReduceAttributes& attr) {
  return attr.dims == std::set<Axis>{Axis::kChannels};
}

bool IsSupportedReduceOp(const GraphView& view, GraphView::OpId op_id) {
  const OperationType type = view.OpType(op_id);
  if (type != OperationType::kMean && type != OperationType::kReduceSum) {
    return false;
  }
  const auto* attr = view.Attr<ReduceAttributes>(op_id);
  return attr != nullptr && IsChannelReduction(*attr);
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

struct PointwiseBranchPattern {
  SubgraphPattern pattern;
  PatternTensor first_common;
  PatternTensor second_common;
  PatternOp slice;
  PatternOp mul;
  PatternOp reduce;
};

const PointwiseBranchPattern& GetPointwiseBranchPattern() {
  static const PointwiseBranchPattern* const kInstance = []() {
    auto* p = new PointwiseBranchPattern();
    PatternBuilder b;
    p->first_common = b.Input("first_common");
    p->second_common = b.Input("second_common");
    p->slice = b.Op("slice", OperationType::kSlice, {p->first_common},
                    MatchAttr<SliceAttributes>(IsSupportedSlice));
    p->mul = b.CommutativeOp("mul", OperationType::kMul, p->slice.output,
                             p->second_common, HasEqualInputShapes);
    p->reduce = b.AnyOp("reduce", {p->mul.output}, IsSupportedReduceOp);
    b.SetAnchor(p->slice);
    p->pattern = b.Build();
    return p;
  }();
  return *kInstance;
}

}  // namespace

GPUOperation CreateConvPointwise(const OperationDef& definition,
                                 CalculationsPrecision precision,
                                 const ConvPointwiseAttributes& attr) {
  const int dst_channels = attr.offsets.size();
  const int dst_depth = DivideRoundUp(dst_channels, 4);
  std::vector<int32_t> offsets_data(dst_depth * 2 * 4, 0);
  for (int i = 0; i < attr.offsets.size(); ++i) {
    offsets_data[i * 2 + 0] = attr.offsets[i].x;
    offsets_data[i * 2 + 1] = attr.offsets[i].y;
  }
  for (int i = attr.offsets.size(); i < offsets_data.size() / 2; ++i) {
    offsets_data[i * 2 + 0] = attr.offsets.back().x;
    offsets_data[i * 2 + 1] = attr.offsets.back().y;
  }

  GPUOperation op;
  op.AddSrcTensor("src_tensor", definition.src_tensors[0]);
  op.AddSrcTensor("weights_tensor", definition.src_tensors[1]);
  op.AddDstTensor("dst_tensor", definition.dst_tensors[0]);
  op.code_ = GenerateCode(attr, precision);
  op.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_SToZ;

  TensorDescriptor desc = CreateConstantHWVec4TensorDescriptor(
      DataType::kInt32, TensorStorageType::kTexture2D, dst_depth * 2, 1,
      reinterpret_cast<uint8_t*>(offsets_data.data()));
  op.args_.AddObject("offsets", std::make_unique<TensorDescriptor>(desc));
  return op;
}

namespace {

absl::Status TryFusedPointwiseConvImpl(
    const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  const PointwiseBranchPattern& p = GetPointwiseBranchPattern();
  const std::optional<SubgraphMatch> anchor_match =
      p.pattern.Match(view, p.slice, first_op_id, is_consumed);
  if (!anchor_match.has_value()) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }

  const GraphView::TensorId first_common_id =
      *anchor_match->Tensor(p.first_common);
  const GraphView::TensorId second_common_id =
      *anchor_match->Tensor(p.second_common);
  const GraphView::OpId anchor_reduce_id = *anchor_match->Op(p.reduce);
  const OperationType reduce_type = view.OpType(anchor_reduce_id);
  const GraphView::TensorId anchor_reduce_out =
      *anchor_match->Tensor(p.reduce.output);

  if (!IsExternalInputReady(view, second_common_id, is_consumed)) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  if (view.IsGraphOutput(anchor_reduce_out)) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  const std::vector<GraphView::OpId> reduce_consumers =
      view.Consumers(anchor_reduce_out);
  if (reduce_consumers.size() != 1) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }

  const GraphView::OpId concat_id = reduce_consumers[0];
  if (!view.HasOp(concat_id) || is_consumed(concat_id) ||
      view.OpType(concat_id) != OperationType::kConcat) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  const auto* concat_attr = view.Attr<ConcatAttributes>(concat_id);
  if (concat_attr == nullptr || concat_attr->axis != Axis::kChannels) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  const std::vector<GraphView::TensorId> concat_inputs =
      view.OpInputs(concat_id);
  const std::vector<GraphView::TensorId> concat_outputs =
      view.OpOutputs(concat_id);
  if (concat_inputs.empty() || concat_outputs.size() != 1) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }

  // Constrain every branch to share `first_common_id`, `second_common_id`, and
  // `reduce_type`, and ensure `CommutativeOp` binds `second_common_id` to the
  // non-slice operand even if `second_common_id` is itself produced by a Slice.
  PatternBuilder b;
  const PatternTensor bound_first_common = b.Input("first_common");
  const PatternTensor bound_second_common = b.Input("second_common");
  const PatternOp bound_slice = b.Op(
      "slice", OperationType::kSlice, {bound_first_common},
      [first_common_id, second_common_id](const GraphView& v,
                                          GraphView::OpId op_id) {
        const auto* attr = v.Attr<SliceAttributes>(op_id);
        if (attr == nullptr || !IsSupportedSlice(*attr)) {
          return false;
        }
        const std::vector<GraphView::TensorId> ins = v.OpInputs(op_id);
        const std::vector<GraphView::TensorId> outs = v.OpOutputs(op_id);
        return ins.size() == 1 && ins[0] == first_common_id &&
               outs.size() == 1 && outs[0] != second_common_id;
      });
  const PatternOp bound_mul = b.CommutativeOp(
      "mul", OperationType::kMul, bound_slice.output, bound_second_common,
      [second_common_id](const GraphView& v, GraphView::OpId op_id) {
        const std::vector<GraphView::TensorId> ins = v.OpInputs(op_id);
        return HasEqualInputShapes(v, op_id) &&
               (ins[0] == second_common_id || ins[1] == second_common_id);
      });
  const PatternOp bound_reduce =
      b.Op("reduce", reduce_type, {bound_mul.output},
           MatchAttr<ReduceAttributes>(IsChannelReduction));
  b.SetAnchor(bound_reduce);
  const SubgraphPattern bound_branch_pattern = b.Build();

  ConvPointwiseAttributes op_attr;
  op_attr.mean = reduce_type == OperationType::kMean;
  op_attr.offsets.reserve(concat_inputs.size());

  absl::flat_hash_set<GraphView::OpId> claimed_ops = {concat_id};
  std::vector<GraphView::OpId> all_matched_ops;
  all_matched_ops.reserve(concat_inputs.size() * 3 + 1);
  const auto is_unavailable = [&](GraphView::OpId op_id) {
    return is_consumed(op_id) || claimed_ops.contains(op_id);
  };

  for (const GraphView::TensorId concat_in : concat_inputs) {
    if (view.IsGraphOutput(concat_in)) {
      return absl::NotFoundError("FusedPointwiseConv not suitable.");
    }
    const std::vector<GraphView::OpId> consumers = view.Consumers(concat_in);
    if (consumers.size() != 1 || consumers[0] != concat_id) {
      return absl::NotFoundError("FusedPointwiseConv not suitable.");
    }
    const std::optional<GraphView::OpId> reduce_id = view.Producer(concat_in);
    if (!reduce_id.has_value()) {
      return absl::NotFoundError("FusedPointwiseConv not suitable.");
    }
    const std::optional<SubgraphMatch> branch_match =
        bound_branch_pattern.Match(view, bound_reduce, *reduce_id,
                                   is_unavailable);
    if (!branch_match.has_value()) {
      return absl::NotFoundError("FusedPointwiseConv not suitable.");
    }
    const auto* slice_attr =
        branch_match->Attr<SliceAttributes>(view, bound_slice);
    op_attr.offsets.push_back(int2(slice_attr->starts.w, slice_attr->starts.h));
    for (const GraphView::OpId op_id : branch_match->matched_ops()) {
      claimed_ops.insert(op_id);
      all_matched_ops.push_back(op_id);
    }
  }

  if (!claimed_ops.contains(first_op_id)) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  const std::optional<GraphView::OpId> first_prod =
      view.Producer(first_common_id);
  const std::optional<GraphView::OpId> second_prod =
      view.Producer(second_common_id);
  if ((first_prod.has_value() && claimed_ops.contains(*first_prod)) ||
      (second_prod.has_value() && claimed_ops.contains(*second_prod))) {
    return absl::NotFoundError("FusedPointwiseConv not suitable.");
  }
  all_matched_ops.push_back(concat_id);

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src0_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(second_common_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src1_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(first_common_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle dst_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(concat_outputs[0])));
  OperationDef op_def;
  op_def.src_tensors.push_back(src0_handle.tensor_desc);
  op_def.src_tensors.push_back(src1_handle.tensor_desc);
  op_def.dst_tensors.push_back(dst_handle.tensor_desc);
  model_builder->AddGpuOperation(
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(second_common_id),
          static_cast<GpuModelBuilder::ValueId>(first_common_id)},
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(concat_outputs[0])},
      std::make_unique<GPUOperation>(
          CreateConvPointwise(op_def,
                              model_builder->GetConvPrecision(
                                  src0_handle.tensor_desc.GetDataType()),
                              op_attr)),
      "slice_mul_reduce_concat");

  *matched_ops = std::move(all_matched_ops);
  return absl::OkStatus();
}

}  // namespace

absl::Status TryFusedPointwiseConv(const GraphFloat32& graph,
                                   NodeId first_node_id,
                                   const std::set<NodeId>& consumed_nodes,
                                   std::set<NodeId>* new_consumed_nodes,
                                   GpuModelBuilder* model_builder) {
  GraphFloat32View view(graph);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryFusedPointwiseConvImpl(
      view, first_node_id,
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

absl::Status TryFusedPointwiseConv(
    const ir::IrModel& ir_model, ir::IrOpId first_op_id,
    const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  IrModelView view(ir_model);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryFusedPointwiseConvImpl(
      view, first_op_id,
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
