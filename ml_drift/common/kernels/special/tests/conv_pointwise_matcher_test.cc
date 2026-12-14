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

#include <set>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/ir_model_util.h"
#include "ml_drift/common/kernels/special/conv_pointwise.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAreArray;

GpuInfo MakeTestGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  gpu_info.vendor = GpuVendor::kQualcomm;
  gpu_info.adreno_info.generation = AdrenoInfo::Generation::kGen7;
  gpu_info.opencl_info.supports_fp16 = true;
  gpu_info.opencl_info.supports_images = true;
  gpu_info.opencl_info.max_allocation_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.buffer_max_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.image2d_max_width = 16384;
  gpu_info.opencl_info.image2d_max_height = 16384;
  gpu_info.opencl_info.image_buffer_max_size = 65536;
  gpu_info.opencl_info.max_work_group_size_x = 1024;
  gpu_info.opencl_info.max_work_group_size_y = 1024;
  gpu_info.opencl_info.max_work_group_size_z = 1024;
  gpu_info.opencl_info.max_work_group_total_size = 1024;
  for (const DataType type : {DataType::kFloat32, DataType::kFloat16}) {
    gpu_info.opencl_info.supported_images_2d.r_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rg_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgb_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgba_layout.insert(type);
  }
  return gpu_info;
}

struct BuildOptions {
  int num_branches = 4;
  OperationType reduce_type = OperationType::kMean;
  bool mix_reduce_type_on_branch1 = false;
  bool alternate_mul_order = false;
  bool different_first_common_on_branch1 = false;
  bool different_second_common_on_branch1 = false;
  bool second_common_produced_by_slice = false;
  bool second_common_produced_by_relu = false;
  bool bad_slice_stride_on_branch1 = false;
  bool mark_branch1_reduce_out_as_graph_output = false;
  bool add_ext_consumer_on_branch1_mul_out = false;
  bool duplicate_concat_input = false;
  Axis concat_axis = Axis::kChannels;
};

struct GraphCase {
  GraphFloat32 graph;
  ValueId first_common_id = 0;
  ValueId second_common_id = 0;
  ValueId concat_out_id = 0;
  NodeId second_prod_id = 0;
  std::vector<NodeId> slice_ids;
  std::vector<NodeId> mul_ids;
  std::vector<NodeId> reduce_ids;
  NodeId concat_id = 0;
  std::vector<NodeId> expected_matched;
};

GraphCase BuildGraph(const BuildOptions& opts = {}) {
  GraphCase c;
  const BHWC src_shape(1, 6, 6, 8);
  const BHWC slice_shape(1, 4, 4, 8);
  const BHWC red_shape(1, 4, 4, 1);

  auto make_val = [&](const BHWC& shape) -> Value* {
    Value* v = c.graph.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v;
  };

  Value* first_common = make_val(src_shape);
  c.first_common_id = first_common->id;

  Value* second_common = nullptr;
  if (opts.second_common_produced_by_slice) {
    Node* s = c.graph.NewNode();
    s->operation.type = ToString(OperationType::kSlice);
    SliceAttributes attr;
    attr.starts = BHWC(0, 0, 0, 0);
    attr.ends = BHWC(1, 4, 4, 8);
    attr.strides = BHWC(1, 1, 1, 1);
    s->operation.attributes = attr;
    c.graph.AddConsumer(s->id, first_common->id);
    second_common = make_val(slice_shape);
    c.graph.SetProducer(s->id, second_common->id);
    c.second_prod_id = s->id;
  } else if (opts.second_common_produced_by_relu) {
    Value* base = make_val(slice_shape);
    Node* r = c.graph.NewNode();
    r->operation.type = ToString(OperationType::kRelu);
    r->operation.attributes = ReLUAttributes{};
    c.graph.AddConsumer(r->id, base->id);
    second_common = make_val(slice_shape);
    c.graph.SetProducer(r->id, second_common->id);
    c.second_prod_id = r->id;
  } else {
    second_common = make_val(slice_shape);
  }
  c.second_common_id = second_common->id;

  Value* alt_first =
      opts.different_first_common_on_branch1 ? make_val(src_shape) : nullptr;
  Value* alt_second = opts.different_second_common_on_branch1
                          ? make_val(slice_shape)
                          : nullptr;

  std::vector<Value*> reduce_outs;
  for (int i = 0; i < opts.num_branches; ++i) {
    Node* slice = c.graph.NewNode();
    slice->operation.type = ToString(OperationType::kSlice);
    SliceAttributes s_attr;
    s_attr.starts = BHWC(0, i / 2, i % 2, 0);
    s_attr.ends = BHWC(1, i / 2 + 4, i % 2 + 4, 8);
    s_attr.strides = (i == 1 && opts.bad_slice_stride_on_branch1)
                         ? BHWC(1, 2, 1, 1)
                         : BHWC(1, 1, 1, 1);
    slice->operation.attributes = s_attr;
    Value* s_in = (i == 1 && alt_first != nullptr) ? alt_first : first_common;
    c.graph.AddConsumer(slice->id, s_in->id);
    Value* s_out = make_val(slice_shape);
    c.graph.SetProducer(slice->id, s_out->id);

    Node* mul = c.graph.NewNode();
    mul->operation.type = ToString(OperationType::kMul);
    mul->operation.attributes = ElementwiseAttributes{};
    Value* m_other =
        (i == 1 && alt_second != nullptr) ? alt_second : second_common;
    if (opts.alternate_mul_order && (i % 2 == 1)) {
      c.graph.AddConsumer(mul->id, m_other->id);
      c.graph.AddConsumer(mul->id, s_out->id);
    } else {
      c.graph.AddConsumer(mul->id, s_out->id);
      c.graph.AddConsumer(mul->id, m_other->id);
    }
    Value* m_out = make_val(slice_shape);
    c.graph.SetProducer(mul->id, m_out->id);

    if (i == 1 && opts.add_ext_consumer_on_branch1_mul_out) {
      Node* ext = c.graph.NewNode();
      ext->operation.type = ToString(OperationType::kRelu);
      ext->operation.attributes = ReLUAttributes{};
      c.graph.AddConsumer(ext->id, m_out->id);
      Value* ext_out = make_val(slice_shape);
      c.graph.SetProducer(ext->id, ext_out->id);
    }

    Node* reduce = c.graph.NewNode();
    OperationType r_type = opts.reduce_type;
    if (i == 1 && opts.mix_reduce_type_on_branch1) {
      r_type = opts.reduce_type == OperationType::kMean
                   ? OperationType::kReduceSum
                   : OperationType::kMean;
    }
    reduce->operation.type = ToString(r_type);
    ReduceAttributes r_attr;
    r_attr.dims = {Axis::kChannels};
    reduce->operation.attributes = r_attr;
    c.graph.AddConsumer(reduce->id, m_out->id);
    Value* r_out = make_val(red_shape);
    c.graph.SetProducer(reduce->id, r_out->id);
    if (i == 1 && opts.mark_branch1_reduce_out_as_graph_output) {
      c.graph.AddKnownGraphOutput(r_out);
    }

    c.slice_ids.push_back(slice->id);
    c.mul_ids.push_back(mul->id);
    c.reduce_ids.push_back(reduce->id);
    c.expected_matched.push_back(slice->id);
    c.expected_matched.push_back(mul->id);
    c.expected_matched.push_back(reduce->id);
    reduce_outs.push_back(r_out);
  }

  Node* concat = c.graph.NewNode();
  concat->operation.type = ToString(OperationType::kConcat);
  ConcatAttributes c_attr;
  c_attr.axis = opts.concat_axis;
  concat->operation.attributes = c_attr;
  for (int i = 0; i < reduce_outs.size(); ++i) {
    c.graph.AddConsumer(concat->id, reduce_outs[i]->id);
  }
  Value* concat_out = make_val(BHWC(1, 4, 4, opts.num_branches));
  c.graph.SetProducer(concat->id, concat_out->id);
  c.concat_id = concat->id;
  c.concat_out_id = concat_out->id;
  c.expected_matched.push_back(concat->id);
  return c;
}

struct IrCase {
  ir::IrModel model;
  ir::IrTensorId first_common_id = 0;
  ir::IrTensorId second_common_id = 0;
  ir::IrTensorId concat_out_id = 0;
  ir::IrOpId second_prod_id = 0;
  std::vector<ir::IrOpId> slice_ids;
  std::vector<ir::IrOpId> mul_ids;
  std::vector<ir::IrOpId> reduce_ids;
  ir::IrOpId concat_id = 0;
  std::vector<ir::IrOpId> expected_matched;
};

IrCase BuildIrModel(const BuildOptions& opts = {}) {
  IrCase c;
  const BHWC src_shape(1, 6, 6, 8);
  const BHWC slice_shape(1, 4, 4, 8);
  const BHWC red_shape(1, 4, 4, 1);

  ir::IrTensor* first_common =
      c.model.add_tensor(DataType::kFloat32, src_shape);
  c.model.add_input(first_common->id);
  c.first_common_id = first_common->id;

  ir::IrTensor* second_common = nullptr;
  if (opts.second_common_produced_by_slice) {
    ir::IrOp* s = c.model.add_op();
    s->name = ToString(OperationType::kSlice);
    SliceAttributes attr;
    attr.starts = BHWC(0, 0, 0, 0);
    attr.ends = BHWC(1, 4, 4, 8);
    attr.strides = BHWC(1, 1, 1, 1);
    s->attr = attr;
    c.model.AddConsumer(first_common->id, s->id);
    second_common = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.SetProducer(second_common->id, s->id);
    c.second_prod_id = s->id;
  } else if (opts.second_common_produced_by_relu) {
    ir::IrTensor* base = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.add_input(base->id);
    ir::IrOp* r = c.model.add_op();
    r->name = ToString(OperationType::kRelu);
    r->attr = ReLUAttributes{};
    c.model.AddConsumer(base->id, r->id);
    second_common = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.SetProducer(second_common->id, r->id);
    c.second_prod_id = r->id;
  } else {
    second_common = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.add_input(second_common->id);
  }
  c.second_common_id = second_common->id;

  ir::IrTensor* alt_first = nullptr;
  if (opts.different_first_common_on_branch1) {
    alt_first = c.model.add_tensor(DataType::kFloat32, src_shape);
    c.model.add_input(alt_first->id);
  }
  ir::IrTensor* alt_second = nullptr;
  if (opts.different_second_common_on_branch1) {
    alt_second = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.add_input(alt_second->id);
  }

  std::vector<ir::IrTensor*> reduce_outs;
  for (int i = 0; i < opts.num_branches; ++i) {
    ir::IrOp* slice = c.model.add_op();
    slice->name = ToString(OperationType::kSlice);
    SliceAttributes s_attr;
    s_attr.starts = BHWC(0, i / 2, i % 2, 0);
    s_attr.ends = BHWC(1, i / 2 + 4, i % 2 + 4, 8);
    s_attr.strides = (i == 1 && opts.bad_slice_stride_on_branch1)
                         ? BHWC(1, 2, 1, 1)
                         : BHWC(1, 1, 1, 1);
    slice->attr = s_attr;
    ir::IrTensor* s_in =
        (i == 1 && alt_first != nullptr) ? alt_first : first_common;
    c.model.AddConsumer(s_in->id, slice->id);
    ir::IrTensor* s_out = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.SetProducer(s_out->id, slice->id);

    ir::IrOp* mul = c.model.add_op();
    mul->name = ToString(OperationType::kMul);
    mul->attr = ElementwiseAttributes{};
    ir::IrTensor* m_other =
        (i == 1 && alt_second != nullptr) ? alt_second : second_common;
    if (opts.alternate_mul_order && (i % 2 == 1)) {
      c.model.AddConsumer(m_other->id, mul->id);
      c.model.AddConsumer(s_out->id, mul->id);
    } else {
      c.model.AddConsumer(s_out->id, mul->id);
      c.model.AddConsumer(m_other->id, mul->id);
    }
    ir::IrTensor* m_out = c.model.add_tensor(DataType::kFloat32, slice_shape);
    c.model.SetProducer(m_out->id, mul->id);

    if (i == 1 && opts.add_ext_consumer_on_branch1_mul_out) {
      ir::IrOp* ext = c.model.add_op();
      ext->name = ToString(OperationType::kRelu);
      ext->attr = ReLUAttributes{};
      c.model.AddConsumer(m_out->id, ext->id);
      ir::IrTensor* ext_out =
          c.model.add_tensor(DataType::kFloat32, slice_shape);
      c.model.SetProducer(ext_out->id, ext->id);
      c.model.add_output(ext_out->id);
    }

    ir::IrOp* reduce = c.model.add_op();
    OperationType r_type = opts.reduce_type;
    if (i == 1 && opts.mix_reduce_type_on_branch1) {
      r_type = opts.reduce_type == OperationType::kMean
                   ? OperationType::kReduceSum
                   : OperationType::kMean;
    }
    reduce->name = ToString(r_type);
    ReduceAttributes r_attr;
    r_attr.dims = {Axis::kChannels};
    reduce->attr = r_attr;
    c.model.AddConsumer(m_out->id, reduce->id);
    ir::IrTensor* r_out = c.model.add_tensor(DataType::kFloat32, red_shape);
    c.model.SetProducer(r_out->id, reduce->id);
    if (i == 1 && opts.mark_branch1_reduce_out_as_graph_output) {
      c.model.add_output(r_out->id);
    }

    c.slice_ids.push_back(slice->id);
    c.mul_ids.push_back(mul->id);
    c.reduce_ids.push_back(reduce->id);
    c.expected_matched.push_back(slice->id);
    c.expected_matched.push_back(mul->id);
    c.expected_matched.push_back(reduce->id);
    reduce_outs.push_back(r_out);
  }

  ir::IrOp* concat = c.model.add_op();
  concat->name = ToString(OperationType::kConcat);
  ConcatAttributes c_attr;
  c_attr.axis = opts.concat_axis;
  concat->attr = c_attr;
  for (int i = 0; i < reduce_outs.size(); ++i) {
    ir::IrTensor* in = (opts.duplicate_concat_input && i == 1) ? reduce_outs[0]
                                                               : reduce_outs[i];
    c.model.AddConsumer(in->id, concat->id);
  }
  ir::IrTensor* concat_out =
      c.model.add_tensor(DataType::kFloat32, BHWC(1, 4, 4, opts.num_branches));
  c.model.SetProducer(concat_out->id, concat->id);
  c.model.add_output(concat_out->id);
  c.concat_id = concat->id;
  c.concat_out_id = concat_out->id;
  c.expected_matched.push_back(concat->id);
  return c;
}

GpuModelBuilder MakeBuilderForGraph(const GpuInfo& gpu_info,
                                    const GraphFloat32& graph) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const Value* v : graph.values()) {
    TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                          Layout::kHWC);
    desc.SetBHWCShape(v->tensor.shape);
    tensors[v->id] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  return GpuModelBuilder(gpu_info, options, std::move(tensors), {});
}

GpuModelBuilder MakeBuilderForIrModel(const GpuInfo& gpu_info,
                                      const ir::IrModel& model) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const auto& t : model.tensors()) {
    if (t == nullptr) continue;
    TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                          Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  return GpuModelBuilder(gpu_info, options, std::move(tensors), {});
}

TEST(ConvPointwiseMatcherTest, MatchesMeanAndReduceSumWithMixedMulOrder) {
  const GpuInfo gpu_info = MakeTestGpuInfo();

  for (const OperationType reduce_type :
       {OperationType::kMean, OperationType::kReduceSum}) {
    BuildOptions opts;
    opts.reduce_type = reduce_type;
    opts.alternate_mul_order = true;

    const GraphCase g = BuildGraph(opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_consumed;
    // Anchor on a non-zero branch slice to verify concat-input ordering.
    ABSL_ASSERT_OK(TryFusedPointwiseConv(g.graph, g.slice_ids[2], {}, &g_consumed,
                                    &g_builder));
    EXPECT_THAT(g_consumed, UnorderedElementsAreArray(g.expected_matched));
    GpuModel g_model;
    ABSL_ASSERT_OK(g_builder.GetGpuModel({g.first_common_id, g.second_common_id},
                                    {g.concat_out_id}, &g_model));
    ASSERT_EQ(g_model.nodes.size(), 1);
    EXPECT_EQ(g_model.nodes[0].name, "slice_mul_reduce_concat");
    EXPECT_THAT(g_model.nodes[0].inputs,
                ElementsAre(g.second_common_id, g.first_common_id));
    EXPECT_THAT(g_model.nodes[0].outputs, ElementsAre(g.concat_out_id));

    const IrCase ir = BuildIrModel(opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_consumed;
    ABSL_ASSERT_OK(TryFusedPointwiseConv(ir.model, ir.slice_ids[2], {}, &ir_consumed,
                                    &ir_builder));
    EXPECT_THAT(ir_consumed, UnorderedElementsAreArray(ir.expected_matched));
    GpuModel ir_model;
    ABSL_ASSERT_OK(ir_builder.GetGpuModel(
        {static_cast<GpuModelBuilder::ValueId>(ir.first_common_id),
         static_cast<GpuModelBuilder::ValueId>(ir.second_common_id)},
        {static_cast<GpuModelBuilder::ValueId>(ir.concat_out_id)}, &ir_model));
    ASSERT_EQ(ir_model.nodes.size(), 1);
    EXPECT_EQ(ir_model.nodes[0].name, "slice_mul_reduce_concat");
  }
}

TEST(ConvPointwiseMatcherTest,
     MatchesWhenSecondCommonIsProducedByAnotherSlice) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  BuildOptions opts;
  opts.alternate_mul_order = true;
  opts.second_common_produced_by_slice = true;

  const GraphCase g = BuildGraph(opts);
  GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
  std::set<NodeId> g_consumed;
  ABSL_ASSERT_OK(TryFusedPointwiseConv(g.graph, g.slice_ids[0], {g.second_prod_id},
                                  &g_consumed, &g_builder));
  EXPECT_THAT(g_consumed, UnorderedElementsAreArray(g.expected_matched));

  const IrCase ir = BuildIrModel(opts);
  GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
  absl::flat_hash_set<ir::IrOpId> ir_consumed;
  ABSL_ASSERT_OK(TryFusedPointwiseConv(ir.model, ir.slice_ids[0],
                                  {ir.second_prod_id}, &ir_consumed,
                                  &ir_builder));
  EXPECT_THAT(ir_consumed, UnorderedElementsAreArray(ir.expected_matched));
}

TEST(ConvPointwiseMatcherTest, RejectsMismatchedBranchesAndEscapingTensors) {
  const GpuInfo gpu_info = MakeTestGpuInfo();

  auto check_rejected = [&](const BuildOptions& opts) {
    const GraphCase g = BuildGraph(opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(
        TryFusedPointwiseConv(g.graph, g.slice_ids[0], {}, &g_out, &g_builder)
            .code(),
        absl::StatusCode::kNotFound);

    const IrCase ir = BuildIrModel(opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryFusedPointwiseConv(ir.model, ir.slice_ids[0], {}, &ir_out,
                                    &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  };

  // Mixed kMean and kReduceSum across branches.
  {
    BuildOptions opts;
    opts.mix_reduce_type_on_branch1 = true;
    check_rejected(opts);
  }
  // Branch 1 slices a different tensor than first_common.
  {
    BuildOptions opts;
    opts.different_first_common_on_branch1 = true;
    check_rejected(opts);
  }
  // Branch 1 multiplies by a different tensor than second_common.
  {
    BuildOptions opts;
    opts.different_second_common_on_branch1 = true;
    check_rejected(opts);
  }
  // second_common has an unconsumed producer (not ready yet).
  {
    BuildOptions opts;
    opts.second_common_produced_by_relu = true;
    check_rejected(opts);
  }
  // Non-unit slice stride on branch 1.
  {
    BuildOptions opts;
    opts.bad_slice_stride_on_branch1 = true;
    check_rejected(opts);
  }
  // Escaping hidden intermediates on a non-anchor branch.
  {
    BuildOptions opts;
    opts.mark_branch1_reduce_out_as_graph_output = true;
    check_rejected(opts);
  }
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_branch1_mul_out = true;
    check_rejected(opts);
  }
  // Duplicate concat input is only representable in IrModel because
  // GraphFloat32::AddConsumer forbids duplicate inputs on one node.
  {
    BuildOptions opts;
    opts.duplicate_concat_input = true;
    const IrCase ir = BuildIrModel(opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryFusedPointwiseConv(ir.model, ir.slice_ids[0], {}, &ir_out,
                                    &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }
  // Non-channel concat axis.
  {
    BuildOptions opts;
    opts.concat_axis = Axis::kHeight;
    check_rejected(opts);
  }
}

TEST(ConvPointwiseMatcherTest, EndToEndGraphAndIrModelToGpuModel) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  BuildOptions opts;
  opts.alternate_mul_order = true;

  const GraphCase g = BuildGraph(opts);
  GpuModel g_gpu_model;
  ABSL_ASSERT_OK(GraphToGpuModel(g.graph, create_info, gpu_info, &g_gpu_model));
  ASSERT_EQ(g_gpu_model.nodes.size(), 1);
  EXPECT_EQ(g_gpu_model.nodes[0].name, "slice_mul_reduce_concat");

  const IrCase ir = BuildIrModel(opts);
  GpuModel ir_gpu_model;
  ABSL_ASSERT_OK(
      ir::IrModelToGpuModel(ir.model, create_info, gpu_info, &ir_gpu_model));
  ASSERT_EQ(ir_gpu_model.nodes.size(), 1);
  EXPECT_EQ(ir_gpu_model.nodes[0].name, "slice_mul_reduce_concat");
}

}  // namespace
}  // namespace ml_drift
