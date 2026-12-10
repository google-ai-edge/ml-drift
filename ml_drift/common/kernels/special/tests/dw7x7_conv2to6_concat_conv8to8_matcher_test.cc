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
#include "absl/strings/match.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/ir_model_util.h"
#include "ml_drift/common/kernels/special/dw7x7_conv2to6_concat_conv8to8.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/model_hints.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;

GpuInfo MakeQcomAcceleratedGpuInfo() {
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
  gpu_info.opencl_info.extensions.push_back("cl_qcom_accelerated_image_ops");
  return gpu_info;
}

struct DW7x7Attrs {
  DepthwiseConvolution2DAttributes dw;
  Convolution2DAttributes conv1;
  PReLUAttributes prelu1;
  Pooling2DAttributes pool;
  ConcatAttributes concat;
  Convolution2DAttributes conv2;
  PReLUAttributes prelu2;

  static DW7x7Attrs Valid() {
    DW7x7Attrs a;
    a.dw.padding.prepended = HW(2, 2);
    a.dw.padding.appended = HW(3, 3);
    a.dw.strides = HW(2, 2);
    a.dw.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> dw_w;
    dw_w.shape = OHWI(1, 7, 7, 2);
    dw_w.data.assign(1 * 7 * 7 * 2, 0.1f);
    a.dw.weights = std::move(dw_w);
    a.dw.bias.shape = Linear(2);
    a.dw.bias.data.assign(2, 0.0f);

    a.conv1.padding.prepended = HW(0, 0);
    a.conv1.padding.appended = HW(0, 0);
    a.conv1.strides = HW(1, 1);
    a.conv1.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> c1_w;
    c1_w.shape = OHWI(6, 1, 1, 2);
    c1_w.data.assign(6 * 1 * 1 * 2, 0.1f);
    a.conv1.weights = std::move(c1_w);
    a.conv1.bias.shape = Linear(6);
    a.conv1.bias.data.assign(6, 0.0f);

    Tensor<Linear, DataType::kFloat32> alpha1;
    alpha1.shape = Linear(6);
    alpha1.data.assign(6, 0.25f);
    a.prelu1.alpha = std::move(alpha1);

    a.pool.type = PoolingType::kMax;
    a.pool.kernel = HW(2, 2);
    a.pool.strides = HW(2, 2);
    a.pool.padding.prepended = HW(0, 0);
    a.pool.padding.appended = HW(0, 0);
    a.pool.output_indices = false;

    a.concat.axis = Axis::kChannels;

    a.conv2.padding.prepended = HW(0, 0);
    a.conv2.padding.appended = HW(0, 0);
    a.conv2.strides = HW(1, 1);
    a.conv2.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> c2_w;
    c2_w.shape = OHWI(8, 1, 1, 8);
    c2_w.data.assign(8 * 1 * 1 * 8, 0.1f);
    a.conv2.weights = std::move(c2_w);
    a.conv2.bias.shape = Linear(8);
    a.conv2.bias.data.assign(8, 0.0f);

    Tensor<Linear, DataType::kFloat32> alpha2;
    alpha2.shape = Linear(8);
    alpha2.data.assign(8, 0.25f);
    a.prelu2.alpha = std::move(alpha2);
    return a;
  }
};

struct BuildOptions {
  bool pooling_before_dw = false;
  bool reverse_concat_inputs = false;
  bool ext_consumer_before_conv2 = false;
  bool add_ext_consumer_on_concat = true;
  bool add_ext_consumer_on_prelu2 = true;
  bool mark_dw_out_as_graph_output = false;
  bool mark_pool_out_as_graph_output = false;
  bool add_ext_consumer_on_pool_out = false;
  bool add_ext_consumer_on_conv1_out = false;
};

struct GraphFloat32Case {
  GraphFloat32 graph;
  ValueId src_id = 0;
  ValueId concat_out_id = 0;
  ValueId prelu2_out_id = 0;
  NodeId dw_id = 0;
  NodeId conv1_id = 0;
  NodeId prelu1_id = 0;
  NodeId pool_id = 0;
  NodeId concat_id = 0;
  NodeId conv2_id = 0;
  NodeId prelu2_id = 0;
  std::vector<ValueId> all_value_ids;
};

GraphFloat32Case BuildGraphFloat32(const DW7x7Attrs& attrs,
                                   const BuildOptions& opts = {}) {
  GraphFloat32Case c;
  auto make_val = [&](const BHWC& shape) -> Value* {
    Value* v = c.graph.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    c.all_value_ids.push_back(v->id);
    return v;
  };
  auto make_node = [&](OperationType type, auto attr) -> Node* {
    Node* n = c.graph.NewNode();
    n->operation.type = ToString(type);
    n->operation.attributes = std::move(attr);
    return n;
  };

  Value* src = make_val(BHWC(1, 14, 16, 2));
  c.src_id = src->id;

  Node* pool = nullptr;
  Value* pool_out = nullptr;
  if (opts.pooling_before_dw) {
    pool = make_node(OperationType::kPooling2D, attrs.pool);
    c.graph.AddConsumer(pool->id, src->id);
    pool_out = make_val(BHWC(1, 7, 8, 2));
    c.graph.SetProducer(pool->id, pool_out->id);
  }

  Node* dw = make_node(OperationType::kDepthwiseConvolution, attrs.dw);
  c.graph.AddConsumer(dw->id, src->id);
  Value* dw_out = make_val(BHWC(1, 7, 8, 2));
  c.graph.SetProducer(dw->id, dw_out->id);

  if (!opts.pooling_before_dw) {
    pool = make_node(OperationType::kPooling2D, attrs.pool);
    c.graph.AddConsumer(pool->id, src->id);
    pool_out = make_val(BHWC(1, 7, 8, 2));
    c.graph.SetProducer(pool->id, pool_out->id);
  }

  Node* conv1 = make_node(OperationType::kConvolution2D, attrs.conv1);
  c.graph.AddConsumer(conv1->id, dw_out->id);
  Value* conv1_out = make_val(BHWC(1, 7, 8, 6));
  c.graph.SetProducer(conv1->id, conv1_out->id);

  Node* prelu1 = make_node(OperationType::kPrelu, attrs.prelu1);
  c.graph.AddConsumer(prelu1->id, conv1_out->id);
  Value* prelu1_out = make_val(BHWC(1, 7, 8, 6));
  c.graph.SetProducer(prelu1->id, prelu1_out->id);

  Node* concat = make_node(OperationType::kConcat, attrs.concat);
  if (opts.reverse_concat_inputs) {
    c.graph.AddConsumer(concat->id, pool_out->id);
    c.graph.AddConsumer(concat->id, prelu1_out->id);
  } else {
    c.graph.AddConsumer(concat->id, prelu1_out->id);
    c.graph.AddConsumer(concat->id, pool_out->id);
  }
  Value* concat_out = make_val(BHWC(1, 7, 8, 8));
  c.graph.SetProducer(concat->id, concat_out->id);
  c.concat_out_id = concat_out->id;

  auto add_ext_relu = [&](Value* in, const BHWC& shape) {
    Node* r = make_node(OperationType::kRelu, ReLUAttributes{});
    c.graph.AddConsumer(r->id, in->id);
    Value* out = make_val(shape);
    c.graph.SetProducer(r->id, out->id);
  };

  if (opts.add_ext_consumer_on_concat && opts.ext_consumer_before_conv2) {
    add_ext_relu(concat_out, BHWC(1, 7, 8, 8));
  }

  Node* conv2 = make_node(OperationType::kConvolution2D, attrs.conv2);
  c.graph.AddConsumer(conv2->id, concat_out->id);
  Value* conv2_out = make_val(BHWC(1, 7, 8, 8));
  c.graph.SetProducer(conv2->id, conv2_out->id);

  if (opts.add_ext_consumer_on_concat && !opts.ext_consumer_before_conv2) {
    add_ext_relu(concat_out, BHWC(1, 7, 8, 8));
  }

  Node* prelu2 = make_node(OperationType::kPrelu, attrs.prelu2);
  c.graph.AddConsumer(prelu2->id, conv2_out->id);
  Value* prelu2_out = make_val(BHWC(1, 7, 8, 8));
  c.graph.SetProducer(prelu2->id, prelu2_out->id);
  c.prelu2_out_id = prelu2_out->id;

  if (opts.add_ext_consumer_on_prelu2) {
    add_ext_relu(prelu2_out, BHWC(1, 7, 8, 8));
  }
  if (opts.mark_dw_out_as_graph_output) {
    c.graph.AddKnownGraphOutput(dw_out);
  }
  if (opts.mark_pool_out_as_graph_output) {
    c.graph.AddKnownGraphOutput(pool_out);
  }
  if (opts.add_ext_consumer_on_pool_out) {
    add_ext_relu(pool_out, BHWC(1, 7, 8, 2));
  }
  if (opts.add_ext_consumer_on_conv1_out) {
    add_ext_relu(conv1_out, BHWC(1, 7, 8, 6));
  }

  c.dw_id = dw->id;
  c.conv1_id = conv1->id;
  c.prelu1_id = prelu1->id;
  c.pool_id = pool->id;
  c.concat_id = concat->id;
  c.conv2_id = conv2->id;
  c.prelu2_id = prelu2->id;
  return c;
}

struct IrModelCase {
  ir::IrModel model;
  ir::IrTensorId src_id = 0;
  ir::IrTensorId concat_out_id = 0;
  ir::IrTensorId prelu2_out_id = 0;
  ir::IrOpId dw_id = 0;
  ir::IrOpId conv1_id = 0;
  ir::IrOpId prelu1_id = 0;
  ir::IrOpId pool_id = 0;
  ir::IrOpId concat_id = 0;
  ir::IrOpId conv2_id = 0;
  ir::IrOpId prelu2_id = 0;
};

IrModelCase BuildIrModel(const DW7x7Attrs& attrs,
                         const BuildOptions& opts = {}) {
  IrModelCase c;
  auto make_op = [&](OperationType type, auto attr) -> ir::IrOp* {
    ir::IrOp* op = c.model.add_op();
    op->name = ToString(type);
    op->attr = std::move(attr);
    return op;
  };
  auto make_tensor = [&](const BHWC& shape) -> ir::IrTensor* {
    return c.model.add_tensor(DataType::kFloat32, shape);
  };

  ir::IrTensor* src = make_tensor(BHWC(1, 14, 16, 2));
  c.model.add_input(src->id);
  c.src_id = src->id;

  ir::IrOp* pool = nullptr;
  ir::IrTensor* pool_out = nullptr;
  if (opts.pooling_before_dw) {
    pool = make_op(OperationType::kPooling2D, attrs.pool);
    c.model.AddConsumer(src->id, pool->id);
    pool_out = make_tensor(BHWC(1, 7, 8, 2));
    c.model.SetProducer(pool_out->id, pool->id);
  }

  ir::IrOp* dw = make_op(OperationType::kDepthwiseConvolution, attrs.dw);
  c.model.AddConsumer(src->id, dw->id);
  ir::IrTensor* dw_out = make_tensor(BHWC(1, 7, 8, 2));
  c.model.SetProducer(dw_out->id, dw->id);

  if (!opts.pooling_before_dw) {
    pool = make_op(OperationType::kPooling2D, attrs.pool);
    c.model.AddConsumer(src->id, pool->id);
    pool_out = make_tensor(BHWC(1, 7, 8, 2));
    c.model.SetProducer(pool_out->id, pool->id);
  }

  ir::IrOp* conv1 = make_op(OperationType::kConvolution2D, attrs.conv1);
  c.model.AddConsumer(dw_out->id, conv1->id);
  ir::IrTensor* conv1_out = make_tensor(BHWC(1, 7, 8, 6));
  c.model.SetProducer(conv1_out->id, conv1->id);

  ir::IrOp* prelu1 = make_op(OperationType::kPrelu, attrs.prelu1);
  c.model.AddConsumer(conv1_out->id, prelu1->id);
  ir::IrTensor* prelu1_out = make_tensor(BHWC(1, 7, 8, 6));
  c.model.SetProducer(prelu1_out->id, prelu1->id);

  ir::IrOp* concat = make_op(OperationType::kConcat, attrs.concat);
  if (opts.reverse_concat_inputs) {
    c.model.AddConsumer(pool_out->id, concat->id);
    c.model.AddConsumer(prelu1_out->id, concat->id);
  } else {
    c.model.AddConsumer(prelu1_out->id, concat->id);
    c.model.AddConsumer(pool_out->id, concat->id);
  }
  ir::IrTensor* concat_out = make_tensor(BHWC(1, 7, 8, 8));
  c.model.SetProducer(concat_out->id, concat->id);
  c.concat_out_id = concat_out->id;

  auto add_ext_relu = [&](ir::IrTensor* in, const BHWC& shape) {
    ir::IrOp* r = make_op(OperationType::kRelu, ReLUAttributes{});
    c.model.AddConsumer(in->id, r->id);
    ir::IrTensor* out = make_tensor(shape);
    c.model.SetProducer(out->id, r->id);
    c.model.add_output(out->id);
  };

  if (opts.add_ext_consumer_on_concat && opts.ext_consumer_before_conv2) {
    add_ext_relu(concat_out, BHWC(1, 7, 8, 8));
  }

  ir::IrOp* conv2 = make_op(OperationType::kConvolution2D, attrs.conv2);
  c.model.AddConsumer(concat_out->id, conv2->id);
  ir::IrTensor* conv2_out = make_tensor(BHWC(1, 7, 8, 8));
  c.model.SetProducer(conv2_out->id, conv2->id);

  if (opts.add_ext_consumer_on_concat && !opts.ext_consumer_before_conv2) {
    add_ext_relu(concat_out, BHWC(1, 7, 8, 8));
  }
  if (!opts.add_ext_consumer_on_concat) {
    c.model.add_output(concat_out->id);
  }

  ir::IrOp* prelu2 = make_op(OperationType::kPrelu, attrs.prelu2);
  c.model.AddConsumer(conv2_out->id, prelu2->id);
  ir::IrTensor* prelu2_out = make_tensor(BHWC(1, 7, 8, 8));
  c.model.SetProducer(prelu2_out->id, prelu2->id);
  c.prelu2_out_id = prelu2_out->id;

  if (opts.add_ext_consumer_on_prelu2) {
    add_ext_relu(prelu2_out, BHWC(1, 7, 8, 8));
  } else {
    c.model.add_output(prelu2_out->id);
  }

  if (opts.mark_dw_out_as_graph_output) {
    c.model.add_output(dw_out->id);
  }
  if (opts.mark_pool_out_as_graph_output) {
    c.model.add_output(pool_out->id);
  }
  if (opts.add_ext_consumer_on_pool_out) {
    add_ext_relu(pool_out, BHWC(1, 7, 8, 2));
  }
  if (opts.add_ext_consumer_on_conv1_out) {
    add_ext_relu(conv1_out, BHWC(1, 7, 8, 6));
  }

  c.dw_id = dw->id;
  c.conv1_id = conv1->id;
  c.prelu1_id = prelu1->id;
  c.pool_id = pool->id;
  c.concat_id = concat->id;
  c.conv2_id = conv2->id;
  c.prelu2_id = prelu2->id;
  return c;
}

GpuModelBuilder MakeBuilderForGraph(
    const GpuInfo& gpu_info, const GraphFloat32& graph,
    DataType src_dtype = DataType::kFloat16,
    TensorStorageType src_storage = TensorStorageType::kSingleTexture2D,
    CalculationsPrecision precision = CalculationsPrecision::kF16) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const Value* v : graph.values()) {
    const bool is_src = graph.IsGraphInput(v->id);
    TensorDescriptor desc(is_src ? src_dtype : DataType::kFloat16,
                          is_src ? src_storage : TensorStorageType::kTexture2D,
                          Layout::kHWC);
    desc.SetBHWCShape(v->tensor.shape);
    tensors[v->id] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  options.use_f32_accum_for_f16_convolutions =
      precision == CalculationsPrecision::kF32F16;
  return GpuModelBuilder(gpu_info, options, std::move(tensors),
                         /*const_tensor_descs=*/{});
}

GpuModelBuilder MakeBuilderForIrModel(
    const GpuInfo& gpu_info, const ir::IrModel& model,
    DataType src_dtype = DataType::kFloat16,
    TensorStorageType src_storage = TensorStorageType::kSingleTexture2D,
    CalculationsPrecision precision = CalculationsPrecision::kF16) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const auto& t : model.tensors()) {
    if (t == nullptr) continue;
    const bool is_src = model.IsGraphInput(t->id);
    TensorDescriptor desc(is_src ? src_dtype : DataType::kFloat16,
                          is_src ? src_storage : TensorStorageType::kTexture2D,
                          Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  options.use_f32_accum_for_f16_convolutions =
      precision == CalculationsPrecision::kF32F16;
  return GpuModelBuilder(gpu_info, options, std::move(tensors),
                         /*const_tensor_descs=*/{});
}

CreateGpuModelInfo MakeCreateInfo() {
  CreateGpuModelInfo info;
  info.precision = CalculationsPrecision::kF16;
  info.storage_type = TensorStorageType::kTexture2D;
  info.hints.Add(ModelHints::kAllowSpecialKernels);
  return info;
}

TEST(DW7x7MatcherTest, MatchesGraphFloat32AndEmitsExpectedFusedOp) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  const GraphFloat32Case c = BuildGraphFloat32(DW7x7Attrs::Valid());
  GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, c.graph);

  std::set<NodeId> consumed;
  std::set<NodeId> new_consumed;
  ABSL_ASSERT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, c.graph, c.dw_id, consumed,
                                           &new_consumed, &builder));
  EXPECT_THAT(new_consumed,
              UnorderedElementsAre(c.dw_id, c.conv1_id, c.prelu1_id, c.pool_id,
                                   c.concat_id, c.conv2_id, c.prelu2_id));

  GpuModel gpu_model;
  ABSL_ASSERT_OK(builder.GetGpuModel({c.src_id}, {c.concat_out_id, c.prelu2_out_id},
                                &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].name, "dw7x7->conv1x1->pooling->conv1x1");
  EXPECT_THAT(gpu_model.nodes[0].inputs, ElementsAre(c.src_id));
  EXPECT_THAT(gpu_model.nodes[0].outputs,
              ElementsAre(c.concat_out_id, c.prelu2_out_id));
  EXPECT_GT(gpu_model.nodes[0].gpu_operation->flops_, 0u);
}

TEST(DW7x7MatcherTest, MatchesIrModelAndEmitsExpectedFusedOp) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  const IrModelCase c = BuildIrModel(DW7x7Attrs::Valid());
  GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, c.model);

  absl::flat_hash_set<ir::IrOpId> consumed;
  absl::flat_hash_set<ir::IrOpId> new_consumed;
  ABSL_ASSERT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, c.model, c.dw_id, consumed,
                                           &new_consumed, &builder));
  EXPECT_THAT(new_consumed,
              UnorderedElementsAre(c.dw_id, c.conv1_id, c.prelu1_id, c.pool_id,
                                   c.concat_id, c.conv2_id, c.prelu2_id));

  GpuModel gpu_model;
  ABSL_ASSERT_OK(builder.GetGpuModel(
      {static_cast<GpuModelBuilder::ValueId>(c.src_id)},
      {static_cast<GpuModelBuilder::ValueId>(c.concat_out_id),
       static_cast<GpuModelBuilder::ValueId>(c.prelu2_out_id)},
      &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].name, "dw7x7->conv1x1->pooling->conv1x1");
  EXPECT_THAT(gpu_model.nodes[0].inputs,
              ElementsAre(static_cast<GpuModelBuilder::ValueId>(c.src_id)));
  EXPECT_THAT(
      gpu_model.nodes[0].outputs,
      ElementsAre(static_cast<GpuModelBuilder::ValueId>(c.concat_out_id),
                  static_cast<GpuModelBuilder::ValueId>(c.prelu2_out_id)));
  EXPECT_GT(gpu_model.nodes[0].gpu_operation->flops_, 0u);
}

TEST(DW7x7MatcherTest, MatchesRegardlessOfConcatOutputConsumerOrder) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  BuildOptions opts;
  opts.ext_consumer_before_conv2 = true;

  const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
  GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
  std::set<NodeId> g_new_consumed;
  ABSL_EXPECT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                           &g_new_consumed, &g_builder));
  EXPECT_EQ(g_new_consumed.size(), 7);

  const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
  GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
  absl::flat_hash_set<ir::IrOpId> ir_new_consumed;
  ABSL_EXPECT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.dw_id, {},
                                           &ir_new_consumed, &ir_builder));
  EXPECT_EQ(ir_new_consumed.size(), 7);
}

TEST(DW7x7MatcherTest, MatchesWhenPoolingPrecedesDwInTopologicalOrder) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  const CreateGpuModelInfo create_info = MakeCreateInfo();
  BuildOptions opts;
  opts.pooling_before_dw = true;

  // Direct TryDW7x7 invocation anchored on pooling op.
  {
    const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_new_consumed;
    ABSL_ASSERT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.pool_id, {},
                                             &g_new_consumed, &g_builder));
    EXPECT_EQ(g_new_consumed.size(), 7);

    const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_new_consumed;
    ABSL_ASSERT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.pool_id, {},
                                             &ir_new_consumed, &ir_builder));
    EXPECT_EQ(ir_new_consumed.size(), 7);
  }

  // GraphFloat32 end-to-end through GraphToGpuModel.
  const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
  GpuModel g_gpu_model;
  ABSL_ASSERT_OK(GraphToGpuModel(g.graph, create_info, gpu_info, &g_gpu_model));
  bool found_fused = false;
  for (const auto& node : g_gpu_model.nodes) {
    if (absl::StrContains(node.name, "dw7x7->conv1x1->pooling->conv1x1")) {
      found_fused = true;
    }
  }
  EXPECT_TRUE(found_fused);

  // IrModel end-to-end through IrModelToGpuModel.
  const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
  GpuModel ir_gpu_model;
  ABSL_ASSERT_OK(
      ir::IrModelToGpuModel(ir.model, create_info, gpu_info, &ir_gpu_model));
  bool found_ir_fused = false;
  for (const auto& node : ir_gpu_model.nodes) {
    if (absl::StrContains(node.name, "dw7x7->conv1x1->pooling->conv1x1")) {
      found_ir_fused = true;
    }
  }
  EXPECT_TRUE(found_ir_fused);
}

TEST(DW7x7MatcherTest, MatchesWhenBothExposedOutputsAreGraphOutputs) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  BuildOptions opts;
  opts.add_ext_consumer_on_concat = false;
  opts.add_ext_consumer_on_prelu2 = false;

  const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
  GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
  std::set<NodeId> g_new_consumed;
  ABSL_EXPECT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                           &g_new_consumed, &g_builder));
  EXPECT_EQ(g_new_consumed.size(), 7);

  const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
  GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
  absl::flat_hash_set<ir::IrOpId> ir_new_consumed;
  ABSL_EXPECT_OK(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.dw_id, {},
                                           &ir_new_consumed, &ir_builder));
  EXPECT_EQ(ir_new_consumed.size(), 7);
}

TEST(DW7x7MatcherTest, RejectsEscapingHiddenIntermediates) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();

  auto check_rejected = [&](const BuildOptions& opts) {
    const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_new_consumed;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                             &g_new_consumed, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_new_consumed;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.dw_id, {},
                                             &ir_new_consumed, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  };

  {
    BuildOptions opts;
    opts.mark_dw_out_as_graph_output = true;
    check_rejected(opts);
  }
  {
    BuildOptions opts;
    opts.mark_pool_out_as_graph_output = true;
    check_rejected(opts);
  }
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_pool_out = true;
    check_rejected(opts);
  }
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_conv1_out = true;
    check_rejected(opts);
  }
}

TEST(DW7x7MatcherTest, RejectsReversedConcatInputsAndWrongAxis) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();

  // Reversed concat input order: [pool_out, prelu1_out].
  {
    BuildOptions opts;
    opts.reverse_concat_inputs = true;
    const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_new_consumed;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                             &g_new_consumed, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_new_consumed;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.dw_id, {},
                                             &ir_new_consumed, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Non-channel concat axis.
  {
    DW7x7Attrs attrs = DW7x7Attrs::Valid();
    attrs.concat.axis = Axis::kWidth;
    const GraphFloat32Case g = BuildGraphFloat32(attrs);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_new_consumed;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                             &g_new_consumed, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }
}

TEST(DW7x7MatcherTest,
     RejectsUnsupportedGpuStoragePrecisionAttributesAndConsumed) {
  const GpuInfo gpu_info = MakeQcomAcceleratedGpuInfo();
  const GraphFloat32Case g = BuildGraphFloat32(DW7x7Attrs::Valid());
  const IrModelCase ir = BuildIrModel(DW7x7Attrs::Valid());

  // Missing required Qualcomm OpenCL extension.
  {
    GpuInfo no_ext_gpu = gpu_info;
    no_ext_gpu.opencl_info.extensions.clear();
    GpuModelBuilder builder = MakeBuilderForGraph(no_ext_gpu, g.graph);
    std::set<NodeId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(no_ext_gpu, g.graph, g.dw_id, {},
                                             &out, &builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Non-SingleTexture2D input storage.
  {
    GpuModelBuilder builder = MakeBuilderForGraph(
        gpu_info, g.graph, DataType::kFloat16, TensorStorageType::kBuffer);
    std::set<NodeId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                             &out, &builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // FP32 precision.
  {
    GpuModelBuilder builder = MakeBuilderForGraph(
        gpu_info, g.graph, DataType::kFloat32,
        TensorStorageType::kSingleTexture2D, CalculationsPrecision::kF32);
    std::set<NodeId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id, {},
                                             &out, &builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Already-consumed op in the subgraph (pooling).
  {
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, g.graph, g.dw_id,
                                             {g.pool_id}, &out, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, ir.model, ir.dw_id,
                                             {ir.pool_id}, &ir_out, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Unsupported DW stride (1x1 instead of 2x2).
  {
    DW7x7Attrs attrs = DW7x7Attrs::Valid();
    attrs.dw.strides = HW(1, 1);
    const GraphFloat32Case bad_dw = BuildGraphFloat32(attrs);
    GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, bad_dw.graph);
    std::set<NodeId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, bad_dw.graph,
                                             bad_dw.dw_id, {}, &out, &builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Unsupported pooling type (average instead of max).
  {
    DW7x7Attrs attrs = DW7x7Attrs::Valid();
    attrs.pool.type = PoolingType::kAverage;
    const IrModelCase bad_pool = BuildIrModel(attrs);
    GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, bad_pool.model);
    absl::flat_hash_set<ir::IrOpId> out;
    EXPECT_EQ(TryDW7x7Conv2To6ConcatConv8to8(gpu_info, bad_pool.model,
                                             bad_pool.dw_id, {}, &out, &builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }
}

}  // namespace
}  // namespace ml_drift
