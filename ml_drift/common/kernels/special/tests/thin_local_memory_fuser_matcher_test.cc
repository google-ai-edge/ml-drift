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
#include "ml_drift/common/kernels/special/thin_local_memory_fuser.h"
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
using ::testing::HasSubstr;
using ::testing::UnorderedElementsAre;

GpuInfo MakeAdrenoGpuInfo() {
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

struct ResizeAddConvAttrs {
  Resize2DAttributes resize;
  Convolution2DAttributes conv;
  QuantizeAndDequantizeAttributes qdq;

  static ResizeAddConvAttrs Valid(OHWI weights_shape = OHWI(1, 3, 3, 4),
                                  HW out_hw = HW(8, 8)) {
    ResizeAddConvAttrs a;
    a.resize.new_shape = out_hw;
    a.resize.type = SamplingType::kBilinear;
    a.resize.half_pixel_centers = true;

    a.conv.padding.prepended = HW(1, 1);
    a.conv.padding.appended = HW(1, 1);
    a.conv.strides = HW(1, 1);
    a.conv.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> weights;
    weights.shape = weights_shape;
    weights.data.assign(weights_shape.DimensionsProduct(), 0.25f);
    a.conv.weights = std::move(weights);
    a.conv.bias.shape = Linear(weights_shape.o);
    a.conv.bias.data.assign(weights_shape.o, 0.0f);

    a.qdq.min = -2.0f;
    a.qdq.max = 2.0f;
    a.qdq.scale = 1.0f / 128.0f;
    return a;
  }
};

struct BuildOptions {
  bool reverse_add_inputs = false;
  int qdq_after_resize = 0;
  int qdq_after_add = 0;
  bool single_input_add = false;
  bool self_add = false;
  bool broadcast_add_shape = false;
  bool add_producer_for_skip = false;
  bool mark_resize_out_as_graph_output = false;
  bool mark_qdq1_out_as_graph_output = false;
  bool mark_add_out_as_graph_output = false;
  bool add_ext_consumer_on_resize_out = false;
  bool add_ext_consumer_on_add_out = false;
};

struct GraphCase {
  GraphFloat32 graph;
  ValueId resize_in_id = 0;
  ValueId skip_in_id = 0;
  ValueId conv_out_id = 0;
  NodeId skip_prod_id = 0;
  NodeId resize_id = 0;
  std::vector<NodeId> qdq_ids;
  NodeId add_id = 0;
  NodeId conv_id = 0;
};

GraphCase BuildGraph(const ResizeAddConvAttrs& attrs,
                     const BuildOptions& opts = {}) {
  GraphCase c;
  const OHWI weights_shape = attrs.conv.GetWeightsShape();
  const BHWC resize_in_shape(1, attrs.resize.new_shape.h / 2,
                             attrs.resize.new_shape.w / 2, weights_shape.i);
  const BHWC mid_shape(1, attrs.resize.new_shape.h, attrs.resize.new_shape.w,
                       weights_shape.i);
  const BHWC out_shape(1, attrs.resize.new_shape.h, attrs.resize.new_shape.w,
                       weights_shape.o);

  auto make_val = [&](const BHWC& shape) -> Value* {
    Value* v = c.graph.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v;
  };
  auto add_ext_relu = [&](Value* in) {
    Node* r = c.graph.NewNode();
    r->operation.type = ToString(OperationType::kRelu);
    r->operation.attributes = ReLUAttributes{};
    c.graph.AddConsumer(r->id, in->id);
    Value* out = make_val(in->tensor.shape);
    c.graph.SetProducer(r->id, out->id);
  };

  Value* resize_in = make_val(resize_in_shape);
  c.resize_in_id = resize_in->id;

  const BHWC skip_shape =
      opts.broadcast_add_shape ? BHWC(1, 1, 1, weights_shape.i) : mid_shape;
  Value* skip_val = make_val(skip_shape);
  if (opts.add_producer_for_skip) {
    Node* skip_prod = c.graph.NewNode();
    skip_prod->operation.type = ToString(OperationType::kRelu);
    skip_prod->operation.attributes = ReLUAttributes{};
    c.graph.AddConsumer(skip_prod->id, skip_val->id);
    Value* prod_out = make_val(skip_shape);
    c.graph.SetProducer(skip_prod->id, prod_out->id);
    c.skip_prod_id = skip_prod->id;
    skip_val = prod_out;
  }
  c.skip_in_id = skip_val->id;

  Node* resize = c.graph.NewNode();
  resize->operation.type = ToString(OperationType::kResize);
  resize->operation.attributes = attrs.resize;
  c.graph.AddConsumer(resize->id, resize_in->id);
  Value* resize_out = make_val(mid_shape);
  c.graph.SetProducer(resize->id, resize_out->id);
  c.resize_id = resize->id;

  Value* cur = resize_out;
  for (int i = 0; i < opts.qdq_after_resize; ++i) {
    Node* q = c.graph.NewNode();
    q->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    q->operation.attributes = attrs.qdq;
    c.graph.AddConsumer(q->id, cur->id);
    Value* q_out = make_val(mid_shape);
    c.graph.SetProducer(q->id, q_out->id);
    c.qdq_ids.push_back(q->id);
    if (i == 0 && opts.mark_qdq1_out_as_graph_output) {
      c.graph.AddKnownGraphOutput(q_out);
    }
    cur = q_out;
  }

  Node* add = c.graph.NewNode();
  add->operation.type = ToString(OperationType::kAdd);
  if (opts.single_input_add) {
    ElementwiseAttributes add_attr;
    add_attr.param = 1.0f;
    add->operation.attributes = add_attr;
    c.graph.AddConsumer(add->id, cur->id);
  } else if (opts.reverse_add_inputs) {
    c.graph.AddConsumer(add->id, skip_val->id);
    c.graph.AddConsumer(add->id, cur->id);
  } else {
    c.graph.AddConsumer(add->id, cur->id);
    c.graph.AddConsumer(add->id, skip_val->id);
  }
  Value* add_out = make_val(mid_shape);
  c.graph.SetProducer(add->id, add_out->id);
  c.add_id = add->id;

  cur = add_out;
  for (int i = 0; i < opts.qdq_after_add; ++i) {
    Node* q = c.graph.NewNode();
    q->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    q->operation.attributes = attrs.qdq;
    c.graph.AddConsumer(q->id, cur->id);
    Value* q_out = make_val(mid_shape);
    c.graph.SetProducer(q->id, q_out->id);
    c.qdq_ids.push_back(q->id);
    cur = q_out;
  }

  Node* conv = c.graph.NewNode();
  conv->operation.type = ToString(OperationType::kConvolution2D);
  conv->operation.attributes = attrs.conv;
  c.graph.AddConsumer(conv->id, cur->id);
  Value* conv_out = make_val(out_shape);
  c.graph.SetProducer(conv->id, conv_out->id);
  c.conv_id = conv->id;
  c.conv_out_id = conv_out->id;

  if (opts.mark_resize_out_as_graph_output) {
    c.graph.AddKnownGraphOutput(resize_out);
  }
  if (opts.mark_add_out_as_graph_output) {
    c.graph.AddKnownGraphOutput(add_out);
  }
  if (opts.add_ext_consumer_on_resize_out) {
    add_ext_relu(resize_out);
  }
  if (opts.add_ext_consumer_on_add_out) {
    add_ext_relu(add_out);
  }
  return c;
}

struct IrCase {
  ir::IrModel model;
  ir::IrTensorId resize_in_id = 0;
  ir::IrTensorId skip_in_id = 0;
  ir::IrTensorId conv_out_id = 0;
  ir::IrOpId skip_prod_id = 0;
  ir::IrOpId resize_id = 0;
  std::vector<ir::IrOpId> qdq_ids;
  ir::IrOpId add_id = 0;
  ir::IrOpId conv_id = 0;
};

IrCase BuildIrModel(const ResizeAddConvAttrs& attrs,
                    const BuildOptions& opts = {}) {
  IrCase c;
  const OHWI weights_shape = attrs.conv.GetWeightsShape();
  const BHWC resize_in_shape(1, attrs.resize.new_shape.h / 2,
                             attrs.resize.new_shape.w / 2, weights_shape.i);
  const BHWC mid_shape(1, attrs.resize.new_shape.h, attrs.resize.new_shape.w,
                       weights_shape.i);
  const BHWC out_shape(1, attrs.resize.new_shape.h, attrs.resize.new_shape.w,
                       weights_shape.o);

  auto add_ext_relu = [&](ir::IrTensor* in) {
    ir::IrOp* r = c.model.add_op();
    r->name = ToString(OperationType::kRelu);
    r->attr = ReLUAttributes{};
    c.model.AddConsumer(in->id, r->id);
    ir::IrTensor* out =
        c.model.add_tensor(DataType::kFloat32, in->desc.GetBHWCShape());
    c.model.SetProducer(out->id, r->id);
    c.model.add_output(out->id);
  };

  ir::IrTensor* resize_in =
      c.model.add_tensor(DataType::kFloat32, resize_in_shape);
  c.model.add_input(resize_in->id);
  c.resize_in_id = resize_in->id;

  const BHWC skip_shape =
      opts.broadcast_add_shape ? BHWC(1, 1, 1, weights_shape.i) : mid_shape;
  ir::IrTensor* skip_val = c.model.add_tensor(DataType::kFloat32, skip_shape);
  c.model.add_input(skip_val->id);
  if (opts.add_producer_for_skip) {
    ir::IrOp* skip_prod = c.model.add_op();
    skip_prod->name = ToString(OperationType::kRelu);
    skip_prod->attr = ReLUAttributes{};
    c.model.AddConsumer(skip_val->id, skip_prod->id);
    ir::IrTensor* prod_out = c.model.add_tensor(DataType::kFloat32, skip_shape);
    c.model.SetProducer(prod_out->id, skip_prod->id);
    c.skip_prod_id = skip_prod->id;
    skip_val = prod_out;
  }
  c.skip_in_id = skip_val->id;

  ir::IrOp* resize = c.model.add_op();
  resize->name = ToString(OperationType::kResize);
  resize->attr = attrs.resize;
  c.model.AddConsumer(resize_in->id, resize->id);
  ir::IrTensor* resize_out = c.model.add_tensor(DataType::kFloat32, mid_shape);
  c.model.SetProducer(resize_out->id, resize->id);
  c.resize_id = resize->id;

  ir::IrTensor* cur = resize_out;
  for (int i = 0; i < opts.qdq_after_resize; ++i) {
    ir::IrOp* q = c.model.add_op();
    q->name = ToString(OperationType::kQuantizeAndDequantize);
    q->attr = attrs.qdq;
    c.model.AddConsumer(cur->id, q->id);
    ir::IrTensor* q_out = c.model.add_tensor(DataType::kFloat32, mid_shape);
    c.model.SetProducer(q_out->id, q->id);
    c.qdq_ids.push_back(q->id);
    if (i == 0 && opts.mark_qdq1_out_as_graph_output) {
      c.model.add_output(q_out->id);
    }
    cur = q_out;
  }

  ir::IrOp* add = c.model.add_op();
  add->name = ToString(OperationType::kAdd);
  if (opts.single_input_add) {
    ElementwiseAttributes add_attr;
    add_attr.param = 1.0f;
    add->attr = add_attr;
    c.model.AddConsumer(cur->id, add->id);
  } else if (opts.self_add) {
    c.model.AddConsumer(cur->id, add->id);
    c.model.AddConsumer(cur->id, add->id);
  } else if (opts.reverse_add_inputs) {
    c.model.AddConsumer(skip_val->id, add->id);
    c.model.AddConsumer(cur->id, add->id);
  } else {
    c.model.AddConsumer(cur->id, add->id);
    c.model.AddConsumer(skip_val->id, add->id);
  }
  ir::IrTensor* add_out = c.model.add_tensor(DataType::kFloat32, mid_shape);
  c.model.SetProducer(add_out->id, add->id);
  c.add_id = add->id;

  cur = add_out;
  for (int i = 0; i < opts.qdq_after_add; ++i) {
    ir::IrOp* q = c.model.add_op();
    q->name = ToString(OperationType::kQuantizeAndDequantize);
    q->attr = attrs.qdq;
    c.model.AddConsumer(cur->id, q->id);
    ir::IrTensor* q_out = c.model.add_tensor(DataType::kFloat32, mid_shape);
    c.model.SetProducer(q_out->id, q->id);
    c.qdq_ids.push_back(q->id);
    cur = q_out;
  }

  ir::IrOp* conv = c.model.add_op();
  conv->name = ToString(OperationType::kConvolution2D);
  conv->attr = attrs.conv;
  c.model.AddConsumer(cur->id, conv->id);
  ir::IrTensor* conv_out = c.model.add_tensor(DataType::kFloat32, out_shape);
  c.model.SetProducer(conv_out->id, conv->id);
  c.model.add_output(conv_out->id);
  c.conv_id = conv->id;
  c.conv_out_id = conv_out->id;

  if (opts.mark_resize_out_as_graph_output) {
    c.model.add_output(resize_out->id);
  }
  if (opts.mark_add_out_as_graph_output) {
    c.model.add_output(add_out->id);
  }
  if (opts.add_ext_consumer_on_resize_out) {
    add_ext_relu(resize_out);
  }
  if (opts.add_ext_consumer_on_add_out) {
    add_ext_relu(add_out);
  }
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

TEST(ThinLocalMemoryFuserMatcherTest, MatchesBothAddOperandOrdersAndQdqChains) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();

  for (const bool reverse_add : {false, true}) {
    BuildOptions opts;
    opts.reverse_add_inputs = reverse_add;
    opts.qdq_after_resize = 2;
    opts.qdq_after_add = 1;

    const GraphCase g = BuildGraph(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_consumed;
    ABSL_ASSERT_OK(TryThinLocalMemoryFuser(gpu_info, g.graph, g.resize_id, {},
                                      &g_consumed, &g_builder));
    EXPECT_THAT(g_consumed,
                UnorderedElementsAre(g.resize_id, g.qdq_ids[0], g.qdq_ids[1],
                                     g.add_id, g.qdq_ids[2], g.conv_id));
    GpuModel g_model;
    ABSL_ASSERT_OK(g_builder.GetGpuModel({g.resize_in_id, g.skip_in_id},
                                    {g.conv_out_id}, &g_model));
    ASSERT_EQ(g_model.nodes.size(), 1);
    EXPECT_THAT(g_model.nodes[0].name,
                HasSubstr("convolution_2d (+ resize input + add)"));
    EXPECT_THAT(g_model.nodes[0].inputs,
                ElementsAre(g.resize_in_id, g.skip_in_id));
    EXPECT_THAT(g_model.nodes[0].outputs, ElementsAre(g.conv_out_id));

    const IrCase ir = BuildIrModel(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_consumed;
    ABSL_ASSERT_OK(TryThinLocalMemoryFuser(gpu_info, ir.model, ir.resize_id, {},
                                      &ir_consumed, &ir_builder));
    EXPECT_THAT(ir_consumed,
                UnorderedElementsAre(ir.resize_id, ir.qdq_ids[0], ir.qdq_ids[1],
                                     ir.add_id, ir.qdq_ids[2], ir.conv_id));
    GpuModel ir_model;
    ABSL_ASSERT_OK(ir_builder.GetGpuModel(
        {static_cast<GpuModelBuilder::ValueId>(ir.resize_in_id),
         static_cast<GpuModelBuilder::ValueId>(ir.skip_in_id)},
        {static_cast<GpuModelBuilder::ValueId>(ir.conv_out_id)}, &ir_model));
    ASSERT_EQ(ir_model.nodes.size(), 1);
    EXPECT_THAT(ir_model.nodes[0].name,
                HasSubstr("convolution_2d (+ resize input + add)"));
  }
}

TEST(ThinLocalMemoryFuserMatcherTest, EnforcesSkipProducerReadiness) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  BuildOptions opts;
  opts.add_producer_for_skip = true;

  // Unconsumed skip producer -> rejected (would cause use-before-def).
  {
    const GraphCase g = BuildGraph(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(TryThinLocalMemoryFuser(gpu_info, g.graph, g.resize_id, {},
                                      &g_out, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    const IrCase ir = BuildIrModel(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryThinLocalMemoryFuser(gpu_info, ir.model, ir.resize_id, {},
                                      &ir_out, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Already-consumed skip producer -> matches.
  {
    const GraphCase g = BuildGraph(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    ABSL_EXPECT_OK(TryThinLocalMemoryFuser(gpu_info, g.graph, g.resize_id,
                                      {g.skip_prod_id}, &g_out, &g_builder));
    EXPECT_THAT(g_out, UnorderedElementsAre(g.resize_id, g.add_id, g.conv_id));

    const IrCase ir = BuildIrModel(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    ABSL_EXPECT_OK(TryThinLocalMemoryFuser(gpu_info, ir.model, ir.resize_id,
                                      {ir.skip_prod_id}, &ir_out, &ir_builder));
    EXPECT_THAT(ir_out,
                UnorderedElementsAre(ir.resize_id, ir.add_id, ir.conv_id));
  }
}

TEST(ThinLocalMemoryFuserMatcherTest, RejectsInvalidAndEscapingPatterns) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();

  auto check_rejected = [&](const ResizeAddConvAttrs& attrs,
                            const BuildOptions& opts) {
    const GraphCase g = BuildGraph(attrs, opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(TryThinLocalMemoryFuser(gpu_info, g.graph, g.resize_id, {},
                                      &g_out, &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    const IrCase ir = BuildIrModel(attrs, opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryThinLocalMemoryFuser(gpu_info, ir.model, ir.resize_id, {},
                                      &ir_out, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  };

  // Single-input ADD (constant-folded scalar parameter).
  {
    BuildOptions opts;
    opts.single_input_add = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  // Self-add Add(resize_out, resize_out) is only representable in IrModel
  // because GraphFloat32::AddConsumer forbids duplicate inputs on one node.
  {
    BuildOptions opts;
    opts.self_add = true;
    const IrCase ir = BuildIrModel(ResizeAddConvAttrs::Valid(), opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryThinLocalMemoryFuser(gpu_info, ir.model, ir.resize_id, {},
                                      &ir_out, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }
  // Broadcast add shape mismatch.
  {
    BuildOptions opts;
    opts.broadcast_add_shape = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  // Escaping hidden intermediates (graph outputs or external consumers).
  {
    BuildOptions opts;
    opts.mark_resize_out_as_graph_output = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.qdq_after_resize = 2;
    opts.mark_qdq1_out_as_graph_output = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.mark_add_out_as_graph_output = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_resize_out = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_add_out = true;
    check_rejected(ResizeAddConvAttrs::Valid(), opts);
  }
  // Unsupported conv weights shape and grouped conv.
  {
    check_rejected(ResizeAddConvAttrs::Valid(OHWI(8, 3, 3, 4)), {});
  }
  {
    ResizeAddConvAttrs attrs = ResizeAddConvAttrs::Valid();
    attrs.conv.groups = 2;
    check_rejected(attrs, {});
  }
}

TEST(ThinLocalMemoryFuserMatcherTest, EndToEndGraphAndIrModelToGpuModel) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;
  create_info.hints.Add(ModelHints::kAllowSpecialKernels);

  BuildOptions opts;
  opts.reverse_add_inputs = true;
  opts.qdq_after_resize = 1;
  opts.qdq_after_add = 1;

  const GraphCase g = BuildGraph(ResizeAddConvAttrs::Valid(), opts);
  GpuModel g_gpu_model;
  ABSL_ASSERT_OK(GraphToGpuModel(g.graph, create_info, gpu_info, &g_gpu_model));
  ASSERT_EQ(g_gpu_model.nodes.size(), 1);
  EXPECT_THAT(g_gpu_model.nodes[0].name,
              HasSubstr("convolution_2d (+ resize input + add)"));

  const IrCase ir = BuildIrModel(ResizeAddConvAttrs::Valid(), opts);
  GpuModel ir_gpu_model;
  ABSL_ASSERT_OK(
      ir::IrModelToGpuModel(ir.model, create_info, gpu_info, &ir_gpu_model));
  ASSERT_EQ(ir_gpu_model.nodes.size(), 1);
  EXPECT_THAT(ir_gpu_model.nodes[0].name,
              HasSubstr("convolution_2d (+ resize input + add)"));
}

}  // namespace
}  // namespace ml_drift
