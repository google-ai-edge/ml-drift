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
#include "ml_drift/common/kernels/special/concat_conv.h"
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

struct ConcatConvAttrs {
  ConcatAttributes concat;
  Convolution2DAttributes conv;

  static ConcatConvAttrs Valid() {
    ConcatConvAttrs a;
    a.concat.axis = Axis::kChannels;
    a.conv.padding.prepended = HW(1, 1);
    a.conv.padding.appended = HW(1, 1);
    a.conv.strides = HW(1, 1);
    a.conv.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> weights;
    weights.shape = OHWI(4, 3, 3, 3);
    weights.data.assign(4 * 3 * 3 * 3, 0.25f);
    a.conv.weights = std::move(weights);
    a.conv.bias.shape = Linear(4);
    a.conv.bias.data.assign(4, 0.0f);
    return a;
  }
};

struct BuildOptions {
  int num_concat_inputs = 3;
  int input_channels = 1;
  bool mark_concat_out_as_graph_output = false;
  bool add_ext_consumer_on_concat_out = false;
  bool omit_concat_attr = false;
  bool omit_conv_attr = false;
};

struct GraphCase {
  GraphFloat32 graph;
  std::vector<ValueId> src_ids;
  ValueId concat_out_id = 0;
  ValueId conv_out_id = 0;
  NodeId concat_id = 0;
  NodeId conv_id = 0;
};

GraphCase BuildGraph(const ConcatConvAttrs& attrs,
                     const BuildOptions& opts = {}) {
  GraphCase c;
  auto make_val = [&](const BHWC& shape) -> Value* {
    Value* v = c.graph.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v;
  };

  Node* concat = c.graph.NewNode();
  concat->operation.type = ToString(OperationType::kConcat);
  if (!opts.omit_concat_attr) {
    concat->operation.attributes = attrs.concat;
  }
  for (int i = 0; i < opts.num_concat_inputs; ++i) {
    Value* src = make_val(BHWC(1, 8, 8, opts.input_channels));
    c.src_ids.push_back(src->id);
    c.graph.AddConsumer(concat->id, src->id);
  }
  Value* concat_out =
      make_val(BHWC(1, 8, 8, opts.num_concat_inputs * opts.input_channels));
  c.graph.SetProducer(concat->id, concat_out->id);
  c.concat_out_id = concat_out->id;

  Node* conv = c.graph.NewNode();
  conv->operation.type = ToString(OperationType::kConvolution2D);
  if (!opts.omit_conv_attr) {
    conv->operation.attributes = attrs.conv;
  }
  c.graph.AddConsumer(conv->id, concat_out->id);
  Value* conv_out = make_val(BHWC(1, 8, 8, 4));
  c.graph.SetProducer(conv->id, conv_out->id);
  c.conv_out_id = conv_out->id;

  if (opts.mark_concat_out_as_graph_output) {
    c.graph.AddKnownGraphOutput(concat_out);
  }
  if (opts.add_ext_consumer_on_concat_out) {
    Node* ext = c.graph.NewNode();
    ext->operation.type = ToString(OperationType::kRelu);
    ext->operation.attributes = ReLUAttributes{};
    c.graph.AddConsumer(ext->id, concat_out->id);
    Value* ext_out = make_val(concat_out->tensor.shape);
    c.graph.SetProducer(ext->id, ext_out->id);
  }

  c.concat_id = concat->id;
  c.conv_id = conv->id;
  return c;
}

struct IrCase {
  ir::IrModel model;
  std::vector<ir::IrTensorId> src_ids;
  ir::IrTensorId concat_out_id = 0;
  ir::IrTensorId conv_out_id = 0;
  ir::IrOpId concat_id = 0;
  ir::IrOpId conv_id = 0;
};

IrCase BuildIrModel(const ConcatConvAttrs& attrs,
                    const BuildOptions& opts = {}) {
  IrCase c;
  ir::IrOp* concat = c.model.add_op();
  concat->name = ToString(OperationType::kConcat);
  if (!opts.omit_concat_attr) {
    concat->attr = attrs.concat;
  }
  for (int i = 0; i < opts.num_concat_inputs; ++i) {
    ir::IrTensor* src = c.model.add_tensor(
        DataType::kFloat32, BHWC(1, 8, 8, opts.input_channels));
    c.model.add_input(src->id);
    c.src_ids.push_back(src->id);
    c.model.AddConsumer(src->id, concat->id);
  }
  ir::IrTensor* concat_out = c.model.add_tensor(
      DataType::kFloat32,
      BHWC(1, 8, 8, opts.num_concat_inputs * opts.input_channels));
  c.model.SetProducer(concat_out->id, concat->id);
  c.concat_out_id = concat_out->id;

  ir::IrOp* conv = c.model.add_op();
  conv->name = ToString(OperationType::kConvolution2D);
  if (!opts.omit_conv_attr) {
    conv->attr = attrs.conv;
  }
  c.model.AddConsumer(concat_out->id, conv->id);
  ir::IrTensor* conv_out =
      c.model.add_tensor(DataType::kFloat32, BHWC(1, 8, 8, 4));
  c.model.SetProducer(conv_out->id, conv->id);
  c.model.add_output(conv_out->id);
  c.conv_out_id = conv_out->id;

  if (opts.mark_concat_out_as_graph_output) {
    c.model.add_output(concat_out->id);
  }
  if (opts.add_ext_consumer_on_concat_out) {
    ir::IrOp* ext = c.model.add_op();
    ext->name = ToString(OperationType::kRelu);
    ext->attr = ReLUAttributes{};
    c.model.AddConsumer(concat_out->id, ext->id);
    ir::IrTensor* ext_out = c.model.add_tensor(
        DataType::kFloat32, concat_out->desc.GetBHWCShape());
    c.model.SetProducer(ext_out->id, ext->id);
    c.model.add_output(ext_out->id);
  }

  c.concat_id = concat->id;
  c.conv_id = conv->id;
  return c;
}

GpuModelBuilder MakeBuilderForGraph(
    const GpuInfo& gpu_info, const GraphFloat32& graph,
    TensorStorageType storage = TensorStorageType::kTexture2D) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const Value* v : graph.values()) {
    TensorDescriptor desc(DataType::kFloat32, storage, Layout::kHWC);
    desc.SetBHWCShape(v->tensor.shape);
    tensors[v->id] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = storage;
  return GpuModelBuilder(gpu_info, options, std::move(tensors), {});
}

GpuModelBuilder MakeBuilderForIrModel(
    const GpuInfo& gpu_info, const ir::IrModel& model,
    TensorStorageType storage = TensorStorageType::kTexture2D) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const auto& t : model.tensors()) {
    if (t == nullptr) continue;
    TensorDescriptor desc(DataType::kFloat32, storage, Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = storage;
  return GpuModelBuilder(gpu_info, options, std::move(tensors), {});
}

TEST(ConcatConvMatcherTest, MatchesGraphFloat32AndIrModel) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();

  {
    const GraphCase g = BuildGraph(ConcatConvAttrs::Valid());
    GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> new_consumed;
    ABSL_ASSERT_OK(TryConcatConv(gpu_info, g.graph, g.concat_id, {}, &new_consumed,
                            &builder));
    EXPECT_THAT(new_consumed, UnorderedElementsAre(g.concat_id, g.conv_id));

    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel(g.src_ids, {g.conv_out_id}, &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1);
    EXPECT_THAT(gpu_model.nodes[0].name,
                HasSubstr("convolution_2d (+ concat input)"));
    EXPECT_THAT(gpu_model.nodes[0].inputs,
                ElementsAre(g.src_ids[0], g.src_ids[1], g.src_ids[2]));
    EXPECT_THAT(gpu_model.nodes[0].outputs, ElementsAre(g.conv_out_id));
    EXPECT_GT(gpu_model.nodes[0].gpu_operation->flops_, 0u);
  }

  {
    const IrCase ir = BuildIrModel(ConcatConvAttrs::Valid());
    GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> new_consumed;
    ABSL_ASSERT_OK(TryConcatConv(gpu_info, ir.model, ir.concat_id, {}, &new_consumed,
                            &builder));
    EXPECT_THAT(new_consumed, UnorderedElementsAre(ir.concat_id, ir.conv_id));

    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel(
        {static_cast<GpuModelBuilder::ValueId>(ir.src_ids[0]),
         static_cast<GpuModelBuilder::ValueId>(ir.src_ids[1]),
         static_cast<GpuModelBuilder::ValueId>(ir.src_ids[2])},
        {static_cast<GpuModelBuilder::ValueId>(ir.conv_out_id)}, &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1);
    EXPECT_THAT(gpu_model.nodes[0].name,
                HasSubstr("convolution_2d (+ concat input)"));
    EXPECT_THAT(
        gpu_model.nodes[0].inputs,
        ElementsAre(static_cast<GpuModelBuilder::ValueId>(ir.src_ids[0]),
                    static_cast<GpuModelBuilder::ValueId>(ir.src_ids[1]),
                    static_cast<GpuModelBuilder::ValueId>(ir.src_ids[2])));
    EXPECT_THAT(
        gpu_model.nodes[0].outputs,
        ElementsAre(static_cast<GpuModelBuilder::ValueId>(ir.conv_out_id)));
    EXPECT_GT(gpu_model.nodes[0].gpu_operation->flops_, 0u);
  }
}

TEST(ConcatConvMatcherTest, EndToEndGraphAndIrModelToGpuModel) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;
  create_info.hints.Add(ModelHints::kAllowSpecialKernels);

  const GraphCase g = BuildGraph(ConcatConvAttrs::Valid());
  GpuModel g_gpu_model;
  ABSL_ASSERT_OK(GraphToGpuModel(g.graph, create_info, gpu_info, &g_gpu_model));
  ASSERT_EQ(g_gpu_model.nodes.size(), 1);
  EXPECT_THAT(g_gpu_model.nodes[0].name,
              HasSubstr("convolution_2d (+ concat input)"));

  const IrCase ir = BuildIrModel(ConcatConvAttrs::Valid());
  GpuModel ir_gpu_model;
  ABSL_ASSERT_OK(
      ir::IrModelToGpuModel(ir.model, create_info, gpu_info, &ir_gpu_model));
  ASSERT_EQ(ir_gpu_model.nodes.size(), 1);
  EXPECT_THAT(ir_gpu_model.nodes[0].name,
              HasSubstr("convolution_2d (+ concat input)"));
}

TEST(ConcatConvMatcherTest, RejectsEscapingIntermediatesAndInvalidCases) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();

  auto check_rejected = [&](const ConcatConvAttrs& attrs,
                            const BuildOptions& opts) {
    const GraphCase g = BuildGraph(attrs, opts);
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(
        TryConcatConv(gpu_info, g.graph, g.concat_id, {}, &g_out, &g_builder)
            .code(),
        absl::StatusCode::kNotFound);

    const IrCase ir = BuildIrModel(attrs, opts);
    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryConcatConv(gpu_info, ir.model, ir.concat_id, {}, &ir_out,
                            &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  };

  // Concat output is a graph output.
  {
    BuildOptions opts;
    opts.mark_concat_out_as_graph_output = true;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  // Concat output has an external consumer.
  {
    BuildOptions opts;
    opts.add_ext_consumer_on_concat_out = true;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  // Wrong concat input count / channels / axis.
  {
    BuildOptions opts;
    opts.num_concat_inputs = 2;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.input_channels = 2;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  {
    ConcatConvAttrs attrs = ConcatConvAttrs::Valid();
    attrs.concat.axis = Axis::kWidth;
    check_rejected(attrs, {});
  }
  // Missing attributes (must not throw bad_any_cast).
  {
    BuildOptions opts;
    opts.omit_concat_attr = true;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  {
    BuildOptions opts;
    opts.omit_conv_attr = true;
    check_rejected(ConcatConvAttrs::Valid(), opts);
  }
  // Wrong conv stride / groups.
  {
    ConcatConvAttrs attrs = ConcatConvAttrs::Valid();
    attrs.conv.strides = HW(2, 2);
    check_rejected(attrs, {});
  }
  {
    ConcatConvAttrs attrs = ConcatConvAttrs::Valid();
    attrs.conv.groups = 2;
    check_rejected(attrs, {});
  }
}

TEST(ConcatConvMatcherTest, RejectsConsumedOpsUnsupportedStorageAndGpu) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  const GraphCase g = BuildGraph(ConcatConvAttrs::Valid());
  const IrCase ir = BuildIrModel(ConcatConvAttrs::Valid());

  // Already consumed conv op.
  {
    GpuModelBuilder g_builder = MakeBuilderForGraph(gpu_info, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(TryConcatConv(gpu_info, g.graph, g.concat_id, {g.conv_id}, &g_out,
                            &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);

    GpuModelBuilder ir_builder = MakeBuilderForIrModel(gpu_info, ir.model);
    absl::flat_hash_set<ir::IrOpId> ir_out;
    EXPECT_EQ(TryConcatConv(gpu_info, ir.model, ir.concat_id, {ir.conv_id},
                            &ir_out, &ir_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }

  // Buffer storage does not support zero clamp.
  {
    GpuModelBuilder g_builder =
        MakeBuilderForGraph(gpu_info, g.graph, TensorStorageType::kBuffer);
    std::set<NodeId> g_out;
    EXPECT_EQ(
        TryConcatConv(gpu_info, g.graph, g.concat_id, {}, &g_out, &g_builder)
            .code(),
        absl::StatusCode::kNotFound);
  }

  // Unsupported GPU.
  {
    GpuInfo unsupported_gpu = gpu_info;
    unsupported_gpu.vendor = GpuVendor::kNvidia;
    GpuModelBuilder g_builder = MakeBuilderForGraph(unsupported_gpu, g.graph);
    std::set<NodeId> g_out;
    EXPECT_EQ(TryConcatConv(unsupported_gpu, g.graph, g.concat_id, {}, &g_out,
                            &g_builder)
                  .code(),
              absl::StatusCode::kNotFound);
  }
}

}  // namespace
}  // namespace ml_drift
