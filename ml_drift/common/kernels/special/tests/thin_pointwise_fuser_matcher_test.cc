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
#include "ml_drift/common/kernels/special/thin_pointwise_fuser.h"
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

DepthwiseConvolution2DAttributes MakeDw3x3Attr(int channels) {
  DepthwiseConvolution2DAttributes attr;
  attr.padding.prepended = HW(1, 1);
  attr.padding.appended = HW(1, 1);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = OHWI(1, 3, 3, channels);
  weights.data.assign(1 * 3 * 3 * channels, 0.1f);
  attr.weights = std::move(weights);
  attr.bias.shape = Linear(channels);
  attr.bias.data.assign(channels, 0.0f);
  return attr;
}

Convolution2DAttributes MakeConv1x1Attr(int in_ch, int out_ch) {
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = OHWI(out_ch, 1, 1, in_ch);
  weights.data.assign(out_ch * in_ch, 0.1f);
  attr.weights = std::move(weights);
  attr.bias.shape = Linear(out_ch);
  attr.bias.data.assign(out_ch, 0.0f);
  return attr;
}

GpuModelBuilder MakeBuilderForGraph(const GpuInfo& gpu_info,
                                    const GraphFloat32& graph) {
  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const Value* v : graph.values()) {
    TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kTexture2D,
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
    TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kTexture2D,
                          Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  return GpuModelBuilder(gpu_info, options, std::move(tensors), {});
}

TEST(ThinPointwiseFuserMatcherTest,
     FusesDwReluAddConv1x1AndTrimsTrailingElementwise) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  const BHWC shape(1, 8, 8, 8);

  // GraphFloat32: DW3x3 -> ReLU -> Add(residual, relu_out) -> Conv1x1 -> ReLU
  {
    GraphFloat32 graph;
    auto make_val = [&]() -> Value* {
      Value* v = graph.NewValue();
      v->tensor.type = DataType::kFloat32;
      v->tensor.shape = shape;
      return v;
    };
    Value* src = make_val();
    Value* residual = make_val();

    Node* dw = graph.NewNode();
    dw->operation.type = ToString(OperationType::kDepthwiseConvolution);
    dw->operation.attributes = MakeDw3x3Attr(8);
    graph.AddConsumer(dw->id, src->id);
    Value* dw_out = make_val();
    graph.SetProducer(dw->id, dw_out->id);

    Node* relu1 = graph.NewNode();
    relu1->operation.type = ToString(OperationType::kRelu);
    relu1->operation.attributes = ReLUAttributes{};
    graph.AddConsumer(relu1->id, dw_out->id);
    Value* relu1_out = make_val();
    graph.SetProducer(relu1->id, relu1_out->id);

    Node* add = graph.NewNode();
    add->operation.type = ToString(OperationType::kAdd);
    add->operation.attributes = ElementwiseAttributes{};
    graph.AddConsumer(add->id, residual->id);
    graph.AddConsumer(add->id, relu1_out->id);
    Value* add_out = make_val();
    graph.SetProducer(add->id, add_out->id);

    Node* conv = graph.NewNode();
    conv->operation.type = ToString(OperationType::kConvolution2D);
    conv->operation.attributes = MakeConv1x1Attr(8, 8);
    graph.AddConsumer(conv->id, add_out->id);
    Value* conv_out = make_val();
    graph.SetProducer(conv->id, conv_out->id);

    Node* trailing_relu = graph.NewNode();
    trailing_relu->operation.type = ToString(OperationType::kRelu);
    trailing_relu->operation.attributes = ReLUAttributes{};
    graph.AddConsumer(trailing_relu->id, conv_out->id);
    Value* final_out = make_val();
    graph.SetProducer(trailing_relu->id, final_out->id);

    GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, graph);
    std::set<NodeId> new_consumed;
    ABSL_ASSERT_OK(TryThinPointwiseFuser(gpu_info, graph, dw->id, {}, &new_consumed,
                                    &builder));
    // Trailing ReLU must be trimmed and left unconsumed.
    EXPECT_THAT(new_consumed,
                UnorderedElementsAre(dw->id, relu1->id, add->id, conv->id));

    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel({src->id, residual->id}, {conv_out->id},
                                  &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1);
    EXPECT_EQ(gpu_model.nodes[0].name, "dw_conv2d->add->conv1x1");
    EXPECT_THAT(gpu_model.nodes[0].inputs, ElementsAre(src->id, residual->id));
    EXPECT_THAT(gpu_model.nodes[0].outputs, ElementsAre(conv_out->id));
  }

  // IrModel: identical graph.
  {
    ir::IrModel model;
    ir::IrTensor* src = model.add_tensor(DataType::kFloat32, shape);
    ir::IrTensor* residual = model.add_tensor(DataType::kFloat32, shape);
    model.add_input(src->id);
    model.add_input(residual->id);

    ir::IrOp* dw = model.add_op();
    dw->name = ToString(OperationType::kDepthwiseConvolution);
    dw->attr = MakeDw3x3Attr(8);
    model.AddConsumer(src->id, dw->id);
    ir::IrTensor* dw_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(dw_out->id, dw->id);

    ir::IrOp* relu1 = model.add_op();
    relu1->name = ToString(OperationType::kRelu);
    relu1->attr = ReLUAttributes{};
    model.AddConsumer(dw_out->id, relu1->id);
    ir::IrTensor* relu1_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(relu1_out->id, relu1->id);

    ir::IrOp* add = model.add_op();
    add->name = ToString(OperationType::kAdd);
    add->attr = ElementwiseAttributes{};
    model.AddConsumer(residual->id, add->id);
    model.AddConsumer(relu1_out->id, add->id);
    ir::IrTensor* add_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(add_out->id, add->id);

    ir::IrOp* conv = model.add_op();
    conv->name = ToString(OperationType::kConvolution2D);
    conv->attr = MakeConv1x1Attr(8, 8);
    model.AddConsumer(add_out->id, conv->id);
    ir::IrTensor* conv_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(conv_out->id, conv->id);

    ir::IrOp* trailing_relu = model.add_op();
    trailing_relu->name = ToString(OperationType::kRelu);
    trailing_relu->attr = ReLUAttributes{};
    model.AddConsumer(conv_out->id, trailing_relu->id);
    ir::IrTensor* final_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(final_out->id, trailing_relu->id);
    model.add_output(final_out->id);

    GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, model);
    absl::flat_hash_set<ir::IrOpId> new_consumed;
    ABSL_ASSERT_OK(TryThinPointwiseFuser(gpu_info, model, dw->id, {}, &new_consumed,
                                    &builder));
    EXPECT_THAT(new_consumed,
                UnorderedElementsAre(dw->id, relu1->id, add->id, conv->id));
  }
}

TEST(ThinPointwiseFuserMatcherTest, StopsAtIntermediateGraphOutput) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  const BHWC shape(1, 8, 8, 8);

  // DW3x3 -> Conv1x1 (graph output!) -> Conv1x1
  // Must stop at the first Conv1x1 so its graph output is preserved.
  {
    GraphFloat32 graph;
    auto make_val = [&]() -> Value* {
      Value* v = graph.NewValue();
      v->tensor.type = DataType::kFloat32;
      v->tensor.shape = shape;
      return v;
    };
    Value* src = make_val();

    Node* dw = graph.NewNode();
    dw->operation.type = ToString(OperationType::kDepthwiseConvolution);
    dw->operation.attributes = MakeDw3x3Attr(8);
    graph.AddConsumer(dw->id, src->id);
    Value* dw_out = make_val();
    graph.SetProducer(dw->id, dw_out->id);

    Node* conv1 = graph.NewNode();
    conv1->operation.type = ToString(OperationType::kConvolution2D);
    conv1->operation.attributes = MakeConv1x1Attr(8, 8);
    graph.AddConsumer(conv1->id, dw_out->id);
    Value* conv1_out = make_val();
    graph.SetProducer(conv1->id, conv1_out->id);
    graph.AddKnownGraphOutput(conv1_out);

    Node* conv2 = graph.NewNode();
    conv2->operation.type = ToString(OperationType::kConvolution2D);
    conv2->operation.attributes = MakeConv1x1Attr(8, 8);
    graph.AddConsumer(conv2->id, conv1_out->id);
    Value* conv2_out = make_val();
    graph.SetProducer(conv2->id, conv2_out->id);

    GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, graph);
    std::set<NodeId> new_consumed;
    ABSL_ASSERT_OK(TryThinPointwiseFuser(gpu_info, graph, dw->id, {}, &new_consumed,
                                    &builder));
    EXPECT_THAT(new_consumed, UnorderedElementsAre(dw->id, conv1->id));
  }

  // IrModel: DW3x3 (graph output!) -> Conv1x1 must NOT fuse at all.
  {
    ir::IrModel model;
    ir::IrTensor* src = model.add_tensor(DataType::kFloat32, shape);
    model.add_input(src->id);

    ir::IrOp* dw = model.add_op();
    dw->name = ToString(OperationType::kDepthwiseConvolution);
    dw->attr = MakeDw3x3Attr(8);
    model.AddConsumer(src->id, dw->id);
    ir::IrTensor* dw_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(dw_out->id, dw->id);
    model.add_output(dw_out->id);

    ir::IrOp* conv1 = model.add_op();
    conv1->name = ToString(OperationType::kConvolution2D);
    conv1->attr = MakeConv1x1Attr(8, 8);
    model.AddConsumer(dw_out->id, conv1->id);
    ir::IrTensor* conv1_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(conv1_out->id, conv1->id);
    model.add_output(conv1_out->id);

    GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, model);
    absl::flat_hash_set<ir::IrOpId> new_consumed;
    EXPECT_FALSE(TryThinPointwiseFuser(gpu_info, model, dw->id, {},
                                       &new_consumed, &builder)
                     .ok());
    EXPECT_TRUE(new_consumed.empty());
  }
}

TEST(ThinPointwiseFuserMatcherTest,
     RejectsUnconsumedAddProducerSelfAddAndMissingAttrs) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  const BHWC shape(1, 8, 8, 8);

  // Unconsumed Add residual producer blocks fusion across Add.
  {
    ir::IrModel model;
    ir::IrTensor* src = model.add_tensor(DataType::kFloat32, shape);
    ir::IrTensor* other = model.add_tensor(DataType::kFloat32, shape);
    model.add_input(src->id);
    model.add_input(other->id);

    ir::IrOp* prod = model.add_op();
    prod->name = ToString(OperationType::kRelu);
    prod->attr = ReLUAttributes{};
    model.AddConsumer(other->id, prod->id);
    ir::IrTensor* prod_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(prod_out->id, prod->id);

    ir::IrOp* dw = model.add_op();
    dw->name = ToString(OperationType::kDepthwiseConvolution);
    dw->attr = MakeDw3x3Attr(8);
    model.AddConsumer(src->id, dw->id);
    ir::IrTensor* dw_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(dw_out->id, dw->id);

    ir::IrOp* add = model.add_op();
    add->name = ToString(OperationType::kAdd);
    add->attr = ElementwiseAttributes{};
    model.AddConsumer(dw_out->id, add->id);
    model.AddConsumer(prod_out->id, add->id);
    ir::IrTensor* add_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(add_out->id, add->id);

    ir::IrOp* conv = model.add_op();
    conv->name = ToString(OperationType::kConvolution2D);
    conv->attr = MakeConv1x1Attr(8, 8);
    model.AddConsumer(add_out->id, conv->id);
    ir::IrTensor* conv_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(conv_out->id, conv->id);
    model.add_output(conv_out->id);

    // Without prod in consumed_ops -> cannot fuse across Add.
    {
      GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, model);
      absl::flat_hash_set<ir::IrOpId> out;
      EXPECT_FALSE(
          TryThinPointwiseFuser(gpu_info, model, dw->id, {}, &out, &builder)
              .ok());
    }
    // With prod in consumed_ops -> fuses cleanly.
    {
      GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, model);
      absl::flat_hash_set<ir::IrOpId> out;
      ABSL_ASSERT_OK(TryThinPointwiseFuser(gpu_info, model, dw->id, {prod->id}, &out,
                                      &builder));
      EXPECT_THAT(out, UnorderedElementsAre(dw->id, add->id, conv->id));
    }
  }

  // Self-add Add(dw_out, dw_out) must be rejected.
  {
    ir::IrModel model;
    ir::IrTensor* src = model.add_tensor(DataType::kFloat32, shape);
    model.add_input(src->id);

    ir::IrOp* dw = model.add_op();
    dw->name = ToString(OperationType::kDepthwiseConvolution);
    dw->attr = MakeDw3x3Attr(8);
    model.AddConsumer(src->id, dw->id);
    ir::IrTensor* dw_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(dw_out->id, dw->id);

    ir::IrOp* add = model.add_op();
    add->name = ToString(OperationType::kAdd);
    add->attr = ElementwiseAttributes{};
    model.AddConsumer(dw_out->id, add->id);
    model.AddConsumer(dw_out->id, add->id);
    ir::IrTensor* add_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(add_out->id, add->id);

    ir::IrOp* conv = model.add_op();
    conv->name = ToString(OperationType::kConvolution2D);
    conv->attr = MakeConv1x1Attr(8, 8);
    model.AddConsumer(add_out->id, conv->id);
    ir::IrTensor* conv_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(conv_out->id, conv->id);
    model.add_output(conv_out->id);

    GpuModelBuilder builder = MakeBuilderForIrModel(gpu_info, model);
    absl::flat_hash_set<ir::IrOpId> out;
    EXPECT_FALSE(
        TryThinPointwiseFuser(gpu_info, model, dw->id, {}, &out, &builder)
            .ok());
  }

  // Missing ReLUAttributes must safely stop rather than crash.
  {
    GraphFloat32 graph;
    auto make_val = [&]() -> Value* {
      Value* v = graph.NewValue();
      v->tensor.type = DataType::kFloat32;
      v->tensor.shape = shape;
      return v;
    };
    Value* src = make_val();
    Node* dw = graph.NewNode();
    dw->operation.type = ToString(OperationType::kDepthwiseConvolution);
    dw->operation.attributes = MakeDw3x3Attr(8);
    graph.AddConsumer(dw->id, src->id);
    Value* dw_out = make_val();
    graph.SetProducer(dw->id, dw_out->id);

    Node* relu = graph.NewNode();
    relu->operation.type = ToString(OperationType::kRelu);
    // Intentionally omit relu->operation.attributes.
    graph.AddConsumer(relu->id, dw_out->id);
    Value* relu_out = make_val();
    graph.SetProducer(relu->id, relu_out->id);

    Node* conv = graph.NewNode();
    conv->operation.type = ToString(OperationType::kConvolution2D);
    conv->operation.attributes = MakeConv1x1Attr(8, 8);
    graph.AddConsumer(conv->id, relu_out->id);
    Value* conv_out = make_val();
    graph.SetProducer(conv->id, conv_out->id);

    GpuModelBuilder builder = MakeBuilderForGraph(gpu_info, graph);
    std::set<NodeId> out;
    EXPECT_FALSE(
        TryThinPointwiseFuser(gpu_info, graph, dw->id, {}, &out, &builder)
            .ok());
  }
}

TEST(ThinPointwiseFuserMatcherTest, EndToEndGraphAndIrModelToGpuModel) {
  const GpuInfo gpu_info = MakeAdrenoGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kTexture2D;
  create_info.hints.Add(ModelHints::kAllowSpecialKernels);
  const BHWC shape(1, 8, 8, 8);

  {
    GraphFloat32 graph;
    auto make_val = [&]() -> Value* {
      Value* v = graph.NewValue();
      v->tensor.type = DataType::kFloat32;
      v->tensor.shape = shape;
      return v;
    };
    Value* src = make_val();
    Node* dw = graph.NewNode();
    dw->operation.type = ToString(OperationType::kDepthwiseConvolution);
    dw->operation.attributes = MakeDw3x3Attr(8);
    graph.AddConsumer(dw->id, src->id);
    Value* dw_out = make_val();
    graph.SetProducer(dw->id, dw_out->id);

    Node* conv = graph.NewNode();
    conv->operation.type = ToString(OperationType::kConvolution2D);
    conv->operation.attributes = MakeConv1x1Attr(8, 8);
    graph.AddConsumer(conv->id, dw_out->id);
    Value* conv_out = make_val();
    graph.SetProducer(conv->id, conv_out->id);

    GpuModel gpu_model;
    ABSL_ASSERT_OK(GraphToGpuModel(graph, create_info, gpu_info, &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1);
    EXPECT_EQ(gpu_model.nodes[0].name, "dw_conv2d->conv1x1");
  }

  {
    ir::IrModel model;
    ir::IrTensor* src = model.add_tensor(DataType::kFloat32, shape);
    model.add_input(src->id);

    ir::IrOp* dw = model.add_op();
    dw->name = ToString(OperationType::kDepthwiseConvolution);
    dw->attr = MakeDw3x3Attr(8);
    model.AddConsumer(src->id, dw->id);
    ir::IrTensor* dw_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(dw_out->id, dw->id);

    ir::IrOp* conv = model.add_op();
    conv->name = ToString(OperationType::kConvolution2D);
    conv->attr = MakeConv1x1Attr(8, 8);
    model.AddConsumer(dw_out->id, conv->id);
    ir::IrTensor* conv_out = model.add_tensor(DataType::kFloat32, shape);
    model.SetProducer(conv_out->id, conv->id);
    model.add_output(conv_out->id);

    GpuModel gpu_model;
    ABSL_ASSERT_OK(ir::IrModelToGpuModel(model, create_info, gpu_info, &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1);
    EXPECT_EQ(gpu_model.nodes[0].name, "dw_conv2d->conv1x1");
  }
}

}  // namespace
}  // namespace ml_drift
