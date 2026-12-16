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

#include "ml_drift/common/kernels/special/resize_commuted_mbconv_fuser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/ir_model_util.h"
#include "ml_drift/common/kernels/tests/kernel_test.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/model_hints.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_ref_ops.h"
#include "ml_drift/common/task/testing_util.h"
#include "ml_drift/common/tensor.h"

namespace ml_drift {
namespace {

using ::testing::Combine;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

template <typename ShapeT>
Tensor<ShapeT, DataType::kFloat32> MakeDeterministicScaledTensor(
    std::mt19937* gen, const ShapeT& shape, float scale, float offset = 0.0f) {
  Tensor<ShapeT, DataType::kFloat32> tensor;
  tensor.shape = shape;
  tensor.data.resize(shape.DimensionsProduct());
  GenerateData(*gen, tensor.data.data(), static_cast<int>(tensor.data.size()));
  for (float& v : tensor.data) {
    v = v * scale + offset;
  }
  return tensor;
}

TensorFloat32 ApplyReluReference(const TensorFloat32& src,
                                 const ReLUAttributes& attr) {
  TensorFloat32 dst = src;
  for (float& v : dst.data) {
    v = std::max(v, attr.activation_min);
    if (attr.activation_max != 0.0f) {
      v = std::min(v, attr.activation_max);
    }
  }
  return dst;
}

struct TestBlockSpec {
  int src_h = 16;
  int src_w = 16;
  int c_in = 8;
  int c_mid = 32;
  int c_out = 8;
  std::optional<ReLUAttributes> relu1;
  std::optional<ReLUAttributes> relu2;
  bool has_self_skip = true;
  bool has_extra_skip = false;
  bool reverse_add_order = false;
  uint32_t seed = 42;
};

ReLUAttributes MakeRelu(float max_val) {
  ReLUAttributes attr;
  attr.activation_min = 0.0f;
  attr.activation_max = max_val;
  attr.alpha = 0.0f;
  return attr;
}

struct BlockAttributes {
  BHWC src_shape;
  BHWC dst_shape;
  Resize2DAttributes resize_attr;
  Convolution2DAttributes conv1_attr;
  DepthwiseConvolution2DAttributes dw_attr;
  Convolution2DAttributes conv2_attr;
  TensorFloat32 src_tensor;
  TensorFloat32 ext_skip_tensor;
};

BlockAttributes MakeBlockAttributes(const TestBlockSpec& spec) {
  std::mt19937 gen(spec.seed);
  BlockAttributes a;
  const int dst_h = spec.src_h * 2;
  const int dst_w = spec.src_w * 2;
  a.src_shape = BHWC(1, spec.src_h, spec.src_w, spec.c_in);
  a.dst_shape = BHWC(1, dst_h, dst_w, spec.c_out);

  a.resize_attr.new_shape = HW(dst_h, dst_w);
  a.resize_attr.type = SamplingType::kBilinear;
  a.resize_attr.align_corners = false;
  a.resize_attr.half_pixel_centers = true;

  const float c1_scale = 0.6f / std::sqrt(static_cast<float>(spec.c_in));
  a.conv1_attr.padding.prepended = HW(0, 0);
  a.conv1_attr.padding.appended = HW(0, 0);
  a.conv1_attr.strides = HW(1, 1);
  a.conv1_attr.dilations = HW(1, 1);
  a.conv1_attr.weights = MakeDeterministicScaledTensor(
      &gen, OHWI(spec.c_mid, 1, 1, spec.c_in), c1_scale);
  a.conv1_attr.bias =
      MakeDeterministicScaledTensor(&gen, Linear(spec.c_mid), 0.25f, 0.15f);

  a.dw_attr.padding.prepended = HW(1, 1);
  a.dw_attr.padding.appended = HW(1, 1);
  a.dw_attr.strides = HW(1, 1);
  a.dw_attr.dilations = HW(1, 1);
  a.dw_attr.weights =
      MakeDeterministicScaledTensor(&gen, OHWI(1, 3, 3, spec.c_mid), 0.35f);
  a.dw_attr.bias =
      MakeDeterministicScaledTensor(&gen, Linear(spec.c_mid), 0.2f, 0.1f);

  const float c2_scale = 0.6f / std::sqrt(static_cast<float>(spec.c_mid));
  a.conv2_attr.padding.prepended = HW(0, 0);
  a.conv2_attr.padding.appended = HW(0, 0);
  a.conv2_attr.strides = HW(1, 1);
  a.conv2_attr.dilations = HW(1, 1);
  a.conv2_attr.weights = MakeDeterministicScaledTensor(
      &gen, OHWI(spec.c_out, 1, 1, spec.c_mid), c2_scale);
  a.conv2_attr.bias =
      MakeDeterministicScaledTensor(&gen, Linear(spec.c_out), 0.2f);

  a.src_tensor = MakeDeterministicScaledTensor(&gen, a.src_shape, 1.0f);
  if (spec.has_extra_skip) {
    a.ext_skip_tensor = MakeDeterministicScaledTensor(&gen, a.dst_shape, 0.5f);
  }
  return a;
}

TensorFloat32 ComputeReference(const TestBlockSpec& spec,
                               const BlockAttributes& a, bool prefix_only) {
  const TensorFloat32 resized = ResizeReference(a.resize_attr, a.src_tensor);
  TensorFloat32 cur = ConvolutionReference(a.conv1_attr, resized);
  if (spec.relu1.has_value()) {
    cur = ApplyReluReference(cur, *spec.relu1);
  }
  cur = DepthWiseConvolutionReference(a.dw_attr, cur);
  if (spec.relu2.has_value()) {
    cur = ApplyReluReference(cur, *spec.relu2);
  }
  if (prefix_only) {
    return cur;
  }
  cur = ConvolutionReference(a.conv2_attr, cur);
  if (spec.has_self_skip) {
    if (spec.has_extra_skip) {
      cur = AddTableReference({cur, a.ext_skip_tensor});
    }
    cur = AddTableReference({cur, resized});
  }
  return cur;
}

struct BuiltGraph {
  GraphFloat32 graph;
  ValueId src_id = 0;
  ValueId ext_skip_id = 0;
  ValueId conv2_in_id = 0;
  ValueId final_out_id = 0;
  NodeId resize_node_id = 0;
  NodeId conv2_node_id = 0;
};

BuiltGraph BuildTestGraph(const TestBlockSpec& spec, const BlockAttributes& a) {
  BuiltGraph g;
  const int dst_h = spec.src_h * 2;
  const int dst_w = spec.src_w * 2;

  Value* src = g.graph.NewValue();
  src->tensor.type = DataType::kFloat32;
  src->tensor.shape = a.src_shape;
  g.src_id = src->id;

  Value* ext_skip = nullptr;
  if (spec.has_extra_skip) {
    ext_skip = g.graph.NewValue();
    ext_skip->tensor.type = DataType::kFloat32;
    ext_skip->tensor.shape = a.dst_shape;
    g.ext_skip_id = ext_skip->id;
  }

  auto add_node = [&](OperationType type, auto attr,
                      const std::vector<Value*>& inputs, const BHWC& out_shape,
                      NodeId* out_node_id = nullptr) {
    Node* n = g.graph.NewNode();
    n->operation.type = ToString(type);
    n->operation.attributes = std::move(attr);
    for (Value* in : inputs) {
      g.graph.AddConsumer(n->id, in->id);
    }
    Value* out = g.graph.NewValue();
    out->tensor.type = DataType::kFloat32;
    out->tensor.shape = out_shape;
    g.graph.SetProducer(n->id, out->id);
    if (out_node_id != nullptr) *out_node_id = n->id;
    return out;
  };

  Value* res_out =
      add_node(OperationType::kResize, a.resize_attr, {src},
               BHWC(1, dst_h, dst_w, spec.c_in), &g.resize_node_id);
  Value* cur = add_node(OperationType::kConvolution2D, a.conv1_attr, {res_out},
                        BHWC(1, dst_h, dst_w, spec.c_mid));
  if (spec.relu1.has_value()) {
    cur = add_node(OperationType::kRelu, *spec.relu1, {cur},
                   BHWC(1, dst_h, dst_w, spec.c_mid));
  }
  cur = add_node(OperationType::kDepthwiseConvolution, a.dw_attr, {cur},
                 BHWC(1, dst_h, dst_w, spec.c_mid));
  if (spec.relu2.has_value()) {
    cur = add_node(OperationType::kRelu, *spec.relu2, {cur},
                   BHWC(1, dst_h, dst_w, spec.c_mid));
  }
  g.conv2_in_id = cur->id;

  cur = add_node(OperationType::kConvolution2D, a.conv2_attr, {cur},
                 a.dst_shape, &g.conv2_node_id);
  if (spec.has_self_skip) {
    if (spec.has_extra_skip) {
      const std::vector<Value*> ext_in =
          spec.reverse_add_order ? std::vector<Value*>{ext_skip, cur}
                                 : std::vector<Value*>{cur, ext_skip};
      cur = add_node(OperationType::kAdd, ElementwiseAttributes{}, ext_in,
                     a.dst_shape);
    }
    const std::vector<Value*> self_in = spec.reverse_add_order
                                            ? std::vector<Value*>{res_out, cur}
                                            : std::vector<Value*>{cur, res_out};
    cur = add_node(OperationType::kAdd, ElementwiseAttributes{}, self_in,
                   a.dst_shape);
  }
  g.graph.AddKnownGraphOutput(cur);
  g.final_out_id = cur->id;
  return g;
}

struct BuiltIrModel {
  ir::IrModel model;
  ir::IrTensorId src_id = 0;
  ir::IrTensorId ext_skip_id = 0;
  ir::IrTensorId conv2_in_id = 0;
  ir::IrTensorId final_out_id = 0;
  ir::IrOpId resize_op_id = 0;
  ir::IrOpId conv2_op_id = 0;
};

BuiltIrModel BuildTestIrModel(const TestBlockSpec& spec,
                              const BlockAttributes& a) {
  BuiltIrModel m;
  const int dst_h = spec.src_h * 2;
  const int dst_w = spec.src_w * 2;

  ir::IrTensor* src = m.model.add_tensor(DataType::kFloat32, a.src_shape);
  m.model.add_input(src->id);
  m.src_id = src->id;

  ir::IrTensorId ext_skip_id = 0;
  if (spec.has_extra_skip) {
    ir::IrTensor* ext = m.model.add_tensor(DataType::kFloat32, a.dst_shape);
    m.model.add_input(ext->id);
    ext_skip_id = ext->id;
    m.ext_skip_id = ext->id;
  }

  auto add_op = [&](OperationType type, auto attr,
                    const std::vector<ir::IrTensorId>& inputs,
                    const BHWC& out_shape, ir::IrOpId* out_op_id = nullptr) {
    ir::IrOp* op = m.model.add_op();
    op->name = ToString(type);
    op->attr = std::move(attr);
    for (ir::IrTensorId in : inputs) {
      m.model.AddConsumer(in, op->id);
    }
    ir::IrTensor* out = m.model.add_tensor(DataType::kFloat32, out_shape);
    m.model.SetProducer(out->id, op->id);
    if (out_op_id != nullptr) *out_op_id = op->id;
    return out->id;
  };

  ir::IrTensorId res_out =
      add_op(OperationType::kResize, a.resize_attr, {m.src_id},
             BHWC(1, dst_h, dst_w, spec.c_in), &m.resize_op_id);
  ir::IrTensorId cur = add_op(OperationType::kConvolution2D, a.conv1_attr,
                              {res_out}, BHWC(1, dst_h, dst_w, spec.c_mid));
  if (spec.relu1.has_value()) {
    cur = add_op(OperationType::kRelu, *spec.relu1, {cur},
                 BHWC(1, dst_h, dst_w, spec.c_mid));
  }
  cur = add_op(OperationType::kDepthwiseConvolution, a.dw_attr, {cur},
               BHWC(1, dst_h, dst_w, spec.c_mid));
  if (spec.relu2.has_value()) {
    cur = add_op(OperationType::kRelu, *spec.relu2, {cur},
                 BHWC(1, dst_h, dst_w, spec.c_mid));
  }
  m.conv2_in_id = cur;

  cur = add_op(OperationType::kConvolution2D, a.conv2_attr, {cur}, a.dst_shape,
               &m.conv2_op_id);
  if (spec.has_self_skip) {
    if (spec.has_extra_skip) {
      const std::vector<ir::IrTensorId> ext_in =
          spec.reverse_add_order
              ? std::vector<ir::IrTensorId>{ext_skip_id, cur}
              : std::vector<ir::IrTensorId>{cur, ext_skip_id};
      cur = add_op(OperationType::kAdd, ElementwiseAttributes{}, ext_in,
                   a.dst_shape);
    }
    const std::vector<ir::IrTensorId> self_in =
        spec.reverse_add_order ? std::vector<ir::IrTensorId>{res_out, cur}
                               : std::vector<ir::IrTensorId>{cur, res_out};
    cur = add_op(OperationType::kAdd, ElementwiseAttributes{}, self_in,
                 a.dst_shape);
  }
  m.model.add_output(cur);
  m.final_out_id = cur;
  return m;
}

float ToleranceForDataType(DataType data_type) {
  return data_type == DataType::kFloat32 ? 1e-3f : 2e-2f;
}

void RunDirectFuserGraphTest(DataType data_type, TensorStorageType storage,
                             const TestBlockSpec& spec) {
  if (!exec_env->IsStorageSupported(storage, data_type)) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type)
                 << " storage type: " << ToString(storage);
  }
  const BlockAttributes a = MakeBlockAttributes(spec);
  const BuiltGraph g = BuildTestGraph(spec, a);

  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const Value* v : g.graph.values()) {
    TensorDescriptor desc(data_type, storage, Layout::kHWC);
    desc.SetBHWCShape(v->tensor.shape);
    tensors[v->id] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = storage;
  GpuModelBuilder model_builder(exec_env->GetGpuInfo(), options,
                                std::move(tensors),
                                /*const_tensor_descs=*/{});

  std::set<NodeId> consumed;
  const absl::Status status = TryResizeCommutedMBConvFuser(
      exec_env->GetGpuInfo(), g.graph, g.resize_node_id, {}, &consumed,
      &model_builder);
  if (absl::IsNotFound(status)) {
    GTEST_SKIP() << "ResizeCommutedMBConvFuser skipped: " << status.message();
  }
  ABSL_ASSERT_OK(status);

  // Regime 3C leaves Conv2 unconsumed and emits the prefix up to conv2_in_id.
  const bool prefix_only = !consumed.contains(g.conv2_node_id);
  const ValueId out_id = prefix_only ? g.conv2_in_id : g.final_out_id;
  std::vector<GpuModelBuilder::ValueId> in_ids = {g.src_id};
  std::vector<TensorFloat32> src_tensors = {a.src_tensor};
  if (!prefix_only && spec.has_self_skip && spec.has_extra_skip) {
    in_ids.push_back(g.ext_skip_id);
    src_tensors.push_back(a.ext_skip_tensor);
  }

  GpuModel gpu_model;
  ABSL_ASSERT_OK(model_builder.GetGpuModel(in_ids, {out_id}, &gpu_model));
  ASSERT_GE(gpu_model.nodes.size(), 1);

  const TensorFloat32 dst_ref = ComputeReference(spec, a, prefix_only);
  TensorFloat32 dst_gpu;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      src_tensors, std::vector<TensorFloat32*>{&dst_gpu}, &gpu_model));
  EXPECT_EQ(dst_gpu.shape, dst_ref.shape);
  EXPECT_THAT(
      dst_gpu.data,
      Pointwise(FloatNear(ToleranceForDataType(data_type)), dst_ref.data));
}

void RunDirectFuserIrModelTest(DataType data_type, TensorStorageType storage,
                               const TestBlockSpec& spec) {
  if (!exec_env->IsStorageSupported(storage, data_type)) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type)
                 << " storage type: " << ToString(storage);
  }
  const BlockAttributes a = MakeBlockAttributes(spec);
  const BuiltIrModel m = BuildTestIrModel(spec, a);

  absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
  for (const auto& t : m.model.tensors()) {
    if (t == nullptr) continue;
    TensorDescriptor desc(data_type, storage, Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
  }
  GpuModelBuilderOptions options;
  options.storage = storage;
  GpuModelBuilder model_builder(exec_env->GetGpuInfo(), options,
                                std::move(tensors),
                                /*const_tensor_descs=*/{});

  absl::flat_hash_set<ir::IrOpId> consumed;
  const absl::Status status = TryResizeCommutedMBConvFuser(
      exec_env->GetGpuInfo(), m.model, m.resize_op_id, {}, &consumed,
      &model_builder);
  if (absl::IsNotFound(status)) {
    GTEST_SKIP() << "ResizeCommutedMBConvFuser skipped: " << status.message();
  }
  ABSL_ASSERT_OK(status);

  const bool prefix_only = !consumed.contains(m.conv2_op_id);
  const GpuModelBuilder::ValueId out_id = static_cast<GpuModelBuilder::ValueId>(
      prefix_only ? m.conv2_in_id : m.final_out_id);
  std::vector<GpuModelBuilder::ValueId> in_ids = {
      static_cast<GpuModelBuilder::ValueId>(m.src_id)};
  std::vector<TensorFloat32> src_tensors = {a.src_tensor};
  if (!prefix_only && spec.has_self_skip && spec.has_extra_skip) {
    in_ids.push_back(static_cast<GpuModelBuilder::ValueId>(m.ext_skip_id));
    src_tensors.push_back(a.ext_skip_tensor);
  }

  GpuModel gpu_model;
  ABSL_ASSERT_OK(model_builder.GetGpuModel(in_ids, {out_id}, &gpu_model));
  ASSERT_GE(gpu_model.nodes.size(), 1);

  const TensorFloat32 dst_ref = ComputeReference(spec, a, prefix_only);
  TensorFloat32 dst_gpu;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      src_tensors, std::vector<TensorFloat32*>{&dst_gpu}, &gpu_model));
  EXPECT_EQ(dst_gpu.shape, dst_ref.shape);
  EXPECT_THAT(
      dst_gpu.data,
      Pointwise(FloatNear(ToleranceForDataType(data_type)), dst_ref.data));
}

bool HasResizeCommutedNode(const GpuModel& gpu_model) {
  for (const auto& node : gpu_model.nodes) {
    if (absl::StartsWith(node.name, "res2x_") ||
        absl::StartsWith(node.name, "mbconv_commuted_res2x(")) {
      return true;
    }
  }
  return false;
}

}  // namespace

TEST_P(DataTypeTest, Regime3ANarrowAlignedWithSelfSkip) {
  TestBlockSpec spec;
  spec.src_h = 64;
  spec.src_w = 64;
  spec.c_in = 8;
  spec.c_mid = 32;
  spec.c_out = 8;
  spec.relu1 = MakeRelu(6.0f);
  spec.relu2 = MakeRelu(6.0f);
  spec.has_self_skip = true;
  spec.seed = 101;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3ANarrowUnalignedWithExtraAndSelfSkip) {
  TestBlockSpec spec;
  spec.src_h = 17;
  spec.src_w = 23;
  spec.c_in = 8;
  spec.c_mid = 48;
  spec.c_out = 8;
  spec.relu1 = MakeRelu(6.0f);
  spec.relu2 = MakeRelu(1.5f);
  spec.has_self_skip = true;
  spec.has_extra_skip = true;
  spec.reverse_add_order = true;
  spec.seed = 102;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3ANarrowNonMultipleOf4ChannelsNoSkip) {
  TestBlockSpec spec;
  spec.src_h = 15;
  spec.src_w = 19;
  spec.c_in = 6;
  spec.c_mid = 32;
  spec.c_out = 6;
  spec.relu1 = std::nullopt;
  spec.relu2 = MakeRelu(0.0f);
  spec.has_self_skip = false;
  spec.seed = 103;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3BMediumAlignedWithSelfSkip) {
  TestBlockSpec spec;
  spec.src_h = 16;
  spec.src_w = 16;
  spec.c_in = 16;
  spec.c_mid = 96;
  spec.c_out = 16;
  spec.relu1 = MakeRelu(6.0f);
  spec.relu2 = MakeRelu(6.0f);
  spec.has_self_skip = true;
  spec.seed = 201;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3BMediumUnalignedWithExtraAndSelfSkip) {
  TestBlockSpec spec;
  spec.src_h = 13;
  spec.src_w = 19;
  spec.c_in = 16;
  spec.c_mid = 64;
  spec.c_out = 16;
  spec.relu1 = MakeRelu(1.5f);
  spec.relu2 = std::nullopt;
  spec.has_self_skip = true;
  spec.has_extra_skip = true;
  spec.reverse_add_order = true;
  spec.seed = 202;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3BMediumAsymmetricChannelsNoActivations) {
  TestBlockSpec spec;
  spec.src_h = 17;
  spec.src_w = 15;
  spec.c_in = 24;
  spec.c_mid = 64;
  spec.c_out = 12;
  spec.relu1 = std::nullopt;
  spec.relu2 = std::nullopt;
  spec.has_self_skip = false;
  spec.seed = 203;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3CWidePrefixAligned) {
  TestBlockSpec spec;
  spec.src_h = 16;
  spec.src_w = 16;
  spec.c_in = 64;
  spec.c_mid = 288;
  spec.c_out = 32;
  spec.relu1 = MakeRelu(6.0f);
  spec.relu2 = MakeRelu(6.0f);
  spec.has_self_skip = false;
  spec.seed = 301;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, Regime3CWidePrefixUnaligned) {
  TestBlockSpec spec;
  spec.src_h = 13;
  spec.src_w = 17;
  spec.c_in = 64;
  spec.c_mid = 288;
  spec.c_out = 32;
  spec.relu1 = MakeRelu(0.0f);
  spec.relu2 = MakeRelu(1.5f);
  spec.has_self_skip = false;
  spec.seed = 302;
  RunDirectFuserGraphTest(data_type(), storage(), spec);
}

TEST_P(DataTypeTest, IrModelRegime3AAnd3BMatchReference) {
  TestBlockSpec spec_3a;
  spec_3a.src_h = 17;
  spec_3a.src_w = 23;
  spec_3a.c_in = 8;
  spec_3a.c_mid = 32;
  spec_3a.c_out = 8;
  spec_3a.relu1 = MakeRelu(6.0f);
  spec_3a.relu2 = MakeRelu(6.0f);
  spec_3a.has_self_skip = true;
  spec_3a.seed = 401;
  RunDirectFuserIrModelTest(data_type(), storage(), spec_3a);

  TestBlockSpec spec_3b;
  spec_3b.src_h = 13;
  spec_3b.src_w = 19;
  spec_3b.c_in = 16;
  spec_3b.c_mid = 64;
  spec_3b.c_out = 16;
  spec_3b.relu1 = MakeRelu(6.0f);
  spec_3b.relu2 = MakeRelu(6.0f);
  spec_3b.has_self_skip = true;
  spec_3b.seed = 402;
  RunDirectFuserIrModelTest(data_type(), storage(), spec_3b);
}

TEST_P(DataTypeTest, EndToEndRegime3CSelectorMatchesReference) {
  if (!exec_env->IsStorageSupported(storage(), data_type())) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type())
                 << " storage type: " << ToString(storage());
  }
  TestBlockSpec spec;
  spec.src_h = 13;
  spec.src_w = 17;
  spec.c_in = 64;
  spec.c_mid = 288;
  spec.c_out = 32;
  spec.relu1 = MakeRelu(6.0f);
  spec.relu2 = MakeRelu(6.0f);
  spec.has_self_skip = false;
  spec.seed = 501;

  const BlockAttributes a = MakeBlockAttributes(spec);
  const TensorFloat32 dst_ref =
      ComputeReference(spec, a, /*prefix_only=*/false);

  CreateGpuModelInfo create_info;
  create_info.precision = data_type() == DataType::kFloat16
                              ? CalculationsPrecision::kF16
                              : CalculationsPrecision::kF32;
  create_info.storage_type = storage();
  create_info.hints.Add(ModelHints::kAllowSpecialKernels);

  const BuiltGraph g = BuildTestGraph(spec, a);
  GpuModel graph_gpu;
  ABSL_ASSERT_OK(GraphToGpuModel(g.graph, create_info, exec_env->GetGpuInfo(),
                            &graph_gpu));
  if (!HasResizeCommutedNode(graph_gpu)) {
    GTEST_SKIP() << "ResizeCommutedMBConvFuser not selected on this device.";
  }

  TensorFloat32 graph_dst;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&graph_dst}, &graph_gpu));
  EXPECT_THAT(
      graph_dst.data,
      Pointwise(FloatNear(ToleranceForDataType(data_type())), dst_ref.data));

  const BuiltIrModel m = BuildTestIrModel(spec, a);
  GpuModel ir_gpu;
  ABSL_ASSERT_OK(ir::IrModelToGpuModel(m.model, create_info, exec_env->GetGpuInfo(),
                                  &ir_gpu));
  ASSERT_TRUE(HasResizeCommutedNode(ir_gpu));

  TensorFloat32 ir_dst;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&ir_dst}, &ir_gpu));
  EXPECT_THAT(
      ir_dst.data,
      Pointwise(FloatNear(ToleranceForDataType(data_type())), dst_ref.data));
}

INSTANTIATE_TEST_SUITE_P(
    FloatTestSuite, DataTypeTest,
    Combine(ValuesIn(GetFloatTypes()),
            ValuesIn(GetTensorStoragesTypesWithoutSingleTexture2D())),
    [](const TestParamInfo<DataTypeTest::ParamType>& info) {
      return absl::StrReplaceAll(ToString(info.param), {{":", ""}});
    });

}  // namespace ml_drift
