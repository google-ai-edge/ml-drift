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

#include "ml_drift/common/kernels/special/mbconv_local_memory_fuser.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_replace.h"
#include "absl/types/span.h"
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

ReLUAttributes MakeRelu(float max_val) {
  ReLUAttributes attr;
  attr.activation_min = 0.0f;
  attr.activation_max = max_val;
  attr.alpha = 0.0f;
  return attr;
}

struct TestBlockSpec {
  int h = 256;
  int w = 256;
  int c_in = 8;
  int c_mid = 32;
  int c_out = 3;
  int dw_k = 3;
  bool has_resize = false;
  std::optional<ReLUAttributes> relu1;
  std::optional<ReLUAttributes> relu2;
  bool has_self_skip = false;
  bool reverse_add_order = false;
  bool use_spanned_weights = false;
  uint32_t seed = 42;
};

struct BlockCase {
  BHWC src_shape;
  BHWC interm_shape;
  BHWC dst_shape;
  Resize2DAttributes resize_attr;
  Convolution2DAttributes conv1_attr;
  DepthwiseConvolution2DAttributes dw_attr;
  Convolution2DAttributes conv2_attr;
  TensorFloat32 src_tensor;
  mutable std::optional<TensorFloat32> dst_ref;
  // Backing storage when spec.use_spanned_weights is true.
  std::vector<float> c1_w_buf, c1_b_buf, dw_w_buf, dw_b_buf, c2_w_buf, c2_b_buf;

  const TensorFloat32& GetRef(const TestBlockSpec& spec) const {
    if (!dst_ref.has_value()) {
      auto materialize_conv = [](const Convolution2DAttributes& in) {
        Convolution2DAttributes out = in;
        auto& w = std::get<Tensor<OHWI, DataType::kFloat32>>(out.weights);
        if (w.data.empty() && !w.spanned_data.empty()) {
          w.data.assign(w.spanned_data.begin(), w.spanned_data.end());
        }
        if (out.bias.data.empty() && !out.bias.spanned_data.empty()) {
          out.bias.data.assign(out.bias.spanned_data.begin(),
                               out.bias.spanned_data.end());
        }
        return out;
      };
      DepthwiseConvolution2DAttributes dw = dw_attr;
      auto& dww = std::get<Tensor<OHWI, DataType::kFloat32>>(dw.weights);
      if (dww.data.empty() && !dww.spanned_data.empty()) {
        dww.data.assign(dww.spanned_data.begin(), dww.spanned_data.end());
      }
      if (dw.bias.data.empty() && !dw.bias.spanned_data.empty()) {
        dw.bias.data.assign(dw.bias.spanned_data.begin(),
                            dw.bias.spanned_data.end());
      }
      const TensorFloat32 conv1_in =
          spec.has_resize ? ResizeReference(resize_attr, src_tensor)
                          : src_tensor;
      TensorFloat32 cur =
          ConvolutionReference(materialize_conv(conv1_attr), conv1_in);
      if (spec.relu1.has_value()) {
        cur = ApplyReluReference(cur, *spec.relu1);
      }
      cur = DepthWiseConvolutionReference(dw, cur);
      if (spec.relu2.has_value()) {
        cur = ApplyReluReference(cur, *spec.relu2);
      }
      cur = ConvolutionReference(materialize_conv(conv2_attr), cur);
      if (spec.has_self_skip) {
        cur = AddTableReference({cur, conv1_in});
      }
      dst_ref = std::move(cur);
    }
    return *dst_ref;
  }
};

const BlockCase& GetOrCreateBlockCase(const TestBlockSpec& spec) {
  static auto* const kCache =
      new absl::flat_hash_map<uint32_t, std::unique_ptr<BlockCase>>();
  auto it = kCache->find(spec.seed);
  if (it != kCache->end()) {
    return *it->second;
  }

  auto holder = std::make_unique<BlockCase>();
  BlockCase& a = *holder;
  std::mt19937 gen(spec.seed);
  const int src_h = spec.has_resize ? spec.h / 2 : spec.h;
  const int src_w = spec.has_resize ? spec.w / 2 : spec.w;
  const int pad = spec.dw_k / 2;
  a.src_shape = BHWC(1, src_h, src_w, spec.c_in);
  a.interm_shape = BHWC(1, spec.h, spec.w, spec.c_in);
  a.dst_shape = BHWC(1, spec.h, spec.w, spec.c_out);

  a.resize_attr.new_shape = HW(spec.h, spec.w);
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

  const float dw_scale = 1.0f / static_cast<float>(spec.dw_k);
  a.dw_attr.padding.prepended = HW(pad, pad);
  a.dw_attr.padding.appended = HW(pad, pad);
  a.dw_attr.strides = HW(1, 1);
  a.dw_attr.dilations = HW(1, 1);
  a.dw_attr.weights = MakeDeterministicScaledTensor(
      &gen, OHWI(1, spec.dw_k, spec.dw_k, spec.c_mid), dw_scale);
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

  if (spec.use_spanned_weights) {
    auto move_to_span = [](auto& t, std::vector<float>* buf) {
      *buf = std::move(t.data);
      t.data.clear();
      t.spanned_data = absl::MakeSpan(*buf);
    };
    move_to_span(
        std::get<Tensor<OHWI, DataType::kFloat32>>(a.conv1_attr.weights),
        &a.c1_w_buf);
    move_to_span(a.conv1_attr.bias, &a.c1_b_buf);
    move_to_span(std::get<Tensor<OHWI, DataType::kFloat32>>(a.dw_attr.weights),
                 &a.dw_w_buf);
    move_to_span(a.dw_attr.bias, &a.dw_b_buf);
    move_to_span(
        std::get<Tensor<OHWI, DataType::kFloat32>>(a.conv2_attr.weights),
        &a.c2_w_buf);
    move_to_span(a.conv2_attr.bias, &a.c2_b_buf);
  }
  (*kCache)[spec.seed] = std::move(holder);
  return a;
}

struct BuiltGraph {
  GraphFloat32 graph;
  ValueId src_id = 0;
  ValueId final_out_id = 0;
  NodeId anchor_node_id = 0;
};

BuiltGraph BuildTestGraph(const TestBlockSpec& spec, const BlockCase& a) {
  BuiltGraph g;
  Value* src = g.graph.NewValue();
  src->tensor.type = DataType::kFloat32;
  src->tensor.shape = a.src_shape;
  g.src_id = src->id;

  auto add_node = [&](OperationType type, auto attr,
                      const std::vector<Value*>& inputs, const BHWC& out_shape,
                      NodeId* out_id = nullptr) {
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
    if (out_id != nullptr) *out_id = n->id;
    return out;
  };

  Value* conv1_in = src;
  if (spec.has_resize) {
    conv1_in = add_node(OperationType::kResize, a.resize_attr, {src},
                        a.interm_shape, &g.anchor_node_id);
  }
  const BHWC mid_shape(1, spec.h, spec.w, spec.c_mid);
  NodeId c1_id = 0;
  Value* cur = add_node(OperationType::kConvolution2D, a.conv1_attr, {conv1_in},
                        mid_shape, &c1_id);
  if (!spec.has_resize) g.anchor_node_id = c1_id;
  if (spec.relu1.has_value()) {
    cur = add_node(OperationType::kRelu, *spec.relu1, {cur}, mid_shape);
  }
  cur = add_node(OperationType::kDepthwiseConvolution, a.dw_attr, {cur},
                 mid_shape);
  if (spec.relu2.has_value()) {
    cur = add_node(OperationType::kRelu, *spec.relu2, {cur}, mid_shape);
  }
  cur =
      add_node(OperationType::kConvolution2D, a.conv2_attr, {cur}, a.dst_shape);
  if (spec.has_self_skip) {
    const std::vector<Value*> inputs = spec.reverse_add_order
                                           ? std::vector<Value*>{conv1_in, cur}
                                           : std::vector<Value*>{cur, conv1_in};
    cur = add_node(OperationType::kAdd, ElementwiseAttributes{}, inputs,
                   a.dst_shape);
  }
  g.graph.AddKnownGraphOutput(cur);
  g.final_out_id = cur->id;
  return g;
}

struct BuiltIrModel {
  ir::IrModel model;
  ir::IrTensorId src_id = 0;
  ir::IrTensorId final_out_id = 0;
  ir::IrOpId anchor_op_id = 0;
};

BuiltIrModel BuildTestIrModel(const TestBlockSpec& spec, const BlockCase& a) {
  BuiltIrModel m;
  ir::IrTensor* src = m.model.add_tensor(DataType::kFloat32, a.src_shape);
  m.model.add_input(src->id);
  m.src_id = src->id;

  auto add_op = [&](OperationType type, auto attr,
                    const std::vector<ir::IrTensorId>& inputs,
                    const BHWC& out_shape, ir::IrOpId* out_id = nullptr) {
    ir::IrOp* op = m.model.add_op();
    op->name = ToString(type);
    op->attr = std::move(attr);
    for (ir::IrTensorId in : inputs) {
      m.model.AddConsumer(in, op->id);
    }
    ir::IrTensor* out = m.model.add_tensor(DataType::kFloat32, out_shape);
    m.model.SetProducer(out->id, op->id);
    if (out_id != nullptr) *out_id = op->id;
    return out->id;
  };

  ir::IrTensorId conv1_in = m.src_id;
  if (spec.has_resize) {
    conv1_in = add_op(OperationType::kResize, a.resize_attr, {m.src_id},
                      a.interm_shape, &m.anchor_op_id);
  }
  const BHWC mid_shape(1, spec.h, spec.w, spec.c_mid);
  ir::IrOpId c1_id = 0;
  ir::IrTensorId cur = add_op(OperationType::kConvolution2D, a.conv1_attr,
                              {conv1_in}, mid_shape, &c1_id);
  if (!spec.has_resize) m.anchor_op_id = c1_id;
  if (spec.relu1.has_value()) {
    cur = add_op(OperationType::kRelu, *spec.relu1, {cur}, mid_shape);
  }
  cur =
      add_op(OperationType::kDepthwiseConvolution, a.dw_attr, {cur}, mid_shape);
  if (spec.relu2.has_value()) {
    cur = add_op(OperationType::kRelu, *spec.relu2, {cur}, mid_shape);
  }
  cur = add_op(OperationType::kConvolution2D, a.conv2_attr, {cur}, a.dst_shape);
  if (spec.has_self_skip) {
    const std::vector<ir::IrTensorId> inputs =
        spec.reverse_add_order ? std::vector<ir::IrTensorId>{conv1_in, cur}
                               : std::vector<ir::IrTensorId>{cur, conv1_in};
    cur = add_op(OperationType::kAdd, ElementwiseAttributes{}, inputs,
                 a.dst_shape);
  }
  m.model.add_output(cur);
  m.final_out_id = cur;
  return m;
}

float ToleranceForDataType(DataType data_type) {
  return data_type == DataType::kFloat32 ? 1e-3f : 3e-2f;
}

bool HasMBConvLocalNode(const GpuModel& model) {
  return std::any_of(
      model.nodes.begin(), model.nodes.end(), [](const GpuNode& node) {
        return absl::StartsWith(node.name, "mbconv_s1_local(") ||
               absl::StartsWith(node.name, "mbconv_2x2_local(") ||
               absl::StartsWith(node.name, "mbconv_2x2_sp16x6(") ||
               absl::StartsWith(node.name, "mbconv_wm_local(") ||
               absl::StartsWith(node.name, "mbconv_local_mem(");
      });
}

void RunDirectFuserGraphTest(DataType data_type, TensorStorageType storage,
                             const TestBlockSpec& spec) {
  if (!exec_env->IsStorageSupported(storage, data_type)) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type)
                 << " storage type: " << ToString(storage);
  }
  const BlockCase& a = GetOrCreateBlockCase(spec);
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
  const absl::Status status = TryMBConvLocalMemoryFuser(
      exec_env->GetGpuInfo(), g.graph, g.anchor_node_id, {}, &consumed,
      &model_builder);
  if (absl::IsNotFound(status)) {
    GTEST_SKIP() << "MBConvLocalMemoryFuser skipped: " << status.message();
  }
  ABSL_ASSERT_OK(status);

  GpuModel gpu_model;
  ABSL_ASSERT_OK(
      model_builder.GetGpuModel({g.src_id}, {g.final_out_id}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);

  TensorFloat32 dst_gpu;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&dst_gpu}, &gpu_model));
  EXPECT_EQ(dst_gpu.shape, a.GetRef(spec).shape);
  EXPECT_THAT(dst_gpu.data,
              Pointwise(FloatNear(ToleranceForDataType(data_type)),
                        a.GetRef(spec).data));
}

void RunDirectFuserIrModelTest(DataType data_type, TensorStorageType storage,
                               const TestBlockSpec& spec) {
  if (!exec_env->IsStorageSupported(storage, data_type)) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type)
                 << " storage type: " << ToString(storage);
  }
  const BlockCase& a = GetOrCreateBlockCase(spec);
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
  const absl::Status status =
      TryMBConvLocalMemoryFuser(exec_env->GetGpuInfo(), m.model, m.anchor_op_id,
                                {}, &consumed, &model_builder);
  if (absl::IsNotFound(status)) {
    GTEST_SKIP() << "MBConvLocalMemoryFuser skipped: " << status.message();
  }
  ABSL_ASSERT_OK(status);

  GpuModel gpu_model;
  ABSL_ASSERT_OK(model_builder.GetGpuModel(
      {static_cast<GpuModelBuilder::ValueId>(m.src_id)},
      {static_cast<GpuModelBuilder::ValueId>(m.final_out_id)}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);

  TensorFloat32 dst_gpu;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&dst_gpu}, &gpu_model));
  EXPECT_EQ(dst_gpu.shape, a.GetRef(spec).shape);
  EXPECT_THAT(dst_gpu.data,
              Pointwise(FloatNear(ToleranceForDataType(data_type)),
                        a.GetRef(spec).data));
}

}  // namespace

TEST_P(DataTypeTest, Stride1D4bAligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 256,
                           .w = 256,
                           .c_in = 8,
                           .c_mid = 32,
                           .c_out = 3,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = false,
                           .seed = 101});
}

TEST_P(DataTypeTest, Stride1D4bUnaligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 259,
                           .w = 257,
                           .c_in = 8,
                           .c_mid = 32,
                           .c_out = 3,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = false,
                           .seed = 102});
}

TEST_P(DataTypeTest, Stride1E2AlignedWithSelfSkip) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 256,
                           .w = 256,
                           .c_in = 8,
                           .c_mid = 48,
                           .c_out = 8,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = true,
                           .seed = 201});
}

TEST_P(DataTypeTest, Stride1E2UnalignedReverseSkip) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 257,
                           .w = 261,
                           .c_in = 8,
                           .c_mid = 24,
                           .c_out = 8,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = true,
                           .reverse_add_order = true,
                           .seed = 202});
}

TEST_P(DataTypeTest, Stride1NonMultipleOf4ChannelsNoActivations) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 256,
                           .w = 256,
                           .c_in = 5,
                           .c_mid = 12,
                           .c_out = 6,
                           .has_self_skip = false,
                           .seed = 301});
}

TEST_P(DataTypeTest, Stride1WiderInputSingleRowUnaligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 131,
                           .w = 129,
                           .c_in = 12,
                           .c_mid = 16,
                           .c_out = 8,
                           .relu1 = MakeRelu(0.0f),
                           .has_self_skip = false,
                           .seed = 302});
}

TEST_P(DataTypeTest, Stride1WaveMatrixOrFallbackDW3x3Unaligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 131,
                           .w = 129,
                           .c_in = 12,
                           .c_mid = 32,
                           .c_out = 12,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = true,
                           .seed = 401});
}

TEST_P(DataTypeTest, Stride1WaveMatrixOrFallbackDW5x5Unaligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 131,
                           .w = 129,
                           .c_in = 8,
                           .c_mid = 32,
                           .c_out = 8,
                           .dw_k = 5,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = true,
                           .seed = 402});
}

TEST_P(DataTypeTest, Stride1FusedResizeBilinearUnaligned) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 130,
                           .w = 134,
                           .c_in = 8,
                           .c_mid = 16,
                           .c_out = 8,
                           .has_resize = true,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(6.0f),
                           .has_self_skip = true,
                           .seed = 403});
}

TEST_P(DataTypeTest, Stride1SpannedWeights) {
  RunDirectFuserGraphTest(data_type(), storage(),
                          {.h = 256,
                           .w = 256,
                           .c_in = 8,
                           .c_mid = 16,
                           .c_out = 4,
                           .relu1 = MakeRelu(6.0f),
                           .relu2 = MakeRelu(0.0f),
                           .has_self_skip = false,
                           .use_spanned_weights = true,
                           .seed = 404});
}

TEST_P(DataTypeTest, Stride1IrModelDirectExecution) {
  RunDirectFuserIrModelTest(data_type(), storage(),
                            {.h = 257,
                             .w = 257,
                             .c_in = 8,
                             .c_mid = 32,
                             .c_out = 8,
                             .relu1 = MakeRelu(6.0f),
                             .relu2 = MakeRelu(6.0f),
                             .has_self_skip = true,
                             .seed = 501});
}

TEST_P(DataTypeTest, EndToEndSelectorGraphAndIrModel) {
  if (!exec_env->IsStorageSupported(storage(), data_type())) {
    GTEST_SKIP() << "Unsupported data type: " << ToString(data_type())
                 << " storage type: " << ToString(storage());
  }
  const TestBlockSpec spec = {.h = 257,
                              .w = 259,
                              .c_in = 8,
                              .c_mid = 32,
                              .c_out = 3,
                              .relu1 = MakeRelu(6.0f),
                              .relu2 = MakeRelu(6.0f),
                              .has_self_skip = false,
                              .seed = 601};
  const BlockCase& a = GetOrCreateBlockCase(spec);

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
  if (!HasMBConvLocalNode(graph_gpu)) {
    GTEST_SKIP() << "MBConvLocalMemoryFuser not selected on this device.";
  }

  TensorFloat32 graph_dst;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&graph_dst}, &graph_gpu));
  EXPECT_THAT(graph_dst.data,
              Pointwise(FloatNear(ToleranceForDataType(data_type())),
                        a.GetRef(spec).data));

  const BuiltIrModel m = BuildTestIrModel(spec, a);
  GpuModel ir_gpu;
  ABSL_ASSERT_OK(ir::IrModelToGpuModel(m.model, create_info, exec_env->GetGpuInfo(),
                                  &ir_gpu));
  ASSERT_TRUE(HasMBConvLocalNode(ir_gpu));

  TensorFloat32 ir_dst;
  ABSL_ASSERT_OK(exec_env->ExecuteGpuModel(
      {a.src_tensor}, std::vector<TensorFloat32*>{&ir_dst}, &ir_gpu));
  EXPECT_THAT(ir_dst.data,
              Pointwise(FloatNear(ToleranceForDataType(data_type())),
                        a.GetRef(spec).data));
}

INSTANTIATE_TEST_SUITE_P(
    FloatTestSuite, DataTypeTest,
    Combine(ValuesIn(GetFloatTypes()),
            ValuesIn(GetTensorStoragesTypesWithoutSingleTexture2D())),
    [](const TestParamInfo<DataTypeTest::ParamType>& info) {
      return absl::StrReplaceAll(ToString(info.param), {{":", ""}});
    });

}  // namespace ml_drift
