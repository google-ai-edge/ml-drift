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

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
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
#include "absl/strings/str_cat.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/ir_model_util.h"
#include "ml_drift/common/kernels/special/resize_commuted_mbconv_fuser.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/model_hints.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/tensor_handle.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;

GpuInfo MakeBaseOpenClGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  gpu_info.opencl_info.supports_fp16 = true;
  gpu_info.opencl_info.supports_images = true;
  gpu_info.opencl_info.compute_units_count = 10;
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

GpuInfo MakeAdrenoGpuInfo(AdrenoGpu adreno_gpu,
                          AdrenoInfo::Generation generation,
                          bool with_wave_memory = true) {
  GpuInfo gpu_info = MakeBaseOpenClGpuInfo();
  gpu_info.vendor = GpuVendor::kQualcomm;
  gpu_info.adreno_info.adreno_gpu = adreno_gpu;
  gpu_info.adreno_info.generation = generation;
  if (with_wave_memory) {
    gpu_info.opencl_info.extensions.push_back("ucl_wave_memory");
  }
  return gpu_info;
}

GpuInfo MakeMaliGpuInfo(MaliGpu gpu_version, MaliInfo::Gen generation,
                        bool with_matrix_multiply = false) {
  GpuInfo gpu_info = MakeBaseOpenClGpuInfo();
  gpu_info.vendor = GpuVendor::kMali;
  gpu_info.mali_info.gpu_version = gpu_version;
  gpu_info.mali_info.generation = generation;
  if (with_matrix_multiply) {
    gpu_info.opencl_info.extensions.push_back("cl_arm_matrix_multiply");
  }
  return gpu_info;
}

GpuInfo MakeAppleMetalGpuInfo(
    AppleGpu gpu_type, AppleInfo::Family family,
    MetalLanguageVersion msl_version = MetalLanguageVersion::kMetal3_0,
    bool supports_mpp_coop_inputs = false, bool supports_simd8x8_f32 = false) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kMetal;
  gpu_info.vendor = GpuVendor::kApple;
  gpu_info.apple_info.gpu_type = gpu_type;
  gpu_info.apple_info.gpu_family = family;
  gpu_info.metal_info.language_version = msl_version;
  gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs =
      supports_mpp_coop_inputs;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  gpu_info.metal_info.buffer_max_size = 256 * 1024 * 1024;
  gpu_info.metal_info.image2d_max_width = 16384;
  gpu_info.metal_info.image2d_max_height = 16384;
  gpu_info.metal_info.image_array_max_layers = 2048;
  gpu_info.metal_info.image3d_max_width = 2048;
  gpu_info.metal_info.image3d_max_height = 2048;
  gpu_info.metal_info.image3d_max_depth = 2048;
  if (supports_simd8x8_f32) {
    gpu_info.wave_mat_mul_ops.push_back(WaveMatMulOpDescriptor{
        8, 8, 8, DataType::kFloat32, DataType::kFloat32, DataType::kFloat32});
  }
  return gpu_info;
}

GpuInfo MakePowerVRGpuInfo(PowerVRGpu gpu_version) {
  GpuInfo gpu_info = MakeBaseOpenClGpuInfo();
  gpu_info.vendor = GpuVendor::kPowerVR;
  gpu_info.powervr_info.gpu_version = gpu_version;
  return gpu_info;
}

Convolution2DAttributes MakeConvAttr(int c_in, int c_out, int k = 1,
                                     int stride = 1, int pad = 0) {
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(pad, pad);
  attr.padding.appended = HW(pad, pad);
  attr.strides = HW(stride, stride);
  attr.dilations = HW(1, 1);
  Tensor<OHWI, DataType::kFloat32> w;
  w.shape = OHWI(c_out, k, k, c_in);
  w.data.assign(static_cast<size_t>(c_out) * k * k * c_in, 0.05f);
  attr.weights = std::move(w);
  attr.bias.shape = Linear(c_out);
  attr.bias.data.assign(c_out, 0.0f);
  return attr;
}

DepthwiseConvolution2DAttributes MakeDwAttr(int channels, int k = 3,
                                            int stride = 1, int pad_pre = 1,
                                            int pad_app = -1) {
  if (pad_app < 0) pad_app = pad_pre;
  DepthwiseConvolution2DAttributes attr;
  attr.padding.prepended = HW(pad_pre, pad_pre);
  attr.padding.appended = HW(pad_app, pad_app);
  attr.strides = HW(stride, stride);
  attr.dilations = HW(1, 1);
  Tensor<OHWI, DataType::kFloat32> w;
  w.shape = OHWI(1, k, k, channels);
  w.data.assign(static_cast<size_t>(k) * k * channels, 0.05f);
  attr.weights = std::move(w);
  attr.bias.shape = Linear(channels);
  attr.bias.data.assign(channels, 0.0f);
  return attr;
}

ReLUAttributes MakeReluAttr(float max_val = 6.0f, float alpha = 0.0f) {
  ReLUAttributes attr;
  attr.activation_min = 0.0f;
  attr.activation_max = max_val;
  attr.alpha = alpha;
  return attr;
}

Resize2DAttributes MakeResizeAttr(int new_h, int new_w,
                                  SamplingType type = SamplingType::kBilinear,
                                  bool align_corners = false,
                                  bool half_pixel_centers = true) {
  Resize2DAttributes attr;
  attr.new_shape = HW(new_h, new_w);
  attr.type = type;
  attr.align_corners = align_corners;
  attr.half_pixel_centers = half_pixel_centers;
  return attr;
}

struct DualTensor {
  ValueId g_id = 0;
  ir::IrTensorId ir_id = 0;
};

struct DualOp {
  NodeId g_id = 0;
  ir::IrOpId ir_id = 0;
};

// Constructs an identical graph in both GraphFloat32 and ir::IrModel so every
// test validates both graph representations side by side.
class DualGraph {
 public:
  DualTensor AddInput(const BHWC& shape) {
    Value* v = graph_.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    g_values_[v->id] = v;

    ir::IrTensor* t = ir_model_.add_tensor(DataType::kFloat32, shape);
    ir_model_.add_input(t->id);
    return DualTensor{v->id, t->id};
  }

  template <typename Attr>
  DualOp AddOp(OperationType type, const Attr& attr,
               const std::vector<DualTensor>& inputs, const BHWC& out_shape,
               DualTensor* out_tensor = nullptr) {
    Node* n = graph_.NewNode();
    n->operation.type = ToString(type);
    n->operation.attributes = attr;
    for (const DualTensor& in : inputs) {
      graph_.AddConsumer(n->id, in.g_id);
    }
    Value* v = graph_.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = out_shape;
    g_values_[v->id] = v;
    graph_.SetProducer(n->id, v->id);

    ir::IrOp* op = ir_model_.add_op();
    op->name = ToString(type);
    op->attr = attr;
    for (const DualTensor& in : inputs) {
      ir_model_.AddConsumer(in.ir_id, op->id);
    }
    ir::IrTensor* t = ir_model_.add_tensor(DataType::kFloat32, out_shape);
    ir_model_.SetProducer(t->id, op->id);

    if (out_tensor != nullptr) {
      *out_tensor = DualTensor{v->id, t->id};
    }
    return DualOp{n->id, op->id};
  }

  void MarkOutput(DualTensor t) {
    graph_.AddKnownGraphOutput(g_values_.at(t.g_id));
    ir_model_.add_output(t.ir_id);
  }

  GpuModelBuilder MakeGraphBuilder(
      const GpuInfo& gpu_info, DataType dtype = DataType::kFloat16,
      TensorStorageType storage = TensorStorageType::kTexture2D,
      ModelHints hints = {},
      std::shared_ptr<WeightsManager> weights_manager = nullptr) const {
    absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
    for (const Value* v : graph_.values()) {
      const Layout layout =
          v->tensor.shape.b > 1 ? Layout::kBHWC : Layout::kHWC;
      TensorDescriptor desc(dtype, storage, layout);
      desc.SetBHWCShape(v->tensor.shape);
      tensors[v->id] = std::move(desc);
    }
    GpuModelBuilderOptions options;
    options.hints = hints;
    options.storage = storage;
    return GpuModelBuilder(gpu_info, options, std::move(tensors),
                           /*const_tensor_descs=*/{},
                           std::move(weights_manager));
  }

  GpuModelBuilder MakeIrBuilder(
      const GpuInfo& gpu_info, DataType dtype = DataType::kFloat16,
      TensorStorageType storage = TensorStorageType::kTexture2D) const {
    absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
    for (const auto& t : ir_model_.tensors()) {
      if (t == nullptr) continue;
      const BHWC shape = t->desc.GetBHWCShape();
      const Layout layout = shape.b > 1 ? Layout::kBHWC : Layout::kHWC;
      TensorDescriptor desc(dtype, storage, layout);
      desc.SetBHWCShape(shape);
      tensors[static_cast<GpuModelBuilder::ValueId>(t->id)] = std::move(desc);
    }
    GpuModelBuilderOptions options;
    options.storage = storage;
    return GpuModelBuilder(gpu_info, options, std::move(tensors),
                           /*const_tensor_descs=*/{});
  }

  const GraphFloat32& graph() const { return graph_; }
  const ir::IrModel& ir_model() const { return ir_model_; }

 private:
  GraphFloat32 graph_;
  ir::IrModel ir_model_;
  absl::flat_hash_map<ValueId, Value*> g_values_;
};

struct ResizeMBConvSpec {
  int batch = 1;
  int src_h = 64;
  int src_w = 64;
  int dst_h = 128;
  int dst_w = 128;
  int c_in = 8;
  int c_mid = 32;
  int c_out = 8;
  SamplingType resize_type = SamplingType::kBilinear;
  bool align_corners = false;
  bool half_pixel_centers = true;
  int conv1_k = 1;
  int dw_k = 3;
  int dw_stride = 1;
  int dw_pad = 1;
  int dw_pad_appended = -1;
  int conv2_k = 1;
  bool has_relu1 = true;
  bool has_relu2 = true;
  float relu1_alpha = 0.0f;
  float relu2_alpha = 0.0f;
  bool has_self_skip = true;
  bool has_extra_skip = false;
  bool extra_skip_produced_by_op = false;
  bool reverse_ext_add_order = false;
  bool reverse_self_add_order = false;
};

struct BuiltResizeMBConv {
  DualGraph dg;
  DualTensor src;
  DualTensor ext_skip_input;
  DualTensor ext_skip_tensor;
  DualTensor res_out;
  DualTensor c1_out;
  DualTensor r1_out;
  DualTensor dw_out;
  DualTensor r2_out;
  DualTensor c2_out;
  DualTensor final_out;
  DualOp ext_skip_producer;
  DualOp resize_op;
  DualOp conv1_op;
  DualOp dw_op;
  DualOp conv2_op;
  size_t full_op_count = 0;
  size_t prefix_op_count = 0;
};

BuiltResizeMBConv BuildResizeMBConv(const ResizeMBConvSpec& spec) {
  BuiltResizeMBConv b;
  const BHWC src_shape(spec.batch, spec.src_h, spec.src_w, spec.c_in);
  const BHWC res_shape(spec.batch, spec.dst_h, spec.dst_w, spec.c_in);
  const BHWC mid_shape(spec.batch, spec.dst_h, spec.dst_w, spec.c_mid);
  const BHWC dw_out_shape(spec.batch, spec.dst_h / spec.dw_stride,
                          spec.dst_w / spec.dw_stride, spec.c_mid);
  const BHWC out_shape(spec.batch, dw_out_shape.h, dw_out_shape.w, spec.c_out);

  b.src = b.dg.AddInput(src_shape);
  if (spec.has_extra_skip) {
    b.ext_skip_input = b.dg.AddInput(out_shape);
    if (spec.extra_skip_produced_by_op) {
      b.ext_skip_producer =
          b.dg.AddOp(OperationType::kRelu, MakeReluAttr(), {b.ext_skip_input},
                     out_shape, &b.ext_skip_tensor);
    } else {
      b.ext_skip_tensor = b.ext_skip_input;
    }
  }

  b.resize_op =
      b.dg.AddOp(OperationType::kResize,
                 MakeResizeAttr(spec.dst_h, spec.dst_w, spec.resize_type,
                                spec.align_corners, spec.half_pixel_centers),
                 {b.src}, res_shape, &b.res_out);

  const int c1_pad = spec.conv1_k / 2;
  b.conv1_op = b.dg.AddOp(
      OperationType::kConvolution2D,
      MakeConvAttr(spec.c_in, spec.c_mid, spec.conv1_k, /*stride=*/1, c1_pad),
      {b.res_out}, mid_shape, &b.c1_out);

  DualTensor dw_in = b.c1_out;
  if (spec.has_relu1) {
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(6.0f, spec.relu1_alpha),
               {b.c1_out}, mid_shape, &b.r1_out);
    dw_in = b.r1_out;
  }

  b.dw_op = b.dg.AddOp(OperationType::kDepthwiseConvolution,
                       MakeDwAttr(spec.c_mid, spec.dw_k, spec.dw_stride,
                                  spec.dw_pad, spec.dw_pad_appended),
                       {dw_in}, dw_out_shape, &b.dw_out);

  DualTensor c2_in = b.dw_out;
  if (spec.has_relu2) {
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(6.0f, spec.relu2_alpha),
               {b.dw_out}, dw_out_shape, &b.r2_out);
    c2_in = b.r2_out;
  }

  const int c2_pad = spec.conv2_k / 2;
  b.conv2_op = b.dg.AddOp(
      OperationType::kConvolution2D,
      MakeConvAttr(spec.c_mid, spec.c_out, spec.conv2_k, /*stride=*/1, c2_pad),
      {c2_in}, out_shape, &b.c2_out);

  b.final_out = b.c2_out;
  if (spec.has_self_skip) {
    DualTensor skip_lhs = b.c2_out;
    if (spec.has_extra_skip) {
      const std::vector<DualTensor> ext_inputs =
          spec.reverse_ext_add_order
              ? std::vector<DualTensor>{b.ext_skip_tensor, b.c2_out}
              : std::vector<DualTensor>{b.c2_out, b.ext_skip_tensor};
      DualTensor ext_add_out;
      b.dg.AddOp(OperationType::kAdd, ElementwiseAttributes{}, ext_inputs,
                 out_shape, &ext_add_out);
      skip_lhs = ext_add_out;
    }
    const std::vector<DualTensor> self_inputs =
        spec.reverse_self_add_order
            ? std::vector<DualTensor>{b.res_out, skip_lhs}
            : std::vector<DualTensor>{skip_lhs, b.res_out};
    b.dg.AddOp(OperationType::kAdd, ElementwiseAttributes{}, self_inputs,
               out_shape, &b.final_out);
  }
  b.dg.MarkOutput(b.final_out);

  b.prefix_op_count = 3 + (spec.has_relu1 ? 1 : 0) + (spec.has_relu2 ? 1 : 0);
  b.full_op_count = b.prefix_op_count + 1 + (spec.has_self_skip ? 1 : 0) +
                    (spec.has_self_skip && spec.has_extra_skip ? 1 : 0);
  return b;
}

void ExpectRejectedOnBothGraphs(
    const GpuInfo& gpu_info, const BuiltResizeMBConv& b, DualOp anchor,
    DataType dtype = DataType::kFloat16,
    const std::set<NodeId>& pre_consumed_graph = {},
    const absl::flat_hash_set<ir::IrOpId>& pre_consumed_ir = {}) {
  GpuModelBuilder g_builder = b.dg.MakeGraphBuilder(gpu_info, dtype);
  std::set<NodeId> g_consumed;
  EXPECT_EQ(
      TryResizeCommutedMBConvFuser(gpu_info, b.dg.graph(), anchor.g_id,
                                   pre_consumed_graph, &g_consumed, &g_builder)
          .code(),
      absl::StatusCode::kNotFound);
  EXPECT_THAT(g_consumed, IsEmpty());

  GpuModelBuilder ir_builder = b.dg.MakeIrBuilder(gpu_info, dtype);
  absl::flat_hash_set<ir::IrOpId> ir_consumed;
  EXPECT_EQ(
      TryResizeCommutedMBConvFuser(gpu_info, b.dg.ir_model(), anchor.ir_id,
                                   pre_consumed_ir, &ir_consumed, &ir_builder)
          .code(),
      absl::StatusCode::kNotFound);
  EXPECT_THAT(ir_consumed, IsEmpty());
}

struct MatchedDualResult {
  GpuModel graph_model;
  GpuModel ir_model;
  std::set<NodeId> graph_consumed;
  absl::flat_hash_set<ir::IrOpId> ir_consumed;
};

MatchedDualResult ExpectMatchedOnBothGraphs(
    const GpuInfo& gpu_info, const BuiltResizeMBConv& b,
    const std::vector<DualTensor>& model_inputs, DualTensor model_output,
    size_t expected_consumed, size_t expected_nodes,
    DataType dtype = DataType::kFloat16,
    const std::set<NodeId>& pre_consumed_graph = {},
    const absl::flat_hash_set<ir::IrOpId>& pre_consumed_ir = {}) {
  MatchedDualResult res;

  GpuModelBuilder g_builder = b.dg.MakeGraphBuilder(gpu_info, dtype);
  ABSL_EXPECT_OK(TryResizeCommutedMBConvFuser(gpu_info, b.dg.graph(),
                                         b.resize_op.g_id, pre_consumed_graph,
                                         &res.graph_consumed, &g_builder));
  EXPECT_EQ(res.graph_consumed.size(), expected_consumed);
  std::vector<GpuModelBuilder::ValueId> g_in_ids;
  for (const DualTensor& t : model_inputs) g_in_ids.push_back(t.g_id);
  ABSL_EXPECT_OK(
      g_builder.GetGpuModel(g_in_ids, {model_output.g_id}, &res.graph_model));
  EXPECT_EQ(res.graph_model.nodes.size(), expected_nodes);
  for (const auto& node : res.graph_model.nodes) {
    EXPECT_FALSE(node.gpu_operation->code_.empty());
  }

  GpuModelBuilder ir_builder = b.dg.MakeIrBuilder(gpu_info, dtype);
  ABSL_EXPECT_OK(TryResizeCommutedMBConvFuser(gpu_info, b.dg.ir_model(),
                                         b.resize_op.ir_id, pre_consumed_ir,
                                         &res.ir_consumed, &ir_builder));
  EXPECT_EQ(res.ir_consumed.size(), expected_consumed);
  std::vector<GpuModelBuilder::ValueId> ir_in_ids;
  for (const DualTensor& t : model_inputs) {
    ir_in_ids.push_back(static_cast<GpuModelBuilder::ValueId>(t.ir_id));
  }
  ABSL_EXPECT_OK(ir_builder.GetGpuModel(
      ir_in_ids, {static_cast<GpuModelBuilder::ValueId>(model_output.ir_id)},
      &res.ir_model));
  EXPECT_EQ(res.ir_model.nodes.size(), expected_nodes);
  if (res.graph_model.nodes.size() == res.ir_model.nodes.size()) {
    for (size_t i = 0; i < res.graph_model.nodes.size(); ++i) {
      EXPECT_EQ(res.ir_model.nodes[i].name, res.graph_model.nodes[i].name);
      EXPECT_FALSE(res.ir_model.nodes[i].gpu_operation->code_.empty());
    }
  }
  return res;
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     Regime3ASingleKernelMatchesAcrossSupportedGpuFamilies) {
  struct Case {
    std::string label;
    GpuInfo gpu;
    DataType dtype;
    std::string expected_prefix;
  };
  const std::vector<Case> cases = {
      {"Adreno730_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno740_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno740, AdrenoInfo::Generation::kGen7),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno750_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno750, AdrenoInfo::Generation::kGen7),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno825_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno825, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno830_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno830_F32",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat32, "res2x_mbconv_lmem("},
      {"Adreno840_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Adreno850_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno850, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"MaliG77_F16", MakeMaliGpuInfo(MaliGpu::kG77, MaliInfo::Gen::kValhallV1),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG78_F16", MakeMaliGpuInfo(MaliGpu::kG78, MaliInfo::Gen::kValhallV2),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG710_F16",
       MakeMaliGpuInfo(MaliGpu::kG710, MaliInfo::Gen::kValhallV3),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG715_F16",
       MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG720_F16", MakeMaliGpuInfo(MaliGpu::kG720, MaliInfo::Gen::kV5),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG925_F16", MakeMaliGpuInfo(MaliGpu::kG925, MaliInfo::Gen::kV5),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG1Ultra_F16",
       MakeMaliGpuInfo(MaliGpu::kG1Ultra, MaliInfo::Gen::kV5,
                       /*with_matrix_multiply=*/true),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"MaliG2Pro_F16",
       MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                       /*with_matrix_multiply=*/true),
       DataType::kFloat16, "mbconv_commuted_res2x("},
      {"Apple5_A12_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA12, AppleInfo::Family::kApple5),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Apple7_A14_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kA14, AppleInfo::Family::kApple7),
       DataType::kFloat32, "res2x_mbconv_lmem("},
      {"Apple9_A18_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA18, AppleInfo::Family::kApple9),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Apple9_M4_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kM4, AppleInfo::Family::kApple9),
       DataType::kFloat32, "res2x_mbconv_lmem("},
      {"Apple10_A19Pro_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10,
                             MetalLanguageVersion::kMetal4_0,
                             /*supports_mpp_coop_inputs=*/true),
       DataType::kFloat16, "res2x_mbconv_lmem("},
      {"Apple10_M5_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kM5, AppleInfo::Family::kApple10,
                             MetalLanguageVersion::kMetal4_0,
                             /*supports_mpp_coop_inputs=*/true),
       DataType::kFloat32, "res2x_mbconv_lmem("},
  };

  ResizeMBConvSpec spec;
  spec.src_h = 64;
  spec.src_w = 64;
  spec.dst_h = 128;
  spec.dst_w = 128;
  spec.c_in = 8;
  spec.c_mid = 32;
  spec.c_out = 8;
  spec.has_self_skip = true;

  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.label);
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    const MatchedDualResult res = ExpectMatchedOnBothGraphs(
        tc.gpu, b, {b.src}, b.final_out, b.full_op_count,
        /*expected_nodes=*/1, tc.dtype);
    ASSERT_EQ(res.graph_model.nodes.size(), 1);
    EXPECT_THAT(res.graph_model.nodes[0].name, StartsWith(tc.expected_prefix));
    EXPECT_THAT(res.graph_model.nodes[0].name, HasSubstr("+skip)"));
    EXPECT_THAT(res.graph_model.nodes[0].inputs, ElementsAre(b.src.g_id));
    EXPECT_THAT(res.graph_model.nodes[0].outputs,
                ElementsAre(b.final_out.g_id));
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     Regime3BTwoStageMatchesAllDeviceBackends) {
  struct Case {
    std::string label;
    GpuInfo gpu;
    DataType dtype;
    int c_in;
    int c_mid;
    int c_out;
    bool has_self_skip;
    std::string expected_stage2_prefix;
  };
  GpuInfo apple10_mpp_bug =
      MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10,
                            MetalLanguageVersion::kMetal4_0,
                            /*supports_mpp_coop_inputs=*/true);
  apple10_mpp_bug.metal_info.has_bugs_with_mpp = true;

  const std::vector<Case> cases = {
      {"Adreno730_Wave_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7),
       DataType::kFloat16, 16, 96, 16, true, "res2x_dw3x3_c1x1("},
      {"Adreno830_Wave_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, 16, 96, 16, true, "res2x_dw3x3_c1x1("},
      {"Adreno830_Wave_F32",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat32, 16, 96, 16, false, "res2x_dw3x3_c1x1("},
      {"Adreno840_Wave_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, 16, 96, 16, true, "res2x_dw3x3_c1x1("},
      {"Adreno840_Wave_F32_NarrowFallsTo3B",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8),
       DataType::kFloat32, 8, 32, 8, true, "res2x_dw3x3_c1x1("},
      {"MaliG78_Gen2_F16",
       MakeMaliGpuInfo(MaliGpu::kG78, MaliInfo::Gen::kValhallV2),
       DataType::kFloat16, 16, 64, 8, false, "res2x_dw3x3_fma_conv1x1("},
      {"MaliG710_Gen3_4x1_F16",
       MakeMaliGpuInfo(MaliGpu::kG710, MaliInfo::Gen::kValhallV3),
       DataType::kFloat16, 16, 64, 8, false, "res2x_dw3x3_fma_conv1x1("},
      {"MaliG715_Gen4_Fma_F16",
       MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4),
       DataType::kFloat16, 16, 64, 16, true, "res2x_dw3x3_fma_conv1x1("},
      {"MaliG720_V5_F16", MakeMaliGpuInfo(MaliGpu::kG720, MaliInfo::Gen::kV5),
       DataType::kFloat16, 16, 64, 16, true, "res2x_dw3x3_fma_conv1x1("},
      {"MaliG1Ultra_WaveMatrix_F16",
       MakeMaliGpuInfo(MaliGpu::kG1Ultra, MaliInfo::Gen::kV5,
                       /*with_matrix_multiply=*/true),
       DataType::kFloat16, 16, 64, 16, true, "res2x_dw3x3_wm_conv1x1("},
      {"MaliG2Pro_WaveMatrix_Wide_F16",
       MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                       /*with_matrix_multiply=*/true),
       DataType::kFloat16, 32, 256, 32, false, "res2x_dw3x3_wm_conv1x1("},
      {"Apple10_NAX_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10,
                             MetalLanguageVersion::kMetal4_0,
                             /*supports_mpp_coop_inputs=*/true),
       DataType::kFloat16, 16, 96, 16, true, "res2x_dw3x3_wm_conv1x1("},
      {"Apple10_MppBugFallbackScalar_F16", apple10_mpp_bug, DataType::kFloat16,
       16, 96, 16, true, "res2x_dw3x3_c1x1("},
      {"Apple7_PreApple9_Simd8x8_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kA14, AppleInfo::Family::kApple7,
                             MetalLanguageVersion::kMetal3_0,
                             /*supports_mpp_coop_inputs=*/false,
                             /*supports_simd8x8_f32=*/true),
       DataType::kFloat32, 16, 64, 16, true, "res2x_dw3x3_wm_conv1x1("},
      {"Apple9_Scalar_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA18, AppleInfo::Family::kApple9),
       DataType::kFloat16, 16, 96, 16, false, "res2x_dw3x3_c1x1("},
      {"Apple9_Scalar_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kA18, AppleInfo::Family::kApple9),
       DataType::kFloat32, 16, 96, 16, true, "res2x_dw3x3_c1x1("},
      {"PowerVR_DXT_F16", MakePowerVRGpuInfo(PowerVRGpu::kDXT),
       DataType::kFloat16, 16, 64, 8, false, "res2x_dw3x3_c1x1("},
      {"PowerVR_DXT_F32", MakePowerVRGpuInfo(PowerVRGpu::kDXT),
       DataType::kFloat32, 16, 64, 8, false, "res2x_dw3x3_c1x1("},
      {"PowerVR_CXT_F16", MakePowerVRGpuInfo(PowerVRGpu::kCXT),
       DataType::kFloat16, 16, 64, 8, false, "res2x_dw3x3_c1x1("},
      {"PowerVR_CXT_F32", MakePowerVRGpuInfo(PowerVRGpu::kCXT),
       DataType::kFloat32, 16, 64, 8, false, "res2x_dw3x3_c1x1("},
  };

  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.label);
    ResizeMBConvSpec spec;
    spec.src_h = 16;
    spec.src_w = 16;
    spec.dst_h = 32;
    spec.dst_w = 32;
    spec.c_in = tc.c_in;
    spec.c_mid = tc.c_mid;
    spec.c_out = tc.c_out;
    spec.has_self_skip = tc.has_self_skip;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);

    const MatchedDualResult res = ExpectMatchedOnBothGraphs(
        tc.gpu, b, {b.src}, b.final_out, b.full_op_count,
        /*expected_nodes=*/2, tc.dtype);
    ASSERT_EQ(res.graph_model.nodes.size(), 2);
    EXPECT_THAT(res.graph_model.nodes[1].name,
                StartsWith(tc.expected_stage2_prefix));
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     Regime3CLeavesConv2UnconsumedAndSwitchesTo3BWithSelfSkip) {
  struct Case {
    std::string label;
    GpuInfo gpu;
    DataType dtype;
    int c_in;
    int c_mid;
    int c_out;
  };
  const std::vector<Case> cases = {
      {"MaliG78_F16", MakeMaliGpuInfo(MaliGpu::kG78, MaliInfo::Gen::kValhallV2),
       DataType::kFloat16, 32, 64, 32},
      {"MaliG715_F16",
       MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4),
       DataType::kFloat16, 32, 64, 32},
      {"MaliG720_F16", MakeMaliGpuInfo(MaliGpu::kG720, MaliInfo::Gen::kV5),
       DataType::kFloat16, 32, 64, 32},
      {"Adreno730_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7),
       DataType::kFloat16, 64, 288, 32},
      {"Adreno830_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, 64, 256, 32},
      {"Adreno830_F32",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
       DataType::kFloat32, 64, 256, 32},
      {"Adreno840_F16",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8),
       DataType::kFloat16, 64, 288, 32},
      {"Adreno840_F32",
       MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8),
       DataType::kFloat32, 64, 288, 32},
      {"Apple7_F32",
       MakeAppleMetalGpuInfo(AppleGpu::kA14, AppleInfo::Family::kApple7),
       DataType::kFloat32, 64, 288, 32},
      {"Apple9_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA18, AppleInfo::Family::kApple9),
       DataType::kFloat16, 64, 288, 32},
      {"Apple10_F16",
       MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10,
                             MetalLanguageVersion::kMetal4_0,
                             /*supports_mpp_coop_inputs=*/true),
       DataType::kFloat16, 64, 288, 32},
      {"PowerVR_DXT_F16", MakePowerVRGpuInfo(PowerVRGpu::kDXT),
       DataType::kFloat16, 16, 64, 16},
      {"PowerVR_CXT_F16", MakePowerVRGpuInfo(PowerVRGpu::kCXT),
       DataType::kFloat16, 16, 64, 16},
  };

  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.label);
    ResizeMBConvSpec spec;
    spec.src_h = 16;
    spec.src_w = 16;
    spec.dst_h = 32;
    spec.dst_w = 32;
    spec.c_in = tc.c_in;
    spec.c_mid = tc.c_mid;
    spec.c_out = tc.c_out;
    spec.has_self_skip = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);

    const MatchedDualResult res = ExpectMatchedOnBothGraphs(
        tc.gpu, b, {b.src}, b.r2_out, b.prefix_op_count,
        /*expected_nodes=*/2, tc.dtype);
    EXPECT_FALSE(res.graph_consumed.contains(b.conv2_op.g_id));
    EXPECT_FALSE(res.ir_consumed.contains(b.conv2_op.ir_id));
    ASSERT_EQ(res.graph_model.nodes.size(), 2);
    EXPECT_EQ(res.graph_model.nodes[1].name,
              absl::StrCat("res2x_dw3x3(", tc.c_mid, ")"));
    EXPECT_THAT(res.graph_model.nodes[1].outputs, ElementsAre(b.r2_out.g_id));
  }

  // Adding a self-skip prevents Regime 3C and switches to Regime 3B (consuming
  // conv2 and add_self).
  {
    const GpuInfo a730 =
        MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7);
    ResizeMBConvSpec spec;
    spec.src_h = 16;
    spec.src_w = 16;
    spec.dst_h = 32;
    spec.dst_w = 32;
    spec.c_in = 32;
    spec.c_mid = 288;
    spec.c_out = 32;
    spec.has_self_skip = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);

    const MatchedDualResult res = ExpectMatchedOnBothGraphs(
        a730, b, {b.src}, b.final_out, b.full_op_count, /*expected_nodes=*/2);
    EXPECT_TRUE(res.graph_consumed.contains(b.conv2_op.g_id));
    EXPECT_TRUE(res.ir_consumed.contains(b.conv2_op.ir_id));
    ASSERT_EQ(res.graph_model.nodes.size(), 2);
    EXPECT_THAT(res.graph_model.nodes[1].name, StartsWith("res2x_dw3x3_c1x1("));
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     OptionalReluCombinationsMatchAcrossAllRegimes) {
  const GpuInfo a730 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7);
  for (const bool has_relu1 : {false, true}) {
    for (const bool has_relu2 : {false, true}) {
      SCOPED_TRACE(absl::StrCat("relu1=", has_relu1, ", relu2=", has_relu2));

      // Regime 3A (single kernel).
      {
        ResizeMBConvSpec spec;
        spec.c_in = 8;
        spec.c_mid = 32;
        spec.c_out = 8;
        spec.has_relu1 = has_relu1;
        spec.has_relu2 = has_relu2;
        spec.has_self_skip = true;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        ExpectMatchedOnBothGraphs(a730, b, {b.src}, b.final_out,
                                  b.full_op_count, /*expected_nodes=*/1);
      }

      // Regime 3B (2-stage).
      {
        ResizeMBConvSpec spec;
        spec.src_h = 16;
        spec.src_w = 16;
        spec.dst_h = 32;
        spec.dst_w = 32;
        spec.c_in = 16;
        spec.c_mid = 64;
        spec.c_out = 16;
        spec.has_relu1 = has_relu1;
        spec.has_relu2 = has_relu2;
        spec.has_self_skip = false;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        ExpectMatchedOnBothGraphs(a730, b, {b.src}, b.final_out,
                                  b.full_op_count, /*expected_nodes=*/2);
      }

      // Regime 3C (3-stage prefix; output is r2_out if relu2 else dw_out).
      {
        ResizeMBConvSpec spec;
        spec.src_h = 16;
        spec.src_w = 16;
        spec.dst_h = 32;
        spec.dst_w = 32;
        spec.c_in = 64;
        spec.c_mid = 288;
        spec.c_out = 32;
        spec.has_relu1 = has_relu1;
        spec.has_relu2 = has_relu2;
        spec.has_self_skip = false;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        const DualTensor prefix_out = has_relu2 ? b.r2_out : b.dw_out;
        const MatchedDualResult res = ExpectMatchedOnBothGraphs(
            a730, b, {b.src}, prefix_out, b.prefix_op_count,
            /*expected_nodes=*/2);
        EXPECT_FALSE(res.graph_consumed.contains(b.conv2_op.g_id));
        EXPECT_FALSE(res.ir_consumed.contains(b.conv2_op.ir_id));
      }
    }
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     SkipVariantsAndCommutativeAddInputOrders) {
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);
  const GpuInfo apple10 = MakeAppleMetalGpuInfo(
      AppleGpu::kA19Pro, AppleInfo::Family::kApple10,
      MetalLanguageVersion::kMetal4_0, /*supports_mpp_coop_inputs=*/true);
  const GpuInfo pvr_dxt = MakePowerVRGpuInfo(PowerVRGpu::kDXT);

  // Self-skip in both Add input orders.
  for (const bool rev_self : {false, true}) {
    SCOPED_TRACE(absl::StrCat("rev_self=", rev_self));
    ResizeMBConvSpec spec;
    spec.c_in = 8;
    spec.c_mid = 32;
    spec.c_out = 8;
    spec.has_self_skip = true;
    spec.reverse_self_add_order = rev_self;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectMatchedOnBothGraphs(a830, b, {b.src}, b.final_out, b.full_op_count,
                              /*expected_nodes=*/1);
  }

  // Self-skip + Extra-skip across all 4 commutative Add input orders (Regime 3A
  // on Adreno 830, Regime 3B NAX on Apple10, Regime 3B scalar on PowerVR DXT).
  for (const bool rev_ext : {false, true}) {
    for (const bool rev_self : {false, true}) {
      SCOPED_TRACE(absl::StrCat("rev_ext=", rev_ext, ", rev_self=", rev_self));
      // Adreno 830 Regime 3A.
      {
        ResizeMBConvSpec spec;
        spec.c_in = 8;
        spec.c_mid = 32;
        spec.c_out = 8;
        spec.has_self_skip = true;
        spec.has_extra_skip = true;
        spec.reverse_ext_add_order = rev_ext;
        spec.reverse_self_add_order = rev_self;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        const MatchedDualResult res = ExpectMatchedOnBothGraphs(
            a830, b, {b.src, b.ext_skip_input}, b.final_out, b.full_op_count,
            /*expected_nodes=*/1);
        EXPECT_THAT(res.graph_model.nodes[0].inputs,
                    ElementsAre(b.src.g_id, b.ext_skip_input.g_id));
      }
      // Apple10 NAX Regime 3B.
      {
        ResizeMBConvSpec spec;
        spec.src_h = 16;
        spec.src_w = 16;
        spec.dst_h = 32;
        spec.dst_w = 32;
        spec.c_in = 16;
        spec.c_mid = 64;
        spec.c_out = 16;
        spec.has_self_skip = true;
        spec.has_extra_skip = true;
        spec.reverse_ext_add_order = rev_ext;
        spec.reverse_self_add_order = rev_self;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        const MatchedDualResult res = ExpectMatchedOnBothGraphs(
            apple10, b, {b.src, b.ext_skip_input}, b.final_out, b.full_op_count,
            /*expected_nodes=*/2);
        EXPECT_THAT(res.graph_model.nodes[1].name, HasSubstr("+skip+ext)"));
      }
      // PowerVR DXT Regime 3B.
      {
        ResizeMBConvSpec spec;
        spec.src_h = 16;
        spec.src_w = 16;
        spec.dst_h = 32;
        spec.dst_w = 32;
        spec.c_in = 8;
        spec.c_mid = 48;
        spec.c_out = 8;
        spec.has_self_skip = true;
        spec.has_extra_skip = true;
        spec.reverse_ext_add_order = rev_ext;
        spec.reverse_self_add_order = rev_self;
        const BuiltResizeMBConv b = BuildResizeMBConv(spec);
        const MatchedDualResult res = ExpectMatchedOnBothGraphs(
            pvr_dxt, b, {b.src, b.ext_skip_input}, b.final_out, b.full_op_count,
            /*expected_nodes=*/2);
        EXPECT_THAT(res.graph_model.nodes[1].name, HasSubstr("+skip+ext)"));
      }
    }
  }

  // Extra-skip produced by an ALREADY-CONSUMED op is allowed.
  {
    ResizeMBConvSpec spec;
    spec.c_in = 8;
    spec.c_mid = 32;
    spec.c_out = 8;
    spec.has_self_skip = true;
    spec.has_extra_skip = true;
    spec.extra_skip_produced_by_op = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectMatchedOnBothGraphs(a830, b, {b.src, b.ext_skip_tensor}, b.final_out,
                              b.full_op_count, /*expected_nodes=*/1,
                              DataType::kFloat16, {b.ext_skip_producer.g_id},
                              {b.ext_skip_producer.ir_id});
  }

  // Mali and PowerVR CXT do not allow extra-skip.
  for (const GpuInfo& gpu :
       {MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4),
        MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                        /*with_matrix_multiply=*/true),
        MakePowerVRGpuInfo(PowerVRGpu::kCXT)}) {
    ResizeMBConvSpec spec;
    spec.c_in = 8;
    spec.c_mid = 32;
    spec.c_out = 8;
    spec.has_self_skip = true;
    spec.has_extra_skip = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(gpu, b, b.resize_op);
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     RejectsUnsupportedGpusApisPrecisionsAndMissingExtensions) {
  ResizeMBConvSpec narrow_spec;
  narrow_spec.c_in = 8;
  narrow_spec.c_mid = 32;
  narrow_spec.c_out = 8;
  narrow_spec.has_self_skip = true;
  const BuiltResizeMBConv narrow = BuildResizeMBConv(narrow_spec);

  // Ancient / unsupported GPUs.
  const std::vector<GpuInfo> rejected_gpus = {
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno650, AdrenoInfo::Generation::kGen6),
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno702, AdrenoInfo::Generation::kGen7),
      MakeMaliGpuInfo(MaliGpu::kG76, MaliInfo::Gen::kBifrostV3),
      MakeAppleMetalGpuInfo(AppleGpu::kA11, AppleInfo::Family::kApple4),
      MakePowerVRGpuInfo(PowerVRGpu::kRogue),
      MakePowerVRGpuInfo(PowerVRGpu::kBXT),
      MakeBaseOpenClGpuInfo(),
  };
  for (const GpuInfo& gpu : rejected_gpus) {
    ExpectRejectedOnBothGraphs(gpu, narrow, narrow.resize_op);
  }

  // Unsupported GPU APIs (Vulkan, OpenGL ES, WebGPU) on supported hardware.
  for (const GpuApi api : {GpuApi::kVulkan, GpuApi::kOpenGl, GpuApi::kWebGpu}) {
    GpuInfo a730 =
        MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7);
    a730.gpu_api = api;
    ExpectRejectedOnBothGraphs(a730, narrow, narrow.resize_op);

    GpuInfo mali = MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4);
    mali.gpu_api = api;
    ExpectRejectedOnBothGraphs(mali, narrow, narrow.resize_op);

    GpuInfo apple =
        MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10);
    apple.gpu_api = api;
    ExpectRejectedOnBothGraphs(apple, narrow, narrow.resize_op);
  }

  // F32 is rejected on Mali and Adreno 7xx; Int32 rejected everywhere.
  ExpectRejectedOnBothGraphs(
      MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4), narrow,
      narrow.resize_op, DataType::kFloat32);
  ExpectRejectedOnBothGraphs(
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7),
      narrow, narrow.resize_op, DataType::kFloat32);
  ExpectRejectedOnBothGraphs(
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8),
      narrow, narrow.resize_op, DataType::kInt32);

  // Missing required extensions: Adreno 730/830 3B without ucl_wave_memory,
  // Adreno 840 without ucl_wave_memory, Mali G2 without cl_arm_matrix_multiply.
  ResizeMBConvSpec med_spec;
  med_spec.src_h = 16;
  med_spec.src_w = 16;
  med_spec.dst_h = 32;
  med_spec.dst_w = 32;
  med_spec.c_in = 16;
  med_spec.c_mid = 64;
  med_spec.c_out = 16;
  med_spec.has_self_skip = true;
  const BuiltResizeMBConv med = BuildResizeMBConv(med_spec);

  ExpectRejectedOnBothGraphs(
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7,
                        /*with_wave_memory=*/false),
      med, med.resize_op);
  ExpectRejectedOnBothGraphs(
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8,
                        /*with_wave_memory=*/false),
      med, med.resize_op);
  ExpectRejectedOnBothGraphs(
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8,
                        /*with_wave_memory=*/false),
      narrow, narrow.resize_op);
  ExpectRejectedOnBothGraphs(
      MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                      /*with_matrix_multiply=*/false),
      med, med.resize_op);

  // Mali Regime 3A spatial threshold (< 128x128) is rejected.
  ResizeMBConvSpec small_spatial_spec = narrow_spec;
  small_spatial_spec.src_h = 32;
  small_spatial_spec.src_w = 32;
  small_spatial_spec.dst_h = 64;
  small_spatial_spec.dst_w = 64;
  const BuiltResizeMBConv small_spatial = BuildResizeMBConv(small_spatial_spec);
  ExpectRejectedOnBothGraphs(
      MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4), small_spatial,
      small_spatial.resize_op);
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     RejectsInvalidAttributesTopologyAndBatch) {
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);

  // Wrong anchor (starting on conv1 instead of resize).
  {
    const BuiltResizeMBConv b = BuildResizeMBConv({});
    ExpectRejectedOnBothGraphs(a830, b, b.conv1_op);
  }

  // Bad resize attributes: nearest, align_corners=true,
  // half_pixel_centers=false, non-2x scale.
  {
    ResizeMBConvSpec spec;
    spec.resize_type = SamplingType::kNearest;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.align_corners = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.half_pixel_centers = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.dst_h = 192;
    spec.dst_w = 192;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }

  // Bad Conv/DW/ReLU attributes: DW5x5, DW stride-2, DW pad=0, Conv1 3x3,
  // Conv2 3x3, c_mid not divisible by 4, leaky ReLU.
  {
    ResizeMBConvSpec spec;
    spec.dw_k = 5;
    spec.dw_pad = 2;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.dw_stride = 2;
    spec.has_self_skip = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.dw_pad = 0;
    spec.has_self_skip = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.dw_pad = 1;
    spec.dw_pad_appended = 0;
    spec.has_self_skip = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.conv1_k = 3;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.conv2_k = 3;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.c_mid = 30;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
  {
    ResizeMBConvSpec spec;
    spec.relu1_alpha = 0.1f;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }

  // Batch > 1.
  {
    ResizeMBConvSpec spec;
    spec.batch = 2;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }

  // Unready extra_skip (produced by unconsumed Relu op).
  {
    ResizeMBConvSpec spec;
    spec.has_self_skip = true;
    spec.has_extra_skip = true;
    spec.extra_skip_produced_by_op = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }

  // Already-consumed op in the chain.
  {
    const BuiltResizeMBConv b = BuildResizeMBConv({});
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op, DataType::kFloat16,
                               {b.dw_op.g_id}, {b.dw_op.ir_id});
  }

  // Escaping intermediate tensor (external consumer on resize, conv1, or dw).
  for (int escape_idx = 0; escape_idx < 3; ++escape_idx) {
    SCOPED_TRACE(absl::StrCat("escape_idx=", escape_idx));
    ResizeMBConvSpec spec;
    spec.has_self_skip = false;
    BuiltResizeMBConv b = BuildResizeMBConv(spec);
    const DualTensor escaping = escape_idx == 0   ? b.res_out
                                : escape_idx == 1 ? b.c1_out
                                                  : b.dw_out;
    const BHWC esc_shape =
        escape_idx == 0 ? BHWC(1, 128, 128, 8) : BHWC(1, 128, 128, 32);
    DualTensor esc_out;
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(), {escaping}, esc_shape,
               &esc_out);
    b.dg.MarkOutput(esc_out);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }

  // Intermediate tensor marked as graph output.
  {
    ResizeMBConvSpec spec;
    spec.has_self_skip = false;
    BuiltResizeMBConv b = BuildResizeMBConv(spec);
    b.dg.MarkOutput(b.dw_out);
    ExpectRejectedOnBothGraphs(a830, b, b.resize_op);
  }
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     SelectorIntegrationHonorsAllowSpecialKernelsHint) {
  auto count_matching_nodes = [](const GpuModel& model,
                                 const std::string& prefix) {
    int count = 0;
    for (const auto& node : model.nodes) {
      if (absl::StartsWith(node.name, prefix)) {
        ++count;
      }
    }
    return count;
  };

  const GpuInfo a730 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7);

  // Regime 3A end-to-end via GraphToGpuModel and IrModelToGpuModel.
  {
    ResizeMBConvSpec spec;
    spec.c_in = 8;
    spec.c_mid = 32;
    spec.c_out = 8;
    spec.has_self_skip = true;
    spec.has_extra_skip = true;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);

    CreateGpuModelInfo with_hint;
    with_hint.precision = CalculationsPrecision::kF16;
    with_hint.storage_type = TensorStorageType::kTexture2D;
    with_hint.hints.Add(ModelHints::kAllowSpecialKernels);

    GpuModel g_gpu;
    ABSL_ASSERT_OK(GraphToGpuModel(b.dg.graph(), with_hint, a730, &g_gpu));
    EXPECT_EQ(count_matching_nodes(g_gpu, "res2x_mbconv_lmem("), 1);

    GpuModel ir_gpu;
    ABSL_ASSERT_OK(ir::IrModelToGpuModel(b.dg.ir_model(), with_hint, a730, &ir_gpu));
    EXPECT_EQ(count_matching_nodes(ir_gpu, "res2x_mbconv_lmem("), 1);

    // Without kAllowSpecialKernels hint, fuser must NOT trigger.
    CreateGpuModelInfo no_hint;
    no_hint.precision = CalculationsPrecision::kF16;
    no_hint.storage_type = TensorStorageType::kTexture2D;

    GpuModel g_plain;
    ABSL_ASSERT_OK(GraphToGpuModel(b.dg.graph(), no_hint, a730, &g_plain));
    EXPECT_EQ(count_matching_nodes(g_plain, "res2x_mbconv_lmem("), 0);

    GpuModel ir_plain;
    ABSL_ASSERT_OK(ir::IrModelToGpuModel(b.dg.ir_model(), no_hint, a730, &ir_plain));
    EXPECT_EQ(count_matching_nodes(ir_plain, "res2x_mbconv_lmem("), 0);
  }

  // Regime 3C end-to-end: half-res Conv1 + res2x_dw3x3(288) + native Conv2.
  {
    ResizeMBConvSpec spec;
    spec.src_h = 16;
    spec.src_w = 16;
    spec.dst_h = 32;
    spec.dst_w = 32;
    spec.c_in = 64;
    spec.c_mid = 288;
    spec.c_out = 32;
    spec.has_self_skip = false;
    const BuiltResizeMBConv b = BuildResizeMBConv(spec);

    CreateGpuModelInfo with_hint;
    with_hint.precision = CalculationsPrecision::kF16;
    with_hint.storage_type = TensorStorageType::kTexture2D;
    with_hint.hints.Add(ModelHints::kAllowSpecialKernels);

    GpuModel g_gpu;
    ABSL_ASSERT_OK(GraphToGpuModel(b.dg.graph(), with_hint, a730, &g_gpu));
    EXPECT_EQ(count_matching_nodes(g_gpu, "res2x_dw3x3(288)"), 1);
    EXPECT_EQ(g_gpu.nodes.size(), 3);

    GpuModel ir_gpu;
    ABSL_ASSERT_OK(ir::IrModelToGpuModel(b.dg.ir_model(), with_hint, a730, &ir_gpu));
    EXPECT_EQ(count_matching_nodes(ir_gpu, "res2x_dw3x3(288)"), 1);
    EXPECT_EQ(ir_gpu.nodes.size(), 3);
  }
}

std::vector<uint8_t> ExtractOpObjectBytes(const GPUOperation& op) {
  std::vector<uint8_t> bytes;
  for (const auto& [name, obj] : op.args_.GetObjects()) {
    if (const auto* buf = dynamic_cast<const BufferDescriptor*>(obj.get())) {
      bytes.insert(bytes.end(), buf->data.begin(), buf->data.end());
    } else if (const auto* td =
                   dynamic_cast<const TensorDescriptor*>(obj.get())) {
      bytes.insert(bytes.end(), td->GetData().begin(), td->GetData().end());
    }
  }
  return bytes;
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     Adreno840NonExactTileKeepsWaveLoadUniformAndClampsHalo) {
  const GpuInfo a840 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8);
  ResizeMBConvSpec spec;
  spec.src_h = 13;
  spec.src_w = 17;
  spec.dst_h = 26;
  spec.dst_w = 34;
  spec.c_in = 16;
  spec.c_mid = 64;
  spec.c_out = 16;
  spec.has_self_skip = true;
  const BuiltResizeMBConv b = BuildResizeMBConv(spec);

  const MatchedDualResult res = ExpectMatchedOnBothGraphs(
      a840, b, {b.src}, b.final_out, b.full_op_count, /*expected_nodes=*/2);
  ASSERT_EQ(res.graph_model.nodes.size(), 2);
  const std::string& code = res.graph_model.nodes[1].gpu_operation->code_;
  const size_t loop_pos = code.find("for (int ms_base = 0;");
  ASSERT_NE(loop_pos, std::string::npos);
  EXPECT_EQ(code.substr(0, loop_pos).find("return;"), std::string::npos);
  EXPECT_THAT(code,
              HasSubstr("int u_m = clamp(u - 1, 0, args.src_tensor_width - "
                        "1);"));
  EXPECT_THAT(code,
              HasSubstr("int v_m = clamp(v - 1, 0, args.src_tensor_height - "
                        "1);"));
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     MaliGen4BlockY1ExactYNonExactXDoesNotReferenceUndeclaredY1Ok) {
  const GpuInfo mali_g715 =
      MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4);
  ResizeMBConvSpec spec;
  spec.src_h = 64;
  spec.src_w = 65;
  spec.dst_h = 128;  // exact_y = true (128 % 16 == 0)
  spec.dst_w = 130;  // exact_x = false (130 % 32 != 0)
  spec.c_in = 20;    // src_slices = 5 > 4 -> block_y = 1
  spec.c_mid = 32;
  spec.c_out = 8;
  spec.has_self_skip = false;
  const BuiltResizeMBConv b = BuildResizeMBConv(spec);

  const MatchedDualResult res =
      ExpectMatchedOnBothGraphs(mali_g715, b, {b.src}, b.final_out,
                                b.full_op_count, /*expected_nodes=*/1);
  ASSERT_EQ(res.graph_model.nodes.size(), 1);
  EXPECT_THAT(res.graph_model.nodes[0].gpu_operation->code_,
              Not(HasSubstr("y1_ok")));
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     HalfResScaledConv1ScalesSpannedDataWithoutMutatingBackingStorage) {
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);
  constexpr int kCIn = 16;
  constexpr int kCMid = 64;
  constexpr int kCOut = 16;

  auto run_with_conv1 = [&](const Convolution2DAttributes& conv1_attr) {
    DualGraph dg;
    const BHWC src_shape(1, 16, 16, kCIn);
    const BHWC res_shape(1, 32, 32, kCIn);
    const BHWC mid_shape(1, 32, 32, kCMid);
    const BHWC out_shape(1, 32, 32, kCOut);
    const DualTensor src = dg.AddInput(src_shape);
    DualTensor res_out;
    const DualOp resize_op =
        dg.AddOp(OperationType::kResize, MakeResizeAttr(32, 32), {src},
                 res_shape, &res_out);
    DualTensor c1_out;
    dg.AddOp(OperationType::kConvolution2D, conv1_attr, {res_out}, mid_shape,
             &c1_out);
    DualTensor dw_out;
    dg.AddOp(OperationType::kDepthwiseConvolution, MakeDwAttr(kCMid), {c1_out},
             mid_shape, &dw_out);
    DualTensor c2_out;
    dg.AddOp(OperationType::kConvolution2D, MakeConvAttr(kCMid, kCOut),
             {dw_out}, out_shape, &c2_out);
    dg.MarkOutput(c2_out);

    GpuModelBuilder builder = dg.MakeGraphBuilder(a830, DataType::kFloat32);
    std::set<NodeId> consumed;
    ABSL_EXPECT_OK(TryResizeCommutedMBConvFuser(a830, dg.graph(), resize_op.g_id, {},
                                           &consumed, &builder));
    GpuModel model;
    ABSL_EXPECT_OK(builder.GetGpuModel({src.g_id}, {c2_out.g_id}, &model));
    return model;
  };

  std::vector<float> w_storage(static_cast<size_t>(kCMid) * kCIn, 16.0f);
  std::vector<float> b_storage(kCMid, 32.0f);
  Convolution2DAttributes spanned_conv1 = MakeConvAttr(kCIn, kCMid);
  {
    auto& w = std::get<Tensor<OHWI, DataType::kFloat32>>(spanned_conv1.weights);
    w.data.clear();
    w.spanned_data = Tensor<OHWI, DataType::kFloat32>::SpannedStorageType(
        w_storage.data(), w_storage.size());
    spanned_conv1.bias.data.clear();
    spanned_conv1.bias.spanned_data =
        Tensor<Linear, DataType::kFloat32>::SpannedStorageType(
            b_storage.data(), b_storage.size());
  }

  Convolution2DAttributes owned_conv1 = MakeConvAttr(kCIn, kCMid);
  {
    auto& w = std::get<Tensor<OHWI, DataType::kFloat32>>(owned_conv1.weights);
    w.data.assign(w_storage.begin(), w_storage.end());
    owned_conv1.bias.data.assign(b_storage.begin(), b_storage.end());
  }

  Convolution2DAttributes unscaled_equiv_conv1 = MakeConvAttr(kCIn, kCMid);
  {
    auto& w = std::get<Tensor<OHWI, DataType::kFloat32>>(
        unscaled_equiv_conv1.weights);
    w.data.assign(w_storage.size(), 256.0f);
    unscaled_equiv_conv1.bias.data.assign(b_storage.size(), 512.0f);
  }

  const GpuModel spanned_model = run_with_conv1(spanned_conv1);
  const GpuModel owned_model = run_with_conv1(owned_conv1);
  const GpuModel unscaled_equiv_model = run_with_conv1(unscaled_equiv_conv1);
  ASSERT_EQ(spanned_model.nodes.size(), 2);
  ASSERT_EQ(owned_model.nodes.size(), 2);
  ASSERT_EQ(unscaled_equiv_model.nodes.size(), 2);

  const std::vector<uint8_t> spanned_bytes =
      ExtractOpObjectBytes(*spanned_model.nodes[0].gpu_operation);
  const std::vector<uint8_t> owned_bytes =
      ExtractOpObjectBytes(*owned_model.nodes[0].gpu_operation);
  const std::vector<uint8_t> unscaled_equiv_bytes =
      ExtractOpObjectBytes(*unscaled_equiv_model.nodes[0].gpu_operation);
  EXPECT_FALSE(spanned_bytes.empty());
  EXPECT_EQ(spanned_bytes, owned_bytes);
  EXPECT_NE(spanned_bytes, unscaled_equiv_bytes);
  EXPECT_EQ(w_storage[0], 16.0f);
  EXPECT_EQ(b_storage[0], 32.0f);
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     HalfResScaledConv1ResetsWeightIdUnderReuseConvWeightsHint) {
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);
  constexpr int kCIn = 16;
  constexpr int kCMid = 64;
  constexpr int kCOut = 16;

  Convolution2DAttributes shared_conv1 = MakeConvAttr(kCIn, kCMid);
  std::get<Tensor<OHWI, DataType::kFloat32>>(shared_conv1.weights).id = 777;

  DualGraph dg;
  const DualTensor src = dg.AddInput(BHWC(1, 16, 16, kCIn));
  DualTensor res_out;
  const DualOp resize_op =
      dg.AddOp(OperationType::kResize, MakeResizeAttr(32, 32), {src},
               BHWC(1, 32, 32, kCIn), &res_out);
  DualTensor c1_out;
  dg.AddOp(OperationType::kConvolution2D, shared_conv1, {res_out},
           BHWC(1, 32, 32, kCMid), &c1_out);
  DualTensor dw_out;
  dg.AddOp(OperationType::kDepthwiseConvolution, MakeDwAttr(kCMid), {c1_out},
           BHWC(1, 32, 32, kCMid), &dw_out);
  DualTensor c2_out;
  dg.AddOp(OperationType::kConvolution2D, MakeConvAttr(kCMid, kCOut), {dw_out},
           BHWC(1, 32, 32, kCOut), &c2_out);
  dg.MarkOutput(c2_out);

  ModelHints hints;
  hints.Add(ModelHints::kReuseConvWeights);
  GpuModelBuilder builder = dg.MakeGraphBuilder(
      a830, DataType::kFloat16, TensorStorageType::kTexture2D, hints);
  ABSL_ASSERT_OK_AND_ASSIGN(TensorHandle src_handle, builder.GetTensor(src.g_id));
  const TensorHandle uncommuted_out =
      builder.Convolution(src_handle, shared_conv1);

  std::set<NodeId> consumed;
  ABSL_ASSERT_OK(TryResizeCommutedMBConvFuser(a830, dg.graph(), resize_op.g_id, {},
                                         &consumed, &builder));

  GpuModel model;
  ABSL_ASSERT_OK(builder.GetGpuModel({src.g_id}, {uncommuted_out.id, c2_out.g_id},
                                &model));
  ASSERT_EQ(model.nodes.size(), 3);
  // Node 0 is the uncommuted conv using shared external weights (id = 777);
  // Node 1 is the scaled half-res Conv1, which must reset id = -1 and avoid
  // reusing Node 0's unscaled external weight tensor handles.
  EXPECT_GT(model.nodes[0].inputs.size(), 1);
  EXPECT_THAT(model.nodes[1].inputs, ElementsAre(src.g_id));
}

TEST(ResizeCommutedMBConvFuserMatcherTest,
     HalfResConv1SkipsPrescaleWhenWeightsManagerOffloadsToGpu) {
  const GpuInfo mali_g710 =
      MakeMaliGpuInfo(MaliGpu::kG710, MaliInfo::Gen::kValhallV3);
  // 1024 * 2048 == 2^21 meets Mali's kStandard GPU weight prep threshold.
  ResizeMBConvSpec spec;
  spec.src_h = 4;
  spec.src_w = 4;
  spec.dst_h = 8;
  spec.dst_w = 8;
  spec.c_in = 1024;
  spec.c_mid = 2048;
  spec.c_out = 8;
  spec.has_self_skip = false;
  const BuiltResizeMBConv b = BuildResizeMBConv(spec);

  const Node* conv1_node = b.dg.graph().GetNode(b.conv1_op.g_id);
  ASSERT_NE(conv1_node, nullptr);
  const auto* conv1_attr =
      std::any_cast<Convolution2DAttributes>(&conv1_node->operation.attributes);
  ASSERT_NE(conv1_attr, nullptr);
  const float* expected_w_ptr = GetFloatWeights(*conv1_attr).Data();

  auto weights_manager = std::make_shared<WeightsManager>();
  GpuModelBuilder builder = b.dg.MakeGraphBuilder(
      mali_g710, DataType::kFloat16, TensorStorageType::kTexture2D,
      /*hints=*/{}, weights_manager);
  std::set<NodeId> consumed;
  ABSL_ASSERT_OK(TryResizeCommutedMBConvFuser(
      mali_g710, b.dg.graph(), b.resize_op.g_id, {}, &consumed, &builder));

  GpuModel model;
  ABSL_ASSERT_OK(builder.GetGpuModel({b.src.g_id}, {b.final_out.g_id}, &model));
  ASSERT_EQ(model.nodes.size(), 2);
  // Because pre-scaling is disabled, stage 2 must use unscaled 0.75f/0.25f
  // bilinear weights (and not Mali kGen34_4x1 which assumes pre_scaled_16).
  EXPECT_THAT(model.nodes[1].gpu_operation->code_, HasSubstr("0.75f"));

  GpuModel conversion_model;
  absl::flat_hash_map<ValueId, ValueId> io_mapping;
  std::vector<WeightsManager::UploadWeightsInfo> upload_infos;
  ABSL_ASSERT_OK(weights_manager->CreateConversionGpuModel(
      mali_g710, &conversion_model, &io_mapping, &upload_infos));
  ASSERT_EQ(upload_infos.size(), 1);
  EXPECT_EQ(upload_infos[0].data, expected_w_ptr);
}

}  // namespace
}  // namespace ml_drift
