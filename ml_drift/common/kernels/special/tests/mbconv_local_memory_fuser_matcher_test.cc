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

#include <algorithm>
#include <cstddef>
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
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/ir_model_util.h"
#include "ml_drift/common/kernels/special/mbconv_local_memory_fuser.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/model_hints.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"

namespace ml_drift {
namespace {

using ::testing::Contains;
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
                          AdrenoInfo::Generation generation) {
  GpuInfo gpu_info = MakeBaseOpenClGpuInfo();
  gpu_info.vendor = GpuVendor::kQualcomm;
  gpu_info.adreno_info.adreno_gpu = adreno_gpu;
  gpu_info.adreno_info.generation = generation;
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

GpuInfo MakeAppleMetalGpuInfo(AppleGpu gpu_type, AppleInfo::Family family) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kMetal;
  gpu_info.vendor = GpuVendor::kApple;
  gpu_info.apple_info.gpu_type = gpu_type;
  gpu_info.apple_info.gpu_family = family;
  gpu_info.metal_info.language_version = MetalLanguageVersion::kMetal3_0;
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
  attr.bias.data.assign(c_out, 0.01f);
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
  attr.bias.data.assign(channels, 0.02f);
  return attr;
}

ReLUAttributes MakeReluAttr(float max_val = 6.0f, float alpha = 0.0f) {
  ReLUAttributes attr;
  attr.activation_min = 0.0f;
  attr.activation_max = max_val;
  attr.alpha = alpha;
  return attr;
}

Resize2DAttributes MakeResizeAttr(int new_h, int new_w) {
  Resize2DAttributes attr;
  attr.new_shape = HW(new_h, new_w);
  attr.type = SamplingType::kBilinear;
  attr.align_corners = false;
  attr.half_pixel_centers = true;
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
      TensorStorageType storage = TensorStorageType::kTexture2D) const {
    absl::flat_hash_map<GpuModelBuilder::ValueId, TensorDescriptor> tensors;
    for (const Value* v : graph_.values()) {
      const Layout layout =
          v->tensor.shape.b > 1 ? Layout::kBHWC : Layout::kHWC;
      TensorDescriptor desc(dtype, storage, layout);
      desc.SetBHWCShape(v->tensor.shape);
      tensors[v->id] = std::move(desc);
    }
    GpuModelBuilderOptions options;
    options.storage = storage;
    return GpuModelBuilder(gpu_info, options, std::move(tensors),
                           /*const_tensor_descs=*/{});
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

struct MBConvSpec {
  int batch = 1;
  int h = 256;
  int w = 256;
  int c_in = 8;
  int c_mid = 32;
  int c_out = 3;
  bool has_resize = false;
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
  bool has_self_skip = false;
  bool reverse_self_add_order = false;
  bool external_use_on_dw_out = false;
  bool mark_c1_as_graph_output = false;
};

struct BuiltMBConv {
  DualGraph dg;
  DualTensor src;
  DualTensor conv1_in;
  DualTensor c1_out;
  DualTensor dw_out;
  DualTensor final_out;
  DualOp anchor_op;
  DualOp dw_op;
  size_t expected_consumed = 0;
};

BuiltMBConv BuildMBConv(const MBConvSpec& spec) {
  BuiltMBConv b;
  const int src_h = spec.has_resize ? spec.h / 2 : spec.h;
  const int src_w = spec.has_resize ? spec.w / 2 : spec.w;
  const BHWC src_shape(spec.batch, src_h, src_w, spec.c_in);
  const BHWC interm_shape(spec.batch, spec.h, spec.w, spec.c_in);
  const BHWC mid_shape(spec.batch, spec.h, spec.w, spec.c_mid);
  const int pad_app =
      spec.dw_pad_appended < 0 ? spec.dw_pad : spec.dw_pad_appended;
  const int out_h =
      (spec.h + spec.dw_pad + pad_app - spec.dw_k) / spec.dw_stride + 1;
  const int out_w =
      (spec.w + spec.dw_pad + pad_app - spec.dw_k) / spec.dw_stride + 1;
  const BHWC dw_out_shape(spec.batch, out_h, out_w, spec.c_mid);
  const BHWC out_shape(spec.batch, out_h, out_w, spec.c_out);

  b.src = b.dg.AddInput(src_shape);
  b.conv1_in = b.src;
  if (spec.has_resize) {
    b.anchor_op =
        b.dg.AddOp(OperationType::kResize, MakeResizeAttr(spec.h, spec.w),
                   {b.src}, interm_shape, &b.conv1_in);
    ++b.expected_consumed;
  }

  DualOp c1_op = b.dg.AddOp(OperationType::kConvolution2D,
                            MakeConvAttr(spec.c_in, spec.c_mid, spec.conv1_k,
                                         /*stride=*/1, spec.conv1_k / 2),
                            {b.conv1_in}, mid_shape, &b.c1_out);
  if (!spec.has_resize) b.anchor_op = c1_op;
  ++b.expected_consumed;
  if (spec.mark_c1_as_graph_output) {
    b.dg.MarkOutput(b.c1_out);
  }

  DualTensor cur = b.c1_out;
  if (spec.has_relu1) {
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(6.0f, spec.relu1_alpha),
               {cur}, mid_shape, &cur);
    ++b.expected_consumed;
  }

  b.dw_op = b.dg.AddOp(
      OperationType::kDepthwiseConvolution,
      MakeDwAttr(spec.c_mid, spec.dw_k, spec.dw_stride, spec.dw_pad, pad_app),
      {cur}, dw_out_shape, &b.dw_out);
  ++b.expected_consumed;
  cur = b.dw_out;

  if (spec.external_use_on_dw_out) {
    DualTensor side_out;
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(), {b.dw_out}, dw_out_shape,
               &side_out);
    b.dg.MarkOutput(side_out);
  }

  if (spec.has_relu2) {
    b.dg.AddOp(OperationType::kRelu, MakeReluAttr(6.0f, spec.relu2_alpha),
               {cur}, dw_out_shape, &cur);
    ++b.expected_consumed;
  }

  b.dg.AddOp(OperationType::kConvolution2D,
             MakeConvAttr(spec.c_mid, spec.c_out, spec.conv2_k, /*stride=*/1,
                          spec.conv2_k / 2),
             {cur}, out_shape, &cur);
  ++b.expected_consumed;

  if (spec.has_self_skip) {
    const std::vector<DualTensor> inputs =
        spec.reverse_self_add_order ? std::vector<DualTensor>{b.conv1_in, cur}
                                    : std::vector<DualTensor>{cur, b.conv1_in};
    b.dg.AddOp(OperationType::kAdd, ElementwiseAttributes{}, inputs, out_shape,
               &cur);
    ++b.expected_consumed;
  }

  b.final_out = cur;
  b.dg.MarkOutput(b.final_out);
  return b;
}

struct MatchResult {
  std::string op_name;
  std::string code;
  int3 work_group_size;
  std::vector<CompilerOptions> compiler_options;
};

MatchResult ExpectMatchBoth(
    const BuiltMBConv& b, const GpuInfo& gpu_info,
    DataType dtype = DataType::kFloat16,
    TensorStorageType storage = TensorStorageType::kTexture2D) {
  GpuModelBuilder g_builder = b.dg.MakeGraphBuilder(gpu_info, dtype, storage);
  std::set<NodeId> g_consumed;
  ABSL_EXPECT_OK(TryMBConvLocalMemoryFuser(gpu_info, b.dg.graph(), b.anchor_op.g_id,
                                      {}, &g_consumed, &g_builder));
  EXPECT_EQ(g_consumed.size(), b.expected_consumed);

  GpuModel g_model;
  ABSL_EXPECT_OK(g_builder.GetGpuModel({b.src.g_id}, {b.final_out.g_id}, &g_model));
  EXPECT_EQ(g_model.nodes.size(), 1);

  GpuModelBuilder ir_builder = b.dg.MakeIrBuilder(gpu_info, dtype, storage);
  absl::flat_hash_set<ir::IrOpId> ir_consumed;
  ABSL_EXPECT_OK(TryMBConvLocalMemoryFuser(gpu_info, b.dg.ir_model(),
                                      b.anchor_op.ir_id, {}, &ir_consumed,
                                      &ir_builder));
  EXPECT_EQ(ir_consumed.size(), b.expected_consumed);

  GpuModel ir_model;
  ABSL_EXPECT_OK(ir_builder.GetGpuModel(
      {static_cast<GpuModelBuilder::ValueId>(b.src.ir_id)},
      {static_cast<GpuModelBuilder::ValueId>(b.final_out.ir_id)}, &ir_model));
  EXPECT_EQ(ir_model.nodes.size(), 1);

  MatchResult res;
  if (!g_model.nodes.empty() && !ir_model.nodes.empty()) {
    const GpuNode& gn = g_model.nodes[0];
    const GpuNode& irn = ir_model.nodes[0];
    EXPECT_EQ(gn.name, irn.name);
    EXPECT_EQ(gn.gpu_operation->code_, irn.gpu_operation->code_);
    EXPECT_EQ(gn.gpu_operation->work_group_size_,
              irn.gpu_operation->work_group_size_);
    res.op_name = gn.name;
    res.code = gn.gpu_operation->code_;
    res.work_group_size = gn.gpu_operation->work_group_size_;
    res.compiler_options = gn.gpu_operation->compiler_options_;
  }
  return res;
}

void ExpectNoMatchBoth(const BuiltMBConv& b, const GpuInfo& gpu_info,
                       DataType dtype = DataType::kFloat16,
                       const std::set<NodeId>& pre_g = {},
                       const absl::flat_hash_set<ir::IrOpId>& pre_ir = {}) {
  GpuModelBuilder g_builder = b.dg.MakeGraphBuilder(gpu_info, dtype);
  std::set<NodeId> g_consumed;
  const absl::Status gs = TryMBConvLocalMemoryFuser(
      gpu_info, b.dg.graph(), b.anchor_op.g_id, pre_g, &g_consumed, &g_builder);
  EXPECT_FALSE(gs.ok()) << "Expected GraphFloat32 rejection, got OK";
  EXPECT_THAT(g_consumed, IsEmpty());

  GpuModelBuilder ir_builder = b.dg.MakeIrBuilder(gpu_info, dtype);
  absl::flat_hash_set<ir::IrOpId> ir_consumed;
  const absl::Status irs =
      TryMBConvLocalMemoryFuser(gpu_info, b.dg.ir_model(), b.anchor_op.ir_id,
                                pre_ir, &ir_consumed, &ir_builder);
  EXPECT_FALSE(irs.ok()) << "Expected IrModel rejection, got OK";
  EXPECT_THAT(ir_consumed, IsEmpty());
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

// ============================================================================
// Adreno OpenCL Selection Tests
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, Adreno840And850F16AndF32) {
  const GpuInfo a840 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8);
  const GpuInfo a850 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno850, AdrenoInfo::Generation::kGen8);

  // D4b-like (s_chunk=1, flat mid_tile, int4 local loads, FullSimd).
  const BuiltMBConv d4b =
      BuildMBConv({.h = 256, .w = 256, .c_in = 8, .c_mid = 32, .c_out = 3});
  const MatchResult r_d4b = ExpectMatchBoth(d4b, a840, DataType::kFloat16);
  EXPECT_EQ(r_d4b.op_name, "mbconv_s1_local(c8->32->dw3->c3)");
  EXPECT_EQ(r_d4b.work_group_size, int3(16, 8, 1));
  EXPECT_THAT(r_d4b.compiler_options,
              Contains(CompilerOptions::kAdrenoFullSimd));
  EXPECT_THAT(r_d4b.code, HasSubstr("aligned(16)"));
  EXPECT_THAT(r_d4b.code, HasSubstr("as_half4"));
  ExpectMatchBoth(d4b, a850, DataType::kFloat16);

  // E2-like (mid_slices=12 -> s_chunk=2, 3D mid_tile with int4 local loads).
  const BuiltMBConv e2 = BuildMBConv({.h = 256,
                                      .w = 256,
                                      .c_in = 8,
                                      .c_mid = 48,
                                      .c_out = 8,
                                      .has_self_skip = true});
  const MatchResult r_e2 = ExpectMatchBoth(e2, a840, DataType::kFloat16);
  EXPECT_EQ(r_e2.op_name, "mbconv_s1_local(c8->48->dw3->c8+skip)");
  EXPECT_THAT(r_e2.code,
              HasSubstr("mid_tile[2][18][34] __attribute__((aligned(16)));"));
  EXPECT_THAT(r_e2.code, HasSubstr("as_half4"));

  // F32 uses in_tile (!keep_in_regs) and omits kAdrenoFullSimd / aligned(16).
  const MatchResult r_f32 = ExpectMatchBoth(e2, a840, DataType::kFloat32);
  EXPECT_THAT(r_f32.code, HasSubstr("in_tile[2]"));
  EXPECT_THAT(r_f32.code, Not(HasSubstr("aligned(16)")));
  EXPECT_THAT(r_f32.compiler_options,
              Not(Contains(CompilerOptions::kAdrenoFullSimd)));

  // Rejects resize, small spatial area, and wide channels.
  ExpectNoMatchBoth(BuildMBConv({.h = 256, .w = 256, .has_resize = true}),
                    a840);
  ExpectNoMatchBoth(BuildMBConv({.h = 128, .w = 128}), a840);
  ExpectNoMatchBoth(BuildMBConv({.h = 256, .w = 256, .c_mid = 96}), a840);
  ExpectNoMatchBoth(BuildMBConv({.h = 256, .w = 256, .c_in = 12}), a840);
  ExpectNoMatchBoth(BuildMBConv({.h = 256, .w = 256, .c_out = 12}), a840);
}

TEST(MBConvLocalMemoryFuserMatcherTest, Adreno7xxF16OnlyAndExcludes702) {
  const GpuInfo a730 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno730, AdrenoInfo::Generation::kGen7);
  const GpuInfo a750 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno750, AdrenoInfo::Generation::kGen7);
  const GpuInfo a702 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno702, AdrenoInfo::Generation::kGen7);
  const GpuInfo a650 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno650, AdrenoInfo::Generation::kGen6);

  const BuiltMBConv d4b =
      BuildMBConv({.h = 256, .w = 256, .c_in = 8, .c_mid = 32, .c_out = 3});
  const MatchResult r_d4b = ExpectMatchBoth(d4b, a730, DataType::kFloat16);
  EXPECT_EQ(r_d4b.op_name, "mbconv_s1_local(c8->32->dw3->c3)");
  EXPECT_EQ(r_d4b.work_group_size, int3(16, 8, 1));
  // dst_slices == 1 uses block_y=1 (2x1 tile: has acc_01_0, no acc_10_0).
  EXPECT_THAT(r_d4b.code, HasSubstr("acc_01_0"));
  EXPECT_THAT(r_d4b.code, Not(HasSubstr("acc_10_0")));
  ExpectMatchBoth(d4b, a750, DataType::kFloat16);

  const BuiltMBConv e2 = BuildMBConv({.h = 256,
                                      .w = 256,
                                      .c_in = 8,
                                      .c_mid = 48,
                                      .c_out = 8,
                                      .has_self_skip = true});
  const MatchResult r_e2 = ExpectMatchBoth(e2, a730, DataType::kFloat16);
  // dst_slices == 2 uses block_y=2 (2x2 tile: has acc_10_0 and acc_11_0).
  EXPECT_THAT(r_e2.code, HasSubstr("acc_10_0"));
  EXPECT_THAT(r_e2.code, HasSubstr("acc_11_0"));

  ExpectNoMatchBoth(d4b, a730, DataType::kFloat32);
  ExpectNoMatchBoth(d4b, a702, DataType::kFloat16);
  ExpectNoMatchBoth(d4b, a650, DataType::kFloat16);
}

TEST(MBConvLocalMemoryFuserMatcherTest, Adreno830ClassMatches128x128AndCMid96) {
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);
  const GpuInfo a825 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno825, AdrenoInfo::Generation::kGen8);

  const BuiltMBConv b = BuildMBConv({.h = 128,
                                     .w = 128,
                                     .c_in = 8,
                                     .c_mid = 96,
                                     .c_out = 8,
                                     .has_self_skip = true});
  const MatchResult r = ExpectMatchBoth(b, a830, DataType::kFloat16);
  EXPECT_EQ(r.op_name, "mbconv_s1_local(c8->96->dw3x3->c8+skip)");
  ExpectMatchBoth(b, a830, DataType::kFloat32);
  ExpectMatchBoth(b, a825, DataType::kFloat16);

  ExpectNoMatchBoth(BuildMBConv({.h = 64, .w = 64}), a830);
  ExpectNoMatchBoth(BuildMBConv({.h = 128, .w = 128, .c_mid = 144}), a830);
}

// ============================================================================
// Apple Metal Selection Tests
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, AppleMetalFamiliesAndPreApple9F32) {
  const GpuInfo a11 =
      MakeAppleMetalGpuInfo(AppleGpu::kA11, AppleInfo::Family::kApple4);
  const GpuInfo a12 =
      MakeAppleMetalGpuInfo(AppleGpu::kA12, AppleInfo::Family::kApple5);
  const GpuInfo a14 =
      MakeAppleMetalGpuInfo(AppleGpu::kA14, AppleInfo::Family::kApple7);
  const GpuInfo a18 =
      MakeAppleMetalGpuInfo(AppleGpu::kA18, AppleInfo::Family::kApple9);
  const GpuInfo a19 =
      MakeAppleMetalGpuInfo(AppleGpu::kA19Pro, AppleInfo::Family::kApple10);
  const GpuInfo m5 =
      MakeAppleMetalGpuInfo(AppleGpu::kM5, AppleInfo::Family::kApple10);

  const BuiltMBConv d4b =
      BuildMBConv({.h = 256, .w = 256, .c_in = 8, .c_mid = 32, .c_out = 3});
  const BuiltMBConv e2 = BuildMBConv({.h = 256,
                                      .w = 256,
                                      .c_in = 8,
                                      .c_mid = 48,
                                      .c_out = 8,
                                      .has_self_skip = true});

  ExpectNoMatchBoth(d4b, a11, DataType::kFloat16);
  ExpectMatchBoth(d4b, a12, DataType::kFloat16);

  const MatchResult r_a19 = ExpectMatchBoth(d4b, a19, DataType::kFloat16);
  EXPECT_EQ(r_a19.op_name, "mbconv_s1_local(c8->32->dw3->c3)");
  EXPECT_THAT(r_a19.code, Not(HasSubstr("reqd_work_group_size")));
  EXPECT_THAT(r_a19.code, HasSubstr("mid_tile[2]"));
  EXPECT_THAT(r_a19.code, Not(HasSubstr("aligned(16)")));
  ExpectMatchBoth(d4b, a18, DataType::kFloat16);
  ExpectMatchBoth(e2, m5, DataType::kFloat16);

  // Pre-Apple9 F16 uses s_chunk=1; F32 uses 2x1 for dst_slices=1 and 1x1
  // WG=(16,16,1) for dst_slices>=2.
  const MatchResult r_a14_f16 = ExpectMatchBoth(e2, a14, DataType::kFloat16);
  EXPECT_THAT(r_a14_f16.code, HasSubstr("mid_tile[1]"));
  EXPECT_EQ(r_a14_f16.work_group_size, int3(16, 8, 1));

  const MatchResult r_a14_f32_d4b =
      ExpectMatchBoth(d4b, a14, DataType::kFloat32);
  EXPECT_EQ(r_a14_f32_d4b.work_group_size, int3(16, 8, 1));
  EXPECT_THAT(r_a14_f32_d4b.code, HasSubstr("acc_01_0"));
  EXPECT_THAT(r_a14_f32_d4b.code, Not(HasSubstr("acc_10_0")));

  const MatchResult r_a14_f32_e2 = ExpectMatchBoth(e2, a14, DataType::kFloat32);
  EXPECT_EQ(r_a14_f32_e2.work_group_size, int3(16, 16, 1));
  EXPECT_THAT(r_a14_f32_e2.code, Not(HasSubstr("acc_01_0")));
  EXPECT_THAT(r_a14_f32_e2.code, Not(HasSubstr("acc_10_0")));
}

// ============================================================================
// PowerVR OpenCL Selection Tests
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, PowerVRDxtAndCxt) {
  const GpuInfo dxt = MakePowerVRGpuInfo(PowerVRGpu::kDXT);
  const GpuInfo cxt = MakePowerVRGpuInfo(PowerVRGpu::kCXT);
  const GpuInfo bxt = MakePowerVRGpuInfo(PowerVRGpu::kBXT);

  const BuiltMBConv b128 =
      BuildMBConv({.h = 128, .w = 128, .c_in = 16, .c_mid = 96, .c_out = 8});
  EXPECT_THAT(ExpectMatchBoth(b128, dxt, DataType::kFloat16).op_name,
              StartsWith("mbconv_2x2_local("));
  ExpectMatchBoth(b128, dxt, DataType::kFloat32);
  ExpectNoMatchBoth(b128, cxt, DataType::kFloat16);
  ExpectNoMatchBoth(b128, bxt, DataType::kFloat16);

  const BuiltMBConv b256 = BuildMBConv({.h = 256,
                                        .w = 256,
                                        .c_in = 8,
                                        .c_mid = 64,
                                        .c_out = 8,
                                        .has_self_skip = true});
  const MatchResult r_cxt = ExpectMatchBoth(b256, cxt, DataType::kFloat16);
  EXPECT_THAT(r_cxt.op_name, StartsWith("mbconv_s1_local("));
  ExpectMatchBoth(b256, cxt, DataType::kFloat32);
  ExpectMatchBoth(
      BuildMBConv({.h = 256, .w = 256, .c_in = 16, .c_mid = 64, .c_out = 8}),
      cxt, DataType::kFloat16);
}

// ============================================================================
// Mali OpenCL Selection Tests (All 5 Sub-Paths)
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, MaliGenerationsAndSubPaths) {
  const GpuInfo g77 = MakeMaliGpuInfo(MaliGpu::kG77, MaliInfo::Gen::kValhallV1);
  const GpuInfo g78 = MakeMaliGpuInfo(MaliGpu::kG78, MaliInfo::Gen::kValhallV2);
  const GpuInfo g710 =
      MakeMaliGpuInfo(MaliGpu::kG710, MaliInfo::Gen::kValhallV3);
  const GpuInfo g715 =
      MakeMaliGpuInfo(MaliGpu::kG715, MaliInfo::Gen::kValhallV4);
  const GpuInfo g925 = MakeMaliGpuInfo(MaliGpu::kG925, MaliInfo::Gen::kV5);
  const GpuInfo g1 = MakeMaliGpuInfo(MaliGpu::kG1Ultra, MaliInfo::Gen::kV5,
                                     /*with_matrix_multiply=*/true);
  const GpuInfo g2_wm = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                                        /*with_matrix_multiply=*/true);
  const GpuInfo g2_nowm = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6,
                                          /*with_matrix_multiply=*/false);
  const GpuInfo bifrost =
      MakeMaliGpuInfo(MaliGpu::kG76, MaliInfo::Gen::kBifrostV3);

  const BuiltMBConv d4b =
      BuildMBConv({.h = 256, .w = 256, .c_in = 8, .c_mid = 32, .c_out = 3});
  const BuiltMBConv e2 = BuildMBConv({.h = 256,
                                      .w = 256,
                                      .c_in = 8,
                                      .c_mid = 48,
                                      .c_out = 8,
                                      .has_self_skip = true});

  // Valhall Gen 1/2: wg=(16,8,1) for dst_slices=1, wg=(8,8,1) for dst_slices=2.
  EXPECT_EQ(ExpectMatchBoth(d4b, g77).work_group_size, int3(16, 8, 1));
  EXPECT_EQ(ExpectMatchBoth(e2, g78).work_group_size, int3(8, 8, 1));

  // Valhall Gen 3: kMali2x2LocalS1 with kClRegisterAllocation64.
  const MatchResult r_g710 = ExpectMatchBoth(d4b, g710);
  EXPECT_THAT(r_g710.op_name, StartsWith("mbconv_2x2_local("));
  EXPECT_THAT(r_g710.compiler_options,
              Contains(CompilerOptions::kClRegisterAllocation64));

  // Valhall Gen 4 / V5: single-pass 16x6 for D4b; standard 2x2 without
  // reg_alloc=64 for E2.
  for (const GpuInfo& gpu : {g715, g925}) {
    const MatchResult r_sp = ExpectMatchBoth(d4b, gpu);
    EXPECT_EQ(r_sp.op_name, "mbconv_2x2_sp16x6(c8->32->dw3x3->c3)");
    EXPECT_EQ(r_sp.work_group_size, int3(16, 6, 1));
    EXPECT_THAT(r_sp.compiler_options,
                Contains(CompilerOptions::kClRegisterAllocation64));

    const MatchResult r_e2 = ExpectMatchBoth(e2, gpu);
    EXPECT_EQ(r_e2.op_name, "mbconv_2x2_local(c8->48->dw3x3->c8+skip)");
    EXPECT_THAT(r_e2.compiler_options,
                Not(Contains(CompilerOptions::kClRegisterAllocation64)));
  }

  // Mali-G2: kMali2x2LocalS1 for D4b/E2 without reg_alloc=64.
  const MatchResult r_g2_d4b = ExpectMatchBoth(d4b, g2_wm);
  EXPECT_EQ(r_g2_d4b.op_name, "mbconv_2x2_local(c8->32->dw3x3->c3)");
  EXPECT_THAT(r_g2_d4b.compiler_options,
              Not(Contains(CompilerOptions::kClRegisterAllocation64)));

  // Mali-G2 & G1 with cl_arm_matrix_multiply: kMaliG2WaveMatrix on wider
  // channels or DW5x5.
  const BuiltMBConv wm_dw5 = BuildMBConv({.h = 128,
                                          .w = 128,
                                          .c_in = 8,
                                          .c_mid = 32,
                                          .c_out = 8,
                                          .dw_k = 5,
                                          .dw_pad = 2,
                                          .has_self_skip = true});
  EXPECT_EQ(ExpectMatchBoth(wm_dw5, g2_wm).op_name,
            "mbconv_wm_local(c8->32->dw5x5->c8+skip)");
  EXPECT_EQ(ExpectMatchBoth(wm_dw5, g1).op_name,
            "mbconv_wm_local(c8->32->dw5x5->c8+skip)");

  // Generic Mali OpenCL fallback: without matrix_multiply, F32, F32+resize, and
  // Bifrost.
  EXPECT_EQ(ExpectMatchBoth(wm_dw5, g2_nowm).op_name,
            "mbconv_local_mem(c8->32->dw5x5->c8+skip)");
  const MatchResult r_f32_d4b = ExpectMatchBoth(d4b, g2_wm, DataType::kFloat32);
  EXPECT_EQ(r_f32_d4b.op_name, "mbconv_local_mem(c8->32->dw3x3->c3)");
  EXPECT_THAT(r_f32_d4b.code, Not(HasSubstr("in_tile")));
  EXPECT_THAT(r_f32_d4b.code, HasSubstr("mid_tile[2][18][18];"));
  const MatchResult r_f16_bifrost =
      ExpectMatchBoth(d4b, bifrost, DataType::kFloat16);
  EXPECT_EQ(r_f16_bifrost.op_name, "mbconv_local_mem(c8->32->dw3x3->c3)");
  EXPECT_THAT(r_f16_bifrost.code, HasSubstr("mid_tile[4][18][18];"));

  // Wider DW3x3 fallback (src_slices > 2 or dst_slices > 2): F16 streams
  // s_chunk=1, F32 stages inputs in __local with s_chunk=2.
  const BuiltMBConv wide_c16 = BuildMBConv({.h = 128,
                                            .w = 128,
                                            .c_in = 16,
                                            .c_mid = 96,
                                            .c_out = 16,
                                            .has_self_skip = true});
  const MatchResult r_wide_f16 =
      ExpectMatchBoth(wide_c16, g925, DataType::kFloat16);
  EXPECT_EQ(r_wide_f16.op_name, "mbconv_local_mem(c16->96->dw3x3->c16+skip)");
  EXPECT_THAT(r_wide_f16.code, HasSubstr("mid_tile[1][18][18];"));
  EXPECT_THAT(r_wide_f16.code, Not(HasSubstr("in_tile")));
  const MatchResult r_wide_f32 =
      ExpectMatchBoth(wide_c16, g925, DataType::kFloat32);
  EXPECT_EQ(r_wide_f32.op_name, "mbconv_local_mem(c16->96->dw3x3->c16+skip)");
  EXPECT_THAT(r_wide_f32.code, HasSubstr("in_tile[4][18][18];"));
  EXPECT_THAT(r_wide_f32.code, HasSubstr("mid_tile[2][18][18];"));

  const BuiltMBConv f32_res = BuildMBConv({.h = 128,
                                           .w = 128,
                                           .c_in = 8,
                                           .c_mid = 32,
                                           .c_out = 8,
                                           .has_resize = true,
                                           .has_self_skip = true});
  EXPECT_EQ(ExpectMatchBoth(f32_res, g2_wm, DataType::kFloat32).op_name,
            "mbconv_local_mem(resize->c8->32->dw3x3->c8+skip)");

  // Bounds rejection on Mali.
  ExpectNoMatchBoth(BuildMBConv({.h = 64, .w = 64}), g2_wm);
  ExpectNoMatchBoth(BuildMBConv({.h = 128, .w = 128, .c_in = 36}), g2_wm);
  ExpectNoMatchBoth(BuildMBConv({.h = 128, .w = 128, .c_out = 20}), g2_wm);
  ExpectNoMatchBoth(BuildMBConv({.h = 128, .w = 128, .c_mid = 272}), g2_wm);
}

// ============================================================================
// Cross-API Isolation, Pattern Variants, and Rejection Cases
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, RejectsUnsupportedApisAndVendors) {
  const BuiltMBConv b = BuildMBConv({.h = 256, .w = 256});

  for (const GpuApi api : {GpuApi::kVulkan, GpuApi::kOpenGl, GpuApi::kWebGpu}) {
    GpuInfo mali = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
    mali.gpu_api = api;
    ExpectNoMatchBoth(b, mali);

    GpuInfo adreno =
        MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8);
    adreno.gpu_api = api;
    ExpectNoMatchBoth(b, adreno);
  }

  for (const GpuVendor vendor :
       {GpuVendor::kNvidia, GpuVendor::kIntel, GpuVendor::kAMD}) {
    GpuInfo gpu = MakeBaseOpenClGpuInfo();
    gpu.vendor = vendor;
    ExpectNoMatchBoth(b, gpu);
  }
}

TEST(MBConvLocalMemoryFuserMatcherTest, OptionalRelusAndCommutativeSelfSkip) {
  const GpuInfo g2 = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
  for (const bool r1 : {false, true}) {
    for (const bool r2 : {false, true}) {
      const BuiltMBConv b = BuildMBConv({.h = 256,
                                         .w = 256,
                                         .c_in = 8,
                                         .c_mid = 32,
                                         .c_out = 8,
                                         .has_relu1 = r1,
                                         .has_relu2 = r2,
                                         .has_self_skip = true,
                                         .reverse_self_add_order = r1 && !r2});
      ExpectMatchBoth(b, g2, DataType::kFloat16);
    }
  }
}

TEST(MBConvLocalMemoryFuserMatcherTest, RejectsInvalidAttributesAndTopology) {
  const GpuInfo g2 = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
  const GpuInfo a840 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno840, AdrenoInfo::Generation::kGen8);

  // Stride-2 DW rejected.
  ExpectNoMatchBoth(BuildMBConv({.dw_stride = 2}), g2);
  ExpectNoMatchBoth(BuildMBConv({.dw_stride = 2}), a840);
  // Asymmetric DW padding rejected.
  ExpectNoMatchBoth(BuildMBConv({.dw_pad = 1, .dw_pad_appended = 0}), g2);
  ExpectNoMatchBoth(BuildMBConv({.dw_pad = 1, .dw_pad_appended = 0}), a840);
  // Leaky ReLU rejected.
  ExpectNoMatchBoth(BuildMBConv({.relu1_alpha = 0.1f}), g2);
  ExpectNoMatchBoth(BuildMBConv({.relu2_alpha = 0.1f}), g2);
  // Non-1x1 pointwise convs rejected.
  ExpectNoMatchBoth(BuildMBConv({.conv1_k = 3}), g2);
  ExpectNoMatchBoth(BuildMBConv({.conv2_k = 3}), g2);
  // Batch > 1 rejected.
  ExpectNoMatchBoth(BuildMBConv({.batch = 2}), g2);
  // Unsupported data type rejected.
  ExpectNoMatchBoth(BuildMBConv({}), g2, DataType::kInt32);
  // Intermediate tensor fan-out / graph output rejected.
  ExpectNoMatchBoth(BuildMBConv({.external_use_on_dw_out = true}), g2);
  ExpectNoMatchBoth(BuildMBConv({.mark_c1_as_graph_output = true}), g2);
  // Already-consumed anchor or interior op rejected.
  const BuiltMBConv clean = BuildMBConv({});
  ExpectNoMatchBoth(clean, g2, DataType::kFloat16, {clean.anchor_op.g_id},
                    {clean.anchor_op.ir_id});
  ExpectNoMatchBoth(clean, g2, DataType::kFloat16, {clean.dw_op.g_id},
                    {clean.dw_op.ir_id});
}

TEST(MBConvLocalMemoryFuserMatcherTest, SupportsSpannedFloat32Weights) {
  auto to_spanned_conv = [](int ci, int co, absl::Span<float> w,
                            absl::Span<float> b) {
    Convolution2DAttributes attr;
    attr.padding.prepended = HW(0, 0);
    attr.padding.appended = HW(0, 0);
    attr.strides = HW(1, 1);
    attr.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> wt;
    wt.shape = OHWI(co, 1, 1, ci);
    wt.spanned_data = w;
    attr.weights = std::move(wt);
    attr.bias.shape = Linear(co);
    attr.bias.spanned_data = b;
    return attr;
  };
  auto run_spanned = [&](const GpuInfo& gpu_info, int h, int w, int ci, int cm,
                         int co, int dw_k, const std::string& expected_prefix) {
    std::vector<float> c1_w(cm * ci, 0.05f), c1_b(cm, 0.01f);
    std::vector<float> dw_w(dw_k * dw_k * cm, 0.03f), dw_b(cm, 0.02f);
    std::vector<float> c2_w(co * cm, 0.04f), c2_b(co, -0.01f);
    DepthwiseConvolution2DAttributes dw_attr;
    dw_attr.padding.prepended = HW(dw_k / 2, dw_k / 2);
    dw_attr.padding.appended = HW(dw_k / 2, dw_k / 2);
    dw_attr.strides = HW(1, 1);
    dw_attr.dilations = HW(1, 1);
    Tensor<OHWI, DataType::kFloat32> dwt;
    dwt.shape = OHWI(1, dw_k, dw_k, cm);
    dwt.spanned_data = absl::MakeSpan(dw_w);
    dw_attr.weights = std::move(dwt);
    dw_attr.bias.shape = Linear(cm);
    dw_attr.bias.spanned_data = absl::MakeSpan(dw_b);

    DualGraph dg;
    const DualTensor src = dg.AddInput(BHWC(1, h, w, ci));
    DualTensor c1, dw, c2;
    const DualOp anchor = dg.AddOp(
        OperationType::kConvolution2D,
        to_spanned_conv(ci, cm, absl::MakeSpan(c1_w), absl::MakeSpan(c1_b)),
        {src}, BHWC(1, h, w, cm), &c1);
    dg.AddOp(OperationType::kDepthwiseConvolution, dw_attr, {c1},
             BHWC(1, h, w, cm), &dw);
    dg.AddOp(
        OperationType::kConvolution2D,
        to_spanned_conv(cm, co, absl::MakeSpan(c2_w), absl::MakeSpan(c2_b)),
        {dw}, BHWC(1, h, w, co), &c2);
    dg.MarkOutput(c2);

    GpuModelBuilder gb = dg.MakeGraphBuilder(gpu_info, DataType::kFloat16);
    std::set<NodeId> consumed;
    ABSL_ASSERT_OK(TryMBConvLocalMemoryFuser(gpu_info, dg.graph(), anchor.g_id, {},
                                        &consumed, &gb));
    EXPECT_EQ(consumed.size(), 3);
    GpuModel model;
    ABSL_ASSERT_OK(gb.GetGpuModel({src.g_id}, {c2.g_id}, &model));
    ASSERT_EQ(model.nodes.size(), 1);
    EXPECT_THAT(model.nodes[0].name, StartsWith(expected_prefix));
  };

  const GpuInfo g2 = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
  const GpuInfo a830 =
      MakeAdrenoGpuInfo(AdrenoGpu::kAdreno830, AdrenoInfo::Generation::kGen8);
  const GpuInfo cxt = MakePowerVRGpuInfo(PowerVRGpu::kCXT);
  // Exercises PackSequentialMBConvWeights.
  run_spanned(g2, 128, 128, 8, 16, 4, 3, "mbconv_2x2_local(");
  // Exercises PackCompactMBConvWeights and AddPaddedBiasTensor.
  run_spanned(a830, 128, 128, 8, 16, 4, 3, "mbconv_s1_local(");
  // Exercises PackPowerVRCxtMBConvWeights and Pack4x4WeightBlock.
  run_spanned(cxt, 256, 256, 8, 16, 4, 3, "mbconv_s1_local(");
  // Exercises PackWaveMatrixBlock8x16 and AddPaddedBiasTensor.
  run_spanned(g2, 128, 128, 8, 32, 8, 5, "mbconv_wm_local(");
}

// ============================================================================
// End-to-End Selector Gating & Priority
// ============================================================================

TEST(MBConvLocalMemoryFuserMatcherTest, SelectorRespectsAllowSpecialHint) {
  const GpuInfo g2 = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
  const BuiltMBConv b =
      BuildMBConv({.h = 256, .w = 256, .c_in = 8, .c_mid = 32, .c_out = 3});

  for (const bool allow_special : {false, true}) {
    CreateGpuModelInfo info;
    info.precision = CalculationsPrecision::kF16;
    info.storage_type = TensorStorageType::kTexture2D;
    if (allow_special) {
      info.hints.Add(ModelHints::kAllowSpecialKernels);
    }

    GpuModel graph_gpu;
    ABSL_ASSERT_OK(GraphToGpuModel(b.dg.graph(), info, g2, &graph_gpu));
    EXPECT_EQ(HasMBConvLocalNode(graph_gpu), allow_special);

    GpuModel ir_gpu;
    ABSL_ASSERT_OK(ir::IrModelToGpuModel(b.dg.ir_model(), info, g2, &ir_gpu));
    EXPECT_EQ(HasMBConvLocalNode(ir_gpu), allow_special);
  }
}

TEST(MBConvLocalMemoryFuserMatcherTest,
     ResizeCommutedTakesPrecedenceOnMaliF16) {
  const GpuInfo g2 = MakeMaliGpuInfo(MaliGpu::kG2Pro, MaliInfo::Gen::kV6, true);
  const BuiltMBConv b = BuildMBConv({.h = 256,
                                     .w = 256,
                                     .c_in = 8,
                                     .c_mid = 48,
                                     .c_out = 8,
                                     .has_resize = true,
                                     .has_self_skip = true});
  CreateGpuModelInfo info;
  info.precision = CalculationsPrecision::kF16;
  info.storage_type = TensorStorageType::kTexture2D;
  info.hints.Add(ModelHints::kAllowSpecialKernels);

  GpuModel gpu_model;
  ABSL_ASSERT_OK(GraphToGpuModel(b.dg.graph(), info, g2, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_THAT(gpu_model.nodes[0].name, StartsWith("mbconv_commuted_res2x("));
}

}  // namespace
}  // namespace ml_drift
