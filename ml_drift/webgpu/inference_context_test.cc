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

#include "ml_drift/webgpu/inference_context.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/log/absl_check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/kernels/fully_connected.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/webgpu/environment.h"
#include "ml_drift/webgpu/spatial_tensor.h"
#include "ml_drift/webgpu/webgpu_headers.h"

namespace ml_drift::webgpu {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

class InferenceContextTest : public testing::Test {
 public:
  void SetUp() override {
    ABSL_CHECK_OK(env_.Initialize());
    ABSL_CHECK(env_.GetInfo().IsApiWebGpu());
  }

  GpuModelBuilder::TensorHandle InitOptionalModel() {
    CreateGpuModelInfo create_info{
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const DataType float_type = DataType::kFloat32;

    GpuModelBuilder model_builder(env_.GetInfo(), create_info.hints,
                                  create_info.precision,
                                  create_info.storage_type);

    GpuModelBuilder::TensorHandle in =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
    GpuModelBuilder::TensorHandle out =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);

    // Reset the output to zero.
    out = model_builder.Multiplication(in, 0);

    GpuModelBuilder::OptionalNodeContext context;
    GpuModelBuilder::TensorHandle tmp;

    // Add 42. (optional)
    context = model_builder.BeginOptionalNodes(13, out);
    tmp = model_builder.Add(out, 42);
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context), tmp));

    // Multiply 3. (optional)
    context = model_builder.BeginOptionalNodes(19, out);
    tmp = model_builder.Multiplication(out, 3);
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context), tmp));

    // Add 17. (optional)
    context = model_builder.BeginOptionalNodes(29, out);
    tmp = model_builder.Add(out, 17);
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context), tmp));

    // Add 5, (optional on both 30 and 31)
    context = model_builder.BeginOptionalNodes(30, out);
    auto context2 = model_builder.BeginOptionalNodes(31, out);
    tmp = model_builder.Add(out, 5);
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context), tmp));
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context2), tmp));

    GpuModel gpu_model;
    ABSL_CHECK_OK(model_builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                            std::vector<uint32_t>{out.id},
                                            &gpu_model));
    ABSL_CHECK_OK(context_.InitFromGpuModel(env_, create_info, &gpu_model));
    return out;
  }

  absl::StatusOr<GpuModelBuilder::TensorHandle> InitSubgraphModel() {
    CreateGpuModelInfo create_info{
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const DataType float_type = DataType::kFloat32;

    GpuModelBuilder model_builder(env_.GetInfo(), create_info.hints,
                                  create_info.precision,
                                  create_info.storage_type);

    GpuModelBuilder::TensorHandle in =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
    GpuModelBuilder::TensorHandle out =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);

    // Reset the output to zero.
    out = model_builder.Multiplication(in, 0);
    out = model_builder.Add(out, 2);

    // Subgraph for adding 2.
    {
      GpuModelBuilder subgraph_builder = model_builder.CreateBuilder();
      GpuModelBuilder::TensorHandle sub_in =
          subgraph_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
      auto sub_out = subgraph_builder.Add(sub_in, 2);
      ABSL_RETURN_IF_ERROR(model_builder.RegisterSubgraph(
          std::move(subgraph_builder), "a", {sub_in}, {sub_out}));
    }
    ABSL_ASSIGN_OR_RETURN(auto outs, model_builder.Subgraph("a", {out}));

    // Subgraph for multiplying by 5.
    {
      GpuModelBuilder subgraph_builder = model_builder.CreateBuilder();
      GpuModelBuilder::TensorHandle sub_in =
          subgraph_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
      auto sub_out = subgraph_builder.Multiplication(sub_in, 5);
      ABSL_RETURN_IF_ERROR(model_builder.RegisterSubgraph(
          std::move(subgraph_builder), "b", {sub_in}, {sub_out}));
    }
    ABSL_ASSIGN_OR_RETURN(outs, model_builder.Subgraph("b", outs));
    // Use each subgraph again.
    ABSL_ASSIGN_OR_RETURN(outs, model_builder.Subgraph("a", outs));
    ABSL_ASSIGN_OR_RETURN(outs, model_builder.Subgraph("b", outs));
    out = outs[0];

    GpuModel gpu_model;
    ABSL_CHECK_OK(model_builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                            std::vector<uint32_t>{out.id},
                                            &gpu_model));
    ABSL_CHECK_OK(context_.InitFromGpuModel(env_, create_info, &gpu_model));
    return out;
  }

  // Builds `out = in * 3 + 2` into `gpu_model` and returns the input and
  // output handles. The GpuModel is returned to the caller so that the same
  // graph can be used to initialize more than one InferenceContext.
  std::pair<GpuModelBuilder::TensorHandle, GpuModelBuilder::TensorHandle>
  BuildLinearModel(const CreateGpuModelInfo& create_info, GpuModel* gpu_model) {
    GpuModelBuilder model_builder(env_.GetInfo(), create_info.hints,
                                  create_info.precision,
                                  create_info.storage_type);

    GpuModelBuilder::TensorHandle in =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, DataType::kFloat32);
    GpuModelBuilder::TensorHandle out = model_builder.Multiplication(in, 3);
    out = model_builder.Add(out, 2);

    ABSL_CHECK_OK(model_builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                            std::vector<uint32_t>{out.id},
                                            gpu_model));
    return {in, out};
  }

  float GetModelResult(GpuModelBuilder::TensorHandle out) {
    return GetModelResult(context_, out);
  }

  float GetModelResult(InferenceContext& context,
                       GpuModelBuilder::TensorHandle out) {
    ABSL_CHECK_OK(context.AddToQueue(env_));

    SpatialTensor* tensor = context.GetTensor(out.id);
    ABSL_CHECK(tensor);

    TensorDescriptor desc;
    ABSL_CHECK_OK(tensor->ToDescriptor(env_.device(), &desc));

    TensorFloat32 cpu_tensor;
    desc.DownloadData(&cpu_tensor);

    return cpu_tensor.Get(0);
  }

 protected:
#ifdef __APPLE__
  Environment env_{wgpu::BackendType::Metal};
#else
  Environment env_{wgpu::BackendType::Vulkan};
#endif  // __APPLE__
  InferenceContext context_;
};

TEST_F(InferenceContextTest, OptionalNodes) {
  GpuModelBuilder::TensorHandle out = InitOptionalModel();

  // 0 = 0
  EXPECT_EQ(GetModelResult(out), 0);

  // 0 + 42 = 42
  context_.EnableOptionalNodes({13});
  EXPECT_EQ(GetModelResult(out), 42);

  // 0 * 3 = 0
  context_.EnableOptionalNodes({19});
  EXPECT_EQ(GetModelResult(out), 0);

  // 0 + 17 = 17
  context_.EnableOptionalNodes({29});
  EXPECT_EQ(GetModelResult(out), 17);

  // (0 + 42) * 3 = 126
  context_.EnableOptionalNodes({13, 19});
  EXPECT_EQ(GetModelResult(out), 126);

  // (0 + 42) + 17 = 59
  context_.EnableOptionalNodes({13, 29});
  EXPECT_EQ(GetModelResult(out), 59);

  // (0 * 3) + 17 = 17
  context_.EnableOptionalNodes({19, 29});
  EXPECT_EQ(GetModelResult(out), 17);

  // ((0 + 42) * 3 ) + 17 = 143
  context_.EnableOptionalNodes({13, 19, 29});
  EXPECT_EQ(GetModelResult(out), 143);

  // ((0 + 42) * 3 ) + 17 = 143
  context_.EnableOptionalNodes({13, 19, 29, 30});
  EXPECT_EQ(GetModelResult(out), 143);

  // ((0 + 42) * 3 ) + 17 = 143
  context_.EnableOptionalNodes({13, 19, 29, 31});
  EXPECT_EQ(GetModelResult(out), 143);

  // ((0 + 42) * 3 ) + 17 + 5 = 148
  context_.EnableOptionalNodes({13, 19, 29, 30, 31});
  EXPECT_EQ(GetModelResult(out), 148);
}

TEST_F(InferenceContextTest, Subgraph) {
  auto out_or = InitSubgraphModel();
  ABSL_ASSERT_OK(out_or);
  auto out = std::move(out_or.value());
  // (((2 + 2) * 5) + 2) * 5 = 20
  EXPECT_EQ(GetModelResult(out), 110);
}

TEST_F(InferenceContextTest, F16ModelWithF32PredefinedInput) {
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kTexture2D;

  const BHWC input_shape = BHWC(1, 32, 32, 4);
  const BHWC output_shape = BHWC(1, 32, 32, 16);
  Convolution2DAttributes conv_attr;
  auto& attr_weights =
      conv_attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
  GraphFloat32 graph;
  auto input = graph.NewValue();
  input->tensor.type = DataType::kFloat32;
  input->tensor.shape = input_shape;

  auto conv_node = graph.NewNode();
  conv_node->operation.type = ToString(OperationType::kConvolution2D);

  conv_attr.padding.prepended = HW(0, 0);
  conv_attr.padding.appended = HW(0, 0);
  conv_attr.strides = HW(1, 1);
  conv_attr.dilations = HW(1, 1);
  attr_weights.shape = OHWI(output_shape.c, 1, 1, input_shape.c);
  attr_weights.data.resize(attr_weights.shape.DimensionsProduct());
  for (int i = 0; i < attr_weights.shape.DimensionsProduct(); ++i) {
    attr_weights.data[i] = 1.0f;
  }
  conv_attr.bias.shape = Linear(output_shape.c);
  conv_attr.bias.data.resize(conv_attr.bias.shape.DimensionsProduct());
  for (int i = 0; i < conv_attr.bias.data.size(); ++i) {
    conv_attr.bias.data[i] = 0.0f;
  }
  conv_node->operation.attributes = conv_attr;
  graph.AddConsumer(conv_node->id, input->id);
  Value* conv_output = nullptr;
  ABSL_CHECK_OK(AddOutput(&graph, conv_node, &conv_output));
  conv_output->tensor.type = DataType::kFloat32;
  conv_output->tensor.shape = output_shape;

  create_info.predefined[input->id] = TensorDescriptor{
      DataType::kFloat32,
      TensorStorageType::kTexture2D,
      Layout::kHWC,
  };
  GpuModel gpu_model;
  ABSL_CHECK_OK(
      GraphToGpuModel(graph, create_info, env_.GetInfo(), &gpu_model));
  ABSL_CHECK_OK(context_.InitFromGpuModel(env_, create_info, &gpu_model));

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 32, 32, 4);
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct(), 1.0f);
  ABSL_CHECK_OK(context_.SetInputTensor(env_, input->id, src_tensor));
  ABSL_CHECK_OK(context_.AddToQueue(env_));
  TensorFloat32 dst_tensor;
  ABSL_CHECK_OK(context_.GetOutputTensor(env_, conv_output->id, &dst_tensor));

  EXPECT_EQ(dst_tensor.data[0], 4.0f);
}

// Serializing a model and restoring it must produce a context that computes
// exactly the same results. `RestoreDeserialized` installs the WGSL stored in
// the flatbuffer but rebuilds the host-side bindings from the current
// operation code, so this also guards against the two drifting apart.
TEST_F(InferenceContextTest, RestoreDeserializedMatchesOriginalContext) {
  CreateGpuModelInfo create_info = {
      .precision = CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  GpuModel gpu_model;
  auto [in, out] = BuildLinearModel(create_info, &gpu_model);

  std::vector<uint8_t> serialized_model;
  ABSL_ASSERT_OK(context_.InitFromGpuModel(env_, create_info, &gpu_model,
                                      &serialized_model));
  ASSERT_THAT(serialized_model, Not(IsEmpty()));

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, 1);
  src_tensor.data = {5.0f};

  // 5 * 3 + 2 = 17
  ABSL_ASSERT_OK(context_.SetInputTensor(env_, in.id, src_tensor));
  EXPECT_EQ(GetModelResult(context_, out), 17.0f);

  InferenceContext restored_context;
  ABSL_ASSERT_OK(restored_context.RestoreDeserialized(serialized_model, env_,
                                                 &create_info));
  ABSL_ASSERT_OK(restored_context.SetInputTensor(env_, in.id, src_tensor));
  EXPECT_EQ(GetModelResult(restored_context, out), 17.0f);
}

TEST_F(InferenceContextTest, ExternalMutableTensorReuseAndSwap) {
  CreateGpuModelInfo create_info = {
      .precision = CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  GpuModel gpu_model;
  auto [in, out] = BuildLinearModel(create_info, &gpu_model);

  TensorDescriptor tensor_desc = {
      DataType::kFloat32, TensorStorageType::kBuffer, Layout::kHWC};
  tensor_desc.SetBHWCShape(BHWC(1, 1, 1, 1));
  create_info.external_mutable_tensors[in.id] = tensor_desc;
  create_info.external_mutable_tensors[out.id] = tensor_desc;

  ABSL_ASSERT_OK(context_.InitFromGpuModel(env_, create_info, &gpu_model));

  auto make_tensor = [&](float val) {
    TensorFloat32 cpu_tensor;
    cpu_tensor.shape = BHWC(1, 1, 1, 1);
    cpu_tensor.data = {val};
    TensorDescriptor desc = tensor_desc;
    desc.UploadData(cpu_tensor);
    SpatialTensor gpu_tensor;
    ABSL_CHECK_OK(gpu_tensor.CreateFromDescriptor(env_.device(), desc));
    return gpu_tensor;
  };

  auto read_output = [&](const SpatialTensor& gpu_tensor) {
    TensorDescriptor desc;
    ABSL_CHECK_OK(gpu_tensor.ToDescriptor(env_.device(), &desc));
    TensorFloat32 cpu_tensor;
    desc.DownloadData(&cpu_tensor);
    return cpu_tensor.data[0];
  };

  SpatialTensor input_a = make_tensor(4.0f);
  SpatialTensor input_b = make_tensor(10.0f);
  SpatialTensor output_a = make_tensor(0.0f);
  SpatialTensor output_b = make_tensor(0.0f);

  // Initial bind of both input and output: 4 * 3 + 2 = 14.
  ABSL_ASSERT_OK(context_.SetTensor(in.id, &input_a));
  ABSL_ASSERT_OK(context_.SetTensor(out.id, &output_a));
  ABSL_ASSERT_OK(context_.Execute(env_));
  EXPECT_EQ(read_output(output_a), 14.0f);

  // Update input_a contents in-place without calling SetTensor (exercises
  // cached bind group fast path): 5 * 3 + 2 = 17.
  TensorFloat32 updated_cpu;
  updated_cpu.shape = BHWC(1, 1, 1, 1);
  updated_cpu.data = {5.0f};
  TensorDescriptor updated_desc = tensor_desc;
  updated_desc.UploadData(updated_cpu);
  ABSL_ASSERT_OK(input_a.UploadDescriptorData(env_.queue(), updated_desc));
  ABSL_ASSERT_OK(context_.Execute(env_));
  EXPECT_EQ(read_output(output_a), 17.0f);

  // Partial update: swap only input (node 0): 10 * 3 + 2 = 32.
  ABSL_ASSERT_OK(context_.SetTensor(in.id, &input_b));
  ABSL_ASSERT_OK(context_.Execute(env_));
  EXPECT_EQ(read_output(output_a), 32.0f);

  // Partial update: swap only output (node 1), keeping input_b cached: 32.
  ABSL_ASSERT_OK(context_.SetTensor(out.id, &output_b));
  ABSL_ASSERT_OK(context_.Execute(env_));
  EXPECT_EQ(read_output(output_b), 32.0f);
}

#ifndef __EMSCRIPTEN__
TEST_F(InferenceContextTest, SubgroupIdBlocklistedFallbackTest) {
  wgpu::InstanceDescriptor instance_desc = {};
  static const auto kTimedWaitAny = wgpu::InstanceFeatureName::TimedWaitAny;
  instance_desc.requiredFeatureCount = 1;
  instance_desc.requiredFeatures = &kTimedWaitAny;

  const char* blocklisted_features[] = {"subgroup_id"};
  wgpu::DawnWGSLBlocklist wgsl_blocklist;
  wgsl_blocklist.blocklistedFeatureCount = 1;
  wgsl_blocklist.blocklistedFeatures = blocklisted_features;

  std::vector<const char*> instance_toggles = {"allow_unsafe_apis"};
  wgpu::DawnTogglesDescriptor instance_toggles_desc;
  instance_toggles_desc.enabledToggles = instance_toggles.data();
  instance_toggles_desc.enabledToggleCount = instance_toggles.size();
  instance_toggles_desc.nextInChain = &wgsl_blocklist;
  instance_desc.nextInChain = &instance_toggles_desc;

  wgpu::Instance local_instance = wgpu::CreateInstance(&instance_desc);
  ASSERT_TRUE(local_instance);
  ASSERT_FALSE(local_instance.HasWGSLLanguageFeature(
      wgpu::WGSLLanguageFeatureName::SubgroupId));

  wgpu::RequestAdapterOptions adapter_options = {};
  adapter_options.powerPreference = wgpu::PowerPreference::HighPerformance;
#ifdef __APPLE__
  adapter_options.backendType = wgpu::BackendType::Metal;
#elif _WIN32
  adapter_options.backendType = wgpu::BackendType::D3D12;
#else
  adapter_options.backendType = wgpu::BackendType::Vulkan;
  std::vector<const char*> adapter_toggles = {"vulkan_enable_f16_on_nvidia"};
  wgpu::DawnTogglesDescriptor adapter_toggles_desc;
  adapter_toggles_desc.enabledToggles = adapter_toggles.data();
  adapter_toggles_desc.enabledToggleCount = adapter_toggles.size();
  adapter_options.nextInChain = &adapter_toggles_desc;
#endif

  struct AdapterResult {
    wgpu::RequestAdapterStatus status = wgpu::RequestAdapterStatus::Error;
    wgpu::Adapter adapter;
  } adapter_result;
  local_instance.RequestAdapter(
      &adapter_options, wgpu::CallbackMode::AllowSpontaneous,
      [](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter,
         wgpu::StringView, AdapterResult* out) {
        out->status = status;
        out->adapter = std::move(adapter);
      },
      &adapter_result);
  ASSERT_EQ(adapter_result.status, wgpu::RequestAdapterStatus::Success);
  wgpu::Adapter adapter = std::move(adapter_result.adapter);
  if (!adapter.HasFeature(wgpu::FeatureName::Subgroups)) {
    GTEST_SKIP() << "Adapter does not support subgroups";
  }

  std::vector<wgpu::FeatureName> features = {
      wgpu::FeatureName::Subgroups,
      wgpu::FeatureName::ImplicitDeviceSynchronization,
  };
  if (adapter.HasFeature(wgpu::FeatureName::ShaderF16)) {
    features.push_back(wgpu::FeatureName::ShaderF16);
  }
  wgpu::Limits adapter_limits;
  adapter.GetLimits(&adapter_limits);
  std::atomic<int> error_count{0};
  wgpu::DeviceDescriptor device_desc;
  device_desc.requiredFeatures = features.data();
  device_desc.requiredFeatureCount = features.size();
  device_desc.requiredLimits = &adapter_limits;
  device_desc.SetUncapturedErrorCallback(
      [](const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView,
         std::atomic<int>* count) {
        if (type != wgpu::ErrorType::NoError) {
          count->fetch_add(1, std::memory_order_relaxed);
        }
      },
      &error_count);
  wgpu::Device device = adapter.CreateDevice(&device_desc);
  ASSERT_TRUE(device);

  wgpu::AdapterInfo adapter_info;
  ASSERT_EQ(adapter.GetInfo(&adapter_info), wgpu::Status::Success);

  Environment local_env;
  local_env.RequestExtension("subgroups");
  local_env.RequestExtension("shader_f16");
  ABSL_ASSERT_OK(local_env.Initialize(device, adapter_info));
  EXPECT_TRUE(local_env.GetInfo().webgpu_info.supports_subgroups);
  EXPECT_FALSE(local_env.GetInfo().webgpu_info.supports_subgroup_id);

  // Run an INT4 FullyConnected graph end-to-end and verify fallback works
  // without shader compilation errors.
  {
    CreateGpuModelInfo create_info = {
        .precision = local_env.GetInfo().SupportsFP16()
                         ? CalculationsPrecision::kF32F16
                         : CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const DataType io_type = DeduceDataTypeFromPrecision(create_info.precision);
    const int src_ch = 512;
    const int dst_ch = 64;
    const int group_size = 32;
    GpuModelBuilder builder(local_env.GetInfo(), create_info.hints,
                            create_info.precision, create_info.storage_type);
    auto in = builder.AddTensor(BHWC(1, 1, 1, src_ch), io_type);
    FullyConnectedInt4Attributes attr;
    auto& weights = attr.weights.emplace<Tensor<OHWI, DataType::kInt8>>();
    weights.shape = OHWI(dst_ch, 1, 1, src_ch);
    weights.data.assign(weights.shape.DimensionsProduct(), 1);
    attr.scale.shape = OHWI(dst_ch, 1, 1, src_ch / group_size);
    attr.scale.data.assign(attr.scale.shape.DimensionsProduct(), 0.25f);
    attr.bias.shape = Linear(dst_ch);
    attr.bias.data.assign(dst_ch, 0.0f);
    auto out = builder.FullyConnected(in, attr);
    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                       std::vector<uint32_t>{out.id},
                                       &gpu_model));

    InferenceContext local_ctx;
    ABSL_ASSERT_OK(
        local_ctx.InitFromGpuModel(local_env, create_info, &gpu_model));
    TensorFloat32 src_tensor;
    src_tensor.shape = BHWC(1, 1, 1, src_ch);
    src_tensor.data.assign(src_ch, 1.0f);
    ABSL_ASSERT_OK(local_ctx.SetInputTensor(local_env, in.id, src_tensor));
    ABSL_ASSERT_OK(local_ctx.Execute(local_env));
    TensorFloat32 dst_tensor;
    ABSL_ASSERT_OK(local_ctx.GetOutputTensor(local_env, out.id, &dst_tensor));
    ASSERT_EQ(dst_tensor.data.size(), dst_ch);
    for (float v : dst_tensor.data) {
      EXPECT_NEAR(v, src_ch * 0.25f, 1e-2f);
    }
  }
  // Run 256-channel Softmax and verify probabilities sum to 1.0f.
  {
    CreateGpuModelInfo create_info = {
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const int ch = 256;
    GpuModelBuilder builder(local_env.GetInfo(), create_info.hints,
                            create_info.precision, create_info.storage_type);
    auto in = builder.AddTensor(BHWC(1, 1, 1, ch), DataType::kFloat32);
    auto out = builder.Softmax(in);
    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                       std::vector<uint32_t>{out.id},
                                       &gpu_model));

    InferenceContext local_ctx;
    ABSL_ASSERT_OK(
        local_ctx.InitFromGpuModel(local_env, create_info, &gpu_model));
    TensorFloat32 src_tensor;
    src_tensor.shape = BHWC(1, 1, 1, ch);
    src_tensor.data.resize(ch);
    for (int i = 0; i < ch; ++i) {
      src_tensor.data[i] = static_cast<float>(i % 17) * 0.1f;
    }
    ABSL_ASSERT_OK(local_ctx.SetInputTensor(local_env, in.id, src_tensor));
    ABSL_ASSERT_OK(local_ctx.Execute(local_env));
    TensorFloat32 dst_tensor;
    ABSL_ASSERT_OK(local_ctx.GetOutputTensor(local_env, out.id, &dst_tensor));
    ASSERT_EQ(dst_tensor.data.size(), ch);
    float prob_sum = 0.0f;
    for (float v : dst_tensor.data) {
      prob_sum += v;
    }
    EXPECT_NEAR(prob_sum, 1.0f, 1e-4f);
  }
  // Run 4096-channel RMSNormalization and verify constant-input output is ~1.0.
  {
    CreateGpuModelInfo create_info = {
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const int ch = 4096;
    GpuModelBuilder builder(local_env.GetInfo(), create_info.hints,
                            create_info.precision, create_info.storage_type);
    auto in = builder.AddTensor(BHWC(1, 1, 1, ch), DataType::kFloat32);
    auto out = builder.RMSNormalization(in, /*epsilon=*/1e-6f);
    GpuModel gpu_model;
    ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{in.id},
                                       std::vector<uint32_t>{out.id},
                                       &gpu_model));

    InferenceContext local_ctx;
    ABSL_ASSERT_OK(
        local_ctx.InitFromGpuModel(local_env, create_info, &gpu_model));
    TensorFloat32 src_tensor;
    src_tensor.shape = BHWC(1, 1, 1, ch);
    src_tensor.data.assign(ch, 2.0f);
    ABSL_ASSERT_OK(local_ctx.SetInputTensor(local_env, in.id, src_tensor));
    ABSL_ASSERT_OK(local_ctx.Execute(local_env));
    TensorFloat32 dst_tensor;
    ABSL_ASSERT_OK(local_ctx.GetOutputTensor(local_env, out.id, &dst_tensor));
    ASSERT_EQ(dst_tensor.data.size(), ch);
    for (float v : dst_tensor.data) {
      EXPECT_NEAR(v, 1.0f, 1e-4f);
    }
  }
  local_env.Tick();
  EXPECT_EQ(error_count.load(), 0);
}
#endif  // !__EMSCRIPTEN__

TEST_F(InferenceContextTest, UnsplitQuantizedFp16OverflowTest) {
  if (!env_.GetInfo().SupportsFP16()) {
    GTEST_SKIP() << "Device does not support FP16";
  }
  for (int which : {0, 1, 2}) {
    for (bool subgroup : {false, true}) {
      GpuInfo info = env_.GetInfo();
      if (!subgroup) {
        info.webgpu_info.supports_subgroup_id = false;
      }
      const int m = which == 2 ? 768 : 1536;
      const int k = which == 2 ? 4096 : 2048;
      CreateGpuModelInfo create_info = {
          .precision = CalculationsPrecision::kF16,
          .storage_type = TensorStorageType::kBuffer,
      };
      GpuModelBuilder builder(info, create_info.hints, create_info.precision,
                              create_info.storage_type);
      auto src = builder.AddTensor(BHWC(1, 1, 1, k), DataType::kFloat16);

      Tensor<OHWI, DataType::kInt8> weights_q;
      weights_q.shape = OHWI(m, 1, 1, k);
      weights_q.data.assign(weights_q.shape.DimensionsProduct(), 4);

      Tensor<OHWI, DataType::kFloat32> scales;
      scales.shape = OHWI(m, 1, 1, k / 32);
      scales.data.assign(scales.shape.DimensionsProduct(), 1.0f);

      GpuModelBuilder::Weights weights;
      weights.desc = builder.GetFullyConnectedInt4WeightsDesc(weights_q.shape);
      weights.shape = weights_q.shape;
      weights.weights = builder.AddConstantTensor(
          GetTensorDescriptorForWeightsLayout(weights_q, weights.desc));
      weights.scale_zp_shape = scales.shape;
      weights.scale = builder.AddConstantTensor(
          ScaleOrZeroPointToTensorDesc(info, scales, DataType::kFloat16));

      auto dst = builder.FullyConnectedInt4ExternalWeights(src, weights,
                                                           nullptr);
      GpuModel graph;
      ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{src.id},
                                         std::vector<uint32_t>{dst.id},
                                         &graph));
      ASSERT_EQ(graph.nodes.size(), 1);

      InferenceContext ctx;
      ABSL_ASSERT_OK(ctx.InitFromGpuModel(env_, create_info, &graph));

      TensorFloat32 inp;
      inp.shape = BHWC(1, 1, 1, k);
      inp.data.assign(k, 0.0f);
      if (which == 0) {
        // Within-subgroup overflow in kF16 reduction tree.
        std::fill_n(inp.data.begin(), 256, -32.0f);
        std::fill_n(inp.data.begin() + 256, 256, 64.0f);
        std::fill_n(inp.data.begin() + 512, 256, -32.0f);
      } else if (which == 1) {
        // Across-subgroup overflow in kF16 reduction tree.
        std::fill_n(inp.data.begin(), 512, 32.0f);
        std::fill_n(inp.data.begin() + 512, 512, -32.0f);
      } else {
        // Per-thread overflow across multiple groups in kF16 accumulator.
        std::fill_n(inp.data.begin(), 32, 256.0f);
        std::fill_n(inp.data.begin() + 32, 32, -256.0f);
        std::fill_n(inp.data.begin() + 2048, 16, 512.0f);
        std::fill_n(inp.data.begin() + 2064, 16, -512.0f);
      }

      ABSL_ASSERT_OK(ctx.SetInputTensor(env_, src.id, inp));
      ABSL_ASSERT_OK(ctx.Execute(env_));
      TensorFloat32 out;
      ABSL_ASSERT_OK(ctx.GetOutputTensor(env_, dst.id, &out));
      ASSERT_EQ(out.data.size(), m);
      EXPECT_THAT(out.data, ::testing::Each(0.0f));
    }
  }
}

TEST_F(InferenceContextTest, UnquantizedFp16OverflowTest) {
  if (!env_.GetInfo().SupportsFP16()) {
    GTEST_SKIP() << "Device does not support FP16";
  }
  for (int which : {0, 1, 2}) {
    for (bool subgroup : {false, true}) {
      GpuInfo info = env_.GetInfo();
      if (which == 2) {
        info.vendor = GpuVendor::kUnknown;
        info.webgpu_info.max_compute_invocations_per_workgroup = 1024;
        info.webgpu_info.max_compute_workgroup_storage_size = 32768;
      }
      if (!subgroup) {
        info.webgpu_info.supports_subgroup_id = false;
      }
      const int m = 1536;
      const int k = 2048;
      CreateGpuModelInfo create_info = {
          .precision = CalculationsPrecision::kF16,
          .storage_type = TensorStorageType::kBuffer,
      };
      GpuModelBuilder builder(info, create_info.hints, create_info.precision,
                              create_info.storage_type);
      auto src = builder.AddTensor(BHWC(1, 1, 1, k), DataType::kFloat16);

      FullyConnectedAttributes attr;
      attr.weights.shape = OHWI(m, 1, 1, k);
      attr.weights.data.assign(attr.weights.shape.DimensionsProduct(), 4.0f);
      auto dst = builder.FullyConnected(src, attr);

      GpuModel graph;
      ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{src.id},
                                         std::vector<uint32_t>{dst.id},
                                         &graph));
      ASSERT_EQ(graph.nodes.size(), 1);

      InferenceContext ctx;
      ABSL_ASSERT_OK(ctx.InitFromGpuModel(env_, create_info, &graph));

      TensorFloat32 inp;
      inp.shape = BHWC(1, 1, 1, k);
      inp.data.assign(k, 0.0f);
      if (which == 0) {
        // Within-subgroup overflow in kF16 reduction tree.
        for (int i = 0; i < k; i += 256) {
          std::fill_n(inp.data.begin() + i, 32, -32.0f);
          std::fill_n(inp.data.begin() + i + 32, 32, 64.0f);
          std::fill_n(inp.data.begin() + i + 64, 32, -32.0f);
        }
      } else if (which == 1) {
        // Across-subgroup overflow in kF16 reduction tree.
        for (int i = 0; i < k; i += 256) {
          std::fill_n(inp.data.begin() + i, 64, 32.0f);
          std::fill_n(inp.data.begin() + i + 64, 64, -32.0f);
        }
      } else {
        // Masked-vendor WebGPU workgroup overflow in kF16 reduction.
        std::fill_n(inp.data.begin(), 4, 2048.0f);
        std::fill_n(inp.data.begin() + 32, 4, -2048.0f);
        std::fill_n(inp.data.begin() + 128, 4, 2048.0f);
        std::fill_n(inp.data.begin() + 160, 4, -2048.0f);
      }

      ABSL_ASSERT_OK(ctx.SetInputTensor(env_, src.id, inp));
      ABSL_ASSERT_OK(ctx.Execute(env_));
      TensorFloat32 out;
      ABSL_ASSERT_OK(ctx.GetOutputTensor(env_, dst.id, &out));
      ASSERT_EQ(out.data.size(), m);
      EXPECT_THAT(out.data, ::testing::Each(0.0f));
    }
  }
}

TEST_F(InferenceContextTest, MaskedVendorWebGpuWorkGroupTest) {
  GpuInfo masked_info = env_.GetInfo();
  masked_info.vendor = GpuVendor::kUnknown;
  masked_info.webgpu_info.max_compute_invocations_per_workgroup = 1024;
  masked_info.webgpu_info.max_compute_workgroup_storage_size = 32768;

  CreateGpuModelInfo create_info = {
      .precision = masked_info.SupportsFP16() ? CalculationsPrecision::kF16
                                              : CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  const DataType io_type = DeduceDataTypeFromPrecision(create_info.precision);
  const int m = 1024;
  const int k = 2048;
  GpuModelBuilder builder(masked_info, create_info.hints, create_info.precision,
                          create_info.storage_type);
  auto src = builder.AddTensor(BHWC(1, 1, 1, k), io_type);

  Tensor<OHWI, DataType::kInt8> weights_q;
  weights_q.shape = OHWI(m, 1, 1, k);
  weights_q.data.assign(weights_q.shape.DimensionsProduct(), 2);

  Tensor<OHWI, DataType::kFloat32> scales;
  scales.shape = OHWI(m, 1, 1, k / 32);
  scales.data.assign(scales.shape.DimensionsProduct(), 0.25f);

  GpuModelBuilder::Weights weights;
  weights.desc = builder.GetFullyConnectedInt4WeightsDesc(weights_q.shape);
  weights.shape = weights_q.shape;
  weights.weights = builder.AddConstantTensor(
      GetTensorDescriptorForWeightsLayout(weights_q, weights.desc));
  weights.scale_zp_shape = scales.shape;
  weights.scale = builder.AddConstantTensor(
      ScaleOrZeroPointToTensorDesc(masked_info, scales, io_type));

  auto dst = builder.FullyConnectedInt4ExternalWeights(src, weights, nullptr);
  GpuModel graph;
  ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{src.id},
                                     std::vector<uint32_t>{dst.id}, &graph));
  ASSERT_EQ(graph.nodes.size(), 1);
  const int3 wg = graph.nodes[0].gpu_operation->work_group_size_;
  EXPECT_GE(wg.x, 4);
  EXPECT_EQ(wg.x * wg.y, 256);

  InferenceContext ctx;
  ABSL_ASSERT_OK(ctx.InitFromGpuModel(env_, create_info, &graph));
  TensorFloat32 inp;
  inp.shape = BHWC(1, 1, 1, k);
  inp.data.assign(k, 1.0f);
  ABSL_ASSERT_OK(ctx.SetInputTensor(env_, src.id, inp));
  ABSL_ASSERT_OK(ctx.Execute(env_));
  TensorFloat32 out;
  ABSL_ASSERT_OK(ctx.GetOutputTensor(env_, dst.id, &out));
  ASSERT_EQ(out.data.size(), m);
  for (float v : out.data) {
    EXPECT_NEAR(v, k * 2.0f * 0.25f, 1e-2f);
  }
}

TEST_F(InferenceContextTest, SplitKIntraSliceFp16OverflowTest) {
  if (!env_.GetInfo().SupportsFP16()) {
    GTEST_SKIP() << "Device does not support FP16";
  }
  auto run_case = [&](const GpuInfo& builder_info, int bit_count,
                      bool blocked) -> int {
    const int m = 1024;
    const int k = bit_count == 2 ? 32768 : 16384;
    CreateGpuModelInfo create_info = {
        .precision = CalculationsPrecision::kF16,
        .storage_type = TensorStorageType::kBuffer,
    };
    GpuModelBuilder builder(builder_info, create_info.hints,
                            create_info.precision, create_info.storage_type);
    auto src = builder.AddTensor(BHWC(1, 1, 1, k), DataType::kFloat16);

    Tensor<OHWI, DataType::kInt8> weights_q;
    weights_q.shape = OHWI(m, 1, 1, k);
    weights_q.data.assign(weights_q.shape.DimensionsProduct(),
                          bit_count == 8 ? 64 : (bit_count == 4 ? 4 : 1));

    Tensor<OHWI, DataType::kFloat32> scales;
    scales.shape = OHWI(m, 1, 1, blocked ? k / 32 : 1);
    scales.data.assign(scales.shape.DimensionsProduct(),
                       bit_count == 2 ? 4.0f : 1.0f);

    GpuModelBuilder::Weights weights;
    weights.desc =
        bit_count == 8 ? builder.GetFullyConnectedInt8WeightsDesc(
                             weights_q.shape)
        : bit_count == 4
            ? builder.GetFullyConnectedInt4WeightsDesc(weights_q.shape)
            : builder.GetFullyConnectedInt2WeightsDesc(weights_q.shape);
    weights.shape = weights_q.shape;
    weights.weights = builder.AddConstantTensor(
        GetTensorDescriptorForWeightsLayout(weights_q, weights.desc));
    weights.scale_zp_shape = scales.shape;
    weights.scale = builder.AddConstantTensor(
        ScaleOrZeroPointToTensorDesc(builder_info, scales, DataType::kFloat16));

    ExternalWeights ext_weights;
    ext_weights.desc = weights.desc;
    ext_weights.shape = weights.shape;
    ext_weights.scale_zp_shape = weights.scale_zp_shape;
    ext_weights.scale = &weights.scale->tensor_desc;
    const int expected_split_k = GetRecommendedFullyConnectedSplitK(
        builder_info, ext_weights, BHWC(1, 1, 1, m), src.tensor_desc);

    auto dst =
        bit_count == 8
            ? builder.FullyConnectedInt8ExternalWeights(src, weights, nullptr)
        : bit_count == 4
            ? builder.FullyConnectedInt4ExternalWeights(src, weights, nullptr)
            : builder.FullyConnectedInt2ExternalWeights(src, weights, nullptr);

    GpuModel graph;
    ABSL_EXPECT_OK(builder.GetGpuModel(std::vector<uint32_t>{src.id},
                                       std::vector<uint32_t>{dst.id}, &graph));
    EXPECT_EQ(graph.nodes.size(), expected_split_k > 1 ? 2 : 1);

    InferenceContext ctx;
    ABSL_EXPECT_OK(ctx.InitFromGpuModel(env_, create_info, &graph));

    TensorFloat32 inp;
    inp.shape = BHWC(1, 1, 1, k);
    inp.data.assign(k, 0.0f);
    // Each nonzero product is +/-16384. Four consecutive positive products in
    // one 4-channel slice sum to +65536 (> FP16 max 65504) before cancelling
    // with two negative pairs (-32768 each).
    const int spacing = blocked ? 4 : 1024;
    const float x = bit_count == 8 ? 256.0f : 4096.0f;
    std::fill_n(inp.data.begin(), 2, -x);
    std::fill_n(inp.data.begin() + spacing, 4, x);
    std::fill_n(inp.data.begin() + 2 * spacing, 2, -x);

    ABSL_EXPECT_OK(ctx.SetInputTensor(env_, src.id, inp));
    ABSL_EXPECT_OK(ctx.Execute(env_));
    TensorFloat32 out;
    ABSL_EXPECT_OK(ctx.GetOutputTensor(env_, dst.id, &out));
    EXPECT_EQ(out.data.size(), m);
    EXPECT_THAT(out.data, ::testing::Each(0.0f));
    return expected_split_k;
  };

  GpuInfo high_cu_info = env_.GetInfo();
  high_cu_info.vendor = GpuVendor::kNvidia;
  high_cu_info.nvidia_info.architecture = NvidiaArchitecture::kAmpere;
  high_cu_info.nvidia_info.gpu_type = NvidiaGpu::kRTX3080Ti;

  GpuInfo low_cu_info = env_.GetInfo();
  low_cu_info.vendor = GpuVendor::kNvidia;
  low_cu_info.nvidia_info.architecture = NvidiaArchitecture::kPascal;
  low_cu_info.nvidia_info.gpu_type = NvidiaGpu::kGTX1080Ti;

  for (int bit_count : {8, 4, 2}) {
    for (bool blocked : {true, false}) {
      const int expected_split_k = run_case(env_.GetInfo(), bit_count, blocked);
      if (expected_split_k == 1) {
        EXPECT_GT(run_case(high_cu_info, bit_count, blocked), 1);
      }
      run_case(low_cu_info, bit_count, blocked);
    }
  }
}

TEST_F(InferenceContextTest, FusedQuantizedFp16OverflowTest) {
  if (!env_.GetInfo().SupportsFP16()) {
    GTEST_SKIP() << "Device does not support FP16";
  }
  for (bool subgroup : {false, true}) {
    GpuInfo info = env_.GetInfo();
    if (!subgroup) {
      info.webgpu_info.supports_subgroup_id = false;
    }
    const int m = 768;
    const int k = 2048;
    CreateGpuModelInfo create_info = {
        .precision = CalculationsPrecision::kF16,
        .storage_type = TensorStorageType::kBuffer,
    };
    GpuModelBuilder builder(info, create_info.hints, create_info.precision,
                            create_info.storage_type);
    auto src = builder.AddTensor(BHWC(1, 1, 1, k), DataType::kFloat16);

    Tensor<OHWI, DataType::kInt8> weights_q;
    weights_q.shape = OHWI(m, 1, 1, k);
    weights_q.data.assign(weights_q.shape.DimensionsProduct(), 4);

    Tensor<OHWI, DataType::kFloat32> scales;
    scales.shape = OHWI(m, 1, 1, k / 32);
    scales.data.assign(scales.shape.DimensionsProduct(), 1.0f);

    GpuModelBuilder::Weights weights;
    weights.desc = builder.GetFullyConnectedInt4WeightsDesc(weights_q.shape);
    weights.shape = weights_q.shape;
    weights.weights = builder.AddConstantTensor(
        GetTensorDescriptorForWeightsLayout(weights_q, weights.desc));
    weights.scale_zp_shape = scales.shape;
    weights.scale = builder.AddConstantTensor(
        ScaleOrZeroPointToTensorDesc(info, scales, DataType::kFloat16));

    auto dst0 = builder.FullyConnectedInt4ExternalWeights(src, weights,
                                                          nullptr);
    auto dst1 = builder.FullyConnectedInt4ExternalWeights(src, weights,
                                                          nullptr);
    GpuModel graph;
    ABSL_ASSERT_OK(builder.GetGpuModel(std::vector<uint32_t>{src.id},
                                       std::vector<uint32_t>{dst0.id, dst1.id},
                                       &graph));
    ASSERT_EQ(graph.nodes.size(), 1);

    InferenceContext ctx;
    ABSL_ASSERT_OK(ctx.InitFromGpuModel(env_, create_info, &graph));

    TensorFloat32 inp;
    inp.shape = BHWC(1, 1, 1, k);
    inp.data.assign(k, 0.0f);
    std::fill_n(inp.data.begin(), 256, -32.0f);
    std::fill_n(inp.data.begin() + 256, 256, 64.0f);
    std::fill_n(inp.data.begin() + 512, 256, -32.0f);

    ABSL_ASSERT_OK(ctx.SetInputTensor(env_, src.id, inp));
    ABSL_ASSERT_OK(ctx.Execute(env_));

    TensorFloat32 out0, out1;
    ABSL_ASSERT_OK(ctx.GetOutputTensor(env_, dst0.id, &out0));
    ASSERT_EQ(out0.data.size(), m);
    EXPECT_THAT(out0.data, ::testing::Each(0.0f));

    ABSL_ASSERT_OK(ctx.GetOutputTensor(env_, dst1.id, &out1));
    ASSERT_EQ(out1.data.size(), m);
    EXPECT_THAT(out1.data, ::testing::Each(0.0f));
  }
}

}  // namespace
}  // namespace ml_drift::webgpu
