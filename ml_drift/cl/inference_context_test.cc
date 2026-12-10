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

#include "ml_drift/cl/inference_context.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "flatbuffers/table.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/log/absl_check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/numbers.h"
#include "ml_drift/cl/cl_operation.h"
#include "ml_drift/cl/cl_test.h"
#include "ml_drift/cl/serialization_generated.h"
#include "ml_drift/cl/tensor.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"

namespace ml_drift::cl {
namespace {

class InferenceContextTest : public OpenCLTest {
 public:
  void SetUp() override { OpenCLTest::SetUp(); }

  GpuModelBuilder::TensorHandle InitOptionalModel() {
    CreateGpuModelInfo create_info{
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const DataType float_type = DataType::kFloat32;

    GpuModelBuilder model_builder(env_.GetDevicePtr()->GetInfo(),
                                  create_info.hints, create_info.precision,
                                  create_info.storage_type);

    GpuModelBuilder::TensorHandle in =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
    GpuModelBuilder::TensorHandle out =
        model_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);

    // Reset the output to zero.
    out = model_builder.Multiplication(in, 0.0f);

    GpuModelBuilder::OptionalNodeContext context;
    GpuModelBuilder::TensorHandle tmp;

    // Add 42. (optional)
    context = model_builder.BeginOptionalNodes(13, out);
    tmp = model_builder.Add(out, 42);
    ABSL_CHECK_OK(model_builder.EndOptionalNodes(std::move(context), tmp));

    // Multiply 3. (optional)
    context = model_builder.BeginOptionalNodes(19, out);
    tmp = model_builder.Multiplication(out, 3.0f);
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
    ABSL_CHECK_OK(model_builder.GetGpuModel(std::vector<ValueId>{in.id},
                                            std::vector<ValueId>{out.id},
                                            &gpu_model));
    ABSL_CHECK_OK(
        context_.InitFromGpuModel(create_info, &gpu_model, &env_, nullptr));
    return out;
  }

  absl::StatusOr<GpuModelBuilder::TensorHandle> InitSubgraphModel() {
    CreateGpuModelInfo create_info{
        .precision = CalculationsPrecision::kF32,
        .storage_type = TensorStorageType::kBuffer,
    };
    const DataType float_type = DataType::kFloat32;

    GpuModelBuilder model_builder(env_.GetDevicePtr()->GetInfo(),
                                  create_info.hints, create_info.precision,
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
    out = outs[0];

    // Subgraph for multiplying by 5.
    {
      GpuModelBuilder subgraph_builder = model_builder.CreateBuilder();
      GpuModelBuilder::TensorHandle sub_in =
          subgraph_builder.AddTensor(BHWC{1, 1, 1, 1}, float_type);
      auto sub_out = subgraph_builder.Multiplication(sub_in, 5);
      ABSL_RETURN_IF_ERROR(model_builder.RegisterSubgraph(
          std::move(subgraph_builder), "b", {sub_in}, {sub_out}));
    }
    ABSL_ASSIGN_OR_RETURN(outs, model_builder.Subgraph("b", {out}));
    out = outs[0];

    GpuModel gpu_model;
    ABSL_CHECK_OK(model_builder.GetGpuModel(std::vector<ValueId>{in.id},
                                            std::vector<ValueId>{out.id},
                                            &gpu_model));
    ABSL_CHECK_OK(
        context_.InitFromGpuModel(create_info, &gpu_model, &env_, nullptr));
    return out;
  }

  float GetModelResult(GpuModelBuilder::TensorHandle out) {
    ABSL_CHECK_OK(context_.AddToQueue(env_.queue()));
    ABSL_CHECK_OK(env_.queue()->WaitForCompletion());

    Tensor* tensor = context_.GetTensor(out.id);
    ABSL_CHECK(tensor);

    TensorDescriptor desc;
    ABSL_CHECK_OK(tensor->ToDescriptor(&desc, env_.queue()));
    ABSL_CHECK_OK(env_.queue()->WaitForCompletion());

    TensorFloat32 cpu_tensor;
    desc.DownloadData(&cpu_tensor);

    return cpu_tensor.Get(0);
  }

 protected:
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
  // (2 + 2) * 4 = 20
  EXPECT_EQ(GetModelResult(out), 20);
}

TEST_F(InferenceContextTest, GraphToInferenceContextPopulatesSerializedModel) {
  GraphFloat32 graph;
  Value* input = graph.NewValue();
  input->tensor.type = DataType::kFloat32;
  input->tensor.shape = BHWC(1, 2, 2, 1);
  Value* output = graph.NewValue();
  output->tensor.type = DataType::kFloat32;
  output->tensor.shape = BHWC(1, 2, 2, 1);
  Node* add_node = graph.NewNode();
  add_node->operation.type = ToString(OperationType::kAdd);
  add_node->operation.attributes = ElementwiseAttributes{.param = 1.0f};
  graph.AddConsumer(add_node->id, input->id);
  graph.SetProducer(add_node->id, output->id);

  CreateGpuModelInfo create_info{
      .precision = CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  InferenceContext weights_prep_context;
  std::vector<uint8_t> serialized_model;
  ABSL_ASSERT_OK(GraphToInferenceContext(env_.GetDevicePtr()->GetInfo(), graph,
                                    &env_, create_info, &context_,
                                    &weights_prep_context, &serialized_model));
  EXPECT_FALSE(serialized_model.empty());

  InferenceContext deserialized_context;
  EXPECT_NE(deserialized_context.GetGpuInfo().vendor,
            env_.GetDevicePtr()->GetInfo().vendor);
  ABSL_EXPECT_OK(deserialized_context.RestoreDeserialized(serialized_model, &env_));
  EXPECT_EQ(deserialized_context.GetGpuInfo().vendor,
            env_.GetDevicePtr()->GetInfo().vendor);
}


// A FullyConnected with 64 inputs and outputs, built for `gpu_info` (whose
// work-group limit FullyConnected writes into its kernel), and its CPU result.
constexpr int kFcChannels = 64;

float FcInput(int i) { return ((i % 7) - 3) * 0.25f; }
float FcWeight(int o, int i) { return (((o * 31 + i * 17) % 13) - 6) * 0.0625f; }
float FcBias(int o) { return (o % 5) * 0.5f; }

struct FcModel {
  GpuModel gpu_model;
  ValueId in;
  ValueId out;
  std::string node_name;
};

FcModel BuildFullyConnected(const GpuInfo& gpu_info) {
  const CreateGpuModelInfo create_info{
      .precision = CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  GpuModelBuilder builder(gpu_info, create_info.hints, create_info.precision,
                          create_info.storage_type);
  GpuModelBuilder::TensorHandle in =
      builder.AddTensor(BHWC{1, 1, 1, kFcChannels}, DataType::kFloat32);
  FullyConnectedAttributes attr;
  attr.weights.shape = OHWI(kFcChannels, 1, 1, kFcChannels);
  attr.weights.data.resize(kFcChannels * kFcChannels);
  for (int o = 0; o < kFcChannels; ++o) {
    for (int i = 0; i < kFcChannels; ++i) {
      attr.weights.data[o * kFcChannels + i] = FcWeight(o, i);
    }
  }
  attr.bias.shape = Linear(kFcChannels);
  attr.bias.data.resize(kFcChannels);
  for (int o = 0; o < kFcChannels; ++o) attr.bias.data[o] = FcBias(o);
  GpuModelBuilder::TensorHandle out = builder.FullyConnected(in, attr);
  FcModel model;
  ABSL_CHECK_OK(builder.GetGpuModel(std::vector<ValueId>{in.id},
                                    std::vector<ValueId>{out.id},
                                    &model.gpu_model));
  model.in = in.id;
  model.out = out.id;
  ABSL_CHECK_EQ(model.gpu_model.nodes.size(), 1);
  model.node_name = model.gpu_model.nodes[0].name;
  return model;
}

std::vector<float> FcReference() {
  std::vector<float> result(kFcChannels);
  for (int o = 0; o < kFcChannels; ++o) {
    float sum = FcBias(o);
    for (int i = 0; i < kFcChannels; ++i) sum += FcWeight(o, i) * FcInput(i);
    result[o] = sum;
  }
  return result;
}

const CreateGpuModelInfo& FcCreateInfo() {
  static const CreateGpuModelInfo* info = new CreateGpuModelInfo{
      .precision = CalculationsPrecision::kF32,
      .storage_type = TensorStorageType::kBuffer,
  };
  return *info;
}

int3 TotalWorkGroup(const FcModel& model) {
  return model.gpu_model.nodes[0].gpu_operation->work_group_size_;
}

std::optional<int> WorkGroupLimit(const absl::Status& status) {
  const auto payload = status.GetPayload(kKernelWorkGroupLimitPayload);
  int limit = 0;
  if (!payload.has_value() || !absl::SimpleAtoi(std::string(*payload), &limit)) {
    return std::nullopt;
  }
  return limit;
}

std::optional<std::string> NodeName(const absl::Status& status) {
  const auto payload = status.GetPayload(kNodeNamePayload);
  if (!payload.has_value()) return std::nullopt;
  return std::string(*payload);
}

class WorkGroupLimitTest : public OpenCLTest {
 protected:
  GpuInfo DeviceInfo() { return env_.GetDevicePtr()->GetInfo(); }

  // Runs `context` on FcInput and returns its output.
  std::vector<float> Run(InferenceContext& context, const FcModel& model) {
    Tensor* input = context.GetTensor(model.in);
    ABSL_CHECK(input);
    TensorDescriptor input_desc;
    ABSL_CHECK_OK(input->ToDescriptor(&input_desc, env_.queue()));
    TensorFloat32 input_data;
    input_data.shape = BHWC(1, 1, 1, kFcChannels);
    input_data.data.resize(kFcChannels);
    for (int i = 0; i < kFcChannels; ++i) input_data.data[i] = FcInput(i);
    input_desc.UploadData(input_data);
    ABSL_CHECK_OK(input->UploadDescriptorData(input_desc, env_.queue()));
    ABSL_CHECK_OK(context.AddToQueue(env_.queue()));
    ABSL_CHECK_OK(env_.queue()->WaitForCompletion());
    Tensor* output = context.GetTensor(model.out);
    ABSL_CHECK(output);
    TensorDescriptor output_desc;
    ABSL_CHECK_OK(output->ToDescriptor(&output_desc, env_.queue()));
    ABSL_CHECK_OK(env_.queue()->WaitForCompletion());
    TensorFloat32 output_data;
    output_desc.DownloadData(&output_data);
    return output_data.data;
  }

  void ExpectReference(const std::vector<float>& output) {
    const std::vector<float> reference = FcReference();
    ASSERT_EQ(output.size(), reference.size());
    for (int o = 0; o < kFcChannels; ++o) {
      EXPECT_NEAR(output[o], reference[o], 1e-4f) << "output " << o;
    }
  }

  // A work group larger than any kernel on this device can allow.
  int3 OversizedWorkGroup() {
    return int3(2 * DeviceInfo().GetMaxWorkGroupTotalSize(), 1, 1);
  }
};

TEST_F(WorkGroupLimitTest, TuneRefusesWorkGroupAboveKernelLimit) {
  FcModel model = BuildFullyConnected(DeviceInfo());
  model.gpu_model.nodes[0].gpu_operation->work_group_size_ =
      OversizedWorkGroup();
  InferenceContext context;
  const absl::Status status = context.InitFromGpuModel(
      FcCreateInfo(), &model.gpu_model, &env_, nullptr);
  EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition) << status;
  EXPECT_THAT(std::string(status.message()),
              testing::StartsWith("'" + model.node_name + "': "));
  EXPECT_EQ(NodeName(status), model.node_name);
  const std::optional<int> limit = WorkGroupLimit(status);
  ASSERT_TRUE(limit.has_value()) << status;
  EXPECT_GT(*limit, 0);
  EXPECT_LE(*limit, DeviceInfo().GetMaxWorkGroupTotalSize());

  // Built again with the device limit lowered to the reported one, as a
  // caller retries: created, and the same result.
  GpuInfo lowered = DeviceInfo();
  lowered.opencl_info.max_work_group_total_size = *limit;
  FcModel retry = BuildFullyConnected(lowered);
  const int3 wg = TotalWorkGroup(retry);
  EXPECT_LE(wg.x * wg.y * wg.z, *limit);
  InferenceContext retry_context;
  ASSERT_TRUE(retry_context
                  .InitFromGpuModel(FcCreateInfo(), &retry.gpu_model, &env_,
                                    nullptr)
                  .ok());
  ExpectReference(Run(retry_context, retry));
}

TEST_F(WorkGroupLimitTest, RestoreRefusesStoredWorkGroupAboveKernelLimit) {
  FcModel model = BuildFullyConnected(DeviceInfo());
  InferenceContext context;
  std::vector<uint8_t> serialized;
  ASSERT_TRUE(context
                  .InitFromGpuModel(FcCreateInfo(), &model.gpu_model, &env_,
                                    &serialized)
                  .ok());
  ExpectReference(Run(context, model));

  // The stored entry as it is restores and computes the same.
  {
    InferenceContext restored;
    ASSERT_TRUE(restored.RestoreDeserialized(serialized, &env_).ok());
    ExpectReference(Run(restored, model));
  }

  // A stored work group above the kernel's limit (an entry written with a
  // higher limit) is refused at restore, not at the first dispatch.
  // The schema is generated without --gen-mutable: write the stored Int3
  // fields in place through the table they live in.
  const auto* work_groups =
      data::GetInferenceContext(serialized.data())
          ->tuned_work_group_sizes_per_node();
  ASSERT_EQ(work_groups->size(), 1);
  auto* stored = const_cast<flatbuffers::Table*>(
      reinterpret_cast<const flatbuffers::Table*>(work_groups->Get(0)));
  const int3 oversized = OversizedWorkGroup();
  ASSERT_TRUE(stored->SetField<int32_t>(::ml_drift::data::Int3::VT_X, oversized.x, 0));
  ASSERT_TRUE(stored->SetField<int32_t>(::ml_drift::data::Int3::VT_Y, oversized.y, 0));
  ASSERT_TRUE(stored->SetField<int32_t>(::ml_drift::data::Int3::VT_Z, oversized.z, 0));
  InferenceContext restored;
  const absl::Status status = restored.RestoreDeserialized(serialized, &env_);
  EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition) << status;
  EXPECT_THAT(std::string(status.message()),
              testing::StartsWith("'" + model.node_name + "': "));
  EXPECT_EQ(NodeName(status), model.node_name);
  const std::optional<int> limit = WorkGroupLimit(status);
  ASSERT_TRUE(limit.has_value()) << status;
  EXPECT_GT(*limit, 0);
  EXPECT_LE(*limit, DeviceInfo().GetMaxWorkGroupTotalSize());
}

TEST_F(WorkGroupLimitTest, FullyConnectedWithinLoweredLimitMatchesReference) {
  for (const int limit : {32, 48, 64}) {
    SCOPED_TRACE(limit);
    GpuInfo lowered = DeviceInfo();
    lowered.opencl_info.max_work_group_total_size = limit;
    FcModel model = BuildFullyConnected(lowered);
    const int3 wg = TotalWorkGroup(model);
    EXPECT_LE(wg.x * wg.y * wg.z, limit) << wg.x << "x" << wg.y << "x" << wg.z;
    InferenceContext context;
    ASSERT_TRUE(context
                    .InitFromGpuModel(FcCreateInfo(), &model.gpu_model, &env_,
                                      nullptr)
                    .ok());
    ExpectReference(Run(context, model));
  }
}

}  // namespace
}  // namespace ml_drift::cl
