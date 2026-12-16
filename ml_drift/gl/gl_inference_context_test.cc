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

#include "ml_drift/gl/gl_inference_context.h"

#include <cstdint>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_util.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/gl/portable_gl31.h"
#include "ml_drift/gl/testing/gl_test.h"

namespace ml_drift {
namespace gl {

class GlInferenceContextTestPeer {
 public:
  using ExecutionHints = GlInferenceContext::ExecutionHints;

  static ExecutionHints InitHints(const GpuInfo& gpu_info) {
    ExecutionHints hints;
    hints.Init(gpu_info);
    return hints;
  }

  static const ExecutionHints& GetHints(const GlInferenceContext& context) {
    return context.execution_hints_;
  }
};

namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;

TEST(GlInferenceContextExecutionHintsTest, MaliMidgard) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kMali;
  gpu_info.mali_info.generation = MaliInfo::Gen::kMidgardV3;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_TRUE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 24);
  EXPECT_TRUE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, MaliBifrost) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kMali;
  gpu_info.mali_info.generation = MaliInfo::Gen::kBifrostV2;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_TRUE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 24);
  EXPECT_TRUE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, MaliOtherGeneration) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kMali;
  gpu_info.mali_info.generation = MaliInfo::Gen::kValhallV1;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_TRUE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 24);
  EXPECT_FALSE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, PowerVR) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kPowerVR;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_FALSE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 1);
  EXPECT_FALSE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, AdrenoGen5OrEarlier) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kQualcomm;
  gpu_info.adreno_info.generation = AdrenoInfo::Generation::kGen5;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_TRUE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 1);
  EXPECT_FALSE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, AdrenoGen6) {
  GpuInfo gpu_info;
  gpu_info.vendor = GpuVendor::kQualcomm;
  gpu_info.adreno_info.generation = AdrenoInfo::Generation::kGen6;

  const GlInferenceContextTestPeer::ExecutionHints hints =
      GlInferenceContextTestPeer::InitHints(gpu_info);
  EXPECT_TRUE(hints.need_flush);
  EXPECT_TRUE(hints.flush_periodically);
  EXPECT_EQ(hints.flush_period, 16);
  EXPECT_FALSE(hints.add_texture_fetch_barrier_for_buffer);
}

TEST(GlInferenceContextExecutionHintsTest, UnaffectedGpus) {
  GpuInfo adreno_gen7;
  adreno_gen7.vendor = GpuVendor::kQualcomm;
  adreno_gen7.adreno_info.generation = AdrenoInfo::Generation::kGen7;

  GpuInfo nvidia;
  nvidia.vendor = GpuVendor::kNvidia;

  for (const GpuInfo& gpu_info : {adreno_gen7, nvidia}) {
    const GlInferenceContextTestPeer::ExecutionHints hints =
        GlInferenceContextTestPeer::InitHints(gpu_info);
    EXPECT_FALSE(hints.need_flush);
    EXPECT_FALSE(hints.flush_periodically);
    EXPECT_EQ(hints.flush_period, 1);
    EXPECT_FALSE(hints.add_texture_fetch_barrier_for_buffer);
  }
}

using GlInferenceContextTest = OpenGlOperationTest;

TEST_F(GlInferenceContextTest, RestoreDeserializedRoundTrip) {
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

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModel gpu_model;
  ABSL_ASSERT_OK(
      GraphToGpuModel(graph, create_info, exec_env_.GetGpuInfo(), &gpu_model));

  GlInferenceContext context;
  std::vector<uint8_t> serialized_model;
  ABSL_ASSERT_OK(context.InitFromGpuModel(create_info, &gpu_model,
                                     &serialized_model));
  ASSERT_FALSE(serialized_model.empty());

  GlInferenceContext deserialized_context;
  ABSL_ASSERT_OK(deserialized_context.RestoreDeserialized(serialized_model));

  const GlInferenceContextTestPeer::ExecutionHints& orig_hints =
      GlInferenceContextTestPeer::GetHints(context);
  const GlInferenceContextTestPeer::ExecutionHints& restored_hints =
      GlInferenceContextTestPeer::GetHints(deserialized_context);
  EXPECT_EQ(restored_hints.need_flush, orig_hints.need_flush);
  EXPECT_EQ(restored_hints.flush_periodically, orig_hints.flush_periodically);
  EXPECT_EQ(restored_hints.flush_period, orig_hints.flush_period);
  EXPECT_EQ(restored_hints.add_texture_fetch_barrier_for_buffer,
            orig_hints.add_texture_fetch_barrier_for_buffer);

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 2, 2, 1);
  src_tensor.data = {1.0f, 2.0f, 3.0f, 4.0f};
  ABSL_ASSERT_OK(deserialized_context.SetInputTensor(input->id, src_tensor));
  ABSL_ASSERT_OK(deserialized_context.AddToQueue());
  glFlush();
  glFinish();

  TensorFloat32 dst_tensor;
  ABSL_ASSERT_OK(deserialized_context.GetOutputTensor(output->id, &dst_tensor));
  EXPECT_THAT(dst_tensor.data,
              Pointwise(FloatNear(1e-5f), {2.0f, 3.0f, 4.0f, 5.0f}));
}

}  // namespace
}  // namespace gl
}  // namespace ml_drift
