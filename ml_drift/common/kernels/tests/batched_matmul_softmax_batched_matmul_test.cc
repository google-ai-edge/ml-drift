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

#include <optional>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/kernels/tests/kernel_test.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_ref_ops.h"
#include "ml_drift/common/task/testing_util.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/util.h"

namespace ml_drift {

using ::testing::Combine;
using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;
using ::absl_testing::StatusIs;

namespace {

struct TestConfig {
  int batches = 2;
  int src_ch = 8;
  int interm_ch = 48;
  int dst_ch = 8;
  std::optional<int> ring_offset;
  std::optional<int> ring_window_size;
  std::optional<int> end_ch;
  bool post_proc = false;
  bool interm_scale = false;
};

// Packs `weights` to `layout` and registers them as external weights.
GpuModelBuilder::Weights AddPackedWeights(
    GpuModelBuilder& builder, const Tensor<OHWI, DataType::kFloat32>& weights,
    DataType data_type, WeightsLayout layout) {
  const WeightsDescription desc = {
      .type = data_type,
      .layout = layout,
      .output_group_size = DivideRoundUp(weights.shape.o, 4)};
  return CreateExternalWeights(
      builder.AddConstantTensor(
          std::move(GetTensorDescriptorsForWeightsLayout(weights, desc)[0])),
      desc, weights.shape);
}

absl::Status RunTest(TestExecutionEnvironment& env, DataType data_type,
                     TensorStorageType storage, const TestConfig& config) {
  constexpr float kPostProcMultiplier = 2.0f;
  const bool use_ring_buffer =
      config.ring_offset.has_value() || config.ring_window_size.has_value();
  const int window_size = config.ring_window_size.value_or(config.interm_ch);
  const int end_ch = config.end_ch.value_or(window_size);
  const int offset = config.ring_offset.value_or(0);

  const auto b = MakeSyntheticTensor(
      OHWI(config.interm_ch, config.batches, 1, config.src_ch));
  const auto c = MakeSyntheticTensor(
      OHWI(config.dst_ch, config.batches, 1, config.interm_ch));
  const TensorFloat32 scale =
      MakeSyntheticTensor(BHWC(1, config.batches, 1, window_size));

  // The reference uses the interm channels [0, end_ch) of the window.
  auto b_ref = MakeZeroTensor(OHWI(end_ch, config.batches, 1, config.src_ch));
  auto c_ref = MakeZeroTensor(OHWI(config.dst_ch, config.batches, 1, end_ch));
  for (int h = 0; h < config.batches; ++h) {
    for (int k = 0; k < end_ch; ++k) {
      const int stored_k = (k + offset) % config.interm_ch;
      for (int i = 0; i < config.src_ch; ++i) {
        b_ref.data[b_ref.shape.LinearIndex({k, h, 0, i})] =
            b.data[b.shape.LinearIndex({stored_k, h, 0, i})];
      }
      for (int o = 0; o < config.dst_ch; ++o) {
        c_ref.data[c_ref.shape.LinearIndex({o, h, 0, k})] =
            c.data[c.shape.LinearIndex({o, h, 0, stored_k})];
      }
    }
  }

  // With 4 and 32 are lowered to different sets of kernels, based on
  // GetRecommendedMaxTotalSpatialSize().
  for (const int rows : {4, 32}) {
    SCOPED_TRACE(::testing::Message() << "rows = " << rows);
    const TensorFloat32 src =
        MakeSyntheticTensor(BHWC(1, config.batches, rows, config.src_ch));
    TensorFloat32 interm =
        FullyConnectedRefDifferentWeightsForHeight(b_ref, src);
    if (config.post_proc) {
      interm = ElementwiseReference(interm, OperationType::kMul,
                                    kPostProcMultiplier);
    }
    interm = SoftmaxReference({.axis = Axis::kChannels}, interm);
    if (config.interm_scale) {
      interm = ElementwiseReference(interm, scale, OperationType::kMul);
    }
    const TensorFloat32 expected =
        FullyConnectedRefDifferentWeightsForHeight(c_ref, interm);

    GpuModelBuilder builder(env.GetGpuInfo(), {.storage = storage});
    const auto a_tensor = builder.AddTensor(src.shape, data_type);
    BatchedMatMulSoftmaxBatchedMatMulOptions options;
    if (use_ring_buffer || config.end_ch) {
      TensorInt32 params;
      params.shape = BHWC(1, 1, 1, 2);
      params.data = {offset, end_ch};
      TensorDescriptor params_desc(DataType::kInt32, TensorStorageType::kBuffer,
                                   Layout::kHWC);
      params_desc.UploadData(params);
      options.runtime_check_tensor =
          builder.AddConstantTensor(std::move(params_desc));
    }
    if (use_ring_buffer) {
      options.weights_ring_buffer =
          BatchedMatMulSoftmaxBatchedMatMulOptions::RingBuffer{
              .offset_index = 0, .window_size = window_size};
    }
    if (config.end_ch) {
      options.interm_end_ch_index = 1;
    }
    if (config.post_proc) {
      options.interm_post_proc = [&](GpuModelBuilder::TensorHandle interm) {
        return builder.Multiplication(interm, kPostProcMultiplier);
      };
    }
    if (config.interm_scale) {
      options.interm_scale = builder.AddConstantTensor(scale, data_type);
    }
    ABSL_ASSIGN_OR_RETURN(
        const auto dst,
        builder.BatchedMatMulSoftmaxBatchedMatMul(
            a_tensor,
            AddPackedWeights(builder, b, data_type,
                             WeightsLayout::kOSpatialIOGroupO4I4),
            AddPackedWeights(builder, c, data_type,
                             WeightsLayout::kOSpatialIOGroupI4O4),
            options));

    GpuModel gpu_model;
    ABSL_RETURN_IF_ERROR(
        builder.GetGpuModel({a_tensor.id}, {dst.id}, &gpu_model));
    TensorFloat32 result;
    ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(
        {src}, std::vector<TensorFloat32*>{&result}, &gpu_model));
    const float eps = GetEpsilon(data_type, env.GetGpuInfo()) *
                      (config.src_ch + config.interm_ch);
    EXPECT_THAT(result.data, Pointwise(FloatNear(eps), expected.data));
  }
  return absl::OkStatus();
}

}  // namespace

class BatchedMatMulSoftmaxBatchedMatMulTest : public DataTypeTest {
 protected:
  void SetUp() override {
    if (!exec_env->IsStorageSupported(storage(), data_type())) {
      GTEST_SKIP() << "Unsupported data type: " << ToString(data_type())
                   << " storage type: " << ToString(storage());
    }
  }
};

TEST_P(BatchedMatMulSoftmaxBatchedMatMulTest, NoOptions) {
  ABSL_ASSERT_OK(RunTest(*exec_env, data_type(), storage(), {}));
}

TEST_P(BatchedMatMulSoftmaxBatchedMatMulTest, RingBufferAndEndChannel) {
  // The window [53, 101) wraps around interm_ch (56), and only its first 32
  // channels are used. The end channel must be aligned for the convolutions.
  ABSL_ASSERT_OK(RunTest(*exec_env, data_type(), storage(),
                    {.interm_ch = 56,
                     .ring_offset = 53,
                     .ring_window_size = 48,
                     .end_ch = ConvRuntimeCheckDesc::kChannelsAlignment}));
}

TEST_P(BatchedMatMulSoftmaxBatchedMatMulTest, PostProcAndScale) {
  ABSL_ASSERT_OK(RunTest(*exec_env, data_type(), storage(),
                    {.post_proc = true, .interm_scale = true}));
}

INSTANTIATE_TEST_SUITE_P(
    Suite, BatchedMatMulSoftmaxBatchedMatMulTest,
    Combine(ValuesIn(GetFloatTypes()),
            ValuesIn(GetTensorStoragesTypesWithoutSingleTexture2D())),
    [](const TestParamInfo<BatchedMatMulSoftmaxBatchedMatMulTest::ParamType>&
           info) { return ToString(info.param); });

TEST(BatchedMatMulSoftmaxBatchedMatMulValidationTest, InvalidArguments) {
  constexpr int kBatches = 2;
  constexpr int kSrcCh = 8;
  constexpr int kIntermCh = 48;
  constexpr int kDstCh = 8;
  GpuModelBuilder builder(exec_env->GetGpuInfo(), GpuModelBuilderOptions());
  const auto a_tensor =
      builder.AddTensor(BHWC(1, kBatches, 4, kSrcCh), DataType::kFloat32);
  const GpuModelBuilder::Weights b_weights = {
      .desc = {.type = DataType::kFloat32},
      .shape = OHWI(kIntermCh, kBatches, 1, kSrcCh)};
  const GpuModelBuilder::Weights c_weights = {
      .desc = {.type = DataType::kFloat32},
      .shape = OHWI(kDstCh, kBatches, 1, kIntermCh)};

  GpuModelBuilder::Weights mismatched_c_weights = c_weights;
  mismatched_c_weights.shape.i = kIntermCh / 2;
  EXPECT_THAT(builder.BatchedMatMulSoftmaxBatchedMatMul(a_tensor, b_weights,
                                                        mismatched_c_weights),
              StatusIs(absl::StatusCode::kInvalidArgument));

  GpuModelBuilder::Weights uint8_b_weights_without_scale = b_weights;
  uint8_b_weights_without_scale.desc.type = DataType::kUint8;
  EXPECT_THAT(builder.BatchedMatMulSoftmaxBatchedMatMul(
                  a_tensor, uint8_b_weights_without_scale, c_weights),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // interm_end_ch_index without runtime_check_tensor.
  BatchedMatMulSoftmaxBatchedMatMulOptions options;
  options.interm_end_ch_index = 0;
  EXPECT_THAT(builder.BatchedMatMulSoftmaxBatchedMatMul(a_tensor, b_weights,
                                                        c_weights, options),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Ring buffer window larger than the stored channels.
  options.runtime_check_tensor =
      builder.AddTensor(BHWC(1, 1, 1, 1), DataType::kInt32);
  options.weights_ring_buffer =
      BatchedMatMulSoftmaxBatchedMatMulOptions::RingBuffer{
          .offset_index = 0, .window_size = kIntermCh + 1};
  EXPECT_THAT(builder.BatchedMatMulSoftmaxBatchedMatMul(a_tensor, b_weights,
                                                        c_weights, options),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace ml_drift
