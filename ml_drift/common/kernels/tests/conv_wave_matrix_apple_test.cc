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

#include "ml_drift/common/kernels/conv_wave_matrix_apple.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/kernels/tests/conv_wave_matrix_apple_test_util.h"
#include "ml_drift/common/kernels/tests/kernel_test.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_util.h"

namespace ml_drift {
namespace {

using ::testing::Test;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;
using ::testing::WithParamInterface;

class ConvWaveMatrixAppleTest : public Test,
                                public WithParamInterface<TensorStorageType> {
 public:
  void SetUp() override {
    const TensorDescriptor fp16_desc{DataType::kFloat16, GetParam(),
                                     Layout::kHWC};
    if (!SupportsConvWaveMatrixApple(exec_env->GetGpuInfo(), fp16_desc,
                                     fp16_desc, CalculationsPrecision::kF16)) {
      GTEST_SKIP() << "ConvWaveMatrixApple is not supported on this device.";
    }
  }
};

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixApple1x1BigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixApple1x1BigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixApple1x1BatchTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixApple1x1BatchTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleBigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleBigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleBatchTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleBatchTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWeightsBigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWeightsBigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalBatchedWeightsBigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleExternalBatchedWeightsBigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWeightsSoftmaxTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleExternalWeightsSoftmaxTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixApplePackedGroupsTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixApplePackedGroupsTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleRuntimeSrcEndChannelsTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleRuntimeSrcEndChannelsTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleRuntimeDstEndChannelsTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleRuntimeDstEndChannelsTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleLargeBarrierTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleLargeBarrierTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8BigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8BigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8BatchTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8BatchTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalWeightsBigTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleInt8ExternalWeightsBigTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8LargeBarrierTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8LargeBarrierTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleInt8WithSrcQuantizationTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleInt8WithSrcQuantizationTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleWeightsConverterTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleWeightsConverterTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWfloatTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, GetParam(), BHWC(1, 1, 32, 96), 68, /*batched_weights=*/false,
      DataType::kFloat16, /*with_bias=*/true));
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, GetParam(), BHWC(2, 3, 17, 44), 37, /*batched_weights=*/false,
      DataType::kFloat32, /*with_bias=*/true));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalBatchedWfloatTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true,
      DataType::kFloat16, /*with_bias=*/true));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWi8Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(*exec_env, GetParam(),
                                               BHWC(1, 1, 32, 128), 64));
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(
      *exec_env, GetParam(), BHWC(2, 3, 17, 44), 37, /*batched_weights=*/false,
      /*group_size=*/-1, /*scale_zp_batch=*/-1, /*with_zero_point=*/false));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalBatchedWi8Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalGroupedWi8Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/false,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalBatchedGroupedWi8Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalBatchedWi8NonBatchedScalesTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi8Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true,
      /*group_size=*/-1, /*scale_zp_batch=*/1));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWi4Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi4Test(*exec_env, GetParam(),
                                               BHWC(1, 1, 32, 128), 64));
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi4Test(
      *exec_env, GetParam(), BHWC(1, 2, 19, 20), 27, /*batched_weights=*/false,
      /*group_size=*/-1, /*with_zero_point=*/false));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalBatchedWi4Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi4Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalGroupedWi4Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi4Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/false,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalBatchedGroupedWi4Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi4Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWi2Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi2Test(*exec_env, GetParam(),
                                               BHWC(1, 1, 32, 128), 64));
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi2Test(
      *exec_env, GetParam(), BHWC(1, 2, 19, 20), 27, /*batched_weights=*/false,
      /*group_size=*/-1, /*with_zero_point=*/false));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalBatchedWi2Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi2Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalGroupedWi2Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi2Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/false,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalBatchedGroupedWi2Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWi2Test(
      *exec_env, GetParam(), BHWC(1, 6, 12, 96), 68, /*batched_weights=*/true,
      /*group_size=*/12));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalScalarQuantTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalScalarQuantTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalWeightsPackedGroupsTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWeightsPackedGroupsTest(*exec_env,
                                                               GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleExternalWeightsRuntimeTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleExternalWeightsRuntimeTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleExternalWeightsSchedulesTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleExternalWeightsSchedulesTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalWi4Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8ExternalWi4Test(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalWi8Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8ExternalWi8Test(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalWi2Test) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8ExternalWi2Test(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalBatchTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8ExternalBatchTest(*exec_env, GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest,
       ConvWaveMatrixAppleInt8ExternalWithSrcQuantizationTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(ConvWaveMatrixAppleInt8ExternalWithSrcQuantizationTest(*exec_env,
                                                                   GetParam()));
}

TEST_P(ConvWaveMatrixAppleTest, ConvWaveMatrixAppleInt8ExternalSchedulesTest) {
  if (!exec_env->IsStorageSupported(GetParam(), DataType::kInt8) ||
      !exec_env->IsStorageSupported(GetParam(), DataType::kInt32)) {
    GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
  }
  ABSL_ASSERT_OK(
      ConvWaveMatrixAppleInt8ExternalSchedulesTest(*exec_env, GetParam()));
}

INSTANTIATE_TEST_SUITE_P(
    ConvWaveMatrixAppleTestSuite, ConvWaveMatrixAppleTest,
    ValuesIn(GetTensorStoragesTypesWithoutSingleTexture2D()),
    [](const TestParamInfo<ConvWaveMatrixAppleTest::ParamType>& info) {
      return absl::StrReplaceAll(ToString(info.param), {{":", ""}});
    });

class ConvWaveMatrixAppleLargeExtentTest : public Test {
 public:
  void SetUp() override {
    const TensorDescriptor fp16_desc{DataType::kFloat16,
                                     TensorStorageType::kBuffer, Layout::kHWC};
    if (!SupportsConvWaveMatrixApple(exec_env->GetGpuInfo(), fp16_desc,
                                     fp16_desc, CalculationsPrecision::kF16)) {
      GTEST_SKIP() << "ConvWaveMatrixApple is not supported on this device.";
    }
    if (!exec_env->IsStorageSupported(TensorStorageType::kBuffer,
                                      DataType::kFloat16)) {
      GTEST_SKIP() << "Unsupported storage: "
                   << ToString(TensorStorageType::kBuffer);
    }
  }
};

// Boundary tests for channel extents around 2^16 = 65536 (regression coverage
// for the macOS 26.3 MPP global device-tensor extent bug).
TEST_F(ConvWaveMatrixAppleLargeExtentTest, ExternalWfloatDstChannels65532) {
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, TensorStorageType::kBuffer, BHWC(1, 1, 1, 32), 65532));
}

TEST_F(ConvWaveMatrixAppleLargeExtentTest, ExternalWfloatDstChannels65536) {
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, TensorStorageType::kBuffer, BHWC(1, 1, 1, 32), 65536));
}

TEST_F(ConvWaveMatrixAppleLargeExtentTest, ExternalWfloatDstChannels65537) {
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, TensorStorageType::kBuffer, BHWC(1, 1, 1, 32), 65537));
}

TEST_F(ConvWaveMatrixAppleLargeExtentTest, ExternalWfloatSrcChannels65532) {
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, TensorStorageType::kBuffer, BHWC(1, 1, 4, 65532), 16));
}

TEST_F(ConvWaveMatrixAppleLargeExtentTest, ExternalWfloatSrcChannels65536) {
  ABSL_ASSERT_OK(ConvWaveMatrixAppleExternalWfloatTest(
      *exec_env, TensorStorageType::kBuffer, BHWC(1, 1, 4, 65536), 16));
}

}  // namespace
}  // namespace ml_drift
