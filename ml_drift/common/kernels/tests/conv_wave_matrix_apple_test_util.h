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

#ifndef ML_DRIFT_COMMON_KERNELS_TESTS_CONV_WAVE_MATRIX_APPLE_TEST_UTIL_H_
#define ML_DRIFT_COMMON_KERNELS_TESTS_CONV_WAVE_MATRIX_APPLE_TEST_UTIL_H_

#include "absl/status/status.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_util.h"

namespace ml_drift {

absl::Status ConvWaveMatrixApple1x1BigTest(TestExecutionEnvironment& env,
                                           TensorStorageType storage);

absl::Status ConvWaveMatrixApple1x1BatchTest(TestExecutionEnvironment& env,
                                             TensorStorageType storage);

absl::Status ConvWaveMatrixAppleBigTest(TestExecutionEnvironment& env,
                                        TensorStorageType storage);

absl::Status ConvWaveMatrixAppleBatchTest(TestExecutionEnvironment& env,
                                          TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalBatchedWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWeightsSoftmaxTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixApplePackedGroupsTest(TestExecutionEnvironment& env,
                                                 TensorStorageType storage);

absl::Status ConvWaveMatrixAppleRuntimeSrcEndChannelsTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleRuntimeDstEndChannelsTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleLargeBarrierTest(TestExecutionEnvironment& env,
                                                 TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8BigTest(TestExecutionEnvironment& env,
                                            TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8BatchTest(TestExecutionEnvironment& env,
                                              TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8LargeBarrierTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8WithSrcQuantizationTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleWeightsConverterTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWfloatTest(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights = false,
    DataType weights_type = DataType::kFloat16, bool with_bias = false);

absl::Status ConvWaveMatrixAppleExternalWi8Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights = false,
    int group_size = -1, int scale_zp_batch = -1, bool with_zero_point = true);

absl::Status ConvWaveMatrixAppleExternalWi4Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights = false,
    int group_size = -1, bool with_zero_point = true);

absl::Status ConvWaveMatrixAppleExternalWi2Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights = false,
    int group_size = -1, bool with_zero_point = true);

absl::Status ConvWaveMatrixAppleExternalScalarQuantTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWeightsPackedGroupsTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWeightsRuntimeTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleExternalWeightsSchedulesTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalWi4Test(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalWi8Test(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalWi2Test(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalBatchTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalWithSrcQuantizationTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

absl::Status ConvWaveMatrixAppleInt8ExternalSchedulesTest(
    TestExecutionEnvironment& env, TensorStorageType storage);

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_TESTS_CONV_WAVE_MATRIX_APPLE_TEST_UTIL_H_
