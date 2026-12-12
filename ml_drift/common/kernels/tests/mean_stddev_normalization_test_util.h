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

#ifndef ML_DRIFT_COMMON_KERNELS_TESTS_MEAN_STDDEV_NORMALIZATION_TEST_UTIL_H_
#define ML_DRIFT_COMMON_KERNELS_TESTS_MEAN_STDDEV_NORMALIZATION_TEST_UTIL_H_

#include "absl/status/status.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_util.h"

namespace ml_drift {

absl::Status MeanStddevNormSeparateBatchesTest(TestExecutionEnvironment& env,
                                               DataType data_type,
                                               TensorStorageType storage);

absl::Status MeanStddevNormalizationAllBatchesTest(
    TestExecutionEnvironment& env, DataType data_type,
    TensorStorageType storage);

absl::Status MeanStddevNormalizationLargeVectorTest(
    TestExecutionEnvironment& env, DataType data_type,
    TensorStorageType storage);

absl::Status HWCGroupNormalizationTest(TestExecutionEnvironment& env,
                                       DataType data_type,
                                       TensorStorageType storage,
                                       int group_size, const BHWC& shape);
absl::Status HWCGroupNormalizationBatchTest(TestExecutionEnvironment& env,
                                            DataType data_type,
                                            TensorStorageType storage,
                                            int group_size);

absl::Status RMSNormalizationBigTest(TestExecutionEnvironment& env,
                                     DataType data_type,
                                     TensorStorageType storage);

absl::Status RMSNormalizationSubgroupShapesTest(TestExecutionEnvironment& env,
                                                DataType data_type,
                                                TensorStorageType storage);

absl::Status StatisticalTopKTest(TestExecutionEnvironment& env,
                                 DataType data_type, TensorStorageType storage);

absl::Status MeanStddevNormalization5DTest(TestExecutionEnvironment& env,
                                           DataType data_type,
                                           TensorStorageType storage);

void MeanStddevSubgroupCodegenUsesSubgroupIdsTest();

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_TESTS_MEAN_STDDEV_NORMALIZATION_TEST_UTIL_H_
