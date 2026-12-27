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

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernels/conv_generic.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"

namespace ml_drift {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class ConvGenericCodeTest
    : public ::testing::TestWithParam<CalculationsPrecision> {};

// 40 output channels at width 1024 make Adreno compute 5 slices at once, which
// takes 20 weight variables. None of them may be called f16, a type in WGSL.
TEST_P(ConvGenericCodeTest, AdrenoWeightsDoNotShadowWgslTypes) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription("qualcomm adreno-7xx", GpuApi::kWebGpu,
                                  &gpu_info);
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(1, 1);
  attr.padding.appended = HW(1, 1);
  auto& weights = attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
  weights.shape = OHWI(40, 3, 3, 40);
  weights.data.resize(weights.shape.DimensionsProduct(), 0.0f);
  const DataType data_type = DeduceDataTypeFromPrecision(GetParam());
  OperationDef op_def;
  op_def.src_tensors.push_back(
      {data_type, TensorStorageType::kTexture2D, Layout::kHWC});
  op_def.dst_tensors.push_back(
      {data_type, TensorStorageType::kTexture2D, Layout::kHWC});
  const BHWC dst_shape(1, 8, 1024, 40);

  const ConvGeneric op =
      CreateConvGeneric(gpu_info, op_def, GetParam(), attr, &dst_shape);

  ASSERT_THAT(op.code_, HasSubstr("args.weights3.Read(w_o_slice + 4"));
  EXPECT_THAT(op.code_, Not(HasSubstr("f16")));
}

INSTANTIATE_TEST_SUITE_P(ConvGenericCodeTest, ConvGenericCodeTest,
                         ::testing::Values(CalculationsPrecision::kF16,
                                           CalculationsPrecision::kF32F16));

}  // namespace
}  // namespace ml_drift
