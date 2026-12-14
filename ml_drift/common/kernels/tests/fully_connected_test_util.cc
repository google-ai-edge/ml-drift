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

#include "ml_drift/common/kernels/tests/fully_connected_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/kernels/elementwise.h"
#include "ml_drift/common/kernels/fully_connected.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/quant_params_conversion.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_ref_ops.h"
#include "ml_drift/common/task/testing_util.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {

using ::testing::FloatNear;
using ::testing::Pointwise;

absl::Status FullyConnectedInt8Test(TestExecutionEnvironment& env,
                                    CalculationsPrecision precision,
                                    TensorStorageType storage) {
  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, 4);
  src_tensor.data = {0.0f, 1.0f, 2.0f, 3.0f};

  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(2, 1, 1, 4);
  weights_i8.data = {2, 4, 6, 8, 10, 12, -14, 16};
  Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(2);
  biases.data = {0.5f, -0.5f};

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = OHWI(1, 1, 1, 1);
  external_weights.scalar_scale = 0.5f;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, 2));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const float eps = precision == CalculationsPrecision::kF32 ? 1e-6f : 1e-3f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), {20.5f, 15.5f}));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt8SingleScaleTensorTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage, int dst_channels, bool with_zero_point,
    bool use_scalar_scale, bool use_scalar_zero_point) {
  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, 4);
  src_tensor.data = {0.0f, 1.0f, 2.0f, 3.0f};

  const std::vector<int8_t> all_weights = {
      2, 4, 6,  8,   // output 0
      10, 12, -14, 16,  // output 1
      4, 2, 0,  -2,  // output 2
      6, 6, 6,  6,   // output 3
      -2, 4, -6, 8,  // output 4
  };
  const std::vector<float> all_biases = {0.5f, -0.5f, 1.0f, 0.0f, 0.25f};
  const float scale_val = 0.5f;
  const float zp_val = with_zero_point ? 2.0f : 0.0f;

  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, 1, 1, 4);
  weights_i8.data.assign(all_weights.begin(),
                         all_weights.begin() + dst_channels * 4);

  Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_channels);
  biases.data.assign(all_biases.begin(), all_biases.begin() + dst_channels);

  Tensor<OHWI, DataType::kFloat32> scale;
  scale.shape = OHWI(1, 1, 1, 1);
  scale.data = {scale_val};

  Tensor<OHWI, DataType::kFloat32> zero_point;
  zero_point.shape = OHWI(1, 1, 1, 1);
  zero_point.data = {zp_val};

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);
  TensorDescriptor scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), scale, type);
  TensorDescriptor zp_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), zero_point, type);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = scale.shape;
  if (use_scalar_scale) {
    external_weights.scalar_scale = scale_val;
  } else {
    external_weights.scale = &scale_desc;
  }
  if (with_zero_point) {
    if (use_scalar_zero_point) {
      external_weights.scalar_zero_point = zp_val;
    } else {
      external_weights.zero_point = &zp_desc;
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
  std::vector<TensorDescriptor*> src_tds = {&src_td, &weights_i8_td};
  if (!use_scalar_scale) {
    src_tds.push_back(&scale_desc);
  }
  if (with_zero_point && !use_scalar_zero_point) {
    src_tds.push_back(&zp_desc);
  }
  src_tds.push_back(&bias_td);
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      src_tds, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  std::vector<float> expected(dst_channels, 0.0f);
  for (int o = 0; o < dst_channels; ++o) {
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
      acc += src_tensor.data[i] *
             (static_cast<float>(weights_i8.data[o * 4 + i]) - zp_val) *
             scale_val;
    }
    expected[o] = acc + biases.data[o];
  }

  const float eps = precision == CalculationsPrecision::kF32 ? 1e-6f : 1e-2f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BlockwiseAttributesTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, 8);
  src_tensor.data = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};

  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(2, 1, 1, 8);
  weights_i8.data = {1, 1, 1, 1, 2, 2, 2, 2,   // output 0
                     3, 3, 3, 3, 4, 4, 4, 4};  // output 1
  Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(2);
  biases.data = {0.0f, 0.0f};

  Tensor<OHWI, DataType::kFloat32> scale;
  // 2 blocks per output channel, scale shape is (2, 1, 1, 2)
  scale.shape = OHWI(2, 1, 1, 2);
  scale.data = {0.5f, 2.0f,   // output 0: block 0 scale=0.5, block 1 scale=2.0
                1.0f, 0.1f};  // output 1: block 0 scale=1.0, block 1 scale=0.1

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), scale, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = scale.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, 2));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  // Output 0, Block 0: (0*1 + 1*1 + 2*1 + 3*1) * 0.5 = 6 * 0.5 = 3
  // Output 0, Block 1: (4*2 + 5*2 + 6*2 + 7*2) * 2.0 = 44 * 2.0 = 88
  // Output 0 total: 3 + 88 = 91
  // Output 1, Block 0: (0*3 + 1*3 + 2*3 + 3*3) * 1.0 = 18 * 1.0 = 18
  // Output 1, Block 1: (4*4 + 5*4 + 6*4 + 7*4) * 0.1 = 88 * 0.1 = 8.8
  // Output 1 total: 18 + 8.8 = 26.8

  const float eps = precision == CalculationsPrecision::kF32 ? 1e-5f : 0.05f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), {91.0f, 26.8f}));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BlockwiseAttributesWithZeroPointsTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, 8);
  src_tensor.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(2, 1, 1, 8);
  weights_i8.data = {1,  2,  3,  4,  5,  6,  7,  8,    // output 0
                     -8, -7, -6, -5, -4, -3, -2, -1};  // output 1
  Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(2);
  biases.data = {0.0f, 0.0f};

  Tensor<OHWI, DataType::kFloat32> scale;
  // 2 blocks per output channel, scale shape is (2, 1, 1, 2)
  scale.shape = OHWI(2, 1, 1, 2);
  scale.data = {0.5f, 2.0f,   // output 0: block 0 scale=0.5, block 1 scale=2.0
                1.5f, 0.1f};  // output 1: block 0 scale=1.5, block 1 scale=0.1

  Tensor<OHWI, DataType::kFloat32> zero_point;
  // 2 blocks per output channel, zero_point shape is (2, 1, 1, 2)
  zero_point.shape = OHWI(2, 1, 1, 2);
  zero_point.data = {2, -3,  // output 0: block 0 zp=2, block 1 zp=-3
                     1, 4};  // output 1: block 0 zp=1, block 1 zp=4

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), scale, type);
  auto zero_point_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), zero_point, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zero_point_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, 2));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td, &scale_desc, &zero_point_desc, &bias_td},
      {&dst_td}, std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const float eps = precision == CalculationsPrecision::kF32 ? 1e-5f : 0.1f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), {509.0f, -121.4f}));

  return absl::OkStatus();
}

absl::Status FullyConnectedWeightsAsSpatialTensorTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage, const OHWI& weights_shape,
    const BHWC& src_shape) {
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  FullyConnectedAttributes attr;
  attr.weights = MakeSyntheticTensor(weights_shape);
  attr.bias.shape = Linear(weights_shape.o);
  attr.bias.data.resize(attr.bias.shape.DimensionsProduct(), 0.0f);

  TensorFloat32 weights_tensor;
  weights_tensor.shape =
      BHWC(weights_shape.o, weights_shape.h, weights_shape.w, weights_shape.i);
  weights_tensor.data = attr.weights.data;

  TensorFloat32 dst_ref_tensor = FullyConnectedReference(attr, src_tensor);

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.src_tensors.push_back({data_type, storage, Layout::kBHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  TensorFloat32 dst_tensor;
  ABSL_ASSIGN_OR_RETURN(
      FullyConnected operation,
      CreateFullyConnectedWeightsAreSpatialTensor(
          env.GetGpuInfo(), op_def, precision, attr.weights.shape,
          /*bias=*/nullptr, &dst_ref_tensor.shape));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {src_tensor, weights_tensor},
      std::make_unique<FullyConnected>(std::move(operation)),
      dst_ref_tensor.shape, &dst_tensor));
  const float eps = GetEpsilon(precision, env.GetGpuInfo(), attr);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

namespace {
absl::Status FullyConnectedInt4Sparse2x4Test(
    TestExecutionEnvironment& exec_env, const TensorFloat32& src_tensor,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i4,
    const ml_drift::Tensor<OHWI, DataType::kUint8>& weights_indices,
    const OperationDef& op_def, CalculationsPrecision precision) {
  TensorFloat32 dst_ref_tensor;
  dst_ref_tensor.shape = src_tensor.shape;
  dst_ref_tensor.shape.c = weights_i4.shape.o;
  dst_ref_tensor.data.resize(dst_ref_tensor.shape.DimensionsProduct(), 0.0f);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = OHWI(weights_i4.shape.o, 1, 1, 1);
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct(),
                            1.0f / 16.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = OHWI(weights_i4.shape.o, 1, 1, 1);
  weights_zero_point.data.resize(weights_zero_point.shape.DimensionsProduct(),
                                 0.0f);

  for (int y = 0; y < src_tensor.shape.h; ++y) {
    for (int x = 0; x < src_tensor.shape.w; ++x) {
      for (int dst_ch = 0; dst_ch < weights_i4.shape.o; ++dst_ch) {
        float dst_val = 0.0f;
        float scale =
            weights_scale
                .data[weights_scale.shape.LinearIndex({dst_ch, 0, 0, 0})];
        for (int src_t0 = 0; src_t0 < src_tensor.shape.c / 4; ++src_t0) {
          float src_vals[4];
          src_vals[0] = src_tensor.data[src_tensor.shape.LinearIndex(
              {0, y, x, src_t0 * 4 + 0})];
          src_vals[1] = src_tensor.data[src_tensor.shape.LinearIndex(
              {0, y, x, src_t0 * 4 + 1})];
          src_vals[2] = src_tensor.data[src_tensor.shape.LinearIndex(
              {0, y, x, src_t0 * 4 + 2})];
          src_vals[3] = src_tensor.data[src_tensor.shape.LinearIndex(
              {0, y, x, src_t0 * 4 + 3})];
          int weights_v0_i32 = weights_i4.data[weights_i4.shape.LinearIndex(
              {dst_ch, 0, 0, src_t0 * 2 + 0})];
          int weights_v1_i32 = weights_i4.data[weights_i4.shape.LinearIndex(
              {dst_ch, 0, 0, src_t0 * 2 + 1})];
          int ind0 = weights_indices.data[weights_indices.shape.LinearIndex(
              {dst_ch, 0, 0, src_t0 * 2 + 0})];
          int ind1 = weights_indices.data[weights_indices.shape.LinearIndex(
              {dst_ch, 0, 0, src_t0 * 2 + 1})];
          dst_val += src_vals[ind0] * weights_v0_i32 * scale +
                     src_vals[ind1] * weights_v1_i32 * scale;
        }
        dst_ref_tensor
            .data[dst_ref_tensor.shape.LinearIndex({0, y, x, dst_ch})] =
            dst_val;
      }
    }
  }

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(), weights_scale, type);
  auto zero_point_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                      weights_zero_point, type);

  ExternalWeights external_weights;
  external_weights.desc.type = DataType::kUint4;
  external_weights.desc.layout = WeightsLayout::kCustomGroups;
  external_weights.desc.group_sizes = {
      {Axis::kOutputChannels, 4},
      {Axis::kInputChannels, 2},
      {Axis::kOutputChannels, DivideRoundUp(weights_i4.shape.o, 4)},
      {Axis::kInputChannels, 0},
      {Axis::kOutputChannels, 0},
  };
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zero_point_desc;

  const int elements_count =
      GetTotalElementsCountForLayout(external_weights.desc, weights_i4.shape);
  TensorDescriptor weights_gpu_desc;
  {
    std::vector<uint8_t> weights_data(elements_count / 2);
    RearrangeWeightsInt8AsUint4(weights_i4, external_weights.desc,
                                absl::MakeSpan(weights_data),
                                /*shift_value=*/8, /*pad_value=*/8u);

    weights_gpu_desc = TensorDescriptor(
        DataType::kUint32, TensorStorageType::kBuffer, Layout::kLinear);
    weights_gpu_desc.SetBHWCShape(BHWC(1, 1, 1, weights_data.size()));
    weights_gpu_desc.UploadDataRaw(absl::MakeConstSpan(weights_data));
  }

  TensorDescriptor weights_indices_desc;
  {
    WeightsDescription indices_desc = external_weights.desc;
    indices_desc.type = DataType::kUint2;
    std::vector<uint8_t> weights_indices_data(elements_count / 4);
    RearrangeWeightsUint2(weights_indices, indices_desc,
                          absl::MakeSpan(weights_indices_data));

    weights_indices_desc = TensorDescriptor(
        DataType::kUint32, TensorStorageType::kBuffer, Layout::kLinear);
    weights_indices_desc.SetBHWCShape(
        BHWC(1, 1, 1, weights_indices_data.size()));
    weights_indices_desc.UploadDataRaw(
        absl::MakeConstSpan(weights_indices_data));
  }

  auto operation = CreateFullyConnectedInt4Sparse2x4(
      exec_env.GetGpuInfo(), precision, op_def.src_tensors[0],
      op_def.dst_tensors[0], external_weights);
  TensorDescriptor src_desc = op_def.src_tensors[0];
  src_desc.UploadData(src_tensor);
  TensorDescriptor dst_desc = op_def.dst_tensors[0];
  dst_desc.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_desc, &weights_gpu_desc, &weights_indices_desc, &scale_desc,
       &zero_point_desc},
      {&dst_desc}, std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_desc.DownloadData(&dst_tensor);
  const float eps =
      GetEpsilon(precision, exec_env.GetGpuInfo()) * weights_i4.shape.i;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}
}  // namespace

absl::Status FullyConnectedInt4Sparse2x4Test(TestExecutionEnvironment& env,
                                             CalculationsPrecision precision,
                                             TensorStorageType storage,
                                             const BHWC& src_shape,
                                             int dst_channels) {
  const int src_channels = src_shape.c;
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels / 2);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  for (int i = 0; i < weights_i4.shape.DimensionsProduct(); ++i) {
    weights_i4.data[i] = ((i % 1331) % 131) % 16 - 8;
  }
  ml_drift::Tensor<OHWI, DataType::kUint8> weights_indices;
  weights_indices.shape = OHWI(dst_channels, 1, 1, src_channels / 2);
  weights_indices.data.resize(weights_indices.shape.DimensionsProduct());
  const std::vector<int2> possible_positions = {{0, 1}, {0, 2}, {0, 3},
                                                {1, 2}, {1, 3}, {2, 3}};
  for (int i = 0; i < weights_indices.shape.DimensionsProduct() / 2; ++i) {
    const int2 positions = possible_positions[(i * 13 + 7) % 6];
    weights_indices.data[i * 2] = positions.x;
    weights_indices.data[i * 2 + 1] = positions.y;
  }

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_RETURN_IF_ERROR(FullyConnectedInt4Sparse2x4Test(
      env, src_tensor, weights_i4, weights_indices, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedExternalTest(
    TestExecutionEnvironment& exec_env, const FullyConnectedAttributes attr,
    WeightsLayout weights_layout, const TensorFloat32& src_tensor,
    const OperationDef& op_def, CalculationsPrecision precision,
    const TestingRuntimeChannels& runtime_channels = {}) {
  TensorFloat32 dst_ref_tensor;
  if (attr.weights.shape.h != 1 || attr.weights.shape.w != 1) {
    dst_ref_tensor = FullyConnectedRefDifferentWeightsForHeight(
        attr.weights, src_tensor, runtime_channels);
  } else {
    dst_ref_tensor =
        FullyConnectedReference(attr, src_tensor, runtime_channels);
  }

  DataType type = op_def.src_tensors[0].GetDataType();
  TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
      exec_env.GetGpuInfo(), type, attr.bias);

  WeightsDescription weights_desc;
  weights_desc.type = DeduceDataTypeFromPrecision(precision);
  weights_desc.layout = weights_layout;
  weights_desc.output_group_size = DivideRoundUp(attr.weights.shape.o, 4);

  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(attr.weights, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = attr.weights.shape;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape,
                            /*src_exp=*/nullptr,
                            runtime_channels.GenerateConvRuntimeCheckDesc()));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu;
  src_cpu.push_back(&src_td);
  for (int i = 0; i < weights_gpu.size(); ++i) {
    src_cpu.push_back(&weights_gpu[i]);
  }
  src_cpu.push_back(&bias_td);

  TensorDescriptor params_td = {DataType::kInt32, TensorStorageType::kBuffer,
                                Layout::kHWC};
  TensorInt32 params_tensor = runtime_channels.GenerateTensorInt32();
  if (std::any_of(params_tensor.data.begin(), params_tensor.data.end(),
                  [](int x) { return x != -1; })) {
    params_td.UploadData(params_tensor);
    src_cpu.push_back(&params_td);
  }

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const int dst_num_ch = dst_ref_tensor.shape.c;
  const int dst_end_ch = runtime_channels.dst_end_ch.has_value()
                             ? *runtime_channels.dst_end_ch
                             : dst_num_ch;
  // `dst_tensor.shape.h` and `dst_tensor.shape.w` might not equal 1
  for (int offset = 0; offset < dst_tensor.data.size(); offset += dst_num_ch) {
    std::vector<float> actual_data =
        std::vector<float>(dst_tensor.data.begin() + offset,
                           dst_tensor.data.begin() + offset + dst_end_ch);
    std::vector<float> expected_data =
        std::vector<float>(dst_ref_tensor.data.begin() + offset,
                           dst_ref_tensor.data.begin() + offset + dst_end_ch);
    EXPECT_THAT(actual_data, Pointwise(FloatNear(eps), expected_data));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedExternalWeightsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 53;
  const int dst_channels = 17;
  FullyConnectedAttributes attr;
  attr.weights = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  attr.weights.data.resize(attr.weights.shape.DimensionsProduct());
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  for (auto weights_layout : {WeightsLayout::kOSpatialIOGroupI4O4,
                              WeightsLayout::kOSpatialIOGroupO4I4}) {
    OperationDef op_def;
    op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
    op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
    ABSL_EXPECT_OK(FullyConnectedExternalTest(env, attr, weights_layout, src_tensor,
                                         op_def, precision));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedRuntimeChWfloatTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 53;
  const int dst_channels = 17;
  constexpr int kExtraRuntimeChannels = 4;
  FullyConnectedAttributes attr;
  attr.weights = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  attr.weights.data.resize(attr.weights.shape.DimensionsProduct());
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  std::vector<TestingRuntimeChannels> test_runtime_channels = {
      {.src_end_ch = 4, .dst_end_ch = 8},
      {.src_end_ch = 8},
      {.src_end_ch = src_channels + kExtraRuntimeChannels},
      {.dst_end_ch = 14}};
  for (auto weights_layout : {WeightsLayout::kOSpatialIOGroupI4O4,
                              WeightsLayout::kOSpatialIOGroupO4I4}) {
    for (auto runtime_channels : test_runtime_channels) {
      OperationDef op_def;
      op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
      op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
      ABSL_EXPECT_OK(FullyConnectedExternalTest(env, attr, weights_layout,
                                           src_tensor, op_def, precision,
                                           runtime_channels));
    }
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedBatchedWeightsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 53;
  const int dst_channels = 17;
  FullyConnectedAttributes attr;
  attr.weights = MakeSyntheticTensor(OHWI(dst_channels, 4, 1, src_channels));
  attr.weights.data.resize(attr.weights.shape.DimensionsProduct());
  attr.bias = MakeZeroTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 4, 2, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  for (auto weights_layout :
       {WeightsLayout::kOSpatialIOGroupI4O4,
        WeightsLayout::kOSpatialIOGroupO4I4,
        WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4}) {
    OperationDef op_def;
    op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
    op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
    ABSL_EXPECT_OK(FullyConnectedExternalTest(env, attr, weights_layout, src_tensor,
                                         op_def, precision));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedRingedOTest(TestExecutionEnvironment& env,
                                       CalculationsPrecision precision,
                                       TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 72;
  const int dst_channels = 20;
  const int weights_o_size = 56;
  auto weights_layout = WeightsLayout::kOSpatialIOGroupO4I4;
  for (int weights_batch : {1, 3}) {
    FullyConnectedAttributes attr;
    attr.weights = MakeSyntheticTensor(
        OHWI(weights_o_size, weights_batch, 1, src_channels));
    attr.weights.data.resize(attr.weights.shape.DimensionsProduct());
    attr.bias = MakeZeroTensor(Linear(dst_channels));

    auto src_shape = BHWC(1, weights_batch, 1, src_channels);
    TensorFloat32 src = MakeSyntheticTensor(src_shape);

    for (int ring_offset : {0, 17, 20, 33, 49}) {
      OperationDef op_def;
      op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
      op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

      const BHWC dst_shape =
          BHWC(src_shape.b, src_shape.h, src_shape.w, dst_channels);
      TensorFloat32 output_ref = MakeZeroTensor(dst_shape);
      for (int b = 0; b < src.shape.b; ++b) {
        for (int y = 0; y < src.shape.h; ++y) {
          for (int x = 0; x < src.shape.w; ++x) {
            for (int o = 0; o < dst_channels; o++) {
              float sum = attr.bias.data.empty() ? 0 : attr.bias.data[o];
              for (int i = 0; i < src_channels; i++) {
                const int src_index = src.shape.LinearIndex({b, y, x, i});
                const int w_o = (o + ring_offset) % weights_o_size;
                const int w_h = attr.weights.shape.h == 1 ? 0 : y;
                const int f_index =
                    attr.weights.shape.LinearIndex({w_o, w_h, 0, i});
                sum += src.data[src_index] * attr.weights.data[f_index];
              }
              const int dst_index = output_ref.shape.LinearIndex({b, y, x, o});
              output_ref.data[dst_index] = sum;
            }
          }
        }
      }

      TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
          env.GetGpuInfo(), data_type, attr.bias);

      WeightsDescription weights_desc;
      weights_desc.type = data_type;
      weights_desc.layout = weights_layout;
      weights_desc.output_group_size = DivideRoundUp(attr.weights.shape.o, 4);

      std::vector<TensorDescriptor> weights_gpu =
          GetTensorDescriptorsForWeightsLayout(attr.weights, weights_desc);

      ConvRuntimeCheckDesc runtime_check;
      runtime_check.ring_o_offset_index = 0;
      runtime_check.ring_size = weights_o_size;

      ExternalWeights external_weights;
      external_weights.desc = weights_desc;
      external_weights.shape = attr.weights.shape;
      ABSL_ASSIGN_OR_RETURN(
          auto operation,
          CreateFullyConnectedExternalWeights(
              env.GetGpuInfo(), precision, op_def.src_tensors[0],
              op_def.dst_tensors[0], external_weights, &bias_td, &dst_shape,
              /*src_exp=*/nullptr, runtime_check));

      TensorDescriptor src_td = op_def.src_tensors[0];
      src_td.UploadData(src);

      TensorDescriptor dst_td = op_def.dst_tensors[0];
      dst_td.SetBHWCShape(dst_shape);

      std::vector<TensorDescriptor*> src_cpu;
      src_cpu.push_back(&src_td);
      for (int i = 0; i < weights_gpu.size(); ++i) {
        src_cpu.push_back(&weights_gpu[i]);
      }
      src_cpu.push_back(&bias_td);

      TensorInt32 params;
      params.shape = BHWC(1, 1, 1, 1);
      params.data = std::vector<int32_t>(1, ring_offset);
      TensorDescriptor params_td = {DataType::kInt32,
                                    TensorStorageType::kBuffer, Layout::kHWC};
      params_td.UploadData(params);
      src_cpu.push_back(&params_td);

      ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
          src_cpu, {&dst_td},
          std::make_unique<FullyConnected>(std::move(operation))));
      TensorFloat32 dst_tensor;
      dst_td.DownloadData(&dst_tensor);

      const float eps = GetEpsilon(precision, env.GetGpuInfo(), attr) * 2.0f;
      EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), output_ref.data));
    }
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedRingedITest(TestExecutionEnvironment& env,
                                       CalculationsPrecision precision,
                                       TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 20;
  const int dst_channels = 72;
  const int weights_i_size = 56;
  constexpr int kExtraRuntimeChannels = 4;
  constexpr float kSoftmaxMaskValue = 0.25f;
  auto weights_layout = WeightsLayout::kOSpatialIOGroupI4O4;
  for (int weights_batch : {1, 3}) {
    FullyConnectedAttributes attr;
    attr.weights = MakeSyntheticTensor(
        OHWI(dst_channels, weights_batch, 1, weights_i_size));
    attr.weights.data.resize(attr.weights.shape.DimensionsProduct());
    attr.bias = MakeZeroTensor(Linear(dst_channels));

    auto src_shape = BHWC(1, weights_batch, 1, src_channels);
    TensorFloat32 src = MakeSyntheticTensor(src_shape);
    TensorFloat32 src_exp =
        MakeSyntheticTensor(BHWC(src_shape.b, src_shape.h, src_shape.w, 4));

    for (bool use_src_exp : {false, true}) {
      std::vector<int> src_end_channels =
          use_src_exp
              ? std::vector<int>{13, src_channels + kExtraRuntimeChannels}
              : std::vector<int>{src_channels};
      for (int src_end_ch : src_end_channels) {
        for (int ring_offset : {0, 17, 20, 33, 49}) {
          OperationDef op_def;
          op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
          op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

          const BHWC dst_shape =
              BHWC(src_shape.b, src_shape.h, src_shape.w, dst_channels);
          TensorFloat32 output_ref = MakeZeroTensor(dst_shape);
          const int clamped_src_end_ch = std::min(src_end_ch, src_channels);
          const int active_src_channels =
              use_src_exp ? DivideRoundUp(clamped_src_end_ch, 4) * 4
                          : clamped_src_end_ch;
          for (int b = 0; b < src.shape.b; ++b) {
            for (int y = 0; y < src.shape.h; ++y) {
              for (int x = 0; x < src.shape.w; ++x) {
                const float exp_scale =
                    src_exp.data[src_exp.shape.LinearIndex({b, y, x, 0})];
                const float exp_max =
                    src_exp.data[src_exp.shape.LinearIndex({b, y, x, 1})];
                for (int o = 0; o < dst_channels; o++) {
                  float sum = attr.bias.data.empty() ? 0 : attr.bias.data[o];
                  for (int i = 0; i < active_src_channels; i++) {
                    const int src_index = src.shape.LinearIndex({b, y, x, i});
                    float src_val = src.data[src_index];
                    if (use_src_exp) {
                      src_val = i < clamped_src_end_ch
                                    ? std::exp(src_val - exp_max) * exp_scale
                                    : kSoftmaxMaskValue;
                    }
                    const int w_i = (i + ring_offset) % weights_i_size;
                    const int w_h = attr.weights.shape.h == 1 ? 0 : y;
                    const int f_index =
                        attr.weights.shape.LinearIndex({o, w_h, 0, w_i});
                    sum += src_val * attr.weights.data[f_index];
                  }
                  const int dst_index =
                      output_ref.shape.LinearIndex({b, y, x, o});
                  output_ref.data[dst_index] = sum;
                }
              }
            }
          }

          TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
              env.GetGpuInfo(), data_type, attr.bias);

          WeightsDescription weights_desc;
          weights_desc.type = data_type;
          weights_desc.layout = weights_layout;
          weights_desc.output_group_size =
              DivideRoundUp(attr.weights.shape.o, 4);

          std::vector<TensorDescriptor> weights_gpu =
              GetTensorDescriptorsForWeightsLayout(attr.weights, weights_desc);

          ConvRuntimeCheckDesc runtime_check;
          runtime_check.ring_i_offset_index = 0;
          runtime_check.ring_size = weights_i_size;
          if (use_src_exp) {
            runtime_check.src_end_ch_index = 1;
            runtime_check.softmax_mask_value = kSoftmaxMaskValue;
          }

          TensorDescriptor src_exp_td = {data_type, storage, Layout::kHWC};
          if (use_src_exp) {
            src_exp_td.UploadData(src_exp);
          }

          ExternalWeights external_weights;
          external_weights.desc = weights_desc;
          external_weights.shape = attr.weights.shape;
          ABSL_ASSIGN_OR_RETURN(
              auto operation,
              CreateFullyConnectedExternalWeights(
                  env.GetGpuInfo(), precision, op_def.src_tensors[0],
                  op_def.dst_tensors[0], external_weights, &bias_td, &dst_shape,
                  use_src_exp ? &src_exp_td : nullptr, runtime_check));

          TensorDescriptor src_td = op_def.src_tensors[0];
          src_td.UploadData(src);

          TensorDescriptor dst_td = op_def.dst_tensors[0];
          dst_td.SetBHWCShape(dst_shape);

          std::vector<TensorDescriptor*> src_cpu;
          src_cpu.push_back(&src_td);
          for (int i = 0; i < weights_gpu.size(); ++i) {
            src_cpu.push_back(&weights_gpu[i]);
          }
          src_cpu.push_back(&bias_td);
          if (use_src_exp) {
            src_cpu.push_back(&src_exp_td);
          }

          TensorInt32 params;
          params.shape = BHWC(1, 1, 1, 2);
          params.data = {ring_offset, src_end_ch};
          TensorDescriptor params_td = {
              DataType::kInt32, TensorStorageType::kBuffer, Layout::kHWC};
          params_td.UploadData(params);
          src_cpu.push_back(&params_td);

          ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
              src_cpu, {&dst_td},
              std::make_unique<FullyConnected>(std::move(operation))));
          TensorFloat32 dst_tensor;
          dst_td.DownloadData(&dst_tensor);

          const float eps =
              GetEpsilon(precision, env.GetGpuInfo(), attr) * 4.0f;
          EXPECT_THAT(dst_tensor.data,
                      Pointwise(FloatNear(eps), output_ref.data));
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i8,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i8, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor = FullyConnectedReference(attr, src_tensor);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(exec_env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BigTest(TestExecutionEnvironment& env,
                                       CalculationsPrecision precision,
                                       TensorStorageType storage,
                                       const BHWC& src_shape) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = src_shape.c;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  const Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  op_def.src_tensors.push_back({data_type, storage, layout});
  op_def.dst_tensors.push_back({data_type, storage, layout});
  ABSL_EXPECT_OK(FullyConnectedInt8Test(env, weights_i8, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8GroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 7 * 13 * 4;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 13));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt8Test(env, weights_i8, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8ExternalTest(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i8,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i8, weights_scale, weights_zero_point);
  attr.bias = MakeZeroTensor(Linear(weights_i8.shape.o));
  TensorFloat32 dst_ref_tensor;
  if (attr.weights.shape.h != 1) {
    dst_ref_tensor =
        FullyConnectedRefDifferentWeightsForHeight(attr.weights, src_tensor);
  } else {
    dst_ref_tensor = FullyConnectedReference(attr, src_tensor);
  }

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                weights_zero_point, type);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(exec_env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zp_desc;
  ABSL_ASSIGN_OR_RETURN(
      auto operation,
      CreateFullyConnectedExternalWeights(
          exec_env.GetGpuInfo(), precision, op_def.src_tensors[0],
          op_def.dst_tensors[0], external_weights,
          /*bias=*/nullptr, &dst_ref_tensor.shape));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu = {&src_td, &weights_i8_td,
                                            &scale_desc, &zp_desc};

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BatchedWeightsIdsTest(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i8,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const TensorFloat32& src_tensor, const TensorInt32& weights_ids,
    const OperationDef& op_def, CalculationsPrecision precision) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i8, weights_scale, weights_zero_point);
  attr.bias = MakeZeroTensor(Linear(weights_i8.shape.o));
  TensorFloat32 dst_ref_tensor = FullyConnectedWeightsBatchIdsReference(
      attr.weights, src_tensor, weights_ids);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                weights_zero_point, type);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(exec_env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zp_desc;
  ABSL_ASSIGN_OR_RETURN(
      auto operation,
      CreateFullyConnectedWeightsBatchIds(
          exec_env.GetGpuInfo(), precision, op_def.src_tensors[0],
          op_def.src_tensors[1], op_def.dst_tensors[0], external_weights,
          /*bias=*/nullptr, &dst_ref_tensor.shape));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor weights_ids_td = op_def.src_tensors[1];
  weights_ids_td.UploadData(weights_ids);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu = {
      &src_td, &weights_ids_td, &weights_i8_td, &scale_desc, &zp_desc};

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8ExternalTest(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i8,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision,
    const TestingRuntimeChannels& runtime_channels = {}) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i8, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor;
  if (attr.weights.shape.h != 1 || attr.weights.shape.w != 1) {
    dst_ref_tensor = FullyConnectedRefDifferentWeightsForHeight(
        attr.weights, src_tensor, runtime_channels);
  } else {
    dst_ref_tensor =
        FullyConnectedReference(attr, src_tensor, runtime_channels);
  }

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                weights_zero_point, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(exec_env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zp_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape,
                            /*src_exp=*/nullptr,
                            runtime_channels.GenerateConvRuntimeCheckDesc()));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu = {&src_td, &weights_i8_td,
                                            &scale_desc, &zp_desc, &bias_td};
  TensorDescriptor params_td = {DataType::kInt32, TensorStorageType::kBuffer,
                                Layout::kHWC};
  TensorInt32 params_tensor = runtime_channels.GenerateTensorInt32();
  if (std::any_of(params_tensor.data.begin(), params_tensor.data.end(),
                  [](int x) { return x != -1; })) {
    params_td.UploadData(params_tensor);
    src_cpu.push_back(&params_td);
  }

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const int dst_num_ch = dst_ref_tensor.shape.c;
  const int dst_end_ch = runtime_channels.dst_end_ch.has_value()
                             ? *runtime_channels.dst_end_ch
                             : dst_num_ch;
  // `dst_tensor.shape.h` and `dst_tensor.shape.w` might not equal 1
  for (int offset = 0; offset < dst_tensor.data.size(); offset += dst_num_ch) {
    std::vector<float> actual_data =
        std::vector<float>(dst_tensor.data.begin() + offset,
                           dst_tensor.data.begin() + offset + dst_end_ch);
    std::vector<float> expected_data =
        std::vector<float>(dst_ref_tensor.data.begin() + offset,
                           dst_ref_tensor.data.begin() + offset + dst_end_ch);
    EXPECT_THAT(actual_data, Pointwise(FloatNear(eps), expected_data));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8ExternalBigTest(TestExecutionEnvironment& env,
                                               CalculationsPrecision precision,
                                               TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt8ExternalTest(
      env, weights_i8, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedRuntimeChWi8Test(TestExecutionEnvironment& env,
                                            CalculationsPrecision precision,
                                            TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;
  constexpr int kExtraRuntimeChannels = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  std::vector<TestingRuntimeChannels> test_runtime_channels = {
      {.src_end_ch = 4, .dst_end_ch = 8},
      {.src_end_ch = 8},
      {.src_end_ch = kSrcChannels + kExtraRuntimeChannels},
      {.dst_end_ch = 14}};

  for (auto runtime_channels : test_runtime_channels) {
    OperationDef op_def;
    op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
    op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
    ABSL_EXPECT_OK(FullyConnectedInt8ExternalTest(env, weights_i8, weights_scales,
                                             biases, src_tensor, op_def,
                                             precision, runtime_channels));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BatchedWeightsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int kSrcChannels = 32;
  const int kDstChannels = 32;
  const int kWeightsBatch = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(kDstChannels, kWeightsBatch, 1, kSrcChannels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, kWeightsBatch, 1, kSrcChannels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales =
      MakeSyntheticTensor(OHWI(kDstChannels, kWeightsBatch, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }

  auto src_shape = BHWC(1, kWeightsBatch, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt8ExternalTest(env, weights_i8, weights_scales,
                                           src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8BatchedWeightsIdsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage, const BHWC& src_shape,
    const BHWC& batch_ids_shape) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int kSrcChannels = src_shape.c;
  const int kDstChannels = 32;
  const int kWeightsBatch = 16;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(kDstChannels, kWeightsBatch, 1, kSrcChannels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, kWeightsBatch, 1, kSrcChannels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales =
      MakeSyntheticTensor(OHWI(kDstChannels, kWeightsBatch, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
  TensorInt32 batch_ids_tensor;
  batch_ids_tensor.shape = batch_ids_shape;
  batch_ids_tensor.data.resize(batch_ids_tensor.shape.DimensionsProduct());
  unsigned int seed = 42;
  for (int i = 0; i < batch_ids_tensor.data.size(); ++i) {
    batch_ids_tensor.data[i] = rand_r(&seed) % kWeightsBatch;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.src_tensors.push_back({DataType::kInt32, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt8BatchedWeightsIdsTest(
      env, weights_i8, weights_scales, src_tensor, batch_ids_tensor, op_def,
      precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8ExternalGroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 11 * 4 * 7;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 7));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 128.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt8ExternalTest(
      env, weights_i8, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi8Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<BHWC, DataType::kInt8>& src_tensor_i8,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i8,
    const OperationDef& op_def) {
  const TensorInt32 dst_ref_tensor =
      FullyConnectedReference(src_tensor_i8, weights_i8);

  WeightsDescription weights_desc =
      GetFullyConnectedInt8WeightsDesc(exec_env.GetGpuInfo(), weights_i8.shape);
  TensorDescriptor weights_i8_td =
      GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i8.shape;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), CalculationsPrecision::kF32,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, nullptr, nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor_i8);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, testing::ContainerEq(dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi8BigTest(TestExecutionEnvironment& env,
                                         TensorStorageType src_storage,
                                         TensorStorageType dst_storage) {
  const DataType src_data_type = DataType::kInt8;
  const DataType dst_data_type = DataType::kInt32;
  const int src_channels = 112;
  const int dst_channels = 152;

  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  for (int i = 0; i < weights_i8.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 256.0f;
    weights_i8.data[i] = std::max(std::min(val, 255), 0) - 128;
  }

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);  // range [-1, 1]

  Tensor<BHWC, DataType::kInt8> src_int8_tensor;
  src_int8_tensor.shape = src_shape;
  src_int8_tensor.data.resize(src_shape.DimensionsProduct());
  for (int i = 0; i < src_shape.DimensionsProduct(); ++i) {
    src_int8_tensor.data[i] = src_tensor.data[i] * 128.0f;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({src_data_type, src_storage, Layout::kHWC});
  op_def.dst_tensors.push_back({dst_data_type, dst_storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedSi8Wi8Test(env, src_int8_tensor, weights_i8, op_def));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i4,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i4, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor = FullyConnectedReference(attr, src_tensor);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(exec_env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i4_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4BlockwiseTest(TestExecutionEnvironment& env,
                                             CalculationsPrecision precision,
                                             TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 16;
  const int dst_channels = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct(), 1);  // all 1s

  // 2 blocks per output channel, scale shape is (4, 1, 1, 2)
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, 1, 1, 2);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 0.5f);

  ml_drift::Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_channels);
  biases.data.resize(biases.shape.DimensionsProduct(), 0.0f);

  auto src_shape = BHWC(1, 1, 1, src_channels);
  TensorFloat32 src_tensor;
  src_tensor.shape = src_shape;
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct(), 1.0f);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  // Block 0: 8 * 1 * 0.5 = 4
  // Block 1: 8 * 1 * 0.5 = 4
  // Total: 4 + 4 = 8

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;  // empty

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i4_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  float eps = precision == CalculationsPrecision::kF32 ? 1e-6f : 1e-2f;
  std::vector<float> expected(dst_channels, 8.0f);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt4BlockwiseDeferredScalingOverflowTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 384;
  const int dst_channels = 16;
  const int group_size = 32;
  const int num_groups = src_channels / group_size;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct(), 7);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, 1, 1, num_groups);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 0.125f);

  ml_drift::Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_channels);
  biases.data.resize(biases.shape.DimensionsProduct(), 0.0f);

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, src_channels);
  src_tensor.data.assign(src_tensor.shape.DimensionsProduct(), 0.0f);
  for (int i = 0; i < 4; ++i) {
    src_tensor.data[i] = 2048.0f;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i4_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  // 4 * 2048 * 7 * 0.125 = 7168.0 (unscaled int4 +7 is stored as 15, so
  // 4 * 2048 * 15 = 122880 would overflow FP16 if accumulated before widening).
  const float eps = precision == CalculationsPrecision::kF32 ? 1e-4f : 1e-1f;
  std::vector<float> expected(dst_channels, 7168.0f);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt4BlockwiseDeferredScalingCancellationTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 4096;
  const int dst_channels = 16;
  const int group_size = 32;
  const int num_groups = src_channels / group_size;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.assign(weights_i4.shape.DimensionsProduct(), 0);
  for (int o = 0; o < dst_channels; ++o) {
    for (int g = 0; g < num_groups; ++g) {
      weights_i4.data[weights_i4.shape.LinearIndex({o, 0, 0, g * group_size + 31})] = 1;
    }
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, 1, 1, num_groups);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 1.0f);

  ml_drift::Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_channels);
  biases.data.resize(biases.shape.DimensionsProduct(), 0.0f);

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, src_channels);
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct(), 0.0f);
  for (int g = 0; g < num_groups; ++g) {
    src_tensor.data[g * group_size + 0] = 256.0f;
    for (int j = 1; j <= 30; ++j) {
      src_tensor.data[g * group_size + j] = 1025.0f / 65536.0f;
    }
    src_tensor.data[g * group_size + 31] = 1.0f / 512.0f;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i4_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  // Each of the 128 groups contributes 1/512 -> exact sum is 0.25f.
  // Accumulating unsigned weights and subtracting 8 * sum(x) separately suffers
  // catastrophic cancellation from the 256.0f * 0 terms (returning -0.1875f).
  const float eps = precision == CalculationsPrecision::kF16 ? 1e-3f : 1e-5f;
  std::vector<float> expected(dst_channels, 0.25f);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt4BigTest(TestExecutionEnvironment& env,
                                       CalculationsPrecision precision,
                                       TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 171;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt4Test(env, weights_i4, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2BlockwiseTest(TestExecutionEnvironment& env,
                                             CalculationsPrecision precision,
                                             TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 16;
  const int dst_channels = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct(), 1);  // all 1s

  // 2 blocks per output channel, scale shape is (4, 1, 1, 2)
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, 1, 1, 2);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 0.5f);

  ml_drift::Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_channels);
  biases.data.resize(biases.shape.DimensionsProduct(), 0.0f);

  auto src_shape = BHWC(1, 1, 1, src_channels);
  TensorFloat32 src_tensor;
  src_tensor.shape = src_shape;
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct(), 1.0f);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  // Block 0: 8 * 1 * 0.5 = 4
  // Block 1: 8 * 1 * 0.5 = 4
  // Total: 4 + 4 = 8

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt2WeightsDesc(env.GetGpuInfo(), weights_i2.shape);
  TensorDescriptor weights_i2_td =
      GetTensorDescriptorForWeightsLayout(weights_i2, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i2.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights, &bias_td,
                            /*dst_shape_ptr=*/nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_i2_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  float eps = precision == CalculationsPrecision::kF32 ? 1e-6f : 1e-2f;
  std::vector<float> expected(dst_channels, 8.0f);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  return absl::OkStatus();
}

absl::Status FullyConnectedInt4WidthIs4BigTest(TestExecutionEnvironment& env,
                                               CalculationsPrecision precision,
                                               TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 171;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 4, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt4Test(env, weights_i4, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4GroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 7 * 13 * 4;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 13));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt4Test(env, weights_i4, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4ExternalTest(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i4,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision,
    const TestingRuntimeChannels& runtime_channels = {}) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i4, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor =
      FullyConnectedReference(attr, src_tensor, runtime_channels);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                weights_zero_point, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(exec_env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zp_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape,
                            /*src_exp=*/nullptr,
                            runtime_channels.GenerateConvRuntimeCheckDesc()));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu = {&src_td, &weights_i4_td,
                                            &scale_desc, &zp_desc, &bias_td};
  TensorDescriptor params_td = {DataType::kInt32, TensorStorageType::kBuffer,
                                Layout::kHWC};
  TensorInt32 params_tensor = runtime_channels.GenerateTensorInt32();
  if (std::any_of(params_tensor.data.begin(), params_tensor.data.end(),
                  [](int x) { return x != -1; })) {
    params_td.UploadData(params_tensor);
    src_cpu.push_back(&params_td);
  }

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const int dst_num_ch = dst_ref_tensor.shape.c;
  const int dst_end_ch = runtime_channels.dst_end_ch.has_value()
                             ? *runtime_channels.dst_end_ch
                             : dst_num_ch;
  // `dst_tensor.shape.h` and `dst_tensor.shape.w` might not equal 1
  for (int offset = 0; offset < dst_tensor.data.size(); offset += dst_num_ch) {
    std::vector<float> actual_data =
        std::vector<float>(dst_tensor.data.begin() + offset,
                           dst_tensor.data.begin() + offset + dst_end_ch);
    std::vector<float> expected_data =
        std::vector<float>(dst_ref_tensor.data.begin() + offset,
                           dst_ref_tensor.data.begin() + offset + dst_end_ch);
    EXPECT_THAT(actual_data, Pointwise(FloatNear(eps), expected_data));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4ExternalWeightsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt4ExternalTest(
      env, weights_i4, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedRuntimeChWi4Test(TestExecutionEnvironment& env,
                                            CalculationsPrecision precision,
                                            TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;
  constexpr int kExtraRuntimeChannels = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  std::vector<TestingRuntimeChannels> test_runtime_channels = {
      {.src_end_ch = 4, .dst_end_ch = 8},
      {.src_end_ch = 8},
      {.src_end_ch = kSrcChannels + kExtraRuntimeChannels},
      {.dst_end_ch = 14}};

  for (auto runtime_channels : test_runtime_channels) {
    OperationDef op_def;
    op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
    op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
    ABSL_EXPECT_OK(FullyConnectedInt4ExternalTest(env, weights_i4, weights_scales,
                                             biases, src_tensor, op_def,
                                             precision, runtime_channels));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4ExternalGroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 7 * 13 * 4;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 7));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 8.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt4ExternalTest(
      env, weights_i4, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4BlockwiseZeroPointTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kGroupSize = 32;
  constexpr int kSrcGroups = 12;  // < 32 to exercise max_y_size clamping
  constexpr int kSrcChannels = kGroupSize * kSrcGroups;
  const int dst_channels_list[] = {16, 1024};

  for (int dst_channels : dst_channels_list) {
    for (bool with_zero_point : {false, true}) {
      ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
      weights_i4.shape = OHWI(dst_channels, 1, 1, kSrcChannels);
      weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
      // Cover all 16 INT4 values [-8..7] deterministically.
      for (int i = 0; i < static_cast<int>(weights_i4.data.size()); ++i) {
        weights_i4.data[i] = static_cast<int8_t>((i % 16) - 8);
      }

      auto weights_scales =
          MakeSyntheticTensor(OHWI(dst_channels, 1, 1, kSrcGroups));
      for (float& s : weights_scales.data) {
        s = (s + 1.5f) / 16.0f;
      }

      ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
      if (with_zero_point) {
        weights_zp = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, kSrcGroups));
        for (float& z : weights_zp.data) {
          z = std::round(z * 4.0f);
        }
      }

      auto biases = MakeSyntheticTensor(Linear(dst_channels));
      TensorFloat32 src_tensor =
          MakeSyntheticTensor(BHWC(1, 1, 1, kSrcChannels));

      // Reference output.
      std::vector<float> expected(dst_channels, 0.0f);
      for (int o = 0; o < dst_channels; ++o) {
        float acc = biases.data[o];
        for (int g = 0; g < kSrcGroups; ++g) {
          const float scale = weights_scales.data[o * kSrcGroups + g];
          const float zp =
              with_zero_point ? weights_zp.data[o * kSrcGroups + g] : 0.0f;
          for (int k = 0; k < kGroupSize; ++k) {
            const int i = g * kGroupSize + k;
            const float w =
                (static_cast<float>(weights_i4.data[o * kSrcChannels + i]) -
                 zp) *
                scale;
            acc += src_tensor.data[i] * w;
          }
        }
        expected[o] = acc;
      }

      OperationDef op_def;
      op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
      op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

      DataType type = op_def.src_tensors[0].GetDataType();
      auto scale_desc =
          ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, type);
      TensorDescriptor zp_desc;
      if (with_zero_point) {
        zp_desc =
            ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_zp, type);
      }
      TensorDescriptor bias_td =
          CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), type, biases);
      WeightsDescription weights_desc =
          GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
      TensorDescriptor weights_i4_td =
          GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

      ExternalWeights external_weights;
      external_weights.desc = weights_desc;
      external_weights.shape = weights_i4.shape;
      external_weights.scale_zp_shape = weights_scales.shape;
      external_weights.scale = &scale_desc;
      if (with_zero_point) {
        external_weights.zero_point = &zp_desc;
      }

      ABSL_ASSIGN_OR_RETURN(
          auto operation,
          CreateFullyConnectedExternalWeights(
              env.GetGpuInfo(), precision, op_def.src_tensors[0],
              op_def.dst_tensors[0], external_weights, &bias_td,
              /*dst_shape_ptr=*/nullptr));

      TensorDescriptor src_td = op_def.src_tensors[0];
      src_td.UploadData(src_tensor);
      TensorDescriptor dst_td = op_def.dst_tensors[0];
      dst_td.SetBHWCShape(BHWC(1, 1, 1, dst_channels));
      std::vector<TensorDescriptor*> src_tds = {&src_td, &weights_i4_td,
                                                &scale_desc};
      if (with_zero_point) {
        src_tds.push_back(&zp_desc);
      }
      src_tds.push_back(&bias_td);
      ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
          src_tds, {&dst_td},
          std::make_unique<FullyConnected>(std::move(operation))));

      TensorFloat32 dst_tensor;
      dst_td.DownloadData(&dst_tensor);
      const float eps = precision == CalculationsPrecision::kF32 ? 1e-4f : 0.1f;
      EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));
    }
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi4Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<BHWC, DataType::kInt8>& src_tensor_i8,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i4,
    const OperationDef& op_def) {
  const TensorInt32 dst_ref_tensor =
      FullyConnectedReference(src_tensor_i8, weights_i4);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(exec_env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_i4_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), CalculationsPrecision::kF32,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, nullptr, nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor_i8);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i4_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, testing::ContainerEq(dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi4BigTest(TestExecutionEnvironment& env,
                                         TensorStorageType src_storage,
                                         TensorStorageType dst_storage) {
  const DataType src_data_type = DataType::kInt8;
  const DataType dst_data_type = DataType::kInt32;
  const int src_channels = 112;
  const int dst_channels = 152;

  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 16.0f;
    weights_i4.data[i] = std::max(std::min(val, 15), 0) - 8;
  }

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);  // range [-1, 1]

  Tensor<BHWC, DataType::kInt8> src_int8_tensor;
  src_int8_tensor.shape = src_shape;
  src_int8_tensor.data.resize(src_shape.DimensionsProduct());
  for (int i = 0; i < src_shape.DimensionsProduct(); ++i) {
    src_int8_tensor.data[i] = src_tensor.data[i] * 128.0f;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({src_data_type, src_storage, Layout::kHWC});
  op_def.dst_tensors.push_back({dst_data_type, dst_storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedSi8Wi4Test(env, src_int8_tensor, weights_i4, op_def));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i2,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i2, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor = FullyConnectedReference(attr, src_tensor);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt2WeightsDesc(exec_env.GetGpuInfo(), weights_i2.shape);
  TensorDescriptor weights_i2_td =
      GetTensorDescriptorForWeightsLayout(weights_i2, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i2.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape));

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr);

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i2_td, &scale_desc, &bias_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2BigTest(TestExecutionEnvironment& env,
                                       CalculationsPrecision precision,
                                       TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 171;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt2Test(env, weights_i2, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2WidthIs4BigTest(TestExecutionEnvironment& env,
                                               CalculationsPrecision precision,
                                               TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 171;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 4, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt2Test(env, weights_i2, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2GroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const int src_channels = 7 * 13 * 4;
  const int dst_channels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, 13));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt2Test(env, weights_i2, weights_scales, biases,
                                   src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2ExternalTest(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i2,
    const ml_drift::Tensor<OHWI, DataType::kFloat32>& weights_scale,
    const ml_drift::Tensor<Linear, DataType::kFloat32>& biases,
    const TensorFloat32& src_tensor, const OperationDef& op_def,
    CalculationsPrecision precision,
    const TestingRuntimeChannels& runtime_channels = {}) {
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scale.shape;
  weights_zero_point.data.resize(weights_scale.shape.DimensionsProduct(), 0.0f);
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i2, weights_scale, weights_zero_point);
  attr.bias = biases;
  TensorFloat32 dst_ref_tensor =
      FullyConnectedReference(attr, src_tensor, runtime_channels);

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                   weights_scale, type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(exec_env.GetGpuInfo(),
                                                weights_zero_point, type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(exec_env.GetGpuInfo(), type, biases);

  WeightsDescription weights_desc =
      GetFullyConnectedInt2WeightsDesc(exec_env.GetGpuInfo(), weights_i2.shape);
  TensorDescriptor weights_i2_td =
      GetTensorDescriptorForWeightsLayout(weights_i2, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i2.shape;
  external_weights.scale_zp_shape = weights_scale.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = &zp_desc;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), precision,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, &bias_td, &dst_ref_tensor.shape,
                            /*src_exp=*/nullptr,
                            runtime_channels.GenerateConvRuntimeCheckDesc()));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> src_cpu = {&src_td, &weights_i2_td,
                                            &scale_desc, &zp_desc, &bias_td};
  TensorDescriptor params_td = {DataType::kInt32, TensorStorageType::kBuffer,
                                Layout::kHWC};
  TensorInt32 params_tensor = runtime_channels.GenerateTensorInt32();
  if (std::any_of(params_tensor.data.begin(), params_tensor.data.end(),
                  [](int x) { return x != -1; })) {
    params_td.UploadData(params_tensor);
    src_cpu.push_back(&params_td);
  }

  float eps = GetEpsilon(precision, exec_env.GetGpuInfo(), attr) * 2.0f;

  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_cpu, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);

  const int dst_num_ch = dst_ref_tensor.shape.c;
  const int dst_end_ch = runtime_channels.dst_end_ch.has_value()
                             ? *runtime_channels.dst_end_ch
                             : dst_num_ch;
  // `dst_tensor.shape.h` and `dst_tensor.shape.w` might not equal 1
  for (int offset = 0; offset < dst_tensor.data.size(); offset += dst_num_ch) {
    std::vector<float> actual_data =
        std::vector<float>(dst_tensor.data.begin() + offset,
                           dst_tensor.data.begin() + offset + dst_end_ch);
    std::vector<float> expected_data =
        std::vector<float>(dst_ref_tensor.data.begin() + offset,
                           dst_ref_tensor.data.begin() + offset + dst_end_ch);
    EXPECT_THAT(actual_data, Pointwise(FloatNear(eps), expected_data));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2ExternalWeightsBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt2ExternalTest(
      env, weights_i2, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedRuntimeChWi2Test(TestExecutionEnvironment& env,
                                            CalculationsPrecision precision,
                                            TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 171;
  constexpr int kDstChannels = 533;
  constexpr int kExtraRuntimeChannels = 4;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 1));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  std::vector<TestingRuntimeChannels> test_runtime_channels = {
      {.src_end_ch = 4, .dst_end_ch = 8},
      {.src_end_ch = 8},
      {.src_end_ch = kSrcChannels + kExtraRuntimeChannels},
      {.dst_end_ch = 14}};

  for (auto runtime_channels : test_runtime_channels) {
    OperationDef op_def;
    op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
    op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
    ABSL_EXPECT_OK(FullyConnectedInt2ExternalTest(env, weights_i2, weights_scales,
                                             biases, src_tensor, op_def,
                                             precision, runtime_channels));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt2ExternalGroupedQuantizationBigTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 7 * 13 * 4;
  constexpr int kDstChannels = 533;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  auto weights_f32 =
      MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcChannels));
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    const int val = (weights_f32.data[i] + 1.0f) * 4.0f;
    weights_i2.data[i] = std::max(std::min(val, 3), 0) - 2;
  }
  auto weights_scales = MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, 7));
  for (int i = 0; i < weights_scales.data.size(); ++i) {
    weights_scales.data[i] /= 2.0f;
  }
  auto biases = MakeSyntheticTensor(Linear(kDstChannels));

  auto src_shape = BHWC(1, 1, 1, kSrcChannels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedInt2ExternalTest(
      env, weights_i2, weights_scales, biases, src_tensor, op_def, precision));
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi2Test(
    TestExecutionEnvironment& exec_env,
    const ml_drift::Tensor<BHWC, DataType::kInt8>& src_tensor_i8,
    const ml_drift::Tensor<OHWI, DataType::kInt8>& weights_i2,
    const OperationDef& op_def) {
  const TensorInt32 dst_ref_tensor =
      FullyConnectedReference(src_tensor_i8, weights_i2);

  WeightsDescription weights_desc =
      GetFullyConnectedInt2WeightsDesc(exec_env.GetGpuInfo(), weights_i2.shape);
  TensorDescriptor weights_i2_td =
      GetTensorDescriptorForWeightsLayout(weights_i2, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i2.shape;
  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedExternalWeights(
                            exec_env.GetGpuInfo(), CalculationsPrecision::kF32,
                            op_def.src_tensors[0], op_def.dst_tensors[0],
                            external_weights, nullptr, nullptr));

  TensorDescriptor src_td = op_def.src_tensors[0];
  src_td.UploadData(src_tensor_i8);

  TensorDescriptor dst_td = op_def.dst_tensors[0];
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i2_td}, {&dst_td},
      std::make_unique<FullyConnected>(std::move(operation))));
  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, testing::ContainerEq(dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status FullyConnectedSi8Wi2BigTest(TestExecutionEnvironment& env,
                                         TensorStorageType src_storage,
                                         TensorStorageType dst_storage) {
  const DataType src_data_type = DataType::kInt8;
  const DataType dst_data_type = DataType::kInt32;
  const int src_channels = 112;
  const int dst_channels = 152;

  auto weights_f32 =
      MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i2;
  weights_i2.shape = OHWI(dst_channels, 1, 1, src_channels);
  weights_i2.data.resize(weights_i2.shape.DimensionsProduct());
  for (int i = 0; i < weights_i2.data.size(); ++i) {
    weights_i2.data[i] = (weights_f32.data[i] + 0.0f) * 1.0f;
  }

  auto src_shape = BHWC(1, 1, 1, src_channels);

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);  // range [-1, 1]

  Tensor<BHWC, DataType::kInt8> src_int8_tensor;
  src_int8_tensor.shape = src_shape;
  src_int8_tensor.data.resize(src_shape.DimensionsProduct());
  for (int i = 0; i < src_shape.DimensionsProduct(); ++i) {
    src_int8_tensor.data[i] = src_tensor.data[i] * 128.0f;
  }

  OperationDef op_def;
  op_def.src_tensors.push_back({src_data_type, src_storage, Layout::kHWC});
  op_def.dst_tensors.push_back({dst_data_type, dst_storage, Layout::kHWC});
  ABSL_EXPECT_OK(FullyConnectedSi8Wi2Test(env, src_int8_tensor, weights_i2, op_def));
  return absl::OkStatus();
}

absl::Status FullyConnectedPackedGroupsTest(TestExecutionEnvironment& env,
                                            CalculationsPrecision precision,
                                            TensorStorageType storage) {
  const int src_channels = 64;
  const int width = 64;
  const int dst_channels = 32;
  const int weights_batch_size = 16;
  const int num_groups_per_item = 4;

  Tensor<OHWI, DataType::kFloat32> weights = MakeSyntheticTensor(
      OHWI(dst_channels, weights_batch_size, 1, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());

  TensorFloat32 src_tensor =
      MakeSyntheticTensor(BHWC(1, 1, width, src_channels));
  TensorInt32 group_ids = GenerateGroupIds(
      BHWC(1, 1, width, num_groups_per_item), weights_batch_size);
  TensorFloat32 dst_ref = ConvolutionWithIds(src_tensor, weights, group_ids);

  auto [groups_map, groups_sizes] =
      GroupsMapReference(group_ids, weights_batch_size);
  auto [packed_groups_map, groups_offsets] =
      PackedGroupsMapReference(groups_map, groups_sizes);

  auto src_packed = RemapToReference(src_tensor, packed_groups_map);

  auto dst_packed_shape = src_packed.shape;
  dst_packed_shape.c = dst_channels;

  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, storage, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, storage, Layout::kHWC});

  ConvRuntimeCheckDesc::PackedGroups packed_groups;
  packed_groups.params_offset = 0;
  packed_groups.num_groups = weights_batch_size;
  packed_groups.max_group_size = width;
  ConvRuntimeCheckDesc runtime_check;
  runtime_check.packed_groups = packed_groups;

  WeightsDescription weights_desc =
      GetFullyConnectedWeightsDesc(data_type, weights.shape);

  TensorDescriptor src_desc =
      TensorDescriptor(data_type, storage, Layout::kHWC);
  src_desc.UploadData(src_packed);

  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(weights, weights_desc);

  std::vector<int32_t> runtime_params_cpu(weights_batch_size * 2, 0);
  for (int i = 0; i < weights_batch_size; ++i) {
    runtime_params_cpu[i] = groups_sizes.data[i];
    runtime_params_cpu[weights_batch_size + i] = groups_offsets.data[i];
  }
  TensorDescriptor runtime_params_td(
      DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
  runtime_params_td.SetBHWCShape(BHWC(1, 1, 1, weights_batch_size * 2));
  runtime_params_td.UploadData(runtime_params_cpu.data());

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights.shape;
  ABSL_ASSIGN_OR_RETURN(auto conv_fc,
                        CreateFullyConnectedExternalWeights(
                            env.GetGpuInfo(), precision, op_def.src_tensors[0],
                            op_def.dst_tensors[0], external_weights,
                            /*bias=*/nullptr, &dst_packed_shape,
                            /*src_exp=*/nullptr, runtime_check));

  TensorDescriptor dst_desc =
      TensorDescriptor(data_type, storage, Layout::kHWC);
  dst_desc.SetBHWCShape(dst_packed_shape);
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_desc, &weights_gpu[0], &runtime_params_td}, {&dst_desc},
      std::make_unique<FullyConnected>(std::move(conv_fc))));

  TensorFloat32 dst_packed;
  dst_desc.DownloadData(&dst_packed);
  auto dst_tensor =
      RemapFromReference(dst_packed, packed_groups_map, num_groups_per_item);
  float eps = GetEpsilon(precision, env.GetGpuInfo()) * 2.0f * src_channels;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
  return absl::OkStatus();
}

namespace {
absl::Status RunQuantizedSplitKTest(TestExecutionEnvironment& env,
                                    CalculationsPrecision precision,
                                    TensorStorageType storage, bool is_int4) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const DataType partial_type = DataType::kFloat32;
  const TensorStorageType partial_storage =
      env.IsStorageSupported(storage, partial_type)
          ? storage
          : TensorStorageType::kBuffer;

  constexpr int kGroupSize = 32;
  // Non-divisible by split_k = 2 and 4 to verify uneven K-partitioning.
  constexpr int kSrcGroups = 13;
  constexpr int kSrcChannels = kGroupSize * kSrcGroups;
  constexpr int kDstChannels = 96;  // 24 slices (> 16, non-multiple of 16)

  for (int split_k : {2, 4}) {
    const std::vector<bool> zp_options =
        is_int4 ? std::vector<bool>{false, true} : std::vector<bool>{false};
    for (bool with_zero_point : zp_options) {
      for (bool link_add : {false, true}) {
        ml_drift::Tensor<OHWI, DataType::kInt8> weights_q;
        weights_q.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
        weights_q.data.resize(weights_q.shape.DimensionsProduct());
        for (int i = 0; i < static_cast<int>(weights_q.data.size()); ++i) {
          weights_q.data[i] =
              is_int4 ? static_cast<int8_t>((i % 16) - 8)
                      : static_cast<int8_t>((i % 251) - 125);
        }

        auto weights_scales =
            MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcGroups));
        for (float& s : weights_scales.data) {
          s = (s + 1.5f) / (is_int4 ? 16.0f : 128.0f);
        }

        ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
        if (with_zero_point) {
          weights_zp =
              MakeSyntheticTensor(OHWI(kDstChannels, 1, 1, kSrcGroups));
          for (float& z : weights_zp.data) {
            z = std::round(z * 4.0f);
          }
        }

        auto biases = MakeSyntheticTensor(Linear(kDstChannels));
        TensorFloat32 src_tensor =
            MakeSyntheticTensor(BHWC(1, 1, 1, kSrcChannels));
        TensorFloat32 residual_tensor =
            MakeSyntheticTensor(BHWC(1, 1, 1, kDstChannels));

        std::vector<float> expected(kDstChannels, 0.0f);
        for (int o = 0; o < kDstChannels; ++o) {
          float acc = biases.data[o];
          for (int g = 0; g < kSrcGroups; ++g) {
            const float scale = weights_scales.data[o * kSrcGroups + g];
            const float zp =
                with_zero_point ? weights_zp.data[o * kSrcGroups + g] : 0.0f;
            for (int k = 0; k < kGroupSize; ++k) {
              const int i = g * kGroupSize + k;
              const float w =
                  (static_cast<float>(weights_q.data[o * kSrcChannels + i]) -
                   zp) *
                  scale;
              acc += src_tensor.data[i] * w;
            }
          }
          if (link_add) {
            acc += residual_tensor.data[o];
          }
          expected[o] = acc;
        }

        TensorDescriptor src_td(data_type, storage, Layout::kHWC);
        src_td.UploadData(src_tensor);
        TensorDescriptor partial_td(partial_type, partial_storage,
                                    Layout::kHWC);
        partial_td.SetBHWCShape(BHWC(1, 1, split_k, kDstChannels));
        TensorDescriptor dst_td(data_type, storage, Layout::kHWC);
        dst_td.SetBHWCShape(BHWC(1, 1, 1, kDstChannels));

        auto scale_desc = ScaleOrZeroPointToTensorDesc(
            env.GetGpuInfo(), weights_scales, data_type);
        TensorDescriptor zp_desc;
        if (with_zero_point) {
          zp_desc = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_zp,
                                                 data_type);
        }
        TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
            env.GetGpuInfo(), data_type, biases);
        WeightsDescription weights_desc =
            is_int4 ? GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(),
                                                       weights_q.shape)
                    : GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(),
                                                       weights_q.shape);
        TensorDescriptor weights_td =
            GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

        ExternalWeights external_weights;
        external_weights.desc = weights_desc;
        external_weights.shape = weights_q.shape;
        external_weights.scale_zp_shape = weights_scales.shape;
        external_weights.scale = &scale_desc;
        if (with_zero_point) {
          external_weights.zero_point = &zp_desc;
        }

        const BHWC logical_dst_shape(1, 1, 1, kDstChannels);
        ABSL_ASSIGN_OR_RETURN(
            auto pass1_op,
            CreateFullyConnectedExternalWeights(
                env.GetGpuInfo(), precision, src_td, partial_td,
                external_weights, /*bias=*/nullptr, &logical_dst_shape,
                /*src_exp=*/nullptr, /*runtime_check=*/{}, /*wg_size=*/nullptr,
                split_k));

        std::vector<TensorDescriptor*> pass1_srcs = {&src_td, &weights_td,
                                                     &scale_desc};
        if (with_zero_point) {
          pass1_srcs.push_back(&zp_desc);
        }
        ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
            pass1_srcs, {&partial_td},
            std::make_unique<FullyConnected>(std::move(pass1_op))));

        auto reduce_op = CreateFullyConnectedSplitKReduce(
            env.GetGpuInfo(), partial_td, dst_td, &bias_td, split_k);

        TensorDescriptor residual_td(data_type, storage, Layout::kHWC);
        std::vector<TensorDescriptor*> pass2_srcs = {&partial_td, &bias_td};
        if (link_add) {
          residual_td.UploadData(residual_tensor);
          OperationDef add_def;
          add_def.src_tensors.push_back(dst_td);
          add_def.src_tensors.push_back(residual_td);
          add_def.dst_tensors.push_back(dst_td);
          GPUOperation add_op = CreateElementwiseTwoInput(
              env.GetGpuInfo(), add_def, OperationType::kAdd, logical_dst_shape,
              logical_dst_shape);
          ABSL_RETURN_IF_ERROR(
              reduce_op->AddOperation(env.GetGpuInfo(), &add_op));
          pass2_srcs.push_back(&residual_td);
        }

        ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(pass2_srcs, {&dst_td},
                                                     std::move(reduce_op)));

        TensorFloat32 dst_tensor;
        dst_td.DownloadData(&dst_tensor);
        const float eps =
            precision == CalculationsPrecision::kF32 ? 1e-4f : 0.1f;
        EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));
      }
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::Status FullyConnectedInt4SplitKTest(TestExecutionEnvironment& env,
                                          CalculationsPrecision precision,
                                          TensorStorageType storage) {
  return RunQuantizedSplitKTest(env, precision, storage, /*is_int4=*/true);
}

absl::Status FullyConnectedInt4SplitKCancellingPartialsOverflowTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const DataType partial_type = DataType::kFloat32;
  const TensorStorageType partial_storage =
      env.IsStorageSupported(storage, partial_type)
          ? storage
          : TensorStorageType::kBuffer;

  constexpr int kSrcChannels = 16384;
  constexpr int kDstChannels = 1024;
  constexpr int kGroupSize = 32;
  constexpr int kSrcGroups = kSrcChannels / kGroupSize;
  constexpr int kSplitK = 8;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct(), 1);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(kDstChannels, 1, 1, kSrcGroups);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 1.0f);

  ml_drift::Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(kDstChannels);
  biases.data.resize(biases.shape.DimensionsProduct(), 0.0f);

  // Part (a): Full 2-pass Split-K with partials [+65536, -65536, 0, ...].
  // A single split exceeds FP16 max (65504) before the opposite-signed split
  // cancels it. FP32 Pass-1 accumulation + FP32 partial storage yields 0.0f
  // instead of NaN.
  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, kSrcChannels);
  src_tensor.data.assign(src_tensor.shape.DimensionsProduct(), 0.0f);
  for (int i = 0; i < 2048; ++i) {
    src_tensor.data[i] = 32.0f;
  }
  for (int i = 2048; i < 4096; ++i) {
    src_tensor.data[i] = -32.0f;
  }

  TensorDescriptor src_td(data_type, storage, Layout::kHWC);
  src_td.UploadData(src_tensor);
  TensorDescriptor partial_td(partial_type, partial_storage, Layout::kHWC);
  partial_td.SetBHWCShape(BHWC(1, 1, kSplitK, kDstChannels));
  TensorDescriptor dst_td(data_type, storage, Layout::kHWC);
  dst_td.SetBHWCShape(BHWC(1, 1, 1, kDstChannels));

  auto scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales, data_type);
  TensorDescriptor bias_td =
      CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), data_type, biases);
  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
  TensorDescriptor weights_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;

  const BHWC logical_dst_shape(1, 1, 1, kDstChannels);
  ABSL_ASSIGN_OR_RETURN(
      auto pass1_op,
      CreateFullyConnectedExternalWeights(
          env.GetGpuInfo(), precision, src_td, partial_td, external_weights,
          /*bias=*/nullptr, &logical_dst_shape, /*src_exp=*/nullptr,
          /*runtime_check=*/{}, /*wg_size=*/nullptr, kSplitK));
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_td, &scale_desc}, {&partial_td},
      std::make_unique<FullyConnected>(std::move(pass1_op))));

  auto reduce_op = CreateFullyConnectedSplitKReduce(
      env.GetGpuInfo(), partial_td, dst_td, &bias_td, kSplitK);
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&partial_td, &bias_td}, {&dst_td}, std::move(reduce_op)));

  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  const float eps = precision == CalculationsPrecision::kF32 ? 1e-4f : 1e-2f;
  std::vector<float> expected(kDstChannels, 0.0f);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));

  // Part (b): Direct Split-K reduction on FP16 partials [+32768, +32768,
  // -32768, -32768, 0, 0, 0, 0] verifies Pass-2 accumulates in FP32 even if
  // given FP16 partials.
  if (env.GetGpuInfo().SupportsFP16()) {
    const TensorStorageType fp16_partial_storage =
        env.IsStorageSupported(storage, DataType::kFloat16)
            ? storage
            : TensorStorageType::kBuffer;
    TensorFloat32 fp16_partials;
    fp16_partials.shape = BHWC(1, 1, kSplitK, kDstChannels);
    fp16_partials.data.assign(fp16_partials.shape.DimensionsProduct(), 0.0f);
    const float split_vals[kSplitK] = {32768.0f,  32768.0f,  -32768.0f,
                                       -32768.0f, 0.0f,      0.0f,
                                       0.0f,      0.0f};
    for (int s = 0; s < kSplitK; ++s) {
      for (int c = 0; c < kDstChannels; ++c) {
        fp16_partials.data[fp16_partials.shape.LinearIndex({0, 0, s, c})] =
            split_vals[s];
      }
    }
    TensorDescriptor fp16_partial_td(DataType::kFloat16, fp16_partial_storage,
                                     Layout::kHWC);
    fp16_partial_td.UploadData(fp16_partials);
    TensorDescriptor fp16_dst_td(data_type, storage, Layout::kHWC);
    fp16_dst_td.SetBHWCShape(BHWC(1, 1, 1, kDstChannels));

    auto fp16_reduce_op = CreateFullyConnectedSplitKReduce(
        env.GetGpuInfo(), fp16_partial_td, fp16_dst_td, &bias_td, kSplitK);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&fp16_partial_td, &bias_td}, {&fp16_dst_td},
        std::move(fp16_reduce_op)));

    TensorFloat32 fp16_dst_tensor;
    fp16_dst_td.DownloadData(&fp16_dst_tensor);
    EXPECT_THAT(fp16_dst_tensor.data, Pointwise(FloatNear(eps), expected));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8SplitKTest(TestExecutionEnvironment& env,
                                          CalculationsPrecision precision,
                                          TensorStorageType storage) {
  return RunQuantizedSplitKTest(env, precision, storage, /*is_int4=*/false);
}

absl::Status FullyConnectedSplitKIntraSliceOverflowTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const DataType partial_type = DataType::kFloat32;
  const TensorStorageType partial_storage =
      env.IsStorageSupported(storage, partial_type)
          ? storage
          : TensorStorageType::kBuffer;

  constexpr int kSrcChannels = 256;
  constexpr int kDstChannels = 32;
  constexpr int kGroupSize = 32;
  constexpr int kSplitK = 8;

  struct Case {
    bool is_int4;
    bool grouped;
    int8_t weight_val;
    float input_mag;
  };
  const Case cases[] = {
      {/*is_int4=*/false, /*grouped=*/true, /*weight_val=*/64,
       /*input_mag=*/256.0f},
      {/*is_int4=*/true, /*grouped=*/false, /*weight_val=*/4,
       /*input_mag=*/4096.0f},
  };

  for (const Case& tc : cases) {
    ml_drift::Tensor<OHWI, DataType::kInt8> weights;
    weights.shape = OHWI(kDstChannels, 1, 1, kSrcChannels);
    weights.data.assign(weights.shape.DimensionsProduct(), tc.weight_val);

    ml_drift::Tensor<OHWI, DataType::kFloat32> scales;
    scales.shape =
        OHWI(kDstChannels, 1, 1, tc.grouped ? kSrcChannels / kGroupSize : 1);
    scales.data.assign(scales.shape.DimensionsProduct(), 1.0f);

    ml_drift::Tensor<Linear, DataType::kFloat32> biases;
    biases.shape = Linear(kDstChannels);
    biases.data.assign(biases.shape.DimensionsProduct(), 0.0f);

    // Slice 0: [-x, -x, 0, 0] -> -32768
    // Slice 1: [+x, +x, +x, +x] -> +65536 (overflows FP16 if summed before
    // widening to FP32)
    // Slice 2: [-x, -x, 0, 0] -> -32768
    // Exact total: 0.0f.
    TensorFloat32 src_tensor;
    src_tensor.shape = BHWC(1, 1, 1, kSrcChannels);
    src_tensor.data.assign(src_tensor.shape.DimensionsProduct(), 0.0f);
    src_tensor.data[0] = -tc.input_mag;
    src_tensor.data[1] = -tc.input_mag;
    src_tensor.data[4] = tc.input_mag;
    src_tensor.data[5] = tc.input_mag;
    src_tensor.data[6] = tc.input_mag;
    src_tensor.data[7] = tc.input_mag;
    src_tensor.data[8] = -tc.input_mag;
    src_tensor.data[9] = -tc.input_mag;

    TensorDescriptor src_td(data_type, storage, Layout::kHWC);
    src_td.UploadData(src_tensor);
    TensorDescriptor partial_td(partial_type, partial_storage, Layout::kHWC);
    partial_td.SetBHWCShape(BHWC(1, 1, kSplitK, kDstChannels));
    TensorDescriptor dst_td(data_type, storage, Layout::kHWC);
    dst_td.SetBHWCShape(BHWC(1, 1, 1, kDstChannels));

    auto scale_desc =
        ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), scales, data_type);
    TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
        env.GetGpuInfo(), data_type, biases);
    WeightsDescription weights_desc =
        tc.is_int4
            ? GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights.shape)
            : GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights.shape);
    TensorDescriptor weights_td =
        GetTensorDescriptorForWeightsLayout(weights, weights_desc);

    ExternalWeights external_weights;
    external_weights.desc = weights_desc;
    external_weights.shape = weights.shape;
    external_weights.scale_zp_shape = scales.shape;
    external_weights.scale = &scale_desc;

    const BHWC logical_dst_shape(1, 1, 1, kDstChannels);
    ABSL_ASSIGN_OR_RETURN(
        auto pass1_op,
        CreateFullyConnectedExternalWeights(
            env.GetGpuInfo(), precision, src_td, partial_td, external_weights,
            /*bias=*/nullptr, &logical_dst_shape, /*src_exp=*/nullptr,
            /*runtime_check=*/{}, /*wg_size=*/nullptr, kSplitK));
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_td, &weights_td, &scale_desc}, {&partial_td},
        std::make_unique<FullyConnected>(std::move(pass1_op))));

    auto reduce_op = CreateFullyConnectedSplitKReduce(
        env.GetGpuInfo(), partial_td, dst_td, &bias_td, kSplitK);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&partial_td, &bias_td}, {&dst_td}, std::move(reduce_op)));

    TensorFloat32 dst_tensor;
    dst_td.DownloadData(&dst_tensor);
    const float eps = precision == CalculationsPrecision::kF32 ? 1e-4f : 1e-2f;
    std::vector<float> expected(kDstChannels, 0.0f);
    EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));
  }
  return absl::OkStatus();
}

namespace {
absl::Status RunQuantizedHorizontalFusionTest(TestExecutionEnvironment& env,
                                              CalculationsPrecision precision,
                                              TensorStorageType storage,
                                              bool is_int4) {
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 256;
  constexpr int kGroupSize = 32;
  constexpr int kSrcGroups = kSrcChannels / kGroupSize;

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, kSrcChannels);
  src_tensor.data.resize(kSrcChannels);
  for (int i = 0; i < kSrcChannels; ++i) {
    src_tensor.data[i] =
        static_cast<float>(((i * 11 + 5) % 19) - 9) * 0.05f;
  }

  const GpuInfo& gpu_info = env.GetGpuInfo();
  const int max_buffers = gpu_info.IsApiMetal()
                              ? gpu_info.GetMaxBufferArguments() - 2
                              : gpu_info.GetMaxBufferArguments();

  const std::vector<std::vector<int>> sibling_channel_configs = {
      {100, 68, 36},  // 3-way non-equal, non-multiple of WG_SIZE_X (25, 17, 9)
      {256, 128},     // 2-way unequal
  };

  for (const auto& dst_channels_list : sibling_channel_configs) {
    const int n = static_cast<int>(dst_channels_list.size());
    for (bool with_zero_point : {false, true}) {
      for (bool with_bias : {false, true}) {
        const int required_buffers =
            1 + n * (1 + 1 + (with_zero_point ? 1 : 0) + (with_bias ? 1 : 0) +
                     1);
        if (required_buffers > max_buffers) {
          continue;
        }
        if (storage != TensorStorageType::kBuffer &&
            storage != TensorStorageType::kImageBuffer) {
          const int required_images =
              env.GetGpuInfo().IsApiWebGpu() ? (1 + n) : n;
          if (required_images > env.GetGpuInfo().GetMaxImageArguments() ||
              (1 + n) > env.GetGpuInfo().GetMaxTextureArguments()) {
            continue;
          }
        }

        TensorDescriptor src_td(data_type, storage, Layout::kHWC);
        src_td.UploadData(src_tensor);

        std::vector<TensorDescriptor> weights_tds(n);
        std::vector<TensorDescriptor> scale_tds(n);
        std::vector<TensorDescriptor> zp_tds(n);
        std::vector<TensorDescriptor> bias_tds(n);
        std::vector<TensorDescriptor> dst_tds(n);
        std::vector<std::vector<float>> expected(n);
        std::vector<FullyConnected> sibling_ops;
        sibling_ops.reserve(n);

        for (int s = 0; s < n; ++s) {
          const int dst_ch = dst_channels_list[s];
          Tensor<OHWI, DataType::kInt8> weights_q;
          weights_q.shape = OHWI(dst_ch, 1, 1, kSrcChannels);
          weights_q.data.resize(weights_q.shape.DimensionsProduct());
          for (int idx = 0; idx < static_cast<int>(weights_q.data.size());
               ++idx) {
            if (is_int4) {
              weights_q.data[idx] =
                  static_cast<int8_t>(((idx * 7 + s * 13 + 3) % 15) - 7);
            } else {
              weights_q.data[idx] =
                  static_cast<int8_t>(((idx * 13 + s * 17 + 7) % 121) - 60);
            }
          }

          Tensor<OHWI, DataType::kFloat32> weights_scales;
          weights_scales.shape = OHWI(dst_ch, 1, 1, kSrcGroups);
          weights_scales.data.resize(weights_scales.shape.DimensionsProduct());
          for (int idx = 0; idx < static_cast<int>(weights_scales.data.size());
               ++idx) {
            weights_scales.data[idx] =
                0.02f + 0.004f * static_cast<float>((idx + s * 3) % 7);
          }

          Tensor<OHWI, DataType::kFloat32> weights_zp;
          weights_zp.shape = OHWI(dst_ch, 1, 1, kSrcGroups);
          weights_zp.data.resize(weights_zp.shape.DimensionsProduct(), 0.0f);
          if (with_zero_point) {
            for (int idx = 0; idx < static_cast<int>(weights_zp.data.size());
                 ++idx) {
              weights_zp.data[idx] =
                  static_cast<float>(((idx * 3 + s * 5) % 5) - 2);
            }
          }

          Tensor<Linear, DataType::kFloat32> biases;
          biases.shape = Linear(dst_ch);
          biases.data.resize(dst_ch, 0.0f);
          if (with_bias) {
            for (int o = 0; o < dst_ch; ++o) {
              biases.data[o] =
                  static_cast<float>(((o * 5 + s * 3 + 1) % 11) - 5) * 0.05f;
            }
          }

          expected[s].resize(dst_ch, 0.0f);
          for (int o = 0; o < dst_ch; ++o) {
            float acc = with_bias ? biases.data[o] : 0.0f;
            for (int g = 0; g < kSrcGroups; ++g) {
              const float scale = weights_scales.data[o * kSrcGroups + g];
              const float zp =
                  with_zero_point ? weights_zp.data[o * kSrcGroups + g] : 0.0f;
              for (int k = 0; k < kGroupSize; ++k) {
                const int i = g * kGroupSize + k;
                const float w =
                    (static_cast<float>(weights_q.data[o * kSrcChannels + i]) -
                     zp) *
                    scale;
                acc += src_tensor.data[i] * w;
              }
            }
            expected[s][o] = acc;
          }

          dst_tds[s] = TensorDescriptor(data_type, storage, Layout::kHWC);
          dst_tds[s].SetBHWCShape(BHWC(1, 1, 1, dst_ch));
          scale_tds[s] =
              ScaleOrZeroPointToTensorDesc(gpu_info, weights_scales, data_type);
          if (with_zero_point) {
            zp_tds[s] =
                ScaleOrZeroPointToTensorDesc(gpu_info, weights_zp, data_type);
          }
          if (with_bias) {
            bias_tds[s] =
                CreateConstantLinearTensorDescriptor(gpu_info, data_type, biases);
          }
          WeightsDescription weights_desc =
              is_int4 ? GetFullyConnectedInt4WeightsDesc(gpu_info, weights_q.shape)
                      : GetFullyConnectedInt8WeightsDesc(gpu_info, weights_q.shape);
          weights_tds[s] =
              GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

          ExternalWeights external_weights;
          external_weights.desc = weights_desc;
          external_weights.shape = weights_q.shape;
          external_weights.scale_zp_shape = weights_scales.shape;
          external_weights.scale = &scale_tds[s];
          if (with_zero_point) {
            external_weights.zero_point = &zp_tds[s];
          }

          const BHWC logical_dst_shape(1, 1, 1, dst_ch);
          ABSL_ASSIGN_OR_RETURN(
              auto fc_op,
              CreateFullyConnectedExternalWeights(
                  gpu_info, precision, src_td, dst_tds[s], external_weights,
                  with_bias ? &bias_tds[s] : nullptr, &logical_dst_shape));
          fc_op.flops_ = static_cast<uint64_t>(2) * dst_ch * kSrcChannels;
          sibling_ops.push_back(std::move(fc_op));
        }

        std::vector<const FullyConnected*> sibling_ptrs;
        uint64_t expected_flops = 0;
        for (const auto& op : sibling_ops) {
          sibling_ptrs.push_back(&op);
          expected_flops += op.flops_;
        }
        ABSL_ASSIGN_OR_RETURN(
            auto fused_op,
            CreateFusedSiblingFullyConnected(gpu_info, sibling_ptrs));
        EXPECT_EQ(fused_op.flops_, expected_flops);

        std::vector<TensorDescriptor*> srcs = {&src_td};
        std::vector<TensorDescriptor*> dsts;
        for (int s = 0; s < n; ++s) {
          srcs.push_back(&weights_tds[s]);
          srcs.push_back(&scale_tds[s]);
          if (with_zero_point) {
            srcs.push_back(&zp_tds[s]);
          }
          if (with_bias) {
            srcs.push_back(&bias_tds[s]);
          }
          dsts.push_back(&dst_tds[s]);
        }

        ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
            srcs, dsts,
            std::make_unique<FullyConnected>(std::move(fused_op))));

        const float eps =
            precision == CalculationsPrecision::kF32 ? 1e-4f : 0.1f;
        for (int s = 0; s < n; ++s) {
          TensorFloat32 dst_tensor;
          dst_tds[s].DownloadData(&dst_tensor);
          EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected[s]));
        }
      }
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::Status FullyConnectedInt4HorizontalFusionTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  return RunQuantizedHorizontalFusionTest(env, precision, storage,
                                          /*is_int4=*/true);
}

absl::Status FullyConnectedInt4HorizontalFusionDeferredScalingOverflowTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const GpuInfo& gpu_info = env.GetGpuInfo();
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 384;
  constexpr int kGroupSize = 32;
  constexpr int kSrcGroups = kSrcChannels / kGroupSize;
  const std::vector<int> dst_channels_list = {16, 32};
  const int n = static_cast<int>(dst_channels_list.size());

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, kSrcChannels);
  src_tensor.data.assign(kSrcChannels, 0.0f);
  for (int i = 0; i < 4; ++i) {
    src_tensor.data[i] = 2048.0f;
  }
  TensorDescriptor src_td(data_type, storage, Layout::kHWC);
  src_td.UploadData(src_tensor);

  std::vector<TensorDescriptor> weights_tds(n);
  std::vector<TensorDescriptor> scale_tds(n);
  std::vector<TensorDescriptor> bias_tds(n);
  std::vector<TensorDescriptor> dst_tds(n);
  std::vector<FullyConnected> sibling_ops;
  sibling_ops.reserve(n);

  for (int s = 0; s < n; ++s) {
    const int dst_ch = dst_channels_list[s];
    ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
    weights_i4.shape = OHWI(dst_ch, 1, 1, kSrcChannels);
    weights_i4.data.resize(weights_i4.shape.DimensionsProduct(), 7);

    ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
    weights_scales.shape = OHWI(dst_ch, 1, 1, kSrcGroups);
    weights_scales.data.resize(weights_scales.shape.DimensionsProduct(),
                               0.125f);

    ml_drift::Tensor<Linear, DataType::kFloat32> biases;
    biases.shape = Linear(dst_ch);
    biases.data.resize(dst_ch, 0.0f);

    dst_tds[s] = TensorDescriptor(data_type, storage, Layout::kHWC);
    dst_tds[s].SetBHWCShape(BHWC(1, 1, 1, dst_ch));
    scale_tds[s] =
        ScaleOrZeroPointToTensorDesc(gpu_info, weights_scales, data_type);
    bias_tds[s] =
        CreateConstantLinearTensorDescriptor(gpu_info, data_type, biases);
    WeightsDescription weights_desc =
        GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i4.shape);
    weights_tds[s] =
        GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

    ExternalWeights external_weights;
    external_weights.desc = weights_desc;
    external_weights.shape = weights_i4.shape;
    external_weights.scale_zp_shape = weights_scales.shape;
    external_weights.scale = &scale_tds[s];

    const BHWC logical_dst_shape(1, 1, 1, dst_ch);
    ABSL_ASSIGN_OR_RETURN(
        auto fc_op,
        CreateFullyConnectedExternalWeights(gpu_info, precision, src_td,
                                            dst_tds[s], external_weights,
                                            &bias_tds[s], &logical_dst_shape));
    sibling_ops.push_back(std::move(fc_op));
  }

  std::vector<const FullyConnected*> sibling_ptrs;
  for (const auto& op : sibling_ops) {
    sibling_ptrs.push_back(&op);
  }
  ABSL_ASSIGN_OR_RETURN(auto fused_op, CreateFusedSiblingFullyConnected(
                                           gpu_info, sibling_ptrs));

  std::vector<TensorDescriptor*> srcs = {&src_td};
  std::vector<TensorDescriptor*> dsts;
  for (int s = 0; s < n; ++s) {
    srcs.push_back(&weights_tds[s]);
    srcs.push_back(&scale_tds[s]);
    srcs.push_back(&bias_tds[s]);
    dsts.push_back(&dst_tds[s]);
  }
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      srcs, dsts, std::make_unique<FullyConnected>(std::move(fused_op))));

  const float eps = precision == CalculationsPrecision::kF32 ? 1e-4f : 1e-1f;
  for (int s = 0; s < n; ++s) {
    TensorFloat32 dst_tensor;
    dst_tds[s].DownloadData(&dst_tensor);
    std::vector<float> expected(dst_channels_list[s], 7168.0f);
    EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt4HorizontalFusionDeferredScalingCancellationTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  const GpuInfo& gpu_info = env.GetGpuInfo();
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  constexpr int kSrcChannels = 4096;
  constexpr int kGroupSize = 32;
  constexpr int kSrcGroups = kSrcChannels / kGroupSize;
  const std::vector<int> dst_channels_list = {16, 32, 16};
  const int n = static_cast<int>(dst_channels_list.size());

  TensorFloat32 src_tensor;
  src_tensor.shape = BHWC(1, 1, 1, kSrcChannels);
  src_tensor.data.assign(kSrcChannels, 0.0f);
  for (int g = 0; g < kSrcGroups; ++g) {
    src_tensor.data[g * kGroupSize + 0] = 256.0f;
    for (int j = 1; j <= 30; ++j) {
      src_tensor.data[g * kGroupSize + j] = 1025.0f / 65536.0f;
    }
    src_tensor.data[g * kGroupSize + 31] = 1.0f / 512.0f;
  }
  TensorDescriptor src_td(data_type, storage, Layout::kHWC);
  src_td.UploadData(src_tensor);

  std::vector<TensorDescriptor> weights_tds(n);
  std::vector<TensorDescriptor> scale_tds(n);
  std::vector<TensorDescriptor> bias_tds(n);
  std::vector<TensorDescriptor> dst_tds(n);
  std::vector<FullyConnected> sibling_ops;
  sibling_ops.reserve(n);

  for (int s = 0; s < n; ++s) {
    const int dst_ch = dst_channels_list[s];
    ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
    weights_i4.shape = OHWI(dst_ch, 1, 1, kSrcChannels);
    weights_i4.data.assign(weights_i4.shape.DimensionsProduct(), 0);
    for (int o = 0; o < dst_ch; ++o) {
      for (int g = 0; g < kSrcGroups; ++g) {
        weights_i4.data[weights_i4.shape.LinearIndex(
            {o, 0, 0, g * kGroupSize + 31})] = 1;
      }
    }

    ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
    weights_scales.shape = OHWI(dst_ch, 1, 1, kSrcGroups);
    weights_scales.data.resize(weights_scales.shape.DimensionsProduct(), 1.0f);

    ml_drift::Tensor<Linear, DataType::kFloat32> biases;
    biases.shape = Linear(dst_ch);
    biases.data.resize(dst_ch, 0.0f);

    dst_tds[s] = TensorDescriptor(data_type, storage, Layout::kHWC);
    dst_tds[s].SetBHWCShape(BHWC(1, 1, 1, dst_ch));
    scale_tds[s] =
        ScaleOrZeroPointToTensorDesc(gpu_info, weights_scales, data_type);
    bias_tds[s] =
        CreateConstantLinearTensorDescriptor(gpu_info, data_type, biases);
    WeightsDescription weights_desc =
        GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i4.shape);
    weights_tds[s] =
        GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

    ExternalWeights external_weights;
    external_weights.desc = weights_desc;
    external_weights.shape = weights_i4.shape;
    external_weights.scale_zp_shape = weights_scales.shape;
    external_weights.scale = &scale_tds[s];

    const BHWC logical_dst_shape(1, 1, 1, dst_ch);
    ABSL_ASSIGN_OR_RETURN(
        auto fc_op,
        CreateFullyConnectedExternalWeights(gpu_info, precision, src_td,
                                            dst_tds[s], external_weights,
                                            &bias_tds[s], &logical_dst_shape));
    sibling_ops.push_back(std::move(fc_op));
  }

  std::vector<const FullyConnected*> sibling_ptrs;
  for (const auto& op : sibling_ops) {
    sibling_ptrs.push_back(&op);
  }
  ABSL_ASSIGN_OR_RETURN(auto fused_op, CreateFusedSiblingFullyConnected(
                                           gpu_info, sibling_ptrs));

  std::vector<TensorDescriptor*> srcs = {&src_td};
  std::vector<TensorDescriptor*> dsts;
  for (int s = 0; s < n; ++s) {
    srcs.push_back(&weights_tds[s]);
    srcs.push_back(&scale_tds[s]);
    srcs.push_back(&bias_tds[s]);
    dsts.push_back(&dst_tds[s]);
  }
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      srcs, dsts, std::make_unique<FullyConnected>(std::move(fused_op))));

  const float eps = precision == CalculationsPrecision::kF16 ? 1e-3f : 1e-5f;
  for (int s = 0; s < n; ++s) {
    TensorFloat32 dst_tensor;
    dst_tds[s].DownloadData(&dst_tensor);
    std::vector<float> expected(dst_channels_list[s], 0.25f);
    EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), expected));
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedInt8HorizontalFusionTest(
    TestExecutionEnvironment& env, CalculationsPrecision precision,
    TensorStorageType storage) {
  return RunQuantizedHorizontalFusionTest(env, precision, storage,
                                          /*is_int4=*/false);
}

}  // namespace ml_drift
