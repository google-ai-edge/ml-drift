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

#include "ml_drift/common/kernels/tests/conv_wave_matrix_apple_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/kernels/conv_wave_matrix_apple.h"
#include "ml_drift/common/kernels/conv_weights_converter.h"
#include "ml_drift/common/kernels/fully_connected.h"
#include "ml_drift/common/kernels/quantize_and_dequantize.h"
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
#include "ml_drift/common/util.h"

namespace ml_drift {

using ::testing::FloatNear;
using ::testing::Pointwise;

namespace {

absl::Status ConvWaveMatrixAppleTest(TestExecutionEnvironment& exec_env,
                                     const Convolution2DAttributes& attr,
                                     const TensorFloat32& src_tensor,
                                     const TensorDescriptor& src_desc,
                                     const TensorDescriptor& dst_desc) {
  TensorFloat32 dst_ref_tensor = ConvolutionReference(attr, src_tensor);

  auto operation = CreateConvWaveMatrixApple(exec_env.GetGpuInfo(), src_desc,
                                             dst_desc, attr);
  float eps =
      GetEpsilon(CalculationsPrecision::kF16, exec_env.GetGpuInfo(), attr);
  TensorFloat32 dst_tensor;
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_tensor, std::make_unique<ConvWaveMatrixApple>(std::move(operation)),
      dst_ref_tensor.shape, &dst_tensor));
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleExternalWeightsTest(
    TestExecutionEnvironment& exec_env, const Convolution2DAttributes& attr,
    const Tensor<OHWI, DataType::kFloat32>& weights,
    const TensorFloat32& src_tensor, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, bool different_weights_for_height,
    bool with_bias = false) {
  TensorFloat32 dst_ref_tensor;
  if (different_weights_for_height) {
    Tensor<OHWI, DataType::kFloat32> flat_weights = weights;
    flat_weights.shape = OHWI(
        weights.shape.o, weights.shape.h * weights.shape.w, 1, weights.shape.i);
    dst_ref_tensor =
        FullyConnectedRefDifferentWeightsForHeight(flat_weights, src_tensor);
    if (with_bias) {
      for (int b = 0; b < dst_ref_tensor.shape.b; ++b) {
        for (int y = 0; y < dst_ref_tensor.shape.h; ++y) {
          for (int x = 0; x < dst_ref_tensor.shape.w; ++x) {
            for (int c = 0; c < dst_ref_tensor.shape.c; ++c) {
              dst_ref_tensor
                  .data[dst_ref_tensor.shape.LinearIndex({b, y, x, c})] +=
                  attr.bias.data[c];
            }
          }
        }
      }
    }
  } else {
    dst_ref_tensor = ConvolutionReference(attr, src_tensor);
  }

  TensorDescriptor bias_td;
  if (with_bias) {
    bias_td = CreateConstantLinearTensorDescriptor(
        exec_env.GetGpuInfo(), DataType::kFloat16, attr.bias);
  }

  auto operation = CreateConvWaveMatrixAppleExternalWeights(
      exec_env.GetGpuInfo(), src_desc, dst_desc, attr,
      with_bias ? &bias_td : nullptr, /*src_exp=*/nullptr,
      different_weights_for_height);
  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(weights,
                                           operation.GetWeightsDescription());

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_tensor);

  std::vector<TensorDescriptor*> srcs_td;
  srcs_td.push_back(&src_td);
  for (int i = 0; i < weights_gpu.size(); ++i) {
    srcs_td.push_back(&weights_gpu[i]);
  }
  if (with_bias) {
    srcs_td.push_back(&bias_td);
  }

  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  Convolution2DAttributes eps_attr = attr;
  if (different_weights_for_height) {
    auto& eps_weights =
        eps_attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
    eps_weights.shape = OHWI(weights.shape.o, 1, 1, weights.shape.i);
  }
  float eps =
      GetEpsilon(CalculationsPrecision::kF16, exec_env.GetGpuInfo(), eps_attr);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      srcs_td, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleRuntimeChannelsTest(
    TestExecutionEnvironment& exec_env, const TensorFloat32& src_tensor,
    Convolution2DAttributes& attr, TensorStorageType storage,
    const TestingRuntimeChannels& runtime_channels) {
  auto& attr_weights = GetFloatWeights(attr);
  attr_weights.data.resize(attr_weights.data.size());
  TestingRuntimeChannels aligned_runtime_channels =
      runtime_channels.GenerateAlignedRuntimeChannels();
  TensorFloat32 dst_ref_tensor =
      ConvolutionReference(attr, src_tensor, aligned_runtime_channels);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};

  auto operation = CreateConvWaveMatrixAppleExternalWeights(
      exec_env.GetGpuInfo(), src_desc, dst_desc, attr, /*bias=*/nullptr,
      /*src_exp=*/nullptr, /*different_weights_for_height=*/true,
      runtime_channels.GenerateConvRuntimeCheckDesc());

  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(attr_weights,
                                           operation.GetWeightsDescription());

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_tensor);

  std::vector<TensorDescriptor*> srcs_td(weights_gpu.size() + 1);
  srcs_td[0] = &src_td;
  for (int i = 0; i < weights_gpu.size(); ++i) {
    srcs_td[1 + i] = &weights_gpu[i];
  }

  TensorDescriptor params_td = {DataType::kInt32, TensorStorageType::kBuffer,
                                Layout::kHWC};
  TensorInt32 params_tensor = runtime_channels.GenerateTensorInt32();
  if (std::any_of(params_tensor.data.begin(), params_tensor.data.end(),
                  [](int x) { return x != -1; })) {
    params_td.UploadData(params_tensor);
    srcs_td.push_back(&params_td);
  }

  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  float eps =
      GetEpsilon(CalculationsPrecision::kF16, exec_env.GetGpuInfo(), attr);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      srcs_td, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  const int dst_num_ch = dst_ref_tensor.shape.c;
  const int dst_end_ch = aligned_runtime_channels.dst_end_ch.has_value()
                             ? *aligned_runtime_channels.dst_end_ch
                             : dst_num_ch;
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

}  // namespace

absl::Status ConvWaveMatrixApple1x1BigTest(TestExecutionEnvironment& env,
                                           TensorStorageType storage) {
  const int src_channels = 32;
  const int dst_channels = 64;
  auto weights = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  attr.weights = weights;
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 3, 17, src_channels);
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
  return ConvWaveMatrixAppleTest(env, attr, src_tensor, src_desc, dst_desc);
}

absl::Status ConvWaveMatrixApple1x1BatchTest(TestExecutionEnvironment& env,
                                             TensorStorageType storage) {
  for (const auto& [src_shape, dst_channels] :
       std::vector<std::pair<BHWC, int>>{
           {BHWC(1, 3, 17, 32), 64},
           {BHWC(3, 3, 17, 32), 64},
           {BHWC(5, 2, 1, 13), 15},
           {BHWC(2, 3, 19, 20), 27},
       }) {
    auto weights = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_shape.c));
    weights.data.resize(weights.shape.DimensionsProduct());
    Convolution2DAttributes attr;
    attr.padding.prepended = HW(0, 0);
    attr.padding.appended = HW(0, 0);
    attr.strides = HW(1, 1);
    attr.dilations = HW(1, 1);
    attr.weights = weights;
    attr.bias = MakeSyntheticTensor(Linear(dst_channels));

    TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

    TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kBHWC};
    TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kBHWC};
    ABSL_RETURN_IF_ERROR(
        ConvWaveMatrixAppleTest(env, attr, src_tensor, src_desc, dst_desc));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleBigTest(TestExecutionEnvironment& env,
                                        TensorStorageType storage) {
  const int src_channels = 11;
  const int dst_channels = 27;
  auto weights = MakeSyntheticTensor(OHWI(dst_channels, 2, 3, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(1, 0);
  attr.padding.appended = HW(0, 1);
  attr.strides = HW(1, 2);
  attr.dilations = HW(2, 1);
  attr.weights = weights;
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 9, 17, src_channels);
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
  return ConvWaveMatrixAppleTest(env, attr, src_tensor, src_desc, dst_desc);
}

absl::Status ConvWaveMatrixAppleBatchTest(TestExecutionEnvironment& env,
                                          TensorStorageType storage) {
  const int src_channels = 11;
  const int dst_channels = 27;
  auto weights = MakeSyntheticTensor(OHWI(dst_channels, 2, 3, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(1, 0);
  attr.padding.appended = HW(0, 1);
  attr.strides = HW(1, 2);
  attr.dilations = HW(2, 1);
  attr.weights = weights;
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  auto src_shape = BHWC(3, 9, 17, src_channels);
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kBHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kBHWC};
  ABSL_RETURN_IF_ERROR(
      ConvWaveMatrixAppleTest(env, attr, src_tensor, src_desc, dst_desc));

  // Also test external weights with different_weights_for_height and batch.
  const int ext_src_channels = 32;
  const int ext_dst_channels = 64;
  auto ext_src_shape = BHWC(3, 6, 17, ext_src_channels);
  auto ext_weights = MakeSyntheticTensor(
      OHWI(ext_dst_channels, ext_src_shape.h, 1, ext_src_channels));
  ext_weights.data.resize(ext_weights.shape.DimensionsProduct());
  Convolution2DAttributes ext_attr;
  ext_attr.padding.prepended = HW(0, 0);
  ext_attr.padding.appended = HW(0, 0);
  ext_attr.strides = HW(1, 1);
  ext_attr.dilations = HW(1, 1);
  ext_attr.weights = ext_weights;
  ext_attr.bias = MakeZeroTensor(Linear(ext_dst_channels));

  TensorFloat32 ext_src_tensor = MakeSyntheticTensor(ext_src_shape);
  return ConvWaveMatrixAppleExternalWeightsTest(
      env, ext_attr, ext_weights, ext_src_tensor, src_desc, dst_desc,
      /*different_weights_for_height=*/true);
}

absl::Status ConvWaveMatrixAppleExternalWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const int src_channels = 11;
  const int dst_channels = 27;
  auto weights = MakeSyntheticTensor(OHWI(dst_channels, 2, 3, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(1, 0);
  attr.padding.appended = HW(0, 1);
  attr.strides = HW(1, 2);
  attr.dilations = HW(2, 1);
  attr.weights = weights;
  attr.bias = MakeZeroTensor(Linear(dst_channels));

  auto src_shape = BHWC(1, 9, 17, src_channels);
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
  ABSL_RETURN_IF_ERROR(ConvWaveMatrixAppleExternalWeightsTest(
      env, attr, weights, src_tensor, src_desc, dst_desc,
      /*different_weights_for_height=*/false, /*with_bias=*/false));

  attr.bias = MakeSyntheticTensor(Linear(dst_channels));
  return ConvWaveMatrixAppleExternalWeightsTest(
      env, attr, weights, src_tensor, src_desc, dst_desc,
      /*different_weights_for_height=*/false, /*with_bias=*/true);
}

absl::Status ConvWaveMatrixAppleExternalBatchedWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const int src_channels = 32;
  const int dst_channels = 64;
  auto src_shape = BHWC(1, 6, 17, src_channels);
  auto weights =
      MakeSyntheticTensor(OHWI(dst_channels, src_shape.h, 1, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  attr.weights = weights;
  attr.bias = MakeSyntheticTensor(Linear(dst_channels));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
  ABSL_RETURN_IF_ERROR(ConvWaveMatrixAppleExternalWeightsTest(
      env, attr, weights, src_tensor, src_desc, dst_desc,
      /*different_weights_for_height=*/true, /*with_bias=*/true));

  // Winograd-style 2D weights layout (`weights.shape.w > 1`, `h * w == src.h`).
  auto wino_src_shape = BHWC(1, 36, 17, src_channels);
  auto wino_weights =
      MakeSyntheticTensor(OHWI(dst_channels, 6, 6, src_channels));
  wino_weights.data.resize(wino_weights.shape.DimensionsProduct());
  Convolution2DAttributes wino_attr;
  wino_attr.padding.prepended = HW(0, 0);
  wino_attr.padding.appended = HW(0, 0);
  wino_attr.strides = HW(1, 1);
  wino_attr.dilations = HW(1, 1);
  wino_attr.weights = wino_weights;
  wino_attr.bias = MakeZeroTensor(Linear(dst_channels));
  TensorFloat32 wino_src_tensor = MakeSyntheticTensor(wino_src_shape);
  return ConvWaveMatrixAppleExternalWeightsTest(
      env, wino_attr, wino_weights, wino_src_tensor, src_desc, dst_desc,
      /*different_weights_for_height=*/true, /*with_bias=*/false);
}

absl::Status ConvWaveMatrixAppleExternalWeightsSoftmaxTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const int src_channels = 64;
  const int dst_channels = 48;
  const int src_end_ch = 21;
  const float kSoftmaxMaskValue = 0.0f;
  const BHWC src_shape(1, 4, 19, src_channels);

  auto weights =
      MakeSyntheticTensor(OHWI(dst_channels, src_shape.h, 1, src_channels));
  weights.data.resize(weights.shape.DimensionsProduct());
  auto bias = MakeSyntheticTensor(Linear(dst_channels));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
  TensorFloat32 src_exp =
      MakeSyntheticTensor(BHWC(src_shape.b, src_shape.h, src_shape.w, 4));
  // Keep exp_scale positive and exp_max near input range to avoid FP16
  // overflow.
  for (int y = 0; y < src_shape.h; ++y) {
    for (int x = 0; x < src_shape.w; ++x) {
      src_exp.data[src_exp.shape.LinearIndex({0, y, x, 0})] = 0.25f;
      src_exp.data[src_exp.shape.LinearIndex({0, y, x, 1})] = 0.5f;
    }
  }

  const BHWC dst_shape(1, src_shape.h, src_shape.w, dst_channels);
  TensorFloat32 dst_ref = MakeZeroTensor(dst_shape);
  for (int y = 0; y < src_shape.h; ++y) {
    for (int x = 0; x < src_shape.w; ++x) {
      const float exp_scale =
          src_exp.data[src_exp.shape.LinearIndex({0, y, x, 0})];
      const float exp_max =
          src_exp.data[src_exp.shape.LinearIndex({0, y, x, 1})];
      for (int o = 0; o < dst_channels; ++o) {
        float sum = bias.data[o];
        for (int i = 0; i < src_end_ch; ++i) {
          const float s =
              src_tensor.data[src_tensor.shape.LinearIndex({0, y, x, i})];
          const float act = std::exp(s - exp_max) * exp_scale;
          const float w = weights.data[weights.shape.LinearIndex({o, y, 0, i})];
          sum += act * w;
        }
        dst_ref.data[dst_ref.shape.LinearIndex({0, y, x, o})] = sum;
      }
    }
  }

  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  attr.weights = weights;
  attr.bias = bias;

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
      env.GetGpuInfo(), DataType::kFloat16, bias);
  TensorDescriptor src_exp_td = {DataType::kFloat16, storage, Layout::kHWC};
  src_exp_td.UploadData(src_exp);

  ConvRuntimeCheckDesc runtime_check;
  runtime_check.src_end_ch_index = 0;
  runtime_check.softmax_mask_value = kSoftmaxMaskValue;

  auto operation = CreateConvWaveMatrixAppleExternalWeights(
      env.GetGpuInfo(), src_desc, dst_desc, attr, &bias_td, &src_exp_td,
      /*different_weights_for_height=*/true, runtime_check);

  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(weights,
                                           operation.GetWeightsDescription());

  src_desc.UploadData(src_tensor);
  TensorDescriptor params_td(DataType::kInt32, TensorStorageType::kBuffer,
                             Layout::kLinear);
  params_td.SetBHWCShape(BHWC(1, 1, 1, 1));
  const int32_t runtime_param = src_end_ch;
  params_td.UploadData(&runtime_param);

  dst_desc.SetBHWCShape(dst_shape);
  std::vector<TensorDescriptor*> srcs_td;
  srcs_td.push_back(&src_desc);
  for (int i = 0; i < weights_gpu.size(); ++i) {
    srcs_td.push_back(&weights_gpu[i]);
  }
  srcs_td.push_back(&bias_td);
  srcs_td.push_back(&src_exp_td);
  srcs_td.push_back(&params_td);

  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      srcs_td, {&dst_desc},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_desc.DownloadData(&dst_tensor);
  float eps =
      GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo(), attr) * 2.0f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixApplePackedGroupsTest(TestExecutionEnvironment& env,
                                                 TensorStorageType storage) {
  const BHWC src_shape(1, 1, 383, 128);
  const int dst_channels = 64;
  const int weights_batch_size = 16;
  const int num_groups_per_item = 4;

  Tensor<OHWI, DataType::kFloat32> weights = MakeSyntheticTensor(
      OHWI(dst_channels, weights_batch_size, 1, src_shape.c));
  weights.data.resize(weights.shape.DimensionsProduct());

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
  TensorInt32 group_ids = GenerateGroupIds(
      BHWC(1, 1, src_shape.w, num_groups_per_item), weights_batch_size);
  TensorFloat32 dst_ref = ConvolutionWithIds(src_tensor, weights, group_ids);

  auto [groups_map, groups_sizes] =
      GroupsMapReference(group_ids, weights_batch_size);
  auto [packed_groups_map, groups_offsets] =
      PackedGroupsMapReference(groups_map, groups_sizes);

  auto src_packed = RemapToReference(src_tensor, packed_groups_map);

  auto dst_packed_shape = src_packed.shape;
  dst_packed_shape.c = dst_channels;

  TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};

  ConvRuntimeCheckDesc::PackedGroups packed_groups;
  packed_groups.params_offset = 0;
  packed_groups.num_groups = weights_batch_size;
  packed_groups.max_group_size = src_shape.w;
  ConvRuntimeCheckDesc runtime_check;
  runtime_check.packed_groups = packed_groups;

  Convolution2DAttributes conv_attr;
  conv_attr.padding.prepended = HW(0, 0);
  conv_attr.padding.appended = HW(0, 0);
  conv_attr.strides = HW(1, 1);
  conv_attr.dilations = HW(1, 1);
  auto& conv_attr_weights =
      conv_attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
  conv_attr_weights.shape = weights.shape;

  auto convolution = CreateConvWaveMatrixAppleExternalWeights(
      env.GetGpuInfo(), src_desc, dst_desc, conv_attr, /*bias=*/nullptr,
      /*src_exp=*/nullptr, /*different_weights_for_height=*/true,
      runtime_check);

  std::vector<TensorDescriptor> weights_gpu =
      GetTensorDescriptorsForWeightsLayout(weights,
                                           convolution.GetWeightsDescription());

  src_desc.UploadData(src_packed);

  std::vector<int32_t> runtime_params_cpu(weights_batch_size * 2, 0);
  for (int i = 0; i < weights_batch_size; ++i) {
    runtime_params_cpu[i] = groups_sizes.data[i];
    runtime_params_cpu[weights_batch_size + i] = groups_offsets.data[i];
  }
  TensorDescriptor runtime_params_td(
      DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
  runtime_params_td.SetBHWCShape(BHWC(1, 1, 1, weights_batch_size * 2));
  runtime_params_td.UploadData(runtime_params_cpu.data());

  dst_desc.SetBHWCShape(dst_packed_shape);
  std::vector<TensorDescriptor*> srcs_td(weights_gpu.size() + 2);
  int idx = 0;
  srcs_td[idx++] = &src_desc;
  for (int i = 0; i < weights_gpu.size(); ++i) {
    srcs_td[idx++] = &weights_gpu[i];
  }
  srcs_td[idx++] = &runtime_params_td;
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {srcs_td}, {&dst_desc},
      std::make_unique<ConvWaveMatrixApple>(std::move(convolution))));

  TensorFloat32 dst_packed;
  dst_desc.DownloadData(&dst_packed);
  auto dst_tensor =
      RemapFromReference(dst_packed, packed_groups_map, num_groups_per_item);
  float eps = GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) * 2.0f *
              src_shape.c;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleRuntimeSrcEndChannelsTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  auto src_shape = BHWC(1, 1, 32, 128);
  auto weights_shape = OHWI(256, 1, 1, 128);
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  attr.weights = MakeSyntheticTensor(weights_shape);
  attr.bias = MakeZeroTensor(Linear(weights_shape.o));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  for (int src_ch = 4; src_ch <= weights_shape.i; src_ch += 4) {
    TestingRuntimeChannels runtime_channels;
    runtime_channels.src_end_ch = src_ch;
    ABSL_EXPECT_OK(ConvWaveMatrixAppleRuntimeChannelsTest(
        env, src_tensor, attr, storage, runtime_channels));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleRuntimeDstEndChannelsTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  auto src_shape = BHWC(1, 1, 32, 128);
  auto weights_shape = OHWI(256, 1, 1, 128);
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(0, 0);
  attr.padding.appended = HW(0, 0);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  attr.weights = MakeSyntheticTensor(weights_shape);
  attr.bias = MakeZeroTensor(Linear(weights_shape.o));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  for (int dst_ch = 0; dst_ch <= weights_shape.o; dst_ch += 4) {
    TestingRuntimeChannels runtime_channels;
    runtime_channels.dst_end_ch = dst_ch;
    ABSL_EXPECT_OK(ConvWaveMatrixAppleRuntimeChannelsTest(
        env, src_tensor, attr, storage, runtime_channels));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleLargeBarrierTest(TestExecutionEnvironment& env,
                                                 TensorStorageType storage) {
  // Small spatial dimension keeps CPU reference fast while exercising the
  // wide-N (`wn=4`/`wn=8`) + periodic `barrier_k` (256/512) code paths with
  // unaligned M.
  for (const int src_channels : {2048, 4096}) {
    const int dst_channels = 256;
    auto weights = MakeSyntheticTensor(OHWI(dst_channels, 1, 1, src_channels));
    weights.data.resize(weights.shape.DimensionsProduct());
    Convolution2DAttributes attr;
    attr.padding.prepended = HW(0, 0);
    attr.padding.appended = HW(0, 0);
    attr.strides = HW(1, 1);
    attr.dilations = HW(1, 1);
    attr.weights = weights;
    attr.bias = MakeSyntheticTensor(Linear(dst_channels));

    TensorFloat32 src_tensor = MakeSyntheticTensor(BHWC(1, 1, 5, src_channels));
    TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
    ABSL_RETURN_IF_ERROR(
        ConvWaveMatrixAppleTest(env, attr, src_tensor, src_desc, dst_desc));
  }
  return absl::OkStatus();
}

namespace {

template <typename ShapeT>
Tensor<ShapeT, DataType::kInt8> MakeSyntheticInt8Tensor(const ShapeT& shape) {
  Tensor<ShapeT, DataType::kFloat32> f32_tensor = MakeSyntheticTensor(shape);
  Tensor<ShapeT, DataType::kInt8> i8_tensor;
  i8_tensor.shape = shape;
  i8_tensor.data.resize(shape.DimensionsProduct());
  for (int i = 0; i < shape.DimensionsProduct(); ++i) {
    i8_tensor.data[i] = static_cast<int8_t>(
        std::clamp(std::round(f32_tensor.data[i] * 127.0f), -128.0f, 127.0f));
  }
  return i8_tensor;
}

absl::Status RunConvWaveMatrixAppleInt8Test(
    TestExecutionEnvironment& exec_env,
    const Tensor<BHWC, DataType::kInt8>& src_i8_tensor,
    const Tensor<OHWI, DataType::kInt8>& weights_i8,
    const TensorDescriptor& src_desc, const TensorDescriptor& dst_desc) {
  const TensorInt32 dst_ref_tensor =
      FullyConnectedReference(src_i8_tensor, weights_i8);

  ConvWaveMatrixApple operation = CreateConvWaveMatrixAppleInt8(
      exec_env.GetGpuInfo(), src_desc, dst_desc, weights_i8);

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_i8_tensor);

  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td}, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_EQ(dst_tensor.data, dst_ref_tensor.data);
  return absl::OkStatus();
}

absl::Status RunConvWaveMatrixAppleInt8ExternalWeightsTest(
    TestExecutionEnvironment& exec_env,
    const Tensor<BHWC, DataType::kInt8>& src_i8_tensor,
    const Tensor<OHWI, DataType::kInt8>& weights_i8,
    const TensorDescriptor& src_desc, const TensorDescriptor& dst_desc) {
  const TensorInt32 dst_ref_tensor =
      FullyConnectedReference(src_i8_tensor, weights_i8);

  ConvWaveMatrixApple operation = CreateConvWaveMatrixAppleInt8(
      exec_env.GetGpuInfo(), src_desc, dst_desc, weights_i8.shape);

  TensorDescriptor weights_i8_td = GetTensorDescriptorForWeightsLayout(
      weights_i8, operation.GetWeightsDescription());

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_i8_tensor);

  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      {&src_td, &weights_i8_td}, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_EQ(dst_tensor.data, dst_ref_tensor.data);
  return absl::OkStatus();
}

absl::Status RunConvWaveMatrixAppleInt8WithSrcQuantizationTest(
    TestExecutionEnvironment& exec_env, const TensorFloat32& src_tensor,
    const Tensor<OHWI, DataType::kInt8>& weights_i8,
    const Tensor<Linear, DataType::kFloat32>& weights_scale,
    const Tensor<Linear, DataType::kFloat32>* weights_zero_point,
    DataType float_type, TensorStorageType storage,
    const TensorDescriptor& src_i8_desc) {
  FullyConnectedAttributes attr;
  attr.weights =
      MakeWeightsFromInt8(weights_i8, weights_scale, weights_zero_point);
  attr.bias = MakeZeroTensor(Linear(weights_i8.shape.o));
  const TensorFloat32 dst_ref_tensor =
      FullyConnectedReference(attr, src_tensor);

  const Layout layout = src_tensor.shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_i8_td = src_i8_desc;
  TensorDescriptor src_params_td;
  {
    OperationDef op_def;
    op_def.src_tensors.push_back({float_type, storage, layout});
    op_def.dst_tensors.push_back(src_i8_td);
    op_def.dst_tensors.push_back({float_type, storage, layout});
    const bool calculate_sum = weights_zero_point != nullptr;
    std::unique_ptr<GPUOperation> quantization_op =
        CreateQuantization(op_def, PackedType::kInt8C4, exec_env.GetGpuInfo(),
                           src_tensor.shape, calculate_sum);
    TensorDescriptor src_td = op_def.src_tensors[0];
    src_td.UploadData(src_tensor);
    src_i8_td.SetBHWCShape(src_tensor.shape);
    src_params_td = op_def.dst_tensors[1];
    BHWC params_shape = src_tensor.shape;
    params_shape.c = calculate_sum ? 3 : 2;
    src_params_td.SetBHWCShape(params_shape);

    ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
        {&src_td}, {&src_i8_td, &src_params_td}, std::move(quantization_op)));
  }

  TensorDescriptor weights_scale_td = CreateConstantLinearTensorDescriptor(
      exec_env.GetGpuInfo(), float_type, weights_scale);
  TensorDescriptor weights_zero_point_td;
  if (weights_zero_point != nullptr) {
    weights_zero_point_td = CreateConstantLinearTensorDescriptor(
        exec_env.GetGpuInfo(), float_type, *weights_zero_point);
  }
  TensorDescriptor* weights_zero_point_td_ptr =
      weights_zero_point != nullptr ? &weights_zero_point_td : nullptr;

  Tensor<Linear, DataType::kInt32> weights_sum_i =
      GetWeightsAccumulatedInputChannels(weights_i8);
  TensorDescriptor weights_sum_i_td = CreateConstantLinearTensorDescriptor(
      exec_env.GetGpuInfo(), weights_sum_i);

  TensorDescriptor dst_i32_desc{DataType::kInt32, storage, layout};
  ConvWaveMatrixApple conv = CreateConvWaveMatrixAppleInt8(
      exec_env.GetGpuInfo(), src_i8_td, dst_i32_desc, weights_i8.shape);

  TensorDescriptor dequant_dst{float_type, storage, layout};
  GPUOperation dequant_op = CreateDequantization(
      weights_i8.shape, exec_env.GetGpuInfo(), dst_i32_desc, dequant_dst,
      src_params_td, weights_sum_i_td, weights_scale_td,
      weights_zero_point_td_ptr);
  ABSL_RETURN_IF_ERROR(conv.AddOperation(exec_env.GetGpuInfo(), &dequant_op));

  TensorDescriptor weights_i8_td = GetTensorDescriptorForWeightsLayout(
      weights_i8, conv.GetWeightsDescription());

  TensorDescriptor dst_td = dequant_dst;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);
  std::vector<TensorDescriptor*> src_descs = {&src_i8_td, &weights_i8_td,
                                              &src_params_td, &weights_sum_i_td,
                                              &weights_scale_td};
  if (weights_zero_point != nullptr) {
    src_descs.push_back(&weights_zero_point_td);
  }
  ABSL_RETURN_IF_ERROR(exec_env.ExecuteGPUOperation(
      src_descs, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(conv))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  float eps = 0.01f * weights_i8.shape.i;
  if (weights_zero_point != nullptr) {
    eps *= 2.0f;
  }
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

}  // namespace

absl::Status ConvWaveMatrixAppleInt8BigTest(TestExecutionEnvironment& env,
                                            TensorStorageType storage) {
  for (const auto& [src_shape, dst_channels] :
       std::vector<std::pair<BHWC, int>>{
           {BHWC(1, 3, 17, 64), 64},
           {BHWC(1, 2, 11, 13), 15},
           {BHWC(1, 3, 19, 36), 45},
       }) {
    auto weights_i8 =
        MakeSyntheticInt8Tensor(OHWI(dst_channels, 1, 1, src_shape.c));
    auto src_i8_tensor = MakeSyntheticInt8Tensor(src_shape);

    TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kHWC};
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8Test(
        env, src_i8_tensor, weights_i8, src_desc, dst_desc));
    if (storage == TensorStorageType::kBuffer) {
      TensorDescriptor src_cc4_desc = {
          DataType::kInt8, TensorStorageType::kBuffer, Layout::kHWC,
          TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
      ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8Test(
          env, src_i8_tensor, weights_i8, src_cc4_desc, dst_desc));
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8BatchTest(TestExecutionEnvironment& env,
                                              TensorStorageType storage) {
  for (const auto& [src_shape, dst_channels] :
       std::vector<std::pair<BHWC, int>>{
           {BHWC(3, 3, 17, 32), 64},
           {BHWC(5, 2, 1, 13), 15},
           {BHWC(2, 3, 19, 20), 37},
       }) {
    auto weights_i8 =
        MakeSyntheticInt8Tensor(OHWI(dst_channels, 1, 1, src_shape.c));
    auto src_i8_tensor = MakeSyntheticInt8Tensor(src_shape);

    TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kBHWC};
    TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kBHWC};
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8Test(
        env, src_i8_tensor, weights_i8, src_desc, dst_desc));
  }

  // Also test external weights with different_weights_for_height and batch.
  const BHWC ext_src_shape(3, 6, 17, 32);
  const int ext_dst_channels = 64;
  auto ext_weights_i8 = MakeSyntheticInt8Tensor(
      OHWI(ext_dst_channels, ext_src_shape.h, 1, ext_src_shape.c));
  auto ext_src_i8_tensor = MakeSyntheticInt8Tensor(ext_src_shape);
  TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kBHWC};
  TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kBHWC};
  return RunConvWaveMatrixAppleInt8ExternalWeightsTest(
      env, ext_src_i8_tensor, ext_weights_i8, src_desc, dst_desc);
}

absl::Status ConvWaveMatrixAppleInt8ExternalWeightsBigTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  for (const auto& [src_shape, dst_channels, batched_weights] :
       std::vector<std::tuple<BHWC, int, bool>>{
           {BHWC(1, 3, 17, 128), 128, false},
           {BHWC(1, 3, 19, 20), 37, false},
           {BHWC(1, 2, 11, 13), 15, false},
           {BHWC(1, 6, 17, 32), 64, true},
           {BHWC(1, 5, 19, 20), 37, true},
       }) {
    const int weights_h = batched_weights ? src_shape.h : 1;
    auto weights_i8 =
        MakeSyntheticInt8Tensor(OHWI(dst_channels, weights_h, 1, src_shape.c));
    auto src_i8_tensor = MakeSyntheticInt8Tensor(src_shape);

    TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kHWC};
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8ExternalWeightsTest(
        env, src_i8_tensor, weights_i8, src_desc, dst_desc));
    if (storage == TensorStorageType::kBuffer) {
      TensorDescriptor src_cc4_desc = {
          DataType::kInt8, TensorStorageType::kBuffer, Layout::kHWC,
          TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
      ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8ExternalWeightsTest(
          env, src_i8_tensor, weights_i8, src_cc4_desc, dst_desc));
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8LargeBarrierTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // Small spatial dimension keeps CPU reference fast while exercising the
  // wide-N (`wn=4`/`wn=8`) + periodic `barrier_k` (256/512) code paths with
  // unaligned M on INT8.
  for (const int src_channels : {2048, 4096}) {
    const int dst_channels = 256;
    auto weights_i8 =
        MakeSyntheticInt8Tensor(OHWI(dst_channels, 1, 1, src_channels));
    auto src_i8_tensor = MakeSyntheticInt8Tensor(BHWC(1, 1, 5, src_channels));
    TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kHWC};
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8Test(
        env, src_i8_tensor, weights_i8, src_desc, dst_desc));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8WithSrcQuantizationTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const BHWC src_shape(1, 3, 39, 128);
  const int dst_channels = 128;

  auto weights_i8 =
      MakeSyntheticInt8Tensor(OHWI(dst_channels, 1, 1, src_shape.c));
  auto weights_scale = MakeSyntheticTensor(Linear(dst_channels));
  for (float& scale : weights_scale.data) {
    scale /= 127.0f;
  }
  auto weights_zp = MakeSyntheticTensor(Linear(dst_channels));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
  for (float& val : src_tensor.data) {
    val = val * 2.0f + 2.5f;
  }

  for (const DataType float_type : {DataType::kFloat16, DataType::kFloat32}) {
    if (!env.IsStorageSupported(storage, float_type)) {
      continue;
    }
    TensorDescriptor src_i8_desc{DataType::kInt8, storage, Layout::kHWC};
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8WithSrcQuantizationTest(
        env, src_tensor, weights_i8, weights_scale,
        /*weights_zero_point=*/nullptr, float_type, storage, src_i8_desc));
    ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8WithSrcQuantizationTest(
        env, src_tensor, weights_i8, weights_scale, &weights_zp, float_type,
        storage, src_i8_desc));
    if (storage == TensorStorageType::kBuffer) {
      TensorDescriptor src_i8_cc4_desc{
          DataType::kInt8, TensorStorageType::kBuffer, Layout::kHWC,
          TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
      ABSL_RETURN_IF_ERROR(RunConvWaveMatrixAppleInt8WithSrcQuantizationTest(
          env, src_tensor, weights_i8, weights_scale, &weights_zp, float_type,
          storage, src_i8_cc4_desc));
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleWeightsConverterTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // 1. FP16: WeightsConverter (kOSpatialIOGroupI4O4 FP16 -> ConvWaveMatrixApple
  // kCustomGroups FP16) + ConvWaveMatrixApple (both non-batched and batched).
  for (const bool batched_weights : {false, true}) {
    const BHWC src_shape =
        batched_weights ? BHWC(1, 4, 19, 64) : BHWC(1, 3, 17, 64);
    const int dst_channels = 80;
    const OHWI weights_shape(dst_channels, batched_weights ? src_shape.h : 1, 1,
                             src_shape.c);
    Tensor<OHWI, DataType::kFloat32> weights =
        MakeSyntheticTensor(weights_shape);
    TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

    Convolution2DAttributes attr;
    attr.padding.prepended = HW(0, 0);
    attr.padding.appended = HW(0, 0);
    attr.strides = HW(1, 1);
    attr.dilations = HW(1, 1);
    attr.weights = weights;
    attr.bias = MakeZeroTensor(Linear(dst_channels));

    const TensorFloat32 dst_ref =
        batched_weights
            ? FullyConnectedRefDifferentWeightsForHeight(weights, src_tensor)
            : ConvolutionReference(attr, src_tensor);

    TensorDescriptor src_desc = {DataType::kFloat16, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kFloat16, storage, Layout::kHWC};
    ConvWaveMatrixApple conv = CreateConvWaveMatrixAppleExternalWeights(
        env.GetGpuInfo(), src_desc, dst_desc, attr, /*bias=*/nullptr,
        /*src_exp=*/nullptr, batched_weights);

    WeightsDescription src_weights_desc;
    src_weights_desc.type = DataType::kFloat16;
    src_weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    src_weights_desc.output_group_size = DivideRoundUp(dst_channels, 4);
    std::vector<TensorDescriptor> src_weights_tds =
        GetTensorDescriptorsForWeightsLayout(weights, src_weights_desc);

    const WeightsDescription dst_weights_desc = conv.GetWeightsDescription();
    std::vector<TensorDescriptor> dst_weights_tds =
        GetTensorDescriptorsForWeightsLayout(weights_shape, dst_weights_desc);

    ExternalWeights external_weights;
    external_weights.desc = src_weights_desc;
    external_weights.shape = weights_shape;

    OperationDef conv_w_def;
    conv_w_def.src_tensors.push_back(src_weights_tds[0]);
    conv_w_def.dst_tensors.push_back(dst_weights_tds[0]);
    WeightsConverter converter(env.GetGpuInfo(), conv_w_def, external_weights,
                               dst_weights_desc);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_weights_tds[0]}, {&dst_weights_tds[0]},
        std::make_unique<WeightsConverter>(std::move(converter))));

    TensorDescriptor src_td = src_desc;
    src_td.UploadData(src_tensor);
    TensorDescriptor dst_td = dst_desc;
    dst_td.SetBHWCShape(dst_ref.shape);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_td, &dst_weights_tds[0]}, {&dst_td},
        std::make_unique<ConvWaveMatrixApple>(std::move(conv))));

    TensorFloat32 dst_tensor;
    dst_td.DownloadData(&dst_tensor);
    const float eps =
        GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo(), attr);
    EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
  }

  // 2. INT8: WeightsConverter (kOSpatialIOGroupI4O4 UINT8 ->
  // ConvWaveMatrixApple kCustomGroups INT8) + ConvWaveMatrixApple INT8.
  for (const bool batched_weights : {false, true}) {
    const BHWC src_shape =
        batched_weights ? BHWC(1, 4, 19, 64) : BHWC(1, 3, 17, 64);
    const int dst_channels = 80;
    const OHWI weights_shape(dst_channels, batched_weights ? src_shape.h : 1, 1,
                             src_shape.c);
    Tensor<OHWI, DataType::kInt8> weights_i8 =
        MakeSyntheticInt8Tensor(weights_shape);
    Tensor<BHWC, DataType::kInt8> src_i8 = MakeSyntheticInt8Tensor(src_shape);
    const TensorInt32 dst_ref = FullyConnectedReference(src_i8, weights_i8);

    TensorDescriptor src_desc = {DataType::kInt8, storage, Layout::kHWC};
    TensorDescriptor dst_desc = {DataType::kInt32, storage, Layout::kHWC};
    ConvWaveMatrixApple conv = CreateConvWaveMatrixAppleInt8(
        env.GetGpuInfo(), src_desc, dst_desc, weights_shape);

    WeightsDescription src_weights_desc;
    src_weights_desc.type = DataType::kUint8;
    src_weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    src_weights_desc.output_group_size = DivideRoundUp(dst_channels, 4);
    TensorDescriptor src_weights_td =
        GetTensorDescriptorForWeightsLayout(weights_i8, src_weights_desc);

    const WeightsDescription dst_weights_desc = conv.GetWeightsDescription();
    std::vector<TensorDescriptor> dst_weights_tds =
        GetTensorDescriptorsForWeightsLayout(weights_shape, dst_weights_desc);

    ExternalWeights external_weights;
    external_weights.desc = src_weights_desc;
    external_weights.shape = weights_shape;

    OperationDef conv_w_def;
    conv_w_def.src_tensors.push_back(src_weights_td);
    conv_w_def.dst_tensors.push_back(dst_weights_tds[0]);
    WeightsConverter converter(env.GetGpuInfo(), conv_w_def, external_weights,
                               dst_weights_desc);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_weights_td}, {&dst_weights_tds[0]},
        std::make_unique<WeightsConverter>(std::move(converter))));

    TensorDescriptor src_td = src_desc;
    src_td.UploadData(src_i8);
    TensorDescriptor dst_td = dst_desc;
    dst_td.SetBHWCShape(dst_ref.shape);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_td, &dst_weights_tds[0]}, {&dst_td},
        std::make_unique<ConvWaveMatrixApple>(std::move(conv))));

    TensorInt32 dst_tensor;
    dst_td.DownloadData(&dst_tensor);
    EXPECT_EQ(dst_tensor.data, dst_ref.data);
  }
  return absl::OkStatus();
}

namespace {

absl::Status RunExternalQuantizedTest(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, int bits, bool batched_weights,
    int group_size, int scale_zp_batch, bool with_zero_point,
    bool with_bias = false, bool pass_dst_shape = true,
    TensorDescriptor::PhysicalLayout1D layout_1d =
        TensorDescriptor::PhysicalLayout1D::kDCHWBC4) {
  const int src_channels = src_shape.c;
  group_size = group_size != -1 ? group_size : src_channels;
  const int num_groups = src_channels / group_size;

  TensorFloat32 src_tensor;
  src_tensor.shape = src_shape;
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct());
  for (int i = 0; i < src_tensor.data.size(); ++i) {
    src_tensor.data[i] = std::sin(0.01f * i);
  }

  const int weights_batch_size = batched_weights ? src_shape.h : 1;
  scale_zp_batch = scale_zp_batch != -1 ? scale_zp_batch : weights_batch_size;
  const int q_levels = 1 << bits;
  const int q_shift = q_levels / 2;

  Tensor<OHWI, DataType::kInt8> weights_q;
  weights_q.shape = OHWI(dst_channels, weights_batch_size, 1, src_channels);
  weights_q.data.resize(weights_q.shape.DimensionsProduct());
  auto weights_f32 = MakeSyntheticTensor(weights_q.shape);
  for (int i = 0; i < weights_q.data.size(); ++i) {
    const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * q_levels);
    weights_q.data[i] = std::clamp(val, 0, q_levels - 1) - q_shift;
  }

  auto weights_scales =
      MakeSyntheticTensor(OHWI(dst_channels, scale_zp_batch, 1, num_groups));
  for (float& s : weights_scales.data) {
    s /= static_cast<float>(q_shift);
  }
  Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scales.shape;
  if (with_zero_point) {
    weights_zero_point = MakeSyntheticTensor(weights_scales.shape);
    for (float& zp : weights_zero_point.data) {
      zp *= 0.5f;
    }
  } else {
    weights_zero_point.data.resize(weights_scales.shape.DimensionsProduct(),
                                   0.0f);
  }

  auto weights_ref =
      MakeWeightsFromInt8(weights_q, weights_scales, weights_zero_point);
  TensorFloat32 dst_ref_tensor =
      FullyConnectedRefDifferentWeightsForHeight(weights_ref, src_tensor);
  Tensor<Linear, DataType::kFloat32> bias =
      MakeSyntheticTensor(Linear(dst_channels));
  if (with_bias) {
    for (int b = 0; b < dst_ref_tensor.shape.b; ++b) {
      for (int y = 0; y < dst_ref_tensor.shape.h; ++y) {
        for (int x = 0; x < dst_ref_tensor.shape.w; ++x) {
          for (int c = 0; c < dst_ref_tensor.shape.c; ++c) {
            dst_ref_tensor
                .data[dst_ref_tensor.shape.LinearIndex({b, y, x, c})] +=
                bias.data[c];
          }
        }
      }
    }
  }

  const Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  const DataType float_type = DataType::kFloat16;
  TensorDescriptor src_desc =
      storage == TensorStorageType::kBuffer
          ? TensorDescriptor{float_type, storage, layout, layout_1d}
          : TensorDescriptor{float_type, storage, layout};
  TensorDescriptor dst_desc{float_type, storage, layout};

  WeightsDescription weights_desc;
  if (bits == 8) {
    weights_desc =
        GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_q.shape);
  } else if (bits == 4) {
    weights_desc =
        GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_q.shape);
  } else {
    weights_desc =
        GetFullyConnectedInt2WeightsDesc(env.GetGpuInfo(), weights_q.shape);
  }
  auto scale_desc = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(),
                                                 weights_scales, float_type);
  TensorDescriptor zp_desc;
  if (with_zero_point) {
    zp_desc = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_zero_point,
                                           float_type);
  }
  TensorDescriptor bias_desc;
  if (with_bias) {
    bias_desc = CreateConstantLinearTensorDescriptor(env.GetGpuInfo(),
                                                     float_type, bias);
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_q.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  external_weights.zero_point = with_zero_point ? &zp_desc : nullptr;

  EXPECT_TRUE(SupportsConvWaveMatrixApple(env.GetGpuInfo(), src_desc, dst_desc,
                                          CalculationsPrecision::kF16,
                                          external_weights));
  auto operation = CreateConvWaveMatrixAppleExternalWeights(
      env.GetGpuInfo(), src_desc, dst_desc, external_weights,
      with_bias ? &bias_desc : nullptr, /*src_exp=*/nullptr, batched_weights,
      /*runtime_check=*/{}, pass_dst_shape ? &dst_ref_tensor.shape : nullptr);

  TensorDescriptor weights_td =
      GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> srcs = {&src_td, &weights_td, &scale_desc};
  if (with_zero_point) {
    srcs.push_back(&zp_desc);
  }
  if (with_bias) {
    srcs.push_back(&bias_desc);
  }

  const float eps = GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) *
                    src_channels * 4.0f;
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      srcs, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

}  // namespace

absl::Status ConvWaveMatrixAppleExternalWfloatTest(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights,
    DataType weights_type, bool with_bias) {
  TensorFloat32 src_tensor;
  src_tensor.shape = src_shape;
  src_tensor.data.resize(src_tensor.shape.DimensionsProduct());
  for (int i = 0; i < src_tensor.data.size(); ++i) {
    src_tensor.data[i] = std::sin(0.01f * i);
  }

  const int weights_batch_size = batched_weights ? src_shape.h : 1;
  auto weights_f32 = MakeSyntheticTensor(
      OHWI(dst_channels, weights_batch_size, 1, src_shape.c));
  TensorFloat32 dst_ref_tensor =
      FullyConnectedRefDifferentWeightsForHeight(weights_f32, src_tensor);

  Tensor<Linear, DataType::kFloat32> bias =
      MakeSyntheticTensor(Linear(dst_channels));
  if (with_bias) {
    for (int b = 0; b < dst_ref_tensor.shape.b; ++b) {
      for (int y = 0; y < dst_ref_tensor.shape.h; ++y) {
        for (int x = 0; x < dst_ref_tensor.shape.w; ++x) {
          for (int c = 0; c < dst_ref_tensor.shape.c; ++c) {
            dst_ref_tensor
                .data[dst_ref_tensor.shape.LinearIndex({b, y, x, c})] +=
                bias.data[c];
          }
        }
      }
    }
  }

  const Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  const DataType float_type = DataType::kFloat16;
  TensorDescriptor src_desc{float_type, storage, layout};
  TensorDescriptor dst_desc{float_type, storage, layout};

  WeightsDescription weights_desc =
      GetFullyConnectedWeightsDesc(weights_type, weights_f32.shape);
  TensorDescriptor bias_desc;
  if (with_bias) {
    bias_desc = CreateConstantLinearTensorDescriptor(env.GetGpuInfo(),
                                                     float_type, bias);
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_f32.shape;
  EXPECT_TRUE(SupportsConvWaveMatrixApple(env.GetGpuInfo(), src_desc, dst_desc,
                                          CalculationsPrecision::kF16,
                                          external_weights));
  auto operation = CreateConvWaveMatrixAppleExternalWeights(
      env.GetGpuInfo(), src_desc, dst_desc, external_weights,
      with_bias ? &bias_desc : nullptr, /*src_exp=*/nullptr, batched_weights,
      /*runtime_check=*/{}, &dst_ref_tensor.shape);

  TensorDescriptor weights_td =
      GetTensorDescriptorsForWeightsLayout(weights_f32, weights_desc)[0];
  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_tensor);
  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref_tensor.shape);

  std::vector<TensorDescriptor*> srcs = {&src_td, &weights_td};
  if (with_bias) {
    srcs.push_back(&bias_desc);
  }
  const float eps = GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) *
                    weights_f32.shape.i * 4.0f;
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      srcs, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(operation))));
  TensorFloat32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref_tensor.data));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleExternalWi8Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights,
    int group_size, int scale_zp_batch, bool with_zero_point) {
  return RunExternalQuantizedTest(env, storage, src_shape, dst_channels,
                                  /*bits=*/8, batched_weights, group_size,
                                  scale_zp_batch, with_zero_point);
}

absl::Status ConvWaveMatrixAppleExternalWi4Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights,
    int group_size, bool with_zero_point) {
  return RunExternalQuantizedTest(env, storage, src_shape, dst_channels,
                                  /*bits=*/4, batched_weights, group_size,
                                  /*scale_zp_batch=*/-1, with_zero_point);
}

absl::Status ConvWaveMatrixAppleExternalWi2Test(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, bool batched_weights,
    int group_size, bool with_zero_point) {
  return RunExternalQuantizedTest(env, storage, src_shape, dst_channels,
                                  /*bits=*/2, batched_weights, group_size,
                                  /*scale_zp_batch=*/-1, with_zero_point);
}

absl::Status ConvWaveMatrixAppleExternalScalarQuantTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const BHWC src_shape(1, 2, 19, 64);
  const int dst_channels = 48;
  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);

  for (const int bits : {8, 4, 2}) {
    const int q_levels = 1 << bits;
    const int q_shift = q_levels / 2;
    Tensor<OHWI, DataType::kInt8> weights_q;
    weights_q.shape = OHWI(dst_channels, 1, 1, src_shape.c);
    weights_q.data.resize(weights_q.shape.DimensionsProduct());
    auto weights_f32 = MakeSyntheticTensor(weights_q.shape);
    for (int i = 0; i < weights_q.data.size(); ++i) {
      const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * q_levels);
      weights_q.data[i] = std::clamp(val, 0, q_levels - 1) - q_shift;
    }

    const float scale_val = 0.75f / static_cast<float>(q_shift);
    for (const bool with_zp : {false, true}) {
      const float zp_val = with_zp ? 0.25f : 0.0f;
      auto weights_ref = MakeWeightsFromInt8(weights_q, scale_val, zp_val);
      TensorFloat32 dst_ref =
          FullyConnectedRefDifferentWeightsForHeight(weights_ref, src_tensor);

      WeightsDescription weights_desc =
          bits == 8 ? GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(),
                                                       weights_q.shape)
                    : (bits == 4 ? GetFullyConnectedInt4WeightsDesc(
                                       env.GetGpuInfo(), weights_q.shape)
                                 : GetFullyConnectedInt2WeightsDesc(
                                       env.GetGpuInfo(), weights_q.shape));
      TensorDescriptor weights_td =
          GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

      // Test both inline scalar uniform args and 1-element tensor descriptors.
      for (const bool use_tensor_scalar : {false, true}) {
        TensorDescriptor src_desc{DataType::kFloat16, storage, Layout::kHWC};
        TensorDescriptor dst_desc{DataType::kFloat16, storage, Layout::kHWC};

        Tensor<OHWI, DataType::kFloat32> scale_t;
        scale_t.shape = OHWI(1, 1, 1, 1);
        scale_t.data = {scale_val};
        Tensor<OHWI, DataType::kFloat32> zp_t;
        zp_t.shape = OHWI(1, 1, 1, 1);
        zp_t.data = {zp_val};
        TensorDescriptor scale_td = ScaleOrZeroPointToTensorDesc(
            env.GetGpuInfo(), scale_t, DataType::kFloat16);
        TensorDescriptor zp_td = ScaleOrZeroPointToTensorDesc(
            env.GetGpuInfo(), zp_t, DataType::kFloat16);

        ExternalWeights ext;
        ext.desc = weights_desc;
        ext.shape = weights_q.shape;
        ext.scale_zp_shape = OHWI(1, 1, 1, 1);
        if (use_tensor_scalar) {
          ext.scale = &scale_td;
          if (with_zp) ext.zero_point = &zp_td;
        } else {
          ext.scalar_scale = scale_val;
          if (with_zp) ext.scalar_zero_point = zp_val;
        }
        auto op = CreateConvWaveMatrixAppleExternalWeights(
            env.GetGpuInfo(), src_desc, dst_desc, ext);

        TensorDescriptor src_td = src_desc;
        src_td.UploadData(src_tensor);
        TensorDescriptor dst_td = dst_desc;
        dst_td.SetBHWCShape(dst_ref.shape);
        std::vector<TensorDescriptor*> srcs = {&src_td, &weights_td};
        if (use_tensor_scalar) {
          srcs.push_back(&scale_td);
          if (with_zp) srcs.push_back(&zp_td);
        }
        ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
            srcs, {&dst_td},
            std::make_unique<ConvWaveMatrixApple>(std::move(op))));
        TensorFloat32 dst_tensor;
        dst_td.DownloadData(&dst_tensor);
        const float eps =
            GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) *
            src_shape.c * 4.0f;
        EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleExternalWeightsPackedGroupsTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // Test both average_task_size <= 32 (wg_m=1) and > 32 (wg_m=2).
  for (const int seq_len : {64, 383}) {
    const BHWC src_shape(1, 1, seq_len, 128);
    const int dst_channels = 64;
    const int weights_batch_size = 16;
    const int num_groups_per_item = 4;

    Tensor<OHWI, DataType::kInt8> weights_i4;
    weights_i4.shape = OHWI(dst_channels, weights_batch_size, 1, src_shape.c);
    weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
    auto weights_f32 = MakeSyntheticTensor(weights_i4.shape);
    for (int i = 0; i < weights_i4.data.size(); ++i) {
      const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * 16.0f);
      weights_i4.data[i] = std::clamp(val, 0, 15) - 8;
    }
    auto weights_scales =
        MakeSyntheticTensor(OHWI(dst_channels, weights_batch_size, 1, 4));
    for (float& s : weights_scales.data) {
      s /= 8.0f;
    }
    auto weights_zp = MakeSyntheticTensor(weights_scales.shape);
    for (float& z : weights_zp.data) {
      z *= 0.5f;
    }
    auto weights_ref =
        MakeWeightsFromInt8(weights_i4, weights_scales, weights_zp);

    TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
    TensorInt32 group_ids = GenerateGroupIds(
        BHWC(1, 1, src_shape.w, num_groups_per_item), weights_batch_size);
    TensorFloat32 dst_ref =
        ConvolutionWithIds(src_tensor, weights_ref, group_ids);

    auto [groups_map, groups_sizes] =
        GroupsMapReference(group_ids, weights_batch_size);
    auto [packed_groups_map, groups_offsets] =
        PackedGroupsMapReference(groups_map, groups_sizes);
    auto src_packed = RemapToReference(src_tensor, packed_groups_map);
    BHWC dst_packed_shape = src_packed.shape;
    dst_packed_shape.c = dst_channels;

    TensorDescriptor src_desc{DataType::kFloat16, storage, Layout::kHWC};
    TensorDescriptor dst_desc{DataType::kFloat16, storage, Layout::kHWC};

    WeightsDescription weights_desc =
        GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
    auto scale_desc = ScaleOrZeroPointToTensorDesc(
        env.GetGpuInfo(), weights_scales, DataType::kFloat16);
    auto zp_desc = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_zp,
                                                DataType::kFloat16);

    ConvRuntimeCheckDesc::PackedGroups packed_groups;
    packed_groups.params_offset = 0;
    packed_groups.num_groups = weights_batch_size;
    packed_groups.max_group_size = src_shape.w;
    ConvRuntimeCheckDesc runtime_check;
    runtime_check.packed_groups = packed_groups;

    ExternalWeights ext;
    ext.desc = weights_desc;
    ext.shape = weights_i4.shape;
    ext.scale_zp_shape = weights_scales.shape;
    ext.scale = &scale_desc;
    ext.zero_point = &zp_desc;

    auto conv = CreateConvWaveMatrixAppleExternalWeights(
        env.GetGpuInfo(), src_desc, dst_desc, ext, /*bias=*/nullptr,
        /*src_exp=*/nullptr, /*different_weights_for_height=*/true,
        runtime_check, &dst_packed_shape);

    TensorDescriptor weights_td =
        GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);
    src_desc.UploadData(src_packed);

    std::vector<int32_t> runtime_params_cpu(weights_batch_size * 2, 0);
    for (int i = 0; i < weights_batch_size; ++i) {
      runtime_params_cpu[i] = groups_sizes.data[i];
      runtime_params_cpu[weights_batch_size + i] = groups_offsets.data[i];
    }
    TensorDescriptor runtime_params_td(
        DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
    runtime_params_td.SetBHWCShape(BHWC(1, 1, 1, weights_batch_size * 2));
    runtime_params_td.UploadData(runtime_params_cpu.data());

    dst_desc.SetBHWCShape(dst_packed_shape);
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        {&src_desc, &weights_td, &scale_desc, &zp_desc, &runtime_params_td},
        {&dst_desc}, std::make_unique<ConvWaveMatrixApple>(std::move(conv))));

    TensorFloat32 dst_packed;
    dst_desc.DownloadData(&dst_packed);
    auto dst_tensor =
        RemapFromReference(dst_packed, packed_groups_map, num_groups_per_item);
    const float eps =
        GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) * 4.0f *
        src_shape.c;
    EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleExternalWeightsRuntimeTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // Test softmax input activation + runtime src_end_ch + runtime dst_end_ch +
  // bias with grouped Wi4 ExternalWeights.
  const int src_channels = 64;
  const int dst_channels = 48;
  const int src_end_ch = 21;
  const int dst_end_ch = 36;
  const float kSoftmaxMaskValue = 0.0f;
  const BHWC src_shape(1, 4, 19, src_channels);

  Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, src_shape.h, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  auto weights_f32 = MakeSyntheticTensor(weights_i4.shape);
  for (int i = 0; i < weights_i4.data.size(); ++i) {
    const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * 16.0f);
    weights_i4.data[i] = std::clamp(val, 0, 15) - 8;
  }
  auto weights_scales =
      MakeSyntheticTensor(OHWI(dst_channels, src_shape.h, 1, 4));
  for (float& s : weights_scales.data) {
    s /= 8.0f;
  }
  auto weights_zp = MakeSyntheticTensor(weights_scales.shape);
  for (float& z : weights_zp.data) {
    z *= 0.25f;
  }
  auto weights_ref =
      MakeWeightsFromInt8(weights_i4, weights_scales, weights_zp);
  auto bias = MakeSyntheticTensor(Linear(dst_channels));

  TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
  TensorFloat32 src_exp =
      MakeSyntheticTensor(BHWC(src_shape.b, src_shape.h, src_shape.w, 4));
  for (int y = 0; y < src_shape.h; ++y) {
    for (int x = 0; x < src_shape.w; ++x) {
      src_exp.data[src_exp.shape.LinearIndex({0, y, x, 0})] = 0.25f;
      src_exp.data[src_exp.shape.LinearIndex({0, y, x, 1})] = 0.5f;
    }
  }

  const BHWC dst_shape(1, src_shape.h, src_shape.w, dst_channels);
  TensorFloat32 dst_ref = MakeZeroTensor(dst_shape);
  for (int y = 0; y < src_shape.h; ++y) {
    for (int x = 0; x < src_shape.w; ++x) {
      const float exp_scale =
          src_exp.data[src_exp.shape.LinearIndex({0, y, x, 0})];
      const float exp_max =
          src_exp.data[src_exp.shape.LinearIndex({0, y, x, 1})];
      for (int o = 0; o < dst_end_ch; ++o) {
        float sum = bias.data[o];
        for (int i = 0; i < src_end_ch; ++i) {
          const float s =
              src_tensor.data[src_tensor.shape.LinearIndex({0, y, x, i})];
          const float act = std::exp(s - exp_max) * exp_scale;
          const float w =
              weights_ref.data[weights_ref.shape.LinearIndex({o, y, 0, i})];
          sum += act * w;
        }
        dst_ref.data[dst_ref.shape.LinearIndex({0, y, x, o})] = sum;
      }
    }
  }

  TensorDescriptor src_desc{DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor dst_desc{DataType::kFloat16, storage, Layout::kHWC};
  TensorDescriptor bias_td = CreateConstantLinearTensorDescriptor(
      env.GetGpuInfo(), DataType::kFloat16, bias);
  TensorDescriptor src_exp_td{DataType::kFloat16, storage, Layout::kHWC};
  src_exp_td.UploadData(src_exp);

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_i4.shape);
  auto scale_td = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_scales,
                                               DataType::kFloat16);
  auto zp_td = ScaleOrZeroPointToTensorDesc(env.GetGpuInfo(), weights_zp,
                                            DataType::kFloat16);

  ExternalWeights ext;
  ext.desc = weights_desc;
  ext.shape = weights_i4.shape;
  ext.scale_zp_shape = weights_scales.shape;
  ext.scale = &scale_td;
  ext.zero_point = &zp_td;

  ConvRuntimeCheckDesc runtime_check;
  runtime_check.src_end_ch_index = 0;
  runtime_check.dst_end_ch_index = 1;
  runtime_check.softmax_mask_value = kSoftmaxMaskValue;

  auto op = CreateConvWaveMatrixAppleExternalWeights(
      env.GetGpuInfo(), src_desc, dst_desc, ext, &bias_td, &src_exp_td,
      /*different_weights_for_height=*/true, runtime_check, &dst_shape);

  TensorDescriptor weights_td =
      GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);
  src_desc.UploadData(src_tensor);
  TensorDescriptor params_td(DataType::kInt32, TensorStorageType::kBuffer,
                             Layout::kLinear);
  params_td.SetBHWCShape(BHWC(1, 1, 1, 2));
  const int32_t runtime_params[2] = {src_end_ch, dst_end_ch};
  params_td.UploadData(runtime_params);

  dst_desc.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_desc, &weights_td, &scale_td, &zp_td, &bias_td, &src_exp_td,
       &params_td},
      {&dst_desc}, std::make_unique<ConvWaveMatrixApple>(std::move(op))));

  TensorFloat32 dst_tensor;
  dst_desc.DownloadData(&dst_tensor);
  const float eps = GetEpsilon(CalculationsPrecision::kF16, env.GetGpuInfo()) *
                    src_channels * 4.0f;
  for (int offset = 0; offset < dst_tensor.data.size();
       offset += dst_channels) {
    std::vector<float> actual(dst_tensor.data.begin() + offset,
                              dst_tensor.data.begin() + offset + dst_end_ch);
    std::vector<float> expected(dst_ref.data.begin() + offset,
                                dst_ref.data.begin() + offset + dst_end_ch);
    EXPECT_THAT(actual, Pointwise(FloatNear(eps), expected));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleExternalWeightsSchedulesTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // 1. Default 2x2, stage_k_steps=2, double-buffered (`dst_shape == nullptr`)
  //    with non-power-of-2 group size (src_group_slices = 3, unhoisted) and
  //    unaligned src_slices (24 % 16 != 0).
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 3, 21, 96), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/true, /*group_size=*/12, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/true, /*pass_dst_shape=*/false));

  // 2. Small-grid 2x1, stage_k_steps=2, double-buffered with hoisted scale &
  //    always_new_group_per_stage (group_size = 8 -> src_group_slices = 2).
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 3, 21, 96), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/true, /*group_size=*/8, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/true, /*pass_dst_shape=*/true));

  // 3. Hoisted scale with cached last_src_group_id (src_group_slices = 32 >
  //    stage_k_slices = 16) and group_size = 4 (src_group_slices = 1).
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 1, 35, 256), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/false, /*group_size=*/128, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/false, /*pass_dst_shape=*/false));
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 1, 35, 64), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/false, /*group_size=*/4, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/false, /*with_bias=*/false, /*pass_dst_shape=*/true));

  // 4. Single-buffered 2x2, stage_k_steps=2 (`double_buffer_weights = false`)
  //    for moderate quantized grids (`4 * cu < tgs_2x2 <= 16 * cu`; 192 TGs).
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 1, 1024, 64), /*dst_channels=*/768, /*bits=*/4,
      /*batched_weights=*/false, /*group_size=*/32, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/true, /*pass_dst_shape=*/true));

  // 5. Float weights 4x1, stage_k_steps=2 (`total_m >= 256`, non-batched) with
  //    unaligned M and dst_channels.
  ABSL_RETURN_IF_ERROR(ConvWaveMatrixAppleExternalWfloatTest(
      env, storage, BHWC(1, 1, 260, 64), /*dst_channels=*/77,
      /*batched_weights=*/false, DataType::kFloat16, /*with_bias=*/true));

  // 6. Small src/dst channels exercising `k_tiles = 1`, `n_tiles = 1`,
  //    `stage_k_steps = 1`, `need_load_guard`, and unaligned `src_slices`.
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 2, 17, 44), /*dst_channels=*/37, /*bits=*/4,
      /*batched_weights=*/false, /*group_size=*/-1, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/false, /*pass_dst_shape=*/true));
  ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
      env, storage, BHWC(1, 2, 17, 16), /*dst_channels=*/13, /*bits=*/8,
      /*batched_weights=*/false, /*group_size=*/-1, /*scale_zp_batch=*/-1,
      /*with_zero_point=*/true, /*with_bias=*/true, /*pass_dst_shape=*/true));

  // 7. `kDHWBCC4` physical layout on buffer storage.
  if (storage == TensorStorageType::kBuffer) {
    ABSL_RETURN_IF_ERROR(RunExternalQuantizedTest(
        env, storage, BHWC(1, 3, 21, 96), /*dst_channels=*/80, /*bits=*/4,
        /*batched_weights=*/true, /*group_size=*/16, /*scale_zp_batch=*/-1,
        /*with_zero_point=*/true, /*with_bias=*/true, /*pass_dst_shape=*/false,
        TensorDescriptor::PhysicalLayout1D::kDHWBCC4));
  }
  return absl::OkStatus();
}

namespace {

absl::Status RunInt8ExternalBuiltInTest(
    TestExecutionEnvironment& env, TensorStorageType storage,
    const BHWC& src_shape, int dst_channels, int bits, bool batched_weights,
    bool signed_int8_weights = false,
    TensorDescriptor::PhysicalLayout1D layout_1d =
        TensorDescriptor::PhysicalLayout1D::kDCHWBC4) {
  const int weights_h = batched_weights ? src_shape.h : 1;
  const OHWI weights_shape(dst_channels, weights_h, 1, src_shape.c);
  Tensor<OHWI, DataType::kInt8> weights_q;
  weights_q.shape = weights_shape;
  weights_q.data.resize(weights_shape.DimensionsProduct());
  auto weights_f32 = MakeSyntheticTensor(weights_shape);
  const int q_levels = 1 << bits;
  const int q_shift = q_levels / 2;
  for (int i = 0; i < weights_q.data.size(); ++i) {
    const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * q_levels);
    weights_q.data[i] =
        static_cast<int8_t>(std::clamp(val, 0, q_levels - 1) - q_shift);
  }
  auto src_i8 = MakeSyntheticInt8Tensor(src_shape);
  const TensorInt32 dst_ref = FullyConnectedReference(src_i8, weights_q);

  const Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_desc =
      storage == TensorStorageType::kBuffer
          ? TensorDescriptor{DataType::kInt8, storage, layout, layout_1d}
          : TensorDescriptor{DataType::kInt8, storage, layout};
  TensorDescriptor dst_desc{DataType::kInt32, storage, layout};

  WeightsDescription weights_desc;
  if (bits == 8) {
    weights_desc =
        GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(), weights_q.shape);
    if (signed_int8_weights) {
      weights_desc.type = DataType::kInt8;
    }
  } else if (bits == 4) {
    weights_desc =
        GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(), weights_q.shape);
  } else {
    weights_desc =
        GetFullyConnectedInt2WeightsDesc(env.GetGpuInfo(), weights_q.shape);
  }
  TensorDescriptor weights_td =
      GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

  ExternalWeights ext;
  ext.desc = weights_desc;
  ext.shape = weights_q.shape;
  EXPECT_TRUE(
      SupportsConvWaveMatrixAppleInt8(env.GetGpuInfo(), src_desc, dst_desc,
                                      ext));
  ConvWaveMatrixApple op =
      CreateConvWaveMatrixAppleInt8(env.GetGpuInfo(), src_desc, dst_desc, ext);

  TensorDescriptor src_td = src_desc;
  src_td.UploadData(src_i8);
  TensorDescriptor dst_td = dst_desc;
  dst_td.SetBHWCShape(dst_ref.shape);
  ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
      {&src_td, &weights_td}, {&dst_td},
      std::make_unique<ConvWaveMatrixApple>(std::move(op))));

  TensorInt32 dst_tensor;
  dst_td.DownloadData(&dst_tensor);
  EXPECT_EQ(dst_tensor.data, dst_ref.data);
  return absl::OkStatus();
}

}  // namespace

absl::Status ConvWaveMatrixAppleInt8ExternalWi4Test(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  for (const auto& [src_shape, dst_ch, batched] :
       std::vector<std::tuple<BHWC, int, bool>>{
           {BHWC(1, 3, 17, 128), 128, false},
           {BHWC(1, 3, 19, 44), 37, false},
           {BHWC(1, 2, 11, 13), 15, false},
           {BHWC(1, 6, 17, 64), 80, true},
           {BHWC(1, 5, 19, 20), 37, true},
       }) {
    ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
        env, storage, src_shape, dst_ch, /*bits=*/4, batched));
    if (storage == TensorStorageType::kBuffer) {
      ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
          env, storage, src_shape, dst_ch, /*bits=*/4, batched,
          /*signed_int8_weights=*/false,
          TensorDescriptor::PhysicalLayout1D::kDHWBCC4));
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8ExternalWi8Test(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  for (const bool signed_i8 : {false, true}) {
    ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
        env, storage, BHWC(1, 3, 17, 96), /*dst_channels=*/80, /*bits=*/8,
        /*batched_weights=*/false, signed_i8));
    ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
        env, storage, BHWC(1, 4, 19, 44), /*dst_channels=*/37, /*bits=*/8,
        /*batched_weights=*/true, signed_i8));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8ExternalWi2Test(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 3, 17, 96), /*dst_channels=*/80, /*bits=*/2,
      /*batched_weights=*/false));
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 4, 19, 44), /*dst_channels=*/37, /*bits=*/2,
      /*batched_weights=*/true));
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8ExternalBatchTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  for (const int bits : {8, 4, 2}) {
    ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
        env, storage, BHWC(3, 2, 17, 64), /*dst_channels=*/80, bits,
        /*batched_weights=*/false));
    ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
        env, storage, BHWC(2, 4, 19, 44), /*dst_channels=*/37, bits,
        /*batched_weights=*/true));
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8ExternalWithSrcQuantizationTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  const BHWC src_shape(1, 3, 39, 128);
  const int dst_channels = 128;

  for (const int bits : {4, 8}) {
    const int q_levels = 1 << bits;
    const int q_shift = q_levels / 2;
    Tensor<OHWI, DataType::kInt8> weights_q;
    weights_q.shape = OHWI(dst_channels, 1, 1, src_shape.c);
    weights_q.data.resize(weights_q.shape.DimensionsProduct());
    auto weights_f32 = MakeSyntheticTensor(weights_q.shape);
    for (int i = 0; i < weights_q.data.size(); ++i) {
      const int val = static_cast<int>((weights_f32.data[i] + 1.0f) * q_levels);
      weights_q.data[i] =
          static_cast<int8_t>(std::clamp(val, 0, q_levels - 1) - q_shift);
    }
    auto weights_scale = MakeSyntheticTensor(Linear(dst_channels));
    for (float& scale : weights_scale.data) {
      scale /= static_cast<float>(q_shift);
    }
    auto weights_zp = MakeSyntheticTensor(Linear(dst_channels));

    TensorFloat32 src_tensor = MakeSyntheticTensor(src_shape);
    for (float& val : src_tensor.data) {
      val = val * 2.0f + 2.5f;
    }

    for (const bool with_zp : {false, true}) {
      FullyConnectedAttributes attr;
      attr.weights = MakeWeightsFromInt8(weights_q, weights_scale,
                                         with_zp ? &weights_zp : nullptr);
      attr.bias = MakeZeroTensor(Linear(dst_channels));
      const TensorFloat32 dst_ref = FullyConnectedReference(attr, src_tensor);

      const DataType float_type = DataType::kFloat16;
      TensorDescriptor src_i8_td{DataType::kInt8, storage, Layout::kHWC};
      TensorDescriptor src_params_td;
      {
        OperationDef op_def;
        op_def.src_tensors.push_back({float_type, storage, Layout::kHWC});
        op_def.dst_tensors.push_back(src_i8_td);
        op_def.dst_tensors.push_back({float_type, storage, Layout::kHWC});
        std::unique_ptr<GPUOperation> q_op =
            CreateQuantization(op_def, PackedType::kInt8C4, env.GetGpuInfo(),
                               src_tensor.shape, with_zp);
        TensorDescriptor src_td = op_def.src_tensors[0];
        src_td.UploadData(src_tensor);
        src_i8_td.SetBHWCShape(src_tensor.shape);
        src_params_td = op_def.dst_tensors[1];
        BHWC params_shape = src_tensor.shape;
        params_shape.c = with_zp ? 3 : 2;
        src_params_td.SetBHWCShape(params_shape);
        ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
            {&src_td}, {&src_i8_td, &src_params_td}, std::move(q_op)));
      }

      TensorDescriptor scale_td = CreateConstantLinearTensorDescriptor(
          env.GetGpuInfo(), float_type, weights_scale);
      TensorDescriptor zp_td;
      if (with_zp) {
        zp_td = CreateConstantLinearTensorDescriptor(env.GetGpuInfo(),
                                                     float_type, weights_zp);
      }
      Tensor<Linear, DataType::kInt32> weights_sum_i =
          GetWeightsAccumulatedInputChannels(weights_q);
      TensorDescriptor sum_i_td =
          CreateConstantLinearTensorDescriptor(env.GetGpuInfo(), weights_sum_i);

      WeightsDescription weights_desc =
          bits == 4 ? GetFullyConnectedInt4WeightsDesc(env.GetGpuInfo(),
                                                       weights_q.shape)
                    : GetFullyConnectedInt8WeightsDesc(env.GetGpuInfo(),
                                                       weights_q.shape);
      TensorDescriptor weights_td =
          GetTensorDescriptorForWeightsLayout(weights_q, weights_desc);

      ExternalWeights ext;
      ext.desc = weights_desc;
      ext.shape = weights_q.shape;
      ext.scale = &scale_td;
      ext.zero_point = with_zp ? &zp_td : nullptr;

      TensorDescriptor dst_i32_desc{DataType::kInt32, storage, Layout::kHWC};
      ConvWaveMatrixApple conv = CreateConvWaveMatrixAppleInt8(
          env.GetGpuInfo(), src_i8_td, dst_i32_desc, ext);

      TensorDescriptor dequant_dst{float_type, storage, Layout::kHWC};
      GPUOperation dequant_op = CreateDequantization(
          weights_q.shape, env.GetGpuInfo(), dst_i32_desc, dequant_dst,
          src_params_td, sum_i_td, scale_td, with_zp ? &zp_td : nullptr);
      ABSL_RETURN_IF_ERROR(conv.AddOperation(env.GetGpuInfo(), &dequant_op));

      TensorDescriptor dst_td = dequant_dst;
      dst_td.SetBHWCShape(dst_ref.shape);
      std::vector<TensorDescriptor*> srcs = {
          &src_i8_td, &weights_td, &src_params_td, &sum_i_td, &scale_td};
      if (with_zp) srcs.push_back(&zp_td);
      ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
          srcs, {&dst_td},
          std::make_unique<ConvWaveMatrixApple>(std::move(conv))));
      TensorFloat32 dst_tensor;
      dst_td.DownloadData(&dst_tensor);
      float eps = 0.01f * weights_q.shape.i * (with_zp ? 2.0f : 1.0f);
      EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
    }
  }
  return absl::OkStatus();
}

absl::Status ConvWaveMatrixAppleInt8ExternalSchedulesTest(
    TestExecutionEnvironment& env, TensorStorageType storage) {
  // Bucket 1: `src_slices <= 4` (`k_tiles=1, stage_k_steps=1`) + `n_tiles=1`.
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 2, 17, 16), /*dst_channels=*/13, /*bits=*/4,
      /*batched_weights=*/false));
  // Bucket 2: `src_slices in (4, 8]` (`k_tiles=2, stage_k_steps=1`), unaligned.
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 2, 19, 28), /*dst_channels=*/45, /*bits=*/4,
      /*batched_weights=*/false));
  // Bucket 3: `src_slices in (8, 16]` (`k_tiles=4, stage_k_steps=1`), aligned
  // and unaligned (`n_tiles=1` and `n_tiles=2`).
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 2, 19, 44), /*dst_channels=*/16, /*bits=*/4,
      /*batched_weights=*/false));
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 2, 19, 64), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/true));
  // Bucket 4: `src_slices > 16` (`k_tiles=4, stage_k_steps=2`), unaligned (24)
  // and aligned (64, `use_fast_linear_step = true`).
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 3, 21, 96), /*dst_channels=*/80, /*bits=*/4,
      /*batched_weights=*/true));
  ABSL_RETURN_IF_ERROR(RunInt8ExternalBuiltInTest(
      env, storage, BHWC(1, 1, 65, 256), /*dst_channels=*/133, /*bits=*/4,
      /*batched_weights=*/false));
  return absl::OkStatus();
}

}  // namespace ml_drift
