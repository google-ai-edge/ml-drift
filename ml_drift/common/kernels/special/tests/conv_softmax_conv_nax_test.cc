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

#include "ml_drift/common/kernels/special/conv_softmax_conv_nax.h"

#include <cmath>
#include <memory>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/kernels/tests/kernel_test.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_ref_ops.h"
#include "ml_drift/common/task/testing_util.h"
#include "ml_drift/common/tensor.h"

namespace ml_drift {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::Test;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;
using ::testing::WithParamInterface;

TensorFloat32 Conv1x1BatchedHeight(
    const TensorFloat32& src, const Tensor<OHWI, DataType::kFloat32>& weights) {
  const BHWC dst_shape(src.shape.b, src.shape.h, src.shape.w, weights.shape.o);
  TensorFloat32 dst = MakeZeroTensor(dst_shape);
  for (int b = 0; b < dst.shape.b; ++b) {
    for (int dst_y = 0; dst_y < dst.shape.h; ++dst_y) {
      for (int dst_x = 0; dst_x < dst.shape.w; ++dst_x) {
        for (int dst_ch = 0; dst_ch < dst.shape.c; ++dst_ch) {
          float sum = 0.0f;
          for (int src_ch = 0; src_ch < src.shape.c; ++src_ch) {
            const int src_index =
                src.shape.LinearIndex({b, dst_y, dst_x, src_ch});
            const int f_index =
                weights.shape.LinearIndex({dst_ch, 0, dst_y, src_ch});
            sum += src.data[src_index] * weights.data[f_index];
          }
          dst.data[dst.shape.LinearIndex({b, dst_y, dst_x, dst_ch})] = sum;
        }
      }
    }
  }
  return dst;
}

TensorFloat32 MakeScaledSynthetic(const BHWC& shape, float scale) {
  TensorFloat32 t = MakeSyntheticTensor(shape);
  for (float& v : t.data) {
    v *= scale;
  }
  return t;
}

Tensor<OHWI, DataType::kFloat32> MakeScaledSynthetic(const OHWI& shape,
                                                     float scale) {
  Tensor<OHWI, DataType::kFloat32> t = MakeSyntheticTensor(shape);
  for (float& v : t.data) {
    v *= scale;
  }
  return t;
}

void RunConvSoftmaxConvNaxCase(
    TensorStorageType storage_type, const BHWC& src_shape, int interm_ch,
    int dst_ch, bool softmax, bool f32_accum,
    const ConvSoftmaxConvNax::KernelParams* explicit_params = nullptr) {
  const Layout layout = src_shape.b > 1 ? Layout::kBHWC : Layout::kHWC;
  OperationDef op_def;
  op_def.src_tensors.push_back({DataType::kFloat16, storage_type, layout});
  op_def.dst_tensors.push_back({DataType::kFloat16, storage_type, layout});

  const float scale = softmax ? 0.25f : 0.1f;
  const TensorFloat32 src_tensor = MakeScaledSynthetic(src_shape, scale);
  const Tensor<OHWI, DataType::kFloat32> weights0 =
      MakeScaledSynthetic(OHWI(interm_ch, 1, src_shape.h, src_shape.c), scale);
  const Tensor<OHWI, DataType::kFloat32> weights1 =
      MakeScaledSynthetic(OHWI(dst_ch, 1, src_shape.h, interm_ch), scale);

  TensorFloat32 interm = Conv1x1BatchedHeight(src_tensor, weights0);
  if (softmax) {
    SoftmaxAttributes attr;
    attr.axis = Axis::kChannels;
    interm = SoftmaxReference(attr, interm);
  }
  const TensorFloat32 dst_ref = Conv1x1BatchedHeight(interm, weights1);

  ConvSoftmaxConvNax::WeightsDesc weights_desc;
  weights_desc.constant = true;
  weights_desc.weights0 = &weights0;
  weights_desc.weights1 = &weights1;
  ConvSoftmaxConvNax operation =
      explicit_params != nullptr
          ? CreateConvSoftmaxConvNax(exec_env->GetGpuInfo(), op_def,
                                     weights_desc, *explicit_params)
          : CreateConvSoftmaxConvNax(exec_env->GetGpuInfo(), op_def,
                                     weights_desc, softmax, f32_accum);

  TensorFloat32 dst_tensor;
  ABSL_ASSERT_OK(exec_env->ExecuteGPUOperation(
      src_tensor, std::make_unique<ConvSoftmaxConvNax>(std::move(operation)),
      dst_ref.shape, &dst_tensor));
  const float eps = f32_accum ? 1e-2f : 5e-2f;
  EXPECT_THAT(dst_tensor.data, Pointwise(FloatNear(eps), dst_ref.data));
}

class ConvSoftmaxConvNaxTest : public Test,
                               public WithParamInterface<TensorStorageType> {
 public:
  void SetUp() override {
    OperationDef op_def;
    op_def.src_tensors.push_back(
        {DataType::kFloat16, GetParam(), Layout::kHWC});
    op_def.dst_tensors.push_back(
        {DataType::kFloat16, GetParam(), Layout::kHWC});
    if (!IsConvSoftmaxConvNaxSupported(exec_env->GetGpuInfo(), op_def,
                                       CalculationsPrecision::kF16, 64, 64,
                                       64)) {
      GTEST_SKIP() << "ConvSoftmaxConvNax is not supported on this device.";
    }
    if (!exec_env->IsStorageSupported(GetParam(), DataType::kFloat16)) {
      GTEST_SKIP() << "Unsupported storage: " << ToString(GetParam());
    }
  }
};

TEST_P(ConvSoftmaxConvNaxTest, SoftmaxHeadDim40Unaligned) {
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 4, 37, 40), /*interm_ch=*/100,
                            /*dst_ch=*/40, /*softmax=*/true,
                            /*f32_accum=*/true);
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 4, 37, 40), /*interm_ch=*/100,
                            /*dst_ch=*/40, /*softmax=*/true,
                            /*f32_accum=*/false);

  // Explicit `f16_softmax && !f32_accum` without `prescale_q_log2` on unaligned
  // `interm_ch` (exercises tail masking and step-0 `half` delta clamping).
  ConvSoftmaxConvNax::KernelParams f16_no_prescale =
      PickConvSoftmaxConvNaxParams(exec_env->GetGpuInfo(), 40, 100, 40,
                                   /*softmax=*/true, /*f32_accum=*/false);
  f16_no_prescale.f16_softmax = true;
  f16_no_prescale.prescale_q_log2 = false;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 4, 37, 40), /*interm_ch=*/100,
                            /*dst_ch=*/40, /*softmax=*/true,
                            /*f32_accum=*/false, &f16_no_prescale);

  ConvSoftmaxConvNax::KernelParams f16_stream_q = f16_no_prescale;
  f16_stream_q.stream_q = true;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 4, 37, 40), /*interm_ch=*/100,
                            /*dst_ch=*/40, /*softmax=*/true,
                            /*f32_accum=*/false, &f16_stream_q);
}

TEST_P(ConvSoftmaxConvNaxTest, NoSoftmaxAsymmetricChannels) {
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 3, 45, 48), /*interm_ch=*/75,
                            /*dst_ch=*/80, /*softmax=*/false,
                            /*f32_accum=*/true);
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 3, 45, 48), /*interm_ch=*/75,
                            /*dst_ch=*/80, /*softmax=*/false,
                            /*f32_accum=*/false);
}

TEST_P(ConvSoftmaxConvNaxTest, HeadDim128Variants) {
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 64, 128), /*interm_ch=*/128,
                            /*dst_ch=*/128, /*softmax=*/true,
                            /*f32_accum=*/true);

  ConvSoftmaxConvNax::KernelParams dsplit_params;
  dsplit_params.m_tiles = 2;
  dsplit_params.interm_tiles = 2;
  dsplit_params.k0_tiles = 2;
  dsplit_params.n1_tiles = 2;
  dsplit_params.d_split = 2;
  dsplit_params.wg_m = 2;
  dsplit_params.softmax = true;
  dsplit_params.f32_accum = true;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 64, 128), /*interm_ch=*/128,
                            /*dst_ch=*/128, /*softmax=*/true,
                            /*f32_accum=*/true, &dsplit_params);

  ConvSoftmaxConvNax::KernelParams stream_q_params;
  stream_q_params.m_tiles = 2;
  stream_q_params.interm_tiles = 2;
  stream_q_params.k0_tiles = 2;
  stream_q_params.n1_tiles = 2;
  stream_q_params.stream_q = true;
  stream_q_params.wg_m = 4;
  stream_q_params.softmax = true;
  stream_q_params.f32_accum = true;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 64, 128), /*interm_ch=*/128,
                            /*dst_ch=*/128, /*softmax=*/true,
                            /*f32_accum=*/true, &stream_q_params);

  ConvSoftmaxConvNax::KernelParams launch_order_params =
      PickConvSoftmaxConvNaxParams(exec_env->GetGpuInfo(), 128, 128, 128,
                                   /*softmax=*/true, /*f32_accum=*/false);
  launch_order_params.work_group_launch_order = int3(2, 0, 1);
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 3, 65, 128), /*interm_ch=*/128,
                            /*dst_ch=*/128, /*softmax=*/true,
                            /*f32_accum=*/false, &launch_order_params);
}

TEST_P(ConvSoftmaxConvNaxTest, HeadDim256And512) {
  for (int d : {256, 512}) {
    for (bool softmax : {true, false}) {
      for (bool f32_accum : {true, false}) {
        RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 37, d),
                                  /*interm_ch=*/100, /*dst_ch=*/d, softmax,
                                  f32_accum);
      }
    }
  }

  // Unaligned and asymmetric head_dim > 128.
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 37, 200), /*interm_ch=*/100,
                            /*dst_ch=*/200, /*softmax=*/true,
                            /*f32_accum=*/true);
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 37, 256), /*interm_ch=*/100,
                            /*dst_ch=*/512, /*softmax=*/true,
                            /*f32_accum=*/true);

  // Explicit `stage_q_in_tg` and `d_split = 8` paths.
  ConvSoftmaxConvNax::KernelParams tgq_params;
  tgq_params.m_tiles = 1;
  tgq_params.interm_tiles = 2;
  tgq_params.k0_tiles = 2;
  tgq_params.n1_tiles = 2;
  tgq_params.d_split = 2;
  tgq_params.wg_m = 2;
  tgq_params.double_buffer_d_split = false;
  tgq_params.stage_q_in_tg = true;
  tgq_params.softmax = true;
  tgq_params.f32_accum = true;
  tgq_params.f16_softmax = true;
  tgq_params.prescale_q_log2 = true;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 37, 256), /*interm_ch=*/100,
                            /*dst_ch=*/256, /*softmax=*/true,
                            /*f32_accum=*/true, &tgq_params);

  ConvSoftmaxConvNax::KernelParams ds8_params;
  ds8_params.m_tiles = 1;
  ds8_params.interm_tiles = 2;
  ds8_params.k0_tiles = 2;
  ds8_params.n1_tiles = 2;
  ds8_params.d_split = 8;
  ds8_params.wg_m = 1;
  ds8_params.softmax = true;
  ds8_params.f32_accum = true;
  ds8_params.f16_softmax = true;
  ds8_params.prescale_q_log2 = true;
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(1, 2, 37, 512), /*interm_ch=*/100,
                            /*dst_ch=*/512, /*softmax=*/true,
                            /*f32_accum=*/true, &ds8_params);
}

TEST_P(ConvSoftmaxConvNaxTest, BatchedBHWC) {
  RunConvSoftmaxConvNaxCase(GetParam(), BHWC(2, 3, 35, 64), /*interm_ch=*/96,
                            /*dst_ch=*/64, /*softmax=*/true,
                            /*f32_accum=*/true);
}

INSTANTIATE_TEST_SUITE_P(
    Suite, ConvSoftmaxConvNaxTest,
    ValuesIn(GetTensorStoragesTypesWithoutSingleTexture2D()),
    [](const TestParamInfo<ConvSoftmaxConvNaxTest::ParamType>& info) {
      return absl::StrReplaceAll(ToString(info.param), {{":", ""}});
    });

}  // namespace
}  // namespace ml_drift
