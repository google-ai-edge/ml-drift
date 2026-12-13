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

#include "ml_drift/common/task/quant_params_conversion.h"

#include <cstddef>

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"

namespace ml_drift {
namespace {

TEST(QuantParamsConversionTest,
     ScaleOrZeroPointToTensorDescPacksOutputChannels) {
  // [out_channels, batch, 1, in_channels] with out_channels not a multiple of
  // 4, so that the last slice is padded with zeros.
  Tensor<OHWI, DataType::kFloat32> src;
  src.shape = OHWI(6, 3, 1, 5);
  src.data.resize(src.shape.DimensionsProduct());
  for (size_t i = 0; i < src.data.size(); ++i) {
    src.data[i] = static_cast<float>(i + 1);
  }
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  const TensorDescriptor desc =
      ScaleOrZeroPointToTensorDesc(gpu_info, src, DataType::kFloat32);

  // Reference: dst[b][o / 4][i * 4 + o % 4] = src[o][b][0][i], zero padded.
  Tensor<HWC, DataType::kFloat32> expected;
  expected.shape = HWC(3, 2, 4 * 5);
  expected.data.assign(expected.shape.DimensionsProduct(), 0.0f);
  for (int o = 0; o < src.shape.o; ++o) {
    for (int b = 0; b < src.shape.h; ++b) {
      for (int i = 0; i < src.shape.i; ++i) {
        expected.data[expected.shape.LinearIndex({b, o / 4, i * 4 + o % 4})] =
            src.data[src.shape.LinearIndex({o, b, 0, i})];
      }
    }
  }
  TensorDescriptor expected_desc(DataType::kFloat32, desc.GetStorageType(),
                                 Layout::kHWC);
  expected_desc.UploadData(expected);

  EXPECT_EQ(desc.GetBHWCShape(), expected_desc.GetBHWCShape());
  EXPECT_EQ(desc.GetData(), expected_desc.GetData());
}

}  // namespace
}  // namespace ml_drift
