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
#include <vector>

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/util.h"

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

TEST(QuantParamsConversionTest,
     ScaleOrZeroPointToTensorDescMatchesReferenceAcrossLayoutsAndTypes) {
  auto make_webgpu_buffer_gpu = []() {
    GpuInfo gpu_info;
    gpu_info.gpu_api = GpuApi::kWebGpu;
    gpu_info.webgpu_info.max_storage_buffer_binding_size = 1u << 28;
    gpu_info.webgpu_info.max_buffer_size = 1u << 28;
    return gpu_info;
  };
  auto make_opencl_image_gpu = []() {
    GpuInfo gpu_info;
    gpu_info.gpu_api = GpuApi::kOpenCl;
    gpu_info.opencl_info.supports_images = true;
    gpu_info.opencl_info.image2d_max_width = 16384;
    gpu_info.opencl_info.image2d_max_height = 16384;
    gpu_info.opencl_info.max_allocation_size = 1u << 28;
    gpu_info.opencl_info.buffer_max_size = 1u << 28;
    return gpu_info;
  };
  // Each GPU with the storage type that it must select, so that both packed
  // layouts stay covered.
  struct GpuCase {
    GpuInfo gpu_info;
    TensorStorageType expected_storage;
  };
  const std::vector<GpuCase> gpu_cases = {
      {make_webgpu_buffer_gpu(), TensorStorageType::kBuffer},
      {make_opencl_image_gpu(), TensorStorageType::kTexture2D},
  };

  const std::vector<OHWI> shapes = {
      OHWI(40, 1, 1, 44),  // 2D larger than a 32x32 transpose tile (aligned)
      OHWI(13, 1, 1, 7),   // 2D unaligned O and I
      OHWI(16, 4, 1, 8),   // 3D MoE aligned
      OHWI(6, 3, 1, 5),    // 3D MoE unaligned O and I
      OHWI(0, 1, 1, 4),    // Empty O
  };
  for (const OHWI& shape : shapes) {
    std::vector<float> storage(static_cast<size_t>(shape.o) * shape.h *
                               shape.i);
    for (size_t idx = 0; idx < storage.size(); ++idx) {
      storage[idx] =
          static_cast<float>(static_cast<int>(idx % 97) - 48) * 0.125f +
          0.001f * static_cast<float>(idx % 13);
    }
    Tensor<OHWI, DataType::kFloat32> src;
    src.shape = shape;
    src.spanned_data = absl::MakeSpan(storage);

    Tensor<HWC, DataType::kFloat32> expected_hwc;
    expected_hwc.shape = HWC(shape.h, DivideRoundUp(shape.o, 4), 4 * shape.i);
    expected_hwc.data.assign(expected_hwc.shape.DimensionsProduct(), 0.0f);
    for (int o = 0; o < shape.o; ++o) {
      for (int b = 0; b < shape.h; ++b) {
        for (int i = 0; i < shape.i; ++i) {
          expected_hwc
              .data[expected_hwc.shape.LinearIndex({b, o / 4, i * 4 + o % 4})] =
              storage[shape.LinearIndex({o, b, 0, i})];
        }
      }
    }

    for (const GpuCase& gpu_case : gpu_cases) {
      for (DataType dst_type : {DataType::kFloat16, DataType::kFloat32}) {
        const TensorDescriptor desc =
            ScaleOrZeroPointToTensorDesc(gpu_case.gpu_info, src, dst_type);
        EXPECT_EQ(desc.GetStorageType(), gpu_case.expected_storage);
        TensorDescriptor expected_desc(dst_type, gpu_case.expected_storage,
                                       Layout::kHWC);
        expected_desc.UploadData(expected_hwc);
        EXPECT_EQ(desc.GetBHWCShape(), expected_desc.GetBHWCShape());
        EXPECT_EQ(desc.GetData(), expected_desc.GetData());
      }
    }
  }
}

TEST(QuantParamsConversionTest,
     ScaleOrZeroPointToTensorDescPacksFirstWidthPlaneWhenWidthIsNotOne) {
  // Sources with W != 1 are not packed directly. They take the OHIToHOIO4 path,
  // which packs the first width plane.
  Tensor<OHWI, DataType::kFloat32> src;
  src.shape = OHWI(2, 1, 2, 2);
  src.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;

  const TensorDescriptor desc =
      ScaleOrZeroPointToTensorDesc(gpu_info, src, DataType::kFloat32);

  // dst[b][o / 4][i * 4 + o % 4] = src[o][b][0][i], zero padded.
  Tensor<HWC, DataType::kFloat32> expected;
  expected.shape = HWC(1, 1, 8);
  expected.data = {1.0f, 5.0f, 0.0f, 0.0f, 2.0f, 6.0f, 0.0f, 0.0f};
  TensorDescriptor expected_desc(DataType::kFloat32, desc.GetStorageType(),
                                 Layout::kHWC);
  expected_desc.UploadData(expected);
  EXPECT_EQ(desc.GetBHWCShape(), expected_desc.GetBHWCShape());
  EXPECT_EQ(desc.GetData(), expected_desc.GetData());
}

TEST(QuantParamsConversionDeathTest,
     ScaleOrZeroPointToTensorDescDiesOnSourceSmallerThanShape) {
  // The shape describes 4 * 1 * 1 * 2 = 8 values, but the source has 7.
  Tensor<OHWI, DataType::kFloat32> src;
  src.shape = OHWI(4, 1, 1, 2);
  src.data.assign(7, 1.0f);
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;

  EXPECT_DEATH_IF_SUPPORTED(
      ScaleOrZeroPointToTensorDesc(gpu_info, src, DataType::kFloat32),
      "src.size\\(\\) >= src_elems");
}

TEST(QuantParamsConversionDeathTest,
     ScaleOrZeroPointToTensorDescDiesOnUnaddressablePackedSize) {
  // 2^30 * 2^30 * 2^28 float32 values take 2^90 bytes.
  Tensor<OHWI, DataType::kFloat32> src;
  src.shape = OHWI(1 << 30, 1 << 30, 1, 1 << 28);
  src.data.assign(8, 1.0f);
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;

  EXPECT_DEATH_IF_SUPPORTED(
      ScaleOrZeroPointToTensorDesc(gpu_info, src, DataType::kFloat32),
      "Scale tensor is too large to pack");
}

TEST(QuantParamsConversionDeathTest,
     ScaleOrZeroPointToTensorDescDiesOnPackedChannelOverflow) {
  // The packed tensor would have 4 * 2^29 channels, which do not fit in int.
  Tensor<OHWI, DataType::kFloat32> src;
  src.shape = OHWI(4, 1, 1, 1 << 29);
  src.data.assign(8, 1.0f);
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;

  EXPECT_DEATH_IF_SUPPORTED(
      ScaleOrZeroPointToTensorDesc(gpu_info, src, DataType::kFloat32),
      "src.shape.i <= ");
}

}  // namespace
}  // namespace ml_drift
