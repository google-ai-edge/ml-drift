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

// TODO: Include quant_params_conversion.h once this file moves
// from :tensor_desc to :quant_params_conversion.
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

TensorStorageType GetRecommendedStorageTypeFor2D(const GpuInfo& gpu_info) {
  if (gpu_info.IsApiWebGpu()) {
    return TensorStorageType::kBuffer;
  }
  if (gpu_info.IsApple() &&
      gpu_info.apple_info.IsFamilyOrLower(AppleInfo::Family::kApple2)) {
    return TensorStorageType::kTexture2D;
  }
  // Observed that intel has internally big alignment for memory of textures.
  if (gpu_info.IsIntel() && gpu_info.IsApiOpenCl()) {
    return TensorStorageType::kBuffer;
  }
  if (gpu_info.IsApple()) {
    return TensorStorageType::kBuffer;
  }
  return gpu_info.SupportsImages() ? TensorStorageType::kTexture2D
                                   : TensorStorageType::kBuffer;
}

Tensor<HWC, DataType::kFloat32> OHIToHOIO4(
    const Tensor<OHWI, DataType::kFloat32>& tensor) {
  Tensor<HWC, DataType::kFloat32> dst;
  dst.shape =
      HWC(tensor.shape.h, DivideRoundUp(tensor.shape.o, 4), 4 * tensor.shape.i);
  dst.data.resize(dst.shape.DimensionsProduct());
  const int o_ch = tensor.shape.o;
  const int o_slices = DivideRoundUp(o_ch, 4);
  const int i_ch = tensor.shape.i;
  const int weights_batch = tensor.shape.h;
  for (int b = 0; b < weights_batch; ++b) {
    for (int o_slice = 0; o_slice < o_slices; ++o_slice) {
      for (int i = 0; i < i_ch; ++i) {
        for (int ch = 0; ch < 4; ++ch) {
          const int dst_ch = o_slice * 4 + ch;
          float value = 0.0f;
          if (dst_ch < tensor.shape.o) {
            value = tensor.Data()[tensor.shape.LinearIndex({dst_ch, b, 0, i})];
          }
          dst.data[dst.shape.LinearIndex({b, o_slice, i * 4 + ch})] = value;
        }
      }
    }
  }
  return dst;
}

TensorDescriptor ScaleOrZeroPointToHWCTensorDesc(
    const GpuInfo& gpu_info, const Tensor<OHWI, DataType::kFloat32>& src,
    DataType dst_data_type) {
  auto src_hwc = OHIToHOIO4(src);
  const auto default_storage = GetRecommendedStorageTypeFor2D(gpu_info);
  const auto storage_type =
      TensorDescriptor(dst_data_type, default_storage, Layout::kHWC)
              .CanCreateTensorWithShape(
                  gpu_info,
                  BHWC(1, src_hwc.shape.h, src_hwc.shape.w, src_hwc.shape.c))
              .ok()
          ? default_storage
          : TensorStorageType::kBuffer;
  TensorDescriptor td =
      TensorDescriptor(dst_data_type, storage_type, Layout::kHWC);
  td.UploadData(src_hwc);
  return td;
}

}  // namespace

TensorDescriptor ScaleOrZeroPointToTensorDesc(
    const GpuInfo& gpu_info, const Tensor<OHWI, DataType::kFloat32>& src,
    DataType dst_data_type) {
  if (src.shape.i == 1 && src.shape.h == 1) {
    Tensor<Linear, DataType::kFloat32> src_linear;
    src_linear.shape = Linear(src.shape.o);
    src_linear.data = src.data;
    src_linear.spanned_data = src.spanned_data;
    return CreateConstantLinearTensorDescriptor(gpu_info, dst_data_type,
                                                src_linear);
  }
  return ScaleOrZeroPointToHWCTensorDesc(gpu_info, src, dst_data_type);
}

}  // namespace ml_drift
