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
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tensor_reorder_cpu.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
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
  // The packed tensor has `4 * src.shape.i` channels, which must fit in `int`.
  ABSL_CHECK_LE(src.shape.i, std::numeric_limits<int>::max() / 4);
  const int o_slices = DivideRoundUp(src.shape.o, 4);
  const BHWC bhwc_shape(1, src.shape.h, o_slices, 4 * src.shape.i);
  const auto default_storage = GetRecommendedStorageTypeFor2D(gpu_info);
  const auto storage_type =
      TensorDescriptor(dst_data_type, default_storage, Layout::kHWC)
              .CanCreateTensorWithShape(gpu_info, bhwc_shape)
              .ok()
          ? default_storage
          : TensorStorageType::kBuffer;
  TensorDescriptor td =
      TensorDescriptor(dst_data_type, storage_type, Layout::kHWC);

  // Pack directly from OHWI(O, H, 1, I) into `kBuffer` (DSHWBC4) or
  // `kTexture2D` (HSWBDC4) using `tensor_reorder_cpu`, avoiding the
  // intermediate `OHIToHOIO4` allocation and per-element `GetLinearIndex`
  // upload.
  if (src.shape.o >= 0 && src.shape.h >= 0 && src.shape.i >= 0 &&
      src.shape.w == 1 &&
      (dst_data_type == DataType::kFloat16 ||
       dst_data_type == DataType::kFloat32) &&
      (storage_type == TensorStorageType::kBuffer ||
       storage_type == TensorStorageType::kTexture2D)) {
    td.SetBHWCShape(bhwc_shape);
    const size_t o = static_cast<size_t>(src.shape.o);
    const size_t h = static_cast<size_t>(src.shape.h);
    const size_t i = static_cast<size_t>(src.shape.i);
    const size_t o_aligned = static_cast<size_t>(o_slices) * 4;
    const size_t elem_size = SizeOf(dst_data_type);
    // The packed tensor takes `o_aligned * h * i * elem_size` bytes. Check that
    // this fits in `size_t` before computing any size: `size_t` is 32 bits wide
    // on wasm32 and 32-bit Android, where the products below would wrap and the
    // buffers would be too small. `o_aligned * h` cannot overflow 64 bits,
    // because both factors come from `int`s.
    ABSL_CHECK(i == 0 || static_cast<uint64_t>(o_aligned) * h <=
                             std::numeric_limits<size_t>::max() / elem_size / i)
        << "Scale tensor is too large to pack: O=" << src.shape.o
        << ", H=" << src.shape.h << ", I=" << src.shape.i;
    const size_t src_elems = o * h * i;
    const size_t padded_elems = o_aligned * h * i;
    if (padded_elems == 0) {
      return td;
    }
    ABSL_CHECK_GE(src.size(), src_elems);

    // `resize()` zero-initializes the scratch buffers, which provides the zero
    // padding of O to a multiple of 4.
    std::vector<half> scratch_f16;
    std::vector<float> scratch_f32;
    const void* transpose_src = nullptr;
    if (dst_data_type == DataType::kFloat16) {
      scratch_f16.resize(padded_elems);
      ConvertF32ToF16Cpu(src.Data(), scratch_f16.data(), src_elems);
      transpose_src = scratch_f16.data();
    } else if (o == o_aligned) {
      transpose_src = src.Data();
    } else {
      scratch_f32.resize(padded_elems);
      std::copy_n(src.Data(), src_elems, scratch_f32.data());
      transpose_src = scratch_f32.data();
    }

    std::vector<uint8_t> packed(padded_elems * elem_size);
    const size_t src_shape[3] = {o_aligned, h, i};
    const size_t perm[3] = {
        storage_type == TensorStorageType::kTexture2D ? size_t{1} : size_t{2},
        storage_type == TensorStorageType::kTexture2D ? size_t{2} : size_t{1},
        size_t{0},
    };
    TransposeCpu(transpose_src, packed.data(), elem_size, src_shape, perm);
    td.SetData(std::move(packed));
    return td;
  }

  auto src_hwc = OHIToHOIO4(src);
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
