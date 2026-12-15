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

#ifndef ML_DRIFT_COMMON_KERNELS_CONV_WAVE_MATRIX_APPLE_H_
#define ML_DRIFT_COMMON_KERNELS_CONV_WAVE_MATRIX_APPLE_H_

#include <string_view>
#include <vector>

#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

// FP16 and INT8 (`PackedType::kInt8C4`) convolution for Apple10+ (NAX) GPUs
// using Metal 4 MetalPerformancePrimitives persistent register cooperative
// tensors (`execution_simdgroup`) and `WeightsLayout::kCustomGroups` weights.
class ConvWaveMatrixApple : public GPUOperation {
 public:
  struct ConvParams {
    WeightsDescription weights_desc = {
        .type = DataType::kUnknown,
        .layout = WeightsLayout::kUnknown,
        .output_group_size = 0,
    };                                       // only used for ExternalWeights
    OHWI scale_zp_shape = OHWI(1, 1, 1, 1);  // only used for ExternalWeights
    bool has_zero_point = false;             // only used for ExternalWeights
    bool has_scalar_scale = false;           // only used for ExternalWeights
    bool has_scalar_zero_point = false;      // only used for ExternalWeights
    int src_group_slices = 0;                // only used for ExternalWeights
    DataType weights_data_type = DataType::kFloat16;
    bool x_kernel_is_1 = true;
    bool y_kernel_is_1 = true;
    bool different_weights_for_height = false;
    bool has_bias = true;
    bool softmax_input_activation = false;
    OHWI weights_shape;
    ConvRuntimeCheckDesc runtime_check;

    bool HasBuiltInWeightsConversion() const {
      return weights_desc.layout == WeightsLayout::kOSpatialIOGroupI4O4;
    }
  };

  struct KernelParams {
    static constexpr int kBaseTileM = 16;
    static constexpr int kBaseTileN = 16;
    static constexpr int kBaseTileK = 16;

    // Per-simdgroup tile counts in 16x16x16 base blocks (`1` or `2`).
    // Public MPP API requires at least one of M, N, or K to equal 32 when both
    // A and B are register cooperative tensors.
    int m_tiles = 2;
    int n_tiles = 2;
    int k_tiles = 2;

    // Accumulate in FP32 (`float`) before converting to `dst` type on store.
    bool f32_accum = true;

    // Optional `threadgroup_barrier(mem_flags::mem_none)` cadence along K in
    // channels (`0` disables the barrier). Must be a multiple of `sg_k()`.
    int barrier_k = 0;

    // Fixed threadgroup simdgroup layout (`wg_m > 0 && wg_n > 0` fixes
    // `work_group_size_ = int3(32 * wg_m, wg_n, 1)` at shader compilation time;
    // required when built-in weights conversion stages weights in threadgroup
    // memory).
    int wg_m = 0;
    int wg_n = 0;

    // Number of `sg_k` steps staged into threadgroup memory per barrier
    // (built-in weights conversion only).
    int stage_k_steps = 1;

    // Ping-pong double buffer `threadgroup` weights (`1` barrier per K-stage
    // instead of `2`; built-in weights conversion only).
    bool double_buffer_weights = true;

    int sg_m() const { return m_tiles * kBaseTileM; }
    int sg_n() const { return n_tiles * kBaseTileN; }
    int sg_k() const { return k_tiles * kBaseTileK; }
  };

  ConvWaveMatrixApple() = default;
  ConvWaveMatrixApple(const GpuInfo& gpu_info, const ConvParams& conv_params,
                      const TensorDescriptor& src_desc,
                      const TensorDescriptor& dst_desc,
                      const BHWC* dst_shape = nullptr);

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override;

  int3 GetGridSize() const override;

  WeightsDescription GetWeightsDescription() const {
    if (conv_params_.HasBuiltInWeightsConversion()) {
      return conv_params_.weights_desc;
    }
    WeightsDescription weights_desc = {
        .type = conv_params_.weights_data_type,
        .layout = WeightsLayout::kCustomGroups,
        .output_group_size = 0,
    };
    if (conv_params_.weights_data_type == DataType::kInt8) {
      weights_desc.group_sizes = {
          {Axis::kInputChannels, 4},
          {Axis::kOutputChannels, 4},
          {Axis::kInputChannels, 4},
          {Axis::kOutputChannels, 8},
          {Axis::kInputChannels, kernel_params_.k_tiles},
          {Axis::kInputChannels, 0},
          {Axis::kWidth, 0},
          {Axis::kHeight, 0},
          {Axis::kOutputChannels, 0}};
    } else {
      weights_desc.group_sizes = {
          {Axis::kInputChannels, 4},
          {Axis::kOutputChannels, 4},
          {Axis::kInputChannels, 4},
          {Axis::kOutputChannels, 4},
          {Axis::kOutputChannels, kernel_params_.n_tiles},
          {Axis::kInputChannels, kernel_params_.k_tiles},
          {Axis::kInputChannels, 0},
          {Axis::kWidth, 0},
          {Axis::kHeight, 0},
          {Axis::kOutputChannels, 0}};
    }
    return weights_desc;
  }

  std::string_view GetDebugName() const override {
    return "conv_wave_matrix_apple";
  }

  // Move only
  ConvWaveMatrixApple(ConvWaveMatrixApple&& kernel) = default;
  ConvWaveMatrixApple& operator=(ConvWaveMatrixApple&& kernel) = default;
  ConvWaveMatrixApple(const ConvWaveMatrixApple&) = delete;
  ConvWaveMatrixApple& operator=(const ConvWaveMatrixApple&) = delete;

  void AddWeights(const Tensor<OHWI, DataType::kFloat32>& weights);
  void AddWeights(const Tensor<OHWI, DataType::kInt8>& weights);

 private:
  ConvParams conv_params_;
  KernelParams kernel_params_;
};

bool SupportsConvWaveMatrixApple(const GpuInfo& gpu_info,
                                 const TensorDescriptor& src_desc,
                                 const TensorDescriptor& dst_desc,
                                 CalculationsPrecision precision);
bool SupportsConvWaveMatrixApple(const GpuInfo& gpu_info,
                                 const TensorDescriptor& src_desc,
                                 const TensorDescriptor& dst_desc,
                                 CalculationsPrecision precision,
                                 const ExternalWeights& weights);

bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info);
bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info,
                                     const TensorDescriptor& src_desc,
                                     const TensorDescriptor& dst_desc);
bool SupportsConvWaveMatrixAppleInt8(const GpuInfo& gpu_info,
                                     const TensorDescriptor& src_desc,
                                     const TensorDescriptor& dst_desc,
                                     const ExternalWeights& weights);

ConvWaveMatrixApple CreateConvWaveMatrixApple(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr);

// Creates a convolution operation with Apple Metal 4 wave matrix and external
// weights.
ConvWaveMatrixApple CreateConvWaveMatrixAppleExternalWeights(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const Convolution2DAttributes& attr,
    const TensorDescriptor* bias, const TensorDescriptor* src_exp,
    bool different_weights_for_height,
    const ConvRuntimeCheckDesc& runtime_check = {});

// Creates a convolution operation with Apple Metal 4 wave matrix and built-in
// on-the-fly weights conversion / dequantization in threadgroup memory.
ConvWaveMatrixApple CreateConvWaveMatrixAppleExternalWeights(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const ExternalWeights& weights,
    const TensorDescriptor* bias = nullptr,
    const TensorDescriptor* src_exp = nullptr,
    bool different_weights_for_height = false,
    const ConvRuntimeCheckDesc& runtime_check = {},
    const BHWC* dst_shape = nullptr);

// Creates an Apple Metal 4 wave matrix convolution operation with INT8 weights.
ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc,
    const Tensor<OHWI, DataType::kInt8>& weights);

// Creates an Apple Metal 4 wave matrix convolution operation with INT8 external
// weights.
ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const OHWI& weights_shape);

// Creates an Apple Metal 4 wave matrix INT8 convolution operation with built-in
// on-the-fly weights unpacking in threadgroup memory.
ConvWaveMatrixApple CreateConvWaveMatrixAppleInt8(
    const GpuInfo& gpu_info, const TensorDescriptor& src_desc,
    const TensorDescriptor& dst_desc, const ExternalWeights& weights);

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_CONV_WAVE_MATRIX_APPLE_H_
