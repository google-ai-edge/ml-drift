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

#ifndef ML_DRIFT_COMMON_KERNELS_SPECIAL_CONV_SOFTMAX_CONV_NAX_H_
#define ML_DRIFT_COMMON_KERNELS_SPECIAL_CONV_SOFTMAX_CONV_NAX_H_

#include <string_view>
#include <vector>

#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

// Fused batched 1x1 Conv -> optional Softmax -> batched 1x1 Conv
// (FlashAttention pattern) for Apple10+ (NAX) GPUs using Metal 4
// MetalPerformancePrimitives persistent register cooperative tensors
// (`execution_simdgroup`).
//
// Supports FP16 inputs, weights, and outputs with optional FP16 or FP32
// accumulation and `src_ch`, `dst_ch` up to 512.
class ConvSoftmaxConvNax : public GPUOperation {
 public:
  static constexpr int kMaxHeadDim = 512;

  struct WeightsDesc {
    // Conv weights can be constant or runtime external buffers.
    // If constant, `weights0` and `weights1` must be initialized.
    // If non-constant, `src_ch`, `interm_ch`, and `dst_ch` must be initialized.
    bool constant = true;
    const Tensor<OHWI, DataType::kFloat32>* weights0 = nullptr;
    const Tensor<OHWI, DataType::kFloat32>* weights1 = nullptr;
    int src_ch = 0;
    int interm_ch = 0;
    int dst_ch = 0;
  };

  struct KernelParams {
    static constexpr int kBaseTileM = 16;
    static constexpr int kBaseTileN = 16;
    static constexpr int kBaseTileK = 16;

    // Per-simdgroup tile counts in 16x16x16 base blocks (`1` or `2`).
    // Public MPP API requires at least one of (M, N, K) == 32 for both
    // MatMul 0 (`sg_m x sg_interm x sg_k0`) and MatMul 1
    // (`sg_m x sg_n1 x sg_interm`).
    int m_tiles = 2;
    int interm_tiles = 2;
    int k0_tiles = 2;
    int n1_tiles = 2;

    // Apply online softmax along `interm_ch` between MatMul 0 and MatMul 1.
    bool softmax = true;

    // Accumulate MatMul 0 and MatMul 1 in FP32 (`float`) vs FP16 (`half`).
    bool f32_accum = true;

    // Compute softmax `exp2` in FP16 (`half`) while keeping `row_sum` in FP32
    // (works with both FP32 and FP16 MatMul accumulation).
    bool f16_softmax = false;

    // Pre-multiply Q by `log2(e)` once before the `interm` loop so softmax
    // avoids per-element `log2(e)` multiplication inside the loop.
    bool prescale_q_log2 = false;

    // Number of consecutive `sg_interm` blocks combined per online softmax
    // update (`1` or `2`; `2` halves `c_out` rescaling and XOR reductions).
    int softmax_blocks = 1;

    // Number of simdgroups along M per threadgroup (`1`, `2`, `4`, `8`).
    int wg_m = 4;

    // Split `src_ch` and `dst_ch` across `d_split` simdgroups per M-tile
    // (`1`, `2`, `4`, or `8`).
    int d_split = 1;

    // Double-buffer `tg_cs` when `d_split > 1` so reduction uses 1 threadgroup
    // barrier per `interm` step instead of 2 (falls back to single-buffered if
    // double-buffered threadgroup memory would exceed 32 KB).
    bool double_buffer_d_split = true;

    // Re-read Q from `src_tensor` inside the `interm` loop instead of keeping
    // Q in registers (mutually exclusive with `stage_q_in_tg`).
    bool stream_q = false;

    // Stage pre-scaled, lane-packed Q in threadgroup memory once before the
    // `interm` loop to free Q registers while avoiding global reads and
    // per-step `log2(e)` scaling (mutually exclusive with `stream_q`).
    bool stage_q_in_tg = false;

    // Optional `threadgroup_barrier(mem_flags::mem_none)` cadence along
    // `interm_ch` (`0` disables the barrier). Must be a multiple of
    // `sg_interm()`.
    int barrier_interm = 0;

    // Optional `interm` loop unroll count (`<= 1` emits `unroll(disable)`).
    int unroll_interm = 0;

    // Skip rescaling `c_out` when no row in the simdgroup updates its max.
    bool skip_rescale_if_unchanged = false;

    // Permutation of `{0, 1, 2}` mapping logical grid axes `(M_groups, 1, H)`
    // to dispatch workgroup axes `(X, Y, Z)`.
    int3 work_group_launch_order = int3(0, 1, 2);

    int sg_m() const { return m_tiles * kBaseTileM; }
    int sg_interm() const { return interm_tiles * kBaseTileK; }
    int sg_k0() const { return k0_tiles * kBaseTileK; }
    int sg_n1() const { return n1_tiles * kBaseTileN; }
  };

  ConvSoftmaxConvNax() = default;
  int3 GetGridSize() const override;
  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override;

  std::string_view GetDebugName() const override {
    return "conv_softmax_conv_nax";
  }

  const KernelParams& GetKernelParams() const { return kernel_params_; }
  std::vector<WeightsDescription> GetWeightsDescriptions() const;

  // Move only.
  ConvSoftmaxConvNax(ConvSoftmaxConvNax&& kernel) = default;
  ConvSoftmaxConvNax& operator=(ConvSoftmaxConvNax&& kernel) = default;
  ConvSoftmaxConvNax(const ConvSoftmaxConvNax&) = delete;
  ConvSoftmaxConvNax& operator=(const ConvSoftmaxConvNax&) = delete;

 private:
  friend ConvSoftmaxConvNax CreateConvSoftmaxConvNax(
      const GpuInfo& gpu_info, const OperationDef& definition,
      const ConvSoftmaxConvNax::WeightsDesc& weights_desc,
      const ConvSoftmaxConvNax::KernelParams& kernel_params);

  explicit ConvSoftmaxConvNax(const KernelParams& kernel_params)
      : kernel_params_(kernel_params) {}

  KernelParams kernel_params_;
};

// Selects tuned `KernelParams` for the given device and problem shape.
ConvSoftmaxConvNax::KernelParams PickConvSoftmaxConvNaxParams(
    const GpuInfo& gpu_info, int src_ch, int interm_ch, int dst_ch,
    bool softmax = true, bool f32_accum = true);

// Returns `{weights_0_desc, weights_1_desc}` for explicit `kernel_params`.
std::vector<WeightsDescription> GetWeightsDescsForConvSoftmaxConvNax(
    const ConvSoftmaxConvNax::KernelParams& kernel_params);

// Returns `{weights_0_desc, weights_1_desc}` using default heuristic params.
std::vector<WeightsDescription> GetWeightsDescsForConvSoftmaxConvNax(
    const GpuInfo& gpu_info, int src_ch, int interm_ch, int dst_ch,
    bool softmax = true, bool f32_accum = true);

bool IsConvSoftmaxConvNaxSupported(const GpuInfo& gpu_info,
                                   const OperationDef& definition,
                                   CalculationsPrecision precision, int src_ch,
                                   int interm_ch, int dst_ch);

ConvSoftmaxConvNax CreateConvSoftmaxConvNax(
    const GpuInfo& gpu_info, const OperationDef& definition,
    const ConvSoftmaxConvNax::WeightsDesc& weights_desc, bool softmax = true,
    bool f32_accum = true);

ConvSoftmaxConvNax CreateConvSoftmaxConvNax(
    const GpuInfo& gpu_info, const OperationDef& definition,
    const ConvSoftmaxConvNax::WeightsDesc& weights_desc,
    const ConvSoftmaxConvNax::KernelParams& kernel_params);

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_SPECIAL_CONV_SOFTMAX_CONV_NAX_H_
