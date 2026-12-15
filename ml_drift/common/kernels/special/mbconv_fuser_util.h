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

#ifndef ML_DRIFT_COMMON_KERNELS_SPECIAL_MBCONV_FUSER_UTIL_H_
#define ML_DRIFT_COMMON_KERNELS_SPECIAL_MBCONV_FUSER_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"

namespace ml_drift {

// Generic tiled spatial GPUOperation for fused MBConv kernels. Dispatches
// ceil(W/tile_size.x) x ceil(H/tile_size.y) x
// (tile_z > 0 ? ceil(S/tile_z) : 1) workgroups of fixed work_group_size_.
class FusedSpatialOp : public GPUOperation {
 public:
  FusedSpatialOp() = default;
  FusedSpatialOp(FusedSpatialOp&&) = default;
  FusedSpatialOp& operator=(FusedSpatialOp&&) = default;
  FusedSpatialOp(const FusedSpatialOp&) = delete;
  FusedSpatialOp& operator=(const FusedSpatialOp&) = delete;

  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override;

  int3 GetGridSize() const override;

  int2 tile_size_ = int2(1, 1);
  int tile_z_ = 0;
  bool tune_work_group_ = false;
  int2 thread_block_ = int2(1, 1);
};

// ============================================================================
// Generational GPU Classification Helpers for Special Fusers
// ============================================================================

// Adreno 7xx OpenCL (710..750; excludes 6xx-class low-end Adreno 702).
inline bool IsAdreno7xxOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsAdreno() && gpu_info.IsApiOpenCl() &&
         gpu_info.adreno_info.IsAdreno7xx() &&
         gpu_info.adreno_info.adreno_gpu != AdrenoGpu::kAdreno702;
}

// Adreno 840+ OpenCL (840, 850 — 2nd-gen 8xx architecture/compiler profile).
inline bool IsAdreno840ClassOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsAdreno() && gpu_info.IsApiOpenCl() &&
         (gpu_info.adreno_info.adreno_gpu == AdrenoGpu::kAdreno840 ||
          gpu_info.adreno_info.adreno_gpu == AdrenoGpu::kAdreno850);
}

// Adreno 830-class OpenCL (810, 812, 825, 829, 830, 831 — 1st-gen 8xx).
inline bool IsAdreno830ClassOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsAdreno() && gpu_info.IsApiOpenCl() &&
         gpu_info.adreno_info.IsAdreno8xx() &&
         !IsAdreno840ClassOpenCl(gpu_info);
}

// Adreno 7xx (excl. 702) or 8xx OpenCL.
inline bool IsAdreno7xxOr8xxOpenCl(const GpuInfo& gpu_info) {
  return IsAdreno7xxOpenCl(gpu_info) ||
         (gpu_info.IsAdreno() && gpu_info.IsApiOpenCl() &&
          gpu_info.adreno_info.IsAdreno8xx());
}

// Mali Valhall Gen 1 / Gen 2 (G57, G77, G68, G78 — 16-wide warp, 16 KB L1).
inline bool IsMaliValhallGen1Or2(const GpuInfo& gpu_info) {
  return gpu_info.mali_info.IsValhallGen1() ||
         gpu_info.mali_info.IsValhallGen2();
}

// Mali 5th Gen (G620, G720, G925, G1-Pro, G1-Premium, G1-Ultra).
inline bool IsMaliV5(const GpuInfo& gpu_info) {
  return gpu_info.mali_info.generation == MaliInfo::Gen::kV5;
}

// Mali Valhall Gen 1+ / V5 / V6 (G2) OpenCL (excludes Midgard & Bifrost).
inline bool IsMaliValhallOrNewerOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsMali() && gpu_info.IsApiOpenCl() &&
         (gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV1 ||
          gpu_info.mali_info.IsMaliG2());
}

// Mali G1/G2 OpenCL with cl_arm_matrix_multiply extension.
inline bool IsMaliWaveMatrixCapable(const GpuInfo& gpu_info) {
  return gpu_info.IsMali() && gpu_info.IsApiOpenCl() &&
         (gpu_info.mali_info.IsMaliG1() || gpu_info.mali_info.IsMaliG2()) &&
         gpu_info.SupportsExtension("cl_arm_matrix_multiply");
}

// Apple Metal Apple5+ (A12..A20 and M1..M6 — 32 KB threadgroup memory).
inline bool IsAppleMetalSupported(const GpuInfo& gpu_info) {
  return gpu_info.IsApple() && gpu_info.IsApiMetal() &&
         gpu_info.apple_info.gpu_family >= AppleInfo::Family::kApple5;
}

// PowerVR D-Series OpenCL.
inline bool IsPowerVRDxtOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsPowerVR() && gpu_info.IsApiOpenCl() &&
         gpu_info.powervr_info.IsImgDxx();
}

// PowerVR C-Series OpenCL.
inline bool IsPowerVRCxtOpenCl(const GpuInfo& gpu_info) {
  return gpu_info.IsPowerVR() && gpu_info.IsApiOpenCl() &&
         gpu_info.powervr_info.IsImgCxx();
}

// ============================================================================
// Graph Attribute Predicates & Unified GraphView Fuser Entrypoints
// ============================================================================

// Returns true if conv_attr holds float32 OHWI weights.
bool HoldsFloat32Weights(const Convolution2DAttributes& attr);

// Returns true if resize_attr is an exact 2x half-pixel-center bilinear resize.
bool IsBilinearResize2x(const Resize2DAttributes* resize_attr,
                        const BHWC& src_shape, const BHWC& dst_shape);

using GraphViewFuserFn = absl::FunctionRef<absl::Status(
    const GpuInfo&, const GraphView&, GraphView::OpId,
    absl::FunctionRef<bool(GraphView::OpId)>, GpuModelBuilder*,
    std::vector<GraphView::OpId>*)>;

absl::Status RunGraphViewFuser(const GpuInfo& gpu_info,
                               const GraphFloat32& graph, NodeId first_node_id,
                               const std::set<NodeId>& consumed_nodes,
                               std::set<NodeId>* new_consumed_nodes,
                               GpuModelBuilder* model_builder,
                               GraphViewFuserFn impl);

absl::Status RunGraphViewFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder, GraphViewFuserFn impl);

// Copies float32 data into a byte buffer formatted as F16 or F32.
void CopyFloatsToDataType(DataType data_type, const std::vector<float>& src,
                          std::vector<uint8_t>* dst);

// Uploads a vec4 weight buffer as either kGlobal or kConstant memory.
void AddVec4WeightsBuffer(absl::string_view name, DataType data_type,
                          const std::vector<float>& data,
                          MemoryType memory_type,
                          bool add_max_constant_size_attr, Arguments* args);

// Convenience helper for F16 __global vec4 weight buffers.
void AddF16GlobalWeightsBuffer(absl::string_view name,
                               const std::vector<float>& data, Arguments* args);

// Uploads a vec4 weight buffer as __constant if size <= max_constant_bytes,
// otherwise __global. Returns the OpenCL address-space qualifier string.
std::string AddConstantOrGlobalVec4Buffer(
    absl::string_view name, DataType data_type, const std::vector<float>& data,
    int max_constant_bytes, bool add_max_constant_size_attr, Arguments* args);

// Uploads a wave-memory weight buffer (for Adreno ucl_wave_memory).
void AddWaveMemoryWeightsBuffer(const GpuInfo& gpu_info, absl::string_view name,
                                DataType data_type,
                                const std::vector<float>& data,
                                Arguments* args);

// Uploads a 4-channel-padded 1D constant linear bias tensor.
void AddPaddedBiasTensor(const GpuInfo& gpu_info, absl::string_view name,
                         DataType data_type,
                         const Tensor<Linear, DataType::kFloat32>& bias,
                         int num_channels, Arguments* args);

// Packs an 8x16 (in x out) sub-block of a 1x1 conv for ARM
// cl_arm_matrix_multiply.
void PackWaveMatrixBlock8x16(const Tensor<OHWI, DataType::kFloat32>& w,
                             int base_i, int base_o, std::vector<float>* out);

// Packs a 4x4 (in_slice s, out_slice d) 1x1 conv weight block for PowerVR CXT
// img_matmul_half2_acc_1x2_2x2h (or standard column-major vec4 fallback).
void Pack4x4WeightBlock(const Tensor<OHWI, DataType::kFloat32>& w, int c_in,
                        int c_out, int s, int d, float scale,
                        bool use_img_matmul, float* out16);

// Emits a 4x4 matrix-vector accumulation for PowerVR CXT (img_matmul or FMA).
std::string EmitMatMul4x4PowerVR(absl::string_view acc, absl::string_view src,
                                 absl::string_view w_ptr, int off,
                                 bool use_img_matmul, absl::string_view indent);

// Compact per-mid-slice MBConv weight layout used by Adreno constant/global
// MBConv kernels: [c1_bias, dw_bias, c1_w[4*src_s], dw_w[kw*kh],
// c2_w[4*dst_s]].
struct CompactMBConvWeightsLayout {
  int c1_off = 2;
  int dw_off = 0;
  int c2_off = 0;
  int slice_stride = 0;
};

CompactMBConvWeightsLayout ComputeCompactMBConvLayout(
    int src_slices, int kw, int kh, int dst_slices,
    bool align_stride_4 = false);

std::vector<float> PackCompactMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, float c1_scale,
    const CompactMBConvWeightsLayout& layout);

// Sequential per-mid-slice MBConv layout:
//   [c2_bias(header_vec4), mid_slices x (c1_bias, c1_w, dw_bias, dw_w, c2_w)].
struct SequentialMBConvLayout {
  int header_vec4 = 0;
  int c1_w_off = 1;
  int dw_rel_off = 0;
  int dw_w_off = 0;
  int dw_row_stride = 0;
  int c2_rel_off = 0;
  int slice_stride = 0;
  int total_vec4 = 0;
  bool pad_dw_kx1_gap = false;
};

SequentialMBConvLayout ComputeSequentialMBConvLayout(
    int src_slices, int mid_slices, int kw, int kh, int dst_slices,
    bool align_header_and_c1, bool align_dw_rows, bool pad_dw_kx1_gap = false);

// Packs weights into the sequential MBConv layout. `c2_attr` may be nullptr
// when only Conv1 + DW are fused (dst_slices == 0).
std::vector<float> PackSequentialMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes* c2_attr,
    const SequentialMBConvLayout& layout);

// PowerVR CXT per-mid-slice MBConv layout with 16-byte alignment and optional
// img_matmul 4x4 weight reordering.
struct PowerVRCxtMBConvLayout {
  int header_vec4 = 0;
  int c1_w_off = 2;
  int dw_rel_off = 0;
  int dw_w_off = 0;
  int c2_rel_off = 0;
  int slice_stride = 0;
  int total_vec4 = 0;
};

PowerVRCxtMBConvLayout ComputePowerVRCxtMBConvLayout(int src_slices,
                                                     int mid_slices,
                                                     int dst_slices);

std::vector<float> PackPowerVRCxtMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, bool use_img_matmul,
    const PowerVRCxtMBConvLayout& layout);

// Appends `count` floats from a linear tensor (zero-padding beyond data.size).
void AppendLinearFloats(const Tensor<Linear, DataType::kFloat32>& t, int count,
                        std::vector<float>* out);

// Appends 1 bias vec4 + 9 DW3x3 weight vec4s (40 floats) for `slice`.
void AppendDWSlice(const DepthwiseConvolution2DAttributes& dw_attr, int slice,
                   std::vector<float>* out);

// Emits vec4 conv4x4 MACs against constant/wave/global weight array.
std::string EmitConv4(absl::string_view acc, absl::string_view src,
                      absl::string_view w_name, int base,
                      absl::string_view indent);

// Emits Mali 128-bit int4 paired-FMA Conv1x1 accumulation for multiple pixels.
void EmitMaliInt4MultiPixelConv1(int c_in, int src_slices, int c1_w_off,
                                 absl::Span<const std::string> mv_names,
                                 absl::Span<const std::string> in_prefixes,
                                 absl::string_view indent, std::string* code);

// Emits Mali 128-bit int4 paired-FMA Conv1x1 accumulation for a single pixel
// (border/deferred pixel with input slices `<in_prefix>0`, `<in_prefix>1`, ..).
void EmitMaliInt4SinglePixelConv1(int c_in, int src_slices, int c1_w_off,
                                  absl::string_view mv_name,
                                  absl::string_view in_prefix,
                                  absl::string_view indent, std::string* code);

// Emits Mali scalar half4 (non-int4) Conv1x1 accumulation for multiple pixels.
void EmitMaliScalarW4Conv1(int c_in, int src_slices, int c1_w_off,
                           absl::Span<const std::string> mv_names,
                           absl::Span<const std::string> in_prefixes,
                           absl::string_view indent, std::string* code);

// Packs weights for zero-lmem wave-memory fused DW + Conv1x1 (Adreno 7xx/8xx).
std::vector<float> PackWaveDWConv1x1Weights(
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, int s_out, int wave_cache_size);

// Registers ReLU min/max scalar arguments into args.
void RegisterActivationArgs(const ReLUAttributes* relu_attr,
                            absl::string_view prefix, DataType data_type,
                            Arguments* args);

// Controls the exact OpenCL/Metal expression emitted for ReLU/ReLU6
// activations.
enum class ActivationStyle {
  kTypeCast,           // (Type)(args.prefix_min)
  kUclInit,            // ucl::Init<Type>(args.prefix_min)
  kHalf4,              // (half4)(args.prefix_min)
  kHalf4MaliFastZero,  // Literal (half4)(0.0f) on Valhall Gen 3/4/V5, else
                       // kHalf4
};

std::string EmitActivation(const GpuInfo& gpu_info,
                           const ReLUAttributes* relu_attr,
                           absl::string_view var_name, absl::string_view prefix,
                           ActivationStyle style,
                           absl::string_view indent = "      ");

// Replaces "Type", "SType", and "Scalar" aliases with half4/half or
// float4/float.
std::string FinalizeCodeTypeAliases(const std::string& code,
                                    DataType data_type);

// Returns true if conv1_attr weights can be safely pre-scaled by 1/16 on the
// host without triggering GPU-offloaded weight preparation in WeightsManager
// (which retains raw pointers into the passed attribute tensor).
bool CanPreScaleConv1Weights(const GpuInfo& gpu_info,
                             const Convolution2DAttributes& conv1_attr);

// Result of algebraically commuting Conv1x1 before Bilinear Resize2x and
// optionally pre-scaling Conv1 weights/bias by 1/16 (0.0625f).
struct HalfResScaledConvResult {
  TensorHandle small_mid;
  bool pre_scaled_16 = false;
};

HalfResScaledConvResult EmitHalfResScaledConv1(
    const TensorHandle& src_handle, const Convolution2DAttributes& conv1_attr,
    GpuModelBuilder* model_builder);

// ============================================================================
// Shared GraphView SubgraphPattern Matchers for MBConv Subgraphs
// ============================================================================

// Graph-representation-agnostic tensor reference returned by SubgraphPattern
// matchers (works uniformly for GraphFloat32 and ir::IrModel).
struct MatchedTensor {
  GpuModelBuilder::ValueId id = 0;
  BHWC shape;
};

// Matches [Resize2x ->] Conv1x1 [-> ReLU1] -> DW(3x3|5x5, s1) [-> ReLU2] ->
// Conv1x1 [+ self_skip / ext_skip Add].
struct MatchedMBConv {
  std::vector<GraphView::OpId> matched_ops;
  // Index in matched_ops of conv2 (so 3-stage split can drop conv2+adds).
  size_t conv2_match_index = 0;
  const Resize2DAttributes* resize_attr = nullptr;
  const Convolution2DAttributes* conv1_attr = nullptr;
  const ReLUAttributes* relu1_attr = nullptr;
  const DepthwiseConvolution2DAttributes* dw_attr = nullptr;
  const ReLUAttributes* relu2_attr = nullptr;
  const Convolution2DAttributes* conv2_attr = nullptr;
  MatchedTensor external_input;
  MatchedTensor conv1_input;
  MatchedTensor dw_input;
  MatchedTensor dw_output;
  MatchedTensor conv2_input;
  MatchedTensor conv2_output;
  MatchedTensor final_output;
  std::optional<MatchedTensor> extra_skip_input;
  bool has_self_skip = false;
};

absl::Status MatchMBConv(const GraphView& view, GraphView::OpId first_op_id,
                         absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
                         bool allow_extra_skip, MatchedMBConv* out);

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_SPECIAL_MBCONV_FUSER_UTIL_H_
