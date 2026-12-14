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

#include "ml_drift/common/kernels/depthwise_conv_tiled.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_replace.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernel_info.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/arguments.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/wave_memory_util.h"
#include "ml_drift/common/task/work_group_picking.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {

class DepthwiseConvTiled : public GPUOperation {
 public:
  enum class WeightsUploadType {
    kTexture2D,     // (d, ky, kx) 2D texture
    kGlobalMemory,  // (d, ky, kx) flat buffer
    kWaveMemory,    // (d, ky, kx), slice_stride = AlignByN(kw*kh, 4)
  };

  struct KernelParams {
    int tile_size_x = 1;
    int tile_size_y = 3;
    bool unroll_x = false;
    bool unroll_y = true;
    int3 work_group_size = int3(16, 1, 1);
    // When true, the kernel declares reqd_work_group_size(work_group_size_),
    // so the driver rejects every other work group size.
    bool fixed_work_group_size = false;
    WeightsUploadType weights_upload_type = WeightsUploadType::kGlobalMemory;
    std::vector<CompilerOptions> compiler_options;
  };

  DepthwiseConvTiled() = default;
  int3 GetGridSize() const override {
    return int3(
        DivideRoundUp(dst_[0]->Width(), params_.tile_size_x) * dst_[0]->Batch(),
        DivideRoundUp(dst_[0]->Height(), params_.tile_size_y),
        dst_[0]->Slices());
  }
  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override {
    if (params_.fixed_work_group_size) {
      return {work_group_size_};
    }
    if (params_.weights_upload_type == WeightsUploadType::kWaveMemory) {
      if (tuning_type != TuningType::kExhaustive) {
        return {GetSimpleWorkGroupXYisMultipleK(128, grid_size_)};
      }
      std::vector<int3> wgs =
          GetWorkGroupsXYMultipleOf(128, gpu_info, kernel_info, grid_size_);
      if (!gpu_info.powervr_info.IsImgDxx()) {
        // Non-DXT PowerVR lowers ucl_wave_memory to workgroup __local memory,
        // so all work items in a workgroup must share the same slice.
        std::vector<int3> single_slice_wgs;
        single_slice_wgs.reserve(wgs.size());
        for (const int3& wg : wgs) {
          if (wg.z == 1) {
            single_slice_wgs.push_back(wg);
          }
        }
        wgs = std::move(single_slice_wgs);
      }
      return wgs.empty() ? std::vector<int3>{work_group_size_} : wgs;
    }
    if (tuning_type != TuningType::kExhaustive) {
      return {work_group_size_};
    }
    return GetPossibleWorkGroups(tuning_type, gpu_info, kernel_info,
                                 grid_size_);
  }
  KernelParams params_;
};

namespace {

using WeightsUploadType = DepthwiseConvTiled::WeightsUploadType;
using KernelParams = DepthwiseConvTiled::KernelParams;

template <typename T>
void RearrangeWeights(const Tensor<OHWI, DataType::kFloat32>& weights,
                      int slice_stride, absl::Span<T> dst) {
  const int dst_channels = weights.shape.i * weights.shape.o;
  const int dst_depth = DivideRoundUp(dst_channels, 4);
  const int kernel_x = weights.shape.w;
  const int kernel_y = weights.shape.h;

  for (int d = 0; d < dst_depth; ++d) {
    int offset = d * slice_stride;
    for (int y = 0; y < kernel_y; ++y) {
      for (int x = 0; x < kernel_x; ++x) {
        T filter_val;
        for (int i = 0; i < 4; ++i) {
          const int d_ch = d * 4 + i;
          if (d_ch < dst_channels) {
            const int f_index = weights.shape.LinearIndex(
                {d_ch % weights.shape.o, y, x, d_ch / weights.shape.o});
            filter_val[i] = weights.data[f_index];
          } else {
            filter_val[i] = 0.0f;
          }
        }
        dst[offset++] = filter_val;
      }
    }
  }
}

bool UseBuffersForWeights(const GpuInfo& gpu_info) {
  if (gpu_info.IsApple() &&
      gpu_info.apple_info.IsFamilyOrLower(AppleInfo::Family::kApple2)) {
    return false;
  }
  return !gpu_info.SupportsImages() || gpu_info.IsMali() ||
         gpu_info.IsBroadcom() || gpu_info.IsApple() || gpu_info.IsAMD();
}

void PrepareObjects(const GpuInfo& gpu_info,
                    const DepthwiseConvolution2DAttributes& attr,
                    DataType dst_type, const KernelParams& params,
                    Arguments* args) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  const int dst_channels = weights_shape.i * weights_shape.o;
  const int dst_slices = DivideRoundUp(dst_channels, 4);
  const int kw = weights_shape.w;
  const int kh = weights_shape.h;
  const auto& float_weights = GetFloatWeights(attr);

  auto fill_weights = [&](uint8_t* raw_ptr, int elements_count, int stride) {
    if (dst_type == DataType::kFloat32) {
      auto span = absl::MakeSpan(reinterpret_cast<float4*>(raw_ptr),
                                 elements_count);
      RearrangeWeights(float_weights, stride, span);
    } else if (dst_type == DataType::kFloat16) {
      auto span =
          absl::MakeSpan(reinterpret_cast<half4*>(raw_ptr), elements_count);
      RearrangeWeights(float_weights, stride, span);
    }
  };

  switch (params.weights_upload_type) {
    case WeightsUploadType::kWaveMemory: {
      const int slice_stride = AlignByN(kw * kh, 4);
      const int elements_count = slice_stride * dst_slices;
      BufferDescriptor desc =
          GetBufferDescForWaveMemoryUpload(gpu_info, dst_type);
      desc.size = SizeOf(dst_type) * 4 * elements_count;
      desc.data.resize(desc.size, 0);
      fill_weights(desc.data.data(), elements_count, slice_stride);
      args->AddObject("weights",
                      std::make_unique<BufferDescriptor>(std::move(desc)));
      break;
    }
    case WeightsUploadType::kGlobalMemory: {
      const int slice_stride = kw * kh;
      const int elements_count = slice_stride * dst_slices;
      BufferDescriptor desc;
      desc.element_type = dst_type;
      desc.element_size = 4;
      desc.size = SizeOf(dst_type) * 4 * elements_count;
      desc.data.resize(desc.size, 0);
      fill_weights(desc.data.data(), elements_count, slice_stride);
      args->AddObject("weights",
                      std::make_unique<BufferDescriptor>(std::move(desc)));
      break;
    }
    case WeightsUploadType::kTexture2D: {
      const int slice_stride = kw * kh;
      const int elements_count = slice_stride * dst_slices;
      std::vector<uint8_t> data(SizeOf(dst_type) * 4 * elements_count, 0);
      fill_weights(data.data(), elements_count, slice_stride);
      TensorDescriptor desc = CreateConstantHWVec4TensorDescriptor(
          dst_type, TensorStorageType::kTexture2D, slice_stride, dst_slices,
          data.data());
      args->AddObject("weights",
                      std::make_unique<TensorDescriptor>(std::move(desc)));
      break;
    }
  }

  if (!attr.bias.data.empty()) {
    TensorDescriptor bias_tensor_desc =
        CreateConstantLinearTensorDescriptor(gpu_info, dst_type, attr.bias);
    args->AddObject("biases", std::make_unique<TensorDescriptor>(
                                  std::move(bias_tensor_desc)));
  }
}

KernelParams SelectKernelParams(const GpuInfo& gpu_info,
                                const OperationDef& definition,
                                CalculationsPrecision precision,
                                const DepthwiseConvolution2DAttributes& attr) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  const DataType src_type = definition.src_tensors[0].GetDataType();
  const bool is_float =
      (src_type == DataType::kFloat16 || src_type == DataType::kFloat32);

  KernelParams params;

  // Mali Valhall Gen 2, 3 & 4 OpenCL: 2x2 sliding-column DW5x5 stride-1 with
  // rolled kx loop.
  if (gpu_info.IsApiOpenCl() && is_float && gpu_info.IsMali() &&
      (gpu_info.mali_info.IsValhallGen2() ||
       gpu_info.mali_info.IsValhallGen3() ||
       gpu_info.mali_info.IsValhallGen4()) &&
      weights_shape.o == 1 && weights_shape.w == 5 && weights_shape.h == 5 &&
      attr.strides == HW(1, 1) && attr.dilations == HW(1, 1)) {
    params.tile_size_x = 2;
    params.tile_size_y = 2;
    params.unroll_x = false;
    params.unroll_y = true;
    params.work_group_size = int3(16, 4, 1);
    params.weights_upload_type = WeightsUploadType::kGlobalMemory;
    params.compiler_options.push_back(CompilerOptions::kClFastRelaxedMath);
    params.compiler_options.push_back(CompilerOptions::kClRegisterAllocation64);
    return params;
  }

  // PowerVR CXT/DXT+ OpenCL: ucl_wave_memory (zero-barrier sub_group_broadcast
  // on DXT, workgroup memory on CXT).
  if (gpu_info.IsApiOpenCl() && is_float && gpu_info.IsPowerVR() &&
      gpu_info.powervr_info.gpu_version >= PowerVRGpu::kCXT &&
      gpu_info.SupportsExtension("ucl_wave_memory") && weights_shape.o == 1 &&
      weights_shape.w <= 7 &&
      AlignByN(weights_shape.w * weights_shape.h, 4) <= 128) {
    const BHWC dst_shape = definition.dst_tensors[0].GetBHWCShape();
    const bool is_small_spatial =
        (dst_shape.w > 0 && dst_shape.h > 0 &&
         dst_shape.w * dst_shape.h < 24 * 24);
    if ((weights_shape.w <= 3 && weights_shape.h <= 3) || is_small_spatial) {
      params.tile_size_x = 1;
      params.tile_size_y = 1;
    } else if (gpu_info.powervr_info.IsImgDxx() && attr.strides.w >= 2) {
      // Avoid stride-4 X texture fetches (tile_size_x * stride_w) on PowerVR
      // DXT by using vertical Y-blocking with unit X tile for strided DW convs.
      params.tile_size_x = 1;
      params.tile_size_y = (dst_shape.h >= 64) ? 4 : 2;
    } else {
      params.tile_size_x = 2;
      params.tile_size_y = 2;
    }
    params.unroll_x = true;
    params.unroll_y = true;
    params.work_group_size = int3(16, 8, 1);
    params.fixed_work_group_size = false;
    params.weights_upload_type = WeightsUploadType::kWaveMemory;
    if (precision == CalculationsPrecision::kF16) {
      params.compiler_options.push_back(CompilerOptions::kClFastRelaxedMath);
    }
    return params;
  }

  // Generic tiled path across all GPU APIs.
  const int dst_slices = DivideRoundUp(weights_shape.i * weights_shape.o, 4);
  if (gpu_info.IsPowerVR() &&
      gpu_info.powervr_info.gpu_version >= PowerVRGpu::kAXE &&
      dst_slices % 8 == 0) {
    params.work_group_size = int3(16, 1, 8);
  } else if (!gpu_info.IsMali() && !gpu_info.IsIntel() && dst_slices % 4 == 0) {
    params.work_group_size = int3(16, 1, 4);
  } else if (dst_slices % 2 == 0) {
    params.work_group_size = int3(16, 1, 2);
  } else {
    params.work_group_size = int3(16, 1, 1);
  }
  params.fixed_work_group_size =
      (gpu_info.IsApiOpenCl() && gpu_info.IsPowerVR());
  params.weights_upload_type = UseBuffersForWeights(gpu_info)
                                   ? WeightsUploadType::kGlobalMemory
                                   : WeightsUploadType::kTexture2D;
  params.tile_size_x = 1;
  params.tile_size_y = 4;
  if (weights_shape.h == 5) {
    params.tile_size_y = 3;
  }
  if (weights_shape.h == 3) {
    params.tile_size_y = 4;
  }
  if (attr.strides.h >= 2) {
    params.tile_size_y = 2;
  }
  if (gpu_info.IsMali() &&
      gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV1 &&
      !(gpu_info.mali_info.IsValhallGen4() && attr.strides.h >= 2 &&
        weights_shape.h == 5)) {
    params.tile_size_y = 3;
  }
  params.unroll_x = false;
  params.unroll_y = true;
  if (gpu_info.IsMali() && gpu_info.IsApiOpenCl() &&
      (gpu_info.mali_info.IsValhallGen3() ||
       gpu_info.mali_info.IsValhallGen4())) {
    params.compiler_options.push_back(CompilerOptions::kClFastRelaxedMath);
    params.compiler_options.push_back(CompilerOptions::kClRegisterAllocation64);
  }
  return params;
}

std::string ScaleExpr(const std::string& expr, int scale) {
  return scale == 1 ? expr : expr + " * " + std::to_string(scale);
}

std::string OffsetExpr(const std::string& base, int offset) {
  return offset == 0 ? base : base + " + " + std::to_string(offset);
}

struct CodegenContext {
  int kw = 1;
  int kh = 1;
  int stride_w = 1;
  int stride_h = 1;
  int dilation_w = 1;
  int dilation_h = 1;
  int tile_x = 1;
  int tile_y = 1;
  int weights_cache_size = 4;
  int in_w = 1;
  int in_h = 1;
  DataType type = DataType::kFloat16;
  DataType acc_type = DataType::kFloat16;
  bool is_wave_mem = false;
  bool zero_clamp_x = false;
  bool zero_clamp_y = false;
  bool has_batch = false;
  bool has_bias = false;
  bool is_opencl = false;
  KernelParams params;
  std::vector<bool> rx_used;
  std::vector<bool> ry_used;
};

CodegenContext MakeCodegenContext(const GpuInfo& gpu_info,
                                  const OperationDef& definition,
                                  CalculationsPrecision precision,
                                  const DepthwiseConvolution2DAttributes& attr,
                                  const KernelParams& params) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  CodegenContext ctx;
  ctx.kw = weights_shape.w;
  ctx.kh = weights_shape.h;
  ctx.stride_w = attr.strides.w;
  ctx.stride_h = attr.strides.h;
  ctx.dilation_w = attr.dilations.w;
  ctx.dilation_h = attr.dilations.h;
  ctx.tile_x = params.tile_size_x;
  ctx.tile_y = params.tile_size_y;
  ctx.weights_cache_size = AlignByN(ctx.kw * ctx.kh, 4);
  ctx.type = definition.src_tensors[0].GetDataType();
  ctx.acc_type = (precision == CalculationsPrecision::kF16)
                     ? DataType::kFloat16
                     : DataType::kFloat32;
  ctx.is_wave_mem =
      (params.weights_upload_type == WeightsUploadType::kWaveMemory);
  ctx.zero_clamp_x =
      definition.src_tensors[0].SupportsZeroClamp(Axis::kWidth, gpu_info);
  ctx.zero_clamp_y =
      definition.src_tensors[0].SupportsZeroClamp(Axis::kHeight, gpu_info);
  ctx.has_batch = definition.src_tensors[0].HasAxis(Axis::kBatch);
  ctx.has_bias = !attr.bias.data.empty();
  ctx.is_opencl = gpu_info.IsApiOpenCl();
  ctx.params = params;

  const int h_kernel_size = (ctx.kh - 1) * ctx.dilation_h + 1;
  ctx.in_h = h_kernel_size + (ctx.tile_y - 1) * ctx.stride_h;
  const int w_kernel_size = (ctx.kw - 1) * ctx.dilation_w + 1;
  ctx.in_w = w_kernel_size + (ctx.tile_x - 1) * ctx.stride_w;

  ctx.ry_used.assign(ctx.in_h, false);
  for (int by = 0; by < ctx.tile_y; ++by) {
    for (int ky = 0; ky < ctx.kh; ++ky) {
      ctx.ry_used[by * ctx.stride_h + ky * ctx.dilation_h] = true;
    }
  }
  ctx.rx_used.assign(ctx.in_w, false);
  for (int bx = 0; bx < ctx.tile_x; ++bx) {
    for (int kx = 0; kx < ctx.kw; ++kx) {
      ctx.rx_used[bx * ctx.stride_w + kx * ctx.dilation_w] = true;
    }
  }
  return ctx;
}

std::string EmitMac(const std::string& ind, const std::string& acc,
                    const std::string& src, const std::string& weight) {
  return ind + acc + " += ucl::Convert<AccType>(" + src + " * " + weight +
         ");\n";
}

std::string WeightReadConst(const CodegenContext& ctx, int ky, int kx) {
  const std::string idx = std::to_string(ky * ctx.kw + kx);
  switch (ctx.params.weights_upload_type) {
    case WeightsUploadType::kWaveMemory:
      return "weights_cache[" + idx + "]";
    case WeightsUploadType::kGlobalMemory:
      return "args.weights.Read(weights_offset + " + idx + ")";
    case WeightsUploadType::kTexture2D:
      return "args.weights.Read(" + idx + ", dst_s)";
  }
  return "";
}

std::string EmitLoadColWeights(const CodegenContext& ctx,
                               const std::string& ind) {
  std::string c;
  if (ctx.params.weights_upload_type == WeightsUploadType::kGlobalMemory) {
    for (int ky = 0; ky < ctx.kh; ++ky) {
      c += ind + "Type f" + std::to_string(ky) + " = args.weights.Read(" +
           OffsetExpr("weights_offset + kx", ky * ctx.kw) + ");\n";
    }
  } else {
    for (int ky = 0; ky < ctx.kh; ++ky) {
      c += ind + "Type f" + std::to_string(ky) + " = args.weights.Read(" +
           OffsetExpr("kx", ky * ctx.kw) + ", dst_s);\n";
    }
  }
  return c;
}

std::string EmitLoadRowWeights(const CodegenContext& ctx,
                               const std::string& ind) {
  std::string c;
  for (int kx = 0; kx < ctx.kw; ++kx) {
    const std::string ks = std::to_string(kx);
    const std::string idx = OffsetExpr(ScaleExpr("ky", ctx.kw), kx);
    if (ctx.params.weights_upload_type == WeightsUploadType::kGlobalMemory) {
      c += ind + "Type f" + ks + " = args.weights.Read(weights_offset + " +
           idx + ");\n";
    } else {
      c += ind + "Type f" + ks + " = args.weights.Read(" + idx + ", dst_s);\n";
    }
  }
  return c;
}

std::string EmitPrecomputeAxis(bool zero_clamp, const std::vector<bool>& used,
                               const std::string& axis_prefix,
                               const std::string& src_base,
                               const std::string& bound_expr) {
  if (zero_clamp) return "";
  std::string c;
  for (int r = 0; r < static_cast<int>(used.size()); ++r) {
    if (!used[r]) continue;
    const std::string var = axis_prefix + std::to_string(r);
    c += "  int " + var + " = " + OffsetExpr(src_base, r) + ";\n";
    c += "  bool " + var + "_in = " + var + " >= 0 && " + var + " < " +
         bound_expr + ";\n";
    c += "  " + var + " = clamp(" + var + ", 0, " + bound_expr + " - 1);\n";
  }
  return c;
}

std::string EmitLoadCol(const CodegenContext& ctx, const std::string& ind,
                        const std::string& x_expr,
                        const std::string& var_prefix, bool declare_vars) {
  std::string c;
  c += ind + "int x = " + x_expr + ";\n";
  if (!ctx.zero_clamp_x) {
    c += ind + "bool x_in = x >= 0 && x < args.src_tensor.Width();\n";
    c += ind + "x = clamp(x, 0, args.src_tensor.Width() - 1);\n";
  }
  for (int ry = 0; ry < ctx.in_h; ++ry) {
    if (!ctx.ry_used[ry]) continue;
    const std::string rs = std::to_string(ry);
    const std::string y_expr =
        ctx.zero_clamp_y ? OffsetExpr("y_src", ry) : "y" + rs;
    std::string check;
    if (!ctx.zero_clamp_x) {
      check += "x_in";
    }
    if (!ctx.zero_clamp_y) {
      const std::string y_in = "y" + rs + "_in";
      check += check.empty() ? y_in : " && " + y_in;
    }
    const std::string mult =
        check.empty() ? "" : " * ucl::Convert<SType>(" + check + ")";
    c += ind + (declare_vars ? "Type " : "") + var_prefix + rs +
         " = args.src_tensor.Read(x, " + y_expr + ", dst_s)" + mult + ";\n";
  }
  return c;
}

std::string EmitLoadRow(const CodegenContext& ctx, const std::string& ind,
                        const std::string& y_expr,
                        const std::string& var_prefix, bool declare_vars) {
  std::string c;
  c += ind + "int y = " + y_expr + ";\n";
  if (!ctx.zero_clamp_y) {
    c += ind + "bool y_in = y >= 0 && y < args.src_tensor.Height();\n";
    c += ind + "y = clamp(y, 0, args.src_tensor.Height() - 1);\n";
  }
  for (int rx = 0; rx < ctx.in_w; ++rx) {
    if (!ctx.rx_used[rx]) continue;
    const std::string rs = std::to_string(rx);
    const std::string x_expr =
        ctx.zero_clamp_x ? OffsetExpr("x_src", rx) : "x" + rs;
    std::string check;
    if (!ctx.zero_clamp_x) {
      check += "x" + rs + "_in";
    }
    if (!ctx.zero_clamp_y) {
      check += check.empty() ? "y_in" : " && y_in";
    }
    const std::string mult =
        check.empty() ? "" : " * ucl::Convert<SType>(" + check + ")";
    c += ind + (declare_vars ? "Type " : "") + var_prefix + rs +
         " = args.src_tensor.Read(" + x_expr + ", y, dst_s)" + mult + ";\n";
  }
  return c;
}

std::string EmitHeaderAndPrologue(const CodegenContext& ctx) {
  std::string c;
  if (ctx.is_wave_mem) {
    c += "#pragma OPENCL EXTENSION ucl_wave_memory: enable\n";
  }
  if (ctx.params.fixed_work_group_size && ctx.is_opencl) {
    c += "__attribute__((reqd_work_group_size(" +
         std::to_string(ctx.params.work_group_size.x) + ", " +
         std::to_string(ctx.params.work_group_size.y) + ", " +
         std::to_string(ctx.params.work_group_size.z) + ")))\n";
  }
  c += "MAIN_FUNCTION($0) {\n";
  if (ctx.has_batch) {
    c += "  int linear_id = ucl::GetGlobalId<0>();\n";
    c += "  int dst_x = " +
         ScaleExpr("(linear_id / args.dst_tensor.Batch())", ctx.tile_x) + ";\n";
    c += "  int dst_b = linear_id % args.dst_tensor.Batch();\n";
    c += "  args.src_tensor.SetBatchRef(dst_b);\n";
    c += "  args.dst_tensor.SetBatchRef(dst_b);\n";
  } else {
    c += "  int dst_x = " + ScaleExpr("ucl::GetGlobalId<0>()", ctx.tile_x) +
         ";\n";
  }
  c += "  int dst_y = " + ScaleExpr("ucl::GetGlobalId<1>()", ctx.tile_y) +
       ";\n";
  c += "  int dst_s = ucl::GetGlobalId<2>();\n";

  if (ctx.is_wave_mem) {
    // wg_x * wg_y is a multiple of the wave size (128), and wg_z == 1 when
    // lowered to workgroup __local memory, so dst_s is uniform across each wave
    // (and across the workgroup when using __local). Defer XY bounds check
    // until after all wave_memory accesses so every lane remains active through
    // WaveLoad and sub_group_broadcast.
    c += "  if (dst_s >= args.dst_tensor.Slices()) {\n";
    c += "    return;\n";
    c += "  }\n";
    c += "  int weights_offset = dst_s * args.weights_stride;\n";
    c += "  __wave Type weights_cache[" +
         std::to_string(ctx.weights_cache_size) + "];\n";
    c += "  ucl::WaveLoad(weights_cache, args.weights.GetPtr(), "
         "weights_offset, " +
         std::to_string(ctx.weights_cache_size) + ");\n";
    c += "  ucl::SyncThreads<WaveLoad>();\n";
  } else {
    c += "  if (dst_x >= args.dst_tensor.Width() || dst_y >= "
         "args.dst_tensor.Height() || dst_s >= args.dst_tensor.Slices()) {\n";
    c += "    return;\n";
    c += "  }\n";
    if (ctx.params.weights_upload_type == WeightsUploadType::kGlobalMemory) {
      c += "  int weights_offset = dst_s * " + std::to_string(ctx.kw * ctx.kh) +
           ";\n";
    }
  }

  c += "  int x_src = " + ScaleExpr("dst_x", ctx.stride_w) +
       " + args.padding_w;\n";
  c += "  int y_src = " + ScaleExpr("dst_y", ctx.stride_h) +
       " + args.padding_h;\n";
  for (int by = 0; by < ctx.tile_y; ++by) {
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      c += "  AccType r_" + std::to_string(by) + "_" + std::to_string(bx) +
           " = ucl::Init<AccType>(0.0f);\n";
    }
  }
  return c;
}

// Rolled kx outer loop, unrolled ky inner.
std::string EmitRolledXUnrolledYLoop(const CodegenContext& ctx) {
  std::string c;
  c += EmitPrecomputeAxis(ctx.zero_clamp_y, ctx.ry_used, "y", "y_src",
                          "args.src_tensor.Height()");
  const bool use_sliding_col =
      (ctx.tile_x == 2 && ctx.stride_w == 1 && ctx.dilation_w == 1);
  if (use_sliding_col) {
    for (int ry = 0; ry < ctx.in_h; ++ry) {
      if (!ctx.ry_used[ry]) continue;
      c += "  Type col_" + std::to_string(ry) + ";\n";
    }
    c += "  {\n";
    c += EmitLoadCol(ctx, "    ", "x_src", "col_", /*declare_vars=*/false);
    c += "  }\n";
  }
  c += "  for (int kx = 0; kx < args.kernel_w; ++kx) {\n";
  c += EmitLoadColWeights(ctx, "    ");
  if (use_sliding_col) {
    for (int by = 0; by < ctx.tile_y; ++by) {
      const std::string r = "r_" + std::to_string(by) + "_0";
      for (int ky = 0; ky < ctx.kh; ++ky) {
        c += EmitMac(
            "    ", r,
            "col_" + std::to_string(by * ctx.stride_h + ky * ctx.dilation_h),
            "f" + std::to_string(ky));
      }
    }
    c += "    {\n";
    c += EmitLoadCol(ctx, "      ", "x_src + kx + 1", "col_",
                     /*declare_vars=*/false);
    c += "    }\n";
    for (int by = 0; by < ctx.tile_y; ++by) {
      const std::string r = "r_" + std::to_string(by) + "_1";
      for (int ky = 0; ky < ctx.kh; ++ky) {
        c += EmitMac(
            "    ", r,
            "col_" + std::to_string(by * ctx.stride_h + ky * ctx.dilation_h),
            "f" + std::to_string(ky));
      }
    }
  } else {
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      const std::string ind = ctx.tile_x > 1 ? "      " : "    ";
      if (ctx.tile_x > 1) {
        c += "    {\n";
      }
      const std::string x_expr = OffsetExpr("x_src", bx * ctx.stride_w) +
                                 " + " + ScaleExpr("kx", ctx.dilation_w);
      c += EmitLoadCol(ctx, ind, x_expr, "s", /*declare_vars=*/true);
      for (int by = 0; by < ctx.tile_y; ++by) {
        const std::string r =
            "r_" + std::to_string(by) + "_" + std::to_string(bx);
        for (int ky = 0; ky < ctx.kh; ++ky) {
          c += EmitMac(
              ind, r,
              "s" + std::to_string(by * ctx.stride_h + ky * ctx.dilation_h),
              "f" + std::to_string(ky));
        }
      }
      if (ctx.tile_x > 1) {
        c += "    }\n";
      }
    }
  }
  c += "  }\n";
  return c;
}

// Rolled ky outer loop, unrolled kx inner (X<->Y mirror of above).
std::string EmitUnrolledXRolledYLoop(const CodegenContext& ctx) {
  std::string c;
  c += EmitPrecomputeAxis(ctx.zero_clamp_x, ctx.rx_used, "x", "x_src",
                          "args.src_tensor.Width()");
  const bool use_sliding_row =
      (ctx.tile_y == 2 && ctx.stride_h == 1 && ctx.dilation_h == 1);
  if (use_sliding_row) {
    for (int rx = 0; rx < ctx.in_w; ++rx) {
      if (!ctx.rx_used[rx]) continue;
      c += "  Type row_" + std::to_string(rx) + ";\n";
    }
    c += "  {\n";
    c += EmitLoadRow(ctx, "    ", "y_src", "row_", /*declare_vars=*/false);
    c += "  }\n";
  }
  c += "  for (int ky = 0; ky < args.kernel_h; ++ky) {\n";
  c += EmitLoadRowWeights(ctx, "    ");
  if (use_sliding_row) {
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      const std::string r = "r_0_" + std::to_string(bx);
      for (int kx = 0; kx < ctx.kw; ++kx) {
        c += EmitMac(
            "    ", r,
            "row_" + std::to_string(bx * ctx.stride_w + kx * ctx.dilation_w),
            "f" + std::to_string(kx));
      }
    }
    c += "    {\n";
    c += EmitLoadRow(ctx, "      ", "y_src + ky + 1", "row_",
                     /*declare_vars=*/false);
    c += "    }\n";
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      const std::string r = "r_1_" + std::to_string(bx);
      for (int kx = 0; kx < ctx.kw; ++kx) {
        c += EmitMac(
            "    ", r,
            "row_" + std::to_string(bx * ctx.stride_w + kx * ctx.dilation_w),
            "f" + std::to_string(kx));
      }
    }
  } else {
    for (int by = 0; by < ctx.tile_y; ++by) {
      const std::string ind = ctx.tile_y > 1 ? "      " : "    ";
      if (ctx.tile_y > 1) {
        c += "    {\n";
      }
      const std::string y_expr = OffsetExpr("y_src", by * ctx.stride_h) +
                                 " + " + ScaleExpr("ky", ctx.dilation_h);
      c += EmitLoadRow(ctx, ind, y_expr, "t", /*declare_vars=*/true);
      for (int bx = 0; bx < ctx.tile_x; ++bx) {
        const std::string r =
            "r_" + std::to_string(by) + "_" + std::to_string(bx);
        for (int kx = 0; kx < ctx.kw; ++kx) {
          c += EmitMac(
              ind, r,
              "t" + std::to_string(bx * ctx.stride_w + kx * ctx.dilation_w),
              "f" + std::to_string(kx));
        }
      }
      if (ctx.tile_y > 1) {
        c += "    }\n";
      }
    }
  }
  c += "  }\n";
  return c;
}

// Both axes unrolled, row-outer sweep (tile_x >= tile_y).
std::string EmitUnrolledXYRowOuter(const CodegenContext& ctx) {
  std::string c;
  c += EmitPrecomputeAxis(ctx.zero_clamp_x, ctx.rx_used, "x", "x_src",
                          "args.src_tensor.Width()");
  for (int ry = 0; ry < ctx.in_h; ++ry) {
    if (!ctx.ry_used[ry]) continue;
    c += "  {\n";
    c += EmitLoadRow(ctx, "    ", OffsetExpr("y_src", ry), "t_",
                     /*declare_vars=*/true);
    for (int by = 0; by < ctx.tile_y; ++by) {
      const int dy = ry - by * ctx.stride_h;
      if (dy < 0 || dy % ctx.dilation_h != 0) continue;
      const int ky = dy / ctx.dilation_h;
      if (ky >= ctx.kh) continue;
      for (int kx = 0; kx < ctx.kw; ++kx) {
        c += "    {\n      Type wv = " + WeightReadConst(ctx, ky, kx) + ";\n";
        for (int bx = 0; bx < ctx.tile_x; ++bx) {
          const int rx = bx * ctx.stride_w + kx * ctx.dilation_w;
          c += EmitMac("      ",
                       "r_" + std::to_string(by) + "_" + std::to_string(bx),
                       "t_" + std::to_string(rx), "wv");
        }
        c += "    }\n";
      }
    }
    c += "  }\n";
  }
  return c;
}

// Both axes unrolled, column-outer sweep (tile_x < tile_y).
std::string EmitUnrolledXYColOuter(const CodegenContext& ctx) {
  std::string c;
  c += EmitPrecomputeAxis(ctx.zero_clamp_y, ctx.ry_used, "y", "y_src",
                          "args.src_tensor.Height()");
  for (int rx = 0; rx < ctx.in_w; ++rx) {
    if (!ctx.rx_used[rx]) continue;
    c += "  {\n";
    c += EmitLoadCol(ctx, "    ", OffsetExpr("x_src", rx), "s_",
                     /*declare_vars=*/true);
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      const int dx = rx - bx * ctx.stride_w;
      if (dx < 0 || dx % ctx.dilation_w != 0) continue;
      const int kx = dx / ctx.dilation_w;
      if (kx >= ctx.kw) continue;
      for (int ky = 0; ky < ctx.kh; ++ky) {
        c += "    {\n      Type wv = " + WeightReadConst(ctx, ky, kx) + ";\n";
        for (int by = 0; by < ctx.tile_y; ++by) {
          const int ry = by * ctx.stride_h + ky * ctx.dilation_h;
          c += EmitMac("      ",
                       "r_" + std::to_string(by) + "_" + std::to_string(bx),
                       "s_" + std::to_string(ry), "wv");
        }
        c += "    }\n";
      }
    }
    c += "  }\n";
  }
  return c;
}

// Both kx and ky rolled.
std::string EmitRolledXYLoop(const CodegenContext& ctx) {
  std::string c;
  c += "  for (int ky = 0; ky < args.kernel_h; ++ky) {\n";
  c += "    for (int kx = 0; kx < args.kernel_w; ++kx) {\n";
  if (ctx.params.weights_upload_type == WeightsUploadType::kGlobalMemory) {
    c += "      Type wv = args.weights.Read(weights_offset + " +
         ScaleExpr("ky", ctx.kw) + " + kx);\n";
  } else {
    c += "      Type wv = args.weights.Read(" + ScaleExpr("ky", ctx.kw) +
         " + kx, dst_s);\n";
  }
  for (int by = 0; by < ctx.tile_y; ++by) {
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      c += "      {\n";
      c += "        int x = " + OffsetExpr("x_src", bx * ctx.stride_w) + " + " +
           ScaleExpr("kx", ctx.dilation_w) + ";\n";
      c += "        int y = " + OffsetExpr("y_src", by * ctx.stride_h) + " + " +
           ScaleExpr("ky", ctx.dilation_h) + ";\n";
      std::string check;
      if (!ctx.zero_clamp_x) {
        c += "        bool x_in = x >= 0 && x < args.src_tensor.Width();\n";
        c += "        x = clamp(x, 0, args.src_tensor.Width() - 1);\n";
        check += "x_in";
      }
      if (!ctx.zero_clamp_y) {
        c += "        bool y_in = y >= 0 && y < args.src_tensor.Height();\n";
        c += "        y = clamp(y, 0, args.src_tensor.Height() - 1);\n";
        check += check.empty() ? "y_in" : " && y_in";
      }
      const std::string mult =
          check.empty() ? "" : " * ucl::Convert<SType>(" + check + ")";
      c += "        Type sv = args.src_tensor.Read(x, y, dst_s)" + mult + ";\n";
      c += EmitMac("        ",
                   "r_" + std::to_string(by) + "_" + std::to_string(bx), "sv",
                   "wv");
      c += "      }\n";
    }
  }
  c += "    }\n";
  c += "  }\n";
  return c;
}

std::string EmitEpilogue(const CodegenContext& ctx) {
  std::string c;
  if (ctx.is_wave_mem) {
    c += "  if (dst_x >= args.dst_tensor.Width() || dst_y >= "
         "args.dst_tensor.Height()) {\n";
    c += "    return;\n";
    c += "  }\n";
  }
  if (!ctx.has_bias) {
    c += "  Type bias_val = ucl::Init<Type>(0.0f);\n";
  } else {
    c += "  Type bias_val = args.biases.Read(dst_s);\n";
  }
  c += "  Type result;\n";
  for (int by = 0; by < ctx.tile_y; ++by) {
    const std::string dy = OffsetExpr("dst_y", by);
    if (by > 0) {
      c += "  if (" + dy + " < args.dst_tensor.Height()) {\n";
    }
    const std::string ind = (by > 0 ? "    " : "  ");
    for (int bx = 0; bx < ctx.tile_x; ++bx) {
      const std::string dx = OffsetExpr("dst_x", bx);
      if (bx > 0) {
        c += ind + "if (" + dx + " < args.dst_tensor.Width()) {\n";
      }
      const std::string inner_ind = bx > 0 ? ind + "  " : ind;
      c += inner_ind + "result = ucl::Convert<Type>(r_" + std::to_string(by) +
           "_" + std::to_string(bx) + ") + bias_val;\n";
      c += inner_ind + "args.dst_tensor.Write(result, " + dx + ", " + dy +
           ", dst_s);\n";
      if (bx > 0) {
        c += ind + "}\n";
      }
    }
    if (by > 0) {
      c += "  }\n";
    }
  }
  c += "}\n";
  return c;
}

std::string GenerateDepthwiseConvTiledCode(
    const GpuInfo& gpu_info, const OperationDef& definition,
    CalculationsPrecision precision,
    const DepthwiseConvolution2DAttributes& attr, const KernelParams& params) {
  const CodegenContext ctx =
      MakeCodegenContext(gpu_info, definition, precision, attr, params);
  std::string c;
  c += EmitHeaderAndPrologue(ctx);
  if (!params.unroll_x && params.unroll_y) {
    c += EmitRolledXUnrolledYLoop(ctx);
  } else if (params.unroll_x && !params.unroll_y) {
    c += EmitUnrolledXRolledYLoop(ctx);
  } else if (params.unroll_x && params.unroll_y) {
    c += ctx.tile_x >= ctx.tile_y ? EmitUnrolledXYRowOuter(ctx)
                                  : EmitUnrolledXYColOuter(ctx);
  } else {
    c += EmitRolledXYLoop(ctx);
  }
  c += EmitEpilogue(ctx);

  absl::StrReplaceAll({{"AccType", ToUclDataType(ctx.acc_type, 4)},
                       {"SType", ToUclDataType(ctx.type, 1)},
                       {"Type", ToUclDataType(ctx.type, 4)}},
                      &c);
  return c;
}

}  // namespace

bool IsDepthwiseConvTiledSupported(
    const DepthwiseConvolution2DAttributes& attr) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  if (weights_shape.o != 1) {
    return false;
  }
  if (attr.dilations.h == 2 && attr.strides.h == 1 &&
      (weights_shape.h == 3 || weights_shape.h == 5)) {
    return true;
  }
  if (attr.dilations.h == 1 && (attr.strides.h == 1 || attr.strides.h == 2) &&
      (weights_shape.h == 3 || weights_shape.h == 5)) {
    return true;
  }
  if (attr.dilations.h == 1 && attr.strides.h == 3 && weights_shape.h == 7) {
    return true;
  }
  return false;
}

std::unique_ptr<GPUOperation> CreateDepthwiseConvTiled(
    const GpuInfo& gpu_info, const OperationDef& definition,
    CalculationsPrecision precision,
    const DepthwiseConvolution2DAttributes& attr) {
  const OHWI& weights_shape = attr.GetWeightsShape();
  DepthwiseConvTiled op;
  op.params_ = SelectKernelParams(gpu_info, definition, precision, attr);
  const KernelParams& params = op.params_;
  op.work_group_size_ = params.work_group_size;
  op.AddSrcTensor("src_tensor", definition.src_tensors[0]);
  op.AddDstTensor("dst_tensor", definition.dst_tensors[0]);
  op.args_.AddInt("padding_w", -attr.padding.prepended.w);
  op.args_.AddInt("padding_h", -attr.padding.prepended.h);
  if (!params.unroll_x) {
    op.args_.AddInt("kernel_w", weights_shape.w);
  }
  if (!params.unroll_y) {
    op.args_.AddInt("kernel_h", weights_shape.h);
  }
  if (params.weights_upload_type == WeightsUploadType::kWaveMemory) {
    op.args_.AddInt("weights_stride",
                    AlignByN(weights_shape.w * weights_shape.h, 4));
  }
  PrepareObjects(gpu_info, attr, definition.dst_tensors[0].GetDataType(),
                 params, &op.args_);
  op.code_ = GenerateDepthwiseConvTiledCode(gpu_info, definition, precision,
                                            attr, params);
  op.compiler_options_ = params.compiler_options;
  return std::make_unique<DepthwiseConvTiled>(std::move(op));
}

}  // namespace ml_drift
