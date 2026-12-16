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

#include "ml_drift/metal/perf_util.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/random/distributions.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/flops_util.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/kernels/conv_apple_mpp.h"
#include "ml_drift/common/kernels/conv_generic.h"
#include "ml_drift/common/kernels/conv_wave_matrix.h"
#include "ml_drift/common/kernels/conv_wave_memory.h"
#include "ml_drift/common/kernels/depthwise_conv_tiled.h"
#include "ml_drift/common/kernels/elementwise.h"
#include "ml_drift/common/kernels/fully_connected.h"
#include "ml_drift/common/kernels/fully_connected_oi.h"
#include "ml_drift/common/kernels/quantize_and_dequantize.h"
#include "ml_drift/common/kernels/softmax.h"
#include "ml_drift/common/kernels/special/conv_softmax_conv.h"
#include "ml_drift/common/kernels/special/conv_softmax_conv_nax.h"
#include "ml_drift/common/kernels/winograd.h"
#include "ml_drift/common/model_hints.h"
#include "ml_drift/common/task/profiling_info.h"
#include "ml_drift/common/task/quant_params_conversion.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/testing_ref_ops.h"
#include "ml_drift/common/task/testing_util.h"
#include "ml_drift/common/task/weights_conversion.h"
#include "ml_drift/common/task/weights_layout.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/util.h"
#include "ml_drift/metal/compute_task.h"
#include "ml_drift/metal/environment.h"
#include "ml_drift/metal/inference_context.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

namespace ml_drift {
namespace metal {
namespace {

void FillRandomFloat(absl::Span<float> data, float low = -1.0f, float high = 1.0f) {
  absl::BitGen gen;
  for (float& v : data) {
    v = absl::Uniform<float>(gen, low, high);
  }
}

void FillRandomInt8(absl::Span<int8_t> data, int low, int high) {
  absl::BitGen gen;
  for (int8_t& v : data) {
    v = static_cast<int8_t>(absl::Uniform<int>(absl::IntervalClosedClosed, gen, low, high));
  }
}

void FillRandomUint8(absl::Span<uint8_t> data, int low, int high) {
  absl::BitGen gen;
  for (uint8_t& v : data) {
    v = static_cast<uint8_t>(absl::Uniform<int>(absl::IntervalClosedClosed, gen, low, high));
  }
}

void FillRandomQuantizedWeights(DataType weights_type, absl::Span<int8_t> data) {
  if (weights_type == DataType::kInt4) {
    FillRandomInt8(data, -8, 7);
  } else if (weights_type == DataType::kInt2) {
    FillRandomInt8(data, -2, 1);
  } else {
    FillRandomInt8(data, -128, 127);
  }
}

void UploadRandomTensorData(const BHWC& shape, TensorDescriptor* desc) {
  desc->SetBHWCShape(shape);
  if (desc->GetDataType() == DataType::kFloat16 || desc->GetDataType() == DataType::kFloat32) {
    ml_drift::Tensor<BHWC, DataType::kFloat32> cpu_tensor;
    cpu_tensor.shape = shape;
    cpu_tensor.data.resize(shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(cpu_tensor.data));
    desc->UploadData(cpu_tensor);
    return;
  }
  // For integer and packed quantized spatial tensors (e.g. kInt32/kUint32
  // holding packed int8/int4 lanes), fill all storage bytes uniformly so every
  // packed lane has non-zero random bits.
  absl::BitGen gen;
  std::vector<uint8_t> raw_data(desc->GetMemorySizeInBytes());
  using WordType = absl::BitGen::result_type;
  size_t i = 0;
  for (; i + sizeof(WordType) <= raw_data.size(); i += sizeof(WordType)) {
    const WordType v = gen();
    std::memcpy(raw_data.data() + i, &v, sizeof(WordType));
  }
  for (; i < raw_data.size(); ++i) {
    raw_data[i] =
        static_cast<uint8_t>(absl::Uniform<int>(absl::IntervalClosedClosed, gen, 0, 255));
  }
  desc->UploadDataRaw(absl::MakeConstSpan(raw_data));
}

absl::Status TestConvolutionPerformance(const Convolution2DAttributes& attr, const BHWC& src_shape,
                                        const OperationDef& op_def,
                                        CalculationsPrecision precision) {
  const auto dst_shape = CalculateOutputShape(src_shape, attr);

  Environment env;
  std::unique_ptr<GPUOperation> conv;
  conv = std::make_unique<ConvGeneric>(
      CreateConvGeneric(env.GetInfo(), op_def, precision, attr, &dst_shape));

  // conv = std::make_unique<ConvAppleMPP>(
  //    CreateConvAppleMPP(op_def.src_tensors[0], op_def.dst_tensors[0],
  //                       std::get<Tensor<OHWI, DataType::FLOAT32>>(attr.weights)));

  // conv = std::make_unique<ConvWaveMemory>(
  //    CreateConvWaveMemory(env.GetInfo(), op_def, precision, attr, &dst_shape));

  // conv = std::make_unique<ConvWaveMatrix>(
  //     CreateConvWaveMatrix(op_def, precision, dst_shape, attr, env.GetInfo()));

  // {
  //   FullyConnectedAttributes fc_attr;
  //   fc_attr.weights = attr.weights;
  //   fc_attr.bias = attr.bias;
  //   conv = std::make_unique<FullyConnected>(
  //       CreateFullyConnected(env.GetInfo(), op_def, precision, fc_attr, &dst_shape));
  // }

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  const OHWI& w_shape = attr.GetWeightsShape();

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  std::cout << "Convolution attributes : " << std::endl;
  std::cout << "  Kernel size - " << w_shape.w << "x" << w_shape.h << std::endl;
  std::cout << "  Stride - " << attr.strides.w << "x" << attr.strides.h << std::endl;
  std::cout << "  Dilation - " << attr.dilations.w << "x" << attr.dilations.h << std::endl;
  std::cout << "  Padding (prepended) - " << attr.padding.prepended.w << "x"
            << attr.padding.prepended.h << ", (appended) - " << attr.padding.appended.w << "x"
            << attr.padding.appended.h << std::endl;

  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  const int float_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const int64_t flops_per_element = w_shape.i * w_shape.h * w_shape.w * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * float_size;
  const uint64_t src_bytes = src_elements_alignedx4 * float_size;
  const uint64_t weight_bytes = w_shape.DimensionsProduct() * float_size;
  const uint64_t bias_bytes = w_shape.o * float_size;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);

    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes + bias_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << i << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), GFlops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status TestConvSoftmaxConvPerformance(const BHWC& dst_shape, int src_ch0, int src_ch1,
                                            const OperationDef& op_def,
                                            CalculationsPrecision precision) {
  Environment device;

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights0;
  weights0.shape = OHWI(src_ch1, 1, dst_shape.h, src_ch0);
  weights0.data.resize(weights0.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights0.data), -0.25f, 0.25f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights1;
  weights1.shape = OHWI(dst_shape.c, 1, dst_shape.h, src_ch1);
  weights1.data.resize(weights1.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights1.data), -0.25f, 0.25f);

  const bool use_nax = IsConvSoftmaxConvNaxSupported(device.GetInfo(), op_def, precision, src_ch0,
                                                     src_ch1, dst_shape.c);
  std::unique_ptr<GPUOperation> conv;
  if (use_nax) {
    ConvSoftmaxConvNax::WeightsDesc weights_desc;
    weights_desc.constant = true;
    weights_desc.weights0 = &weights0;
    weights_desc.weights1 = &weights1;
    conv = std::make_unique<ConvSoftmaxConvNax>(CreateConvSoftmaxConvNax(
        device.GetInfo(), op_def, weights_desc, /*softmax=*/true, /*f32_accum=*/false));
  } else {
    ConvSoftmaxConv::WeightsDesc weights_desc;
    weights_desc.constant = true;
    weights_desc.weights0 = &weights0;
    weights_desc.weights1 = &weights1;
    conv = std::make_unique<ConvSoftmaxConv>(
        CreateConvSoftmaxConv(device.GetInfo(), op_def, precision, weights_desc));
  }

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  const BHWC src_shape = BHWC(dst_shape.b, dst_shape.h, dst_shape.w, src_ch0);
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(device.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(device.device(), descriptor_with_shape, &dst));

  std::cout << "Kernel: " << (use_nax ? "ConvSoftmaxConvNax" : "ConvSoftmaxConv") << std::endl;
  std::cout << "Src size(BHWC) - " << src_shape.b << "x" << src_shape.h << "x" << src_shape.w << "x"
            << src_shape.c << ", Interm - " << src_ch1 << std::endl;
  std::cout << "Dst size(BHWC) - " << dst_shape.b << "x" << dst_shape.h << "x" << dst_shape.w << "x"
            << dst_shape.c << std::endl;

  ABSL_RETURN_IF_ERROR(conv->AssembleCode(device.GetInfo()));

  const int float_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const int64_t total_m = static_cast<int64_t>(dst.Batch()) * dst.Width();
  const int64_t conv0_flops_per_element = weights0.shape.i * 2;
  const int64_t conv0_dst_elements = total_m * dst.Height() * weights0.shape.o;
  const int64_t conv0_flops_count = conv0_dst_elements * conv0_flops_per_element;
  const int64_t conv1_flops_per_element = weights1.shape.i * 2;
  const int64_t conv1_dst_elements = total_m * dst.Height() * weights1.shape.o;
  const int64_t conv1_flops_count = conv1_dst_elements * conv1_flops_per_element;
  const int64_t flops_count = conv0_flops_count + conv1_flops_count;

  const int64_t dst_elements_alignedx4 = total_m * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = total_m * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * float_size;
  const uint64_t src_bytes = src_elements_alignedx4 * float_size;
  const uint64_t weight_bytes = static_cast<uint64_t>(weights0.shape.DimensionsProduct() +
                                                      weights1.shape.DimensionsProduct()) *
                                float_size;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&device));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());
  ABSL_RETURN_IF_ERROR(gpu_task.Tune(TuningType::kFast, &device));

  id<MTLCommandQueue> command_queue = [device.device() newCommandQueue];
  for (int i = 0; i < 5; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), GFlops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status TestDepthwiseConvPerformance(const DepthwiseConvolution2DAttributes& attr,
                                          const BHWC& src_shape, const OperationDef& op_def,
                                          CalculationsPrecision precision) {
  const auto dst_shape = CalculateOutputShape(src_shape, attr);

  Environment env;
  std::unique_ptr<GPUOperation> conv =
      CreateDepthwiseConvTiled(env.GetInfo(), op_def, precision, attr);

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  const OHWI& w_shape = attr.GetWeightsShape();

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  std::cout << "DepthwiseConvolution attributes : " << std::endl;
  std::cout << "  Kernel size - " << w_shape.w << "x" << w_shape.h << std::endl;
  std::cout << "  Stride - " << attr.strides.w << "x" << attr.strides.h << std::endl;
  std::cout << "  Dilation - " << attr.dilations.w << "x" << attr.dilations.h << std::endl;
  std::cout << "  Padding (prepended) - " << attr.padding.prepended.w << "x"
            << attr.padding.prepended.h << ", (appended) - " << attr.padding.appended.w << "x"
            << attr.padding.appended.h << std::endl;

  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  const int64_t flops_count = GetDepthwiseConvolutionFlops(dst_shape, w_shape);

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const int float_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const uint64_t dst_bytes = dst_elements_alignedx4 * float_size;
  const uint64_t src_bytes = src_elements_alignedx4 * float_size;
  const uint64_t weight_bytes = w_shape.DimensionsProduct() * float_size;
  const uint64_t bias_bytes = w_shape.o * float_size;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);

    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes + bias_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << i << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), GFlops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

}  // namespace

absl::Status ConvolutionPerfTest(CalculationsPrecision precision, const BHWC& src_shape,
                                 int dst_channels, const HW& kernel_size) {
  Convolution2DAttributes attr;
  attr.padding.prepended = HW(kernel_size.h / 2, kernel_size.w / 2);
  attr.padding.appended = HW(kernel_size.h / 2, kernel_size.w / 2);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  auto& attr_weights = attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
  attr_weights.shape = OHWI(dst_channels, kernel_size.h, kernel_size.w, src_shape.c);
  attr_weights.data.resize(attr_weights.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(attr_weights.data));
  attr.bias.shape = Linear(dst_channels);
  attr.bias.data.resize(attr.bias.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(attr.bias.data));

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});

  ABSL_RETURN_IF_ERROR(TestConvolutionPerformance(attr, src_shape, op_def, precision));

  return absl::OkStatus();
}

absl::Status ConvolutionInt8PerfTest(const BHWC& src_shape, int dst_channels) {
  const bool dequantize = true;
  const bool batched_weights = false;
  const int weights_h = batched_weights ? src_shape.h : 1;
  const DataType float_type = DataType::kFloat16;

  Environment env;

  BHWC dst_shape = src_shape;
  dst_shape.c = dst_channels;

  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_tensor_desc{DataType::kInt8, TensorStorageType::kBuffer, layout,
                                   TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
  TensorDescriptor dst_tensor_desc{DataType::kInt32, TensorStorageType::kBuffer, layout};

  ml_drift::Tensor<OHWI, DataType::kInt8> weights;
  weights.shape = OHWI(dst_channels, weights_h, 1, src_shape.c);
  weights.data.resize(weights.shape.DimensionsProduct());
  FillRandomInt8(absl::MakeSpan(weights.data), -128, 127);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, weights_h, 1, 1);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scales.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = OHWI(dst_channels, weights_h, 1, 1);
  weights_zero_point.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zero_point.data));

  PackedType quantized_type = PackedType::kInt8C4;
  std::unique_ptr<GPUOperation> conv = std::make_unique<ConvAppleMPP>(
      CreateConvAppleMPPInt8(src_tensor_desc, dst_tensor_desc, weights));

  TensorDescriptor src_params_td;
  TensorDescriptor weights_scale_td;
  TensorDescriptor weights_zero_point_td;
  TensorDescriptor weights_sum_i_td;
  if (dequantize) {
    ml_drift::TensorFloat32 src_params;
    src_params.shape = BHWC(src_shape.b, src_shape.h, src_shape.w, 3);
    src_params.data.resize(src_params.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(src_params.data), 0.01f, 1.0f);
    src_params_td = TensorDescriptor{DataType::kFloat32, TensorStorageType::kBuffer, layout};
    src_params_td.UploadData(src_params);

    weights_scale_td = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_scales, float_type);
    weights_zero_point_td =
        ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_zero_point, float_type);

    auto weights_sum_i = GetWeightsAccumulatedInputChannels(weights);
    weights_sum_i_td = CreateConstantLinearTensorDescriptor(env.GetInfo(), weights_sum_i);

    TensorDescriptor dequant_dst = {float_type, dst_tensor_desc.GetStorageType(),
                                    dst_tensor_desc.GetLayout()};
    auto dequant_op = CreateDequantization(weights.shape, env.GetInfo(), dst_tensor_desc,
                                           dequant_dst, src_params_td, weights_sum_i_td,
                                           weights_scale_td, &weights_zero_point_td);
    dst_tensor_desc = dequant_dst;
    ABSL_RETURN_IF_ERROR(conv->AddOperation(env.GetInfo(), &dequant_op));
  }

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = src_tensor_desc;
  UploadRandomTensorData(GetShapeForPackedType(src_shape, quantized_type), &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = dst_tensor_desc;
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  MetalSpatialTensor src_params_tensor;
  MetalSpatialTensor weights_scale_tensor;
  MetalSpatialTensor weights_zero_point_tensor;
  MetalSpatialTensor weights_sum_i_tensor;
  if (dequantize) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), src_params_td, &src_params_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_scale_td, &weights_scale_tensor));
    ABSL_RETURN_IF_ERROR(
        CreateTensor(env.device(), weights_zero_point_td, &weights_zero_point_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_sum_i_td, &weights_sum_i_tensor));
  }

  const auto w_shape = weights.shape;

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  const int64_t flops_per_element = w_shape.i * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const uint64_t src_bytes = src.GetMemorySizeInBytes();
  const uint64_t dst_bytes = dst.GetMemorySizeInBytes();
  const uint64_t weight_bytes = weights.shape.DimensionsProduct() * sizeof(int8_t);

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  if (dequantize) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src_params_tensor, 1));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_sum_i_tensor, 2));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_scale_tensor, 3));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_zero_point_tensor, 4));
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Giops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status ConvolutionSf16Wi4BatchedPerfTest(const BHWC& src_shape, int dst_channels,
                                               OHWI scale_zp_shape) {
  Environment env;
  const DataType float_type = DataType::kFloat16;
  const bool use_zero_point = true;

  BHWC dst_shape = src_shape;
  dst_shape.c = dst_channels;

  const int src_channels = src_shape.c;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, scale_zp_shape.h, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  FillRandomInt8(absl::MakeSpan(weights_i4.data), -8, 7);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = scale_zp_shape;
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scales.data), 0.01f, 1.0f);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scales.shape;
  weights_zero_point.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zero_point.data));

  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_tensor_desc{float_type, TensorStorageType::kBuffer, layout,
                                   TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
  TensorDescriptor dst_tensor_desc{float_type, TensorStorageType::kBuffer, layout};

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetInfo(), weights_i4.shape);

  auto scale_desc = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_scales, float_type);
  auto zp_desc = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_zero_point, float_type);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale_zp_shape = weights_scales.shape;
  external_weights.scale = &scale_desc;
  if (use_zero_point) {
    external_weights.zero_point = &zp_desc;
  }

  std::unique_ptr<GPUOperation> conv;
  const auto& gpu_info = env.GetInfo();
  if (SupportsConvAppleMPP(gpu_info, external_weights)) {
    auto conv_apple_mpp =
        CreateConvAppleMPPExternalWeights(src_tensor_desc, dst_tensor_desc, external_weights,
                                          /*bias=*/nullptr,
                                          /*src_exp=*/nullptr,
                                          /*different_weights_for_height=*/true);
    conv = std::make_unique<ConvAppleMPP>(std::move(conv_apple_mpp));
  } else if (SupportsConvWaveMatrix(gpu_info, CalculationsPrecision::kF16, external_weights)) {
    OperationDef conv_def;
    conv_def.src_tensors.push_back(src_tensor_desc);
    conv_def.dst_tensors.push_back(dst_tensor_desc);
    auto conv_wave_matrix = CreateConvWaveMatrixExternalWeights(
        conv_def, CalculationsPrecision::kF16, dst_shape, external_weights, gpu_info,
        /*bias=*/nullptr, /*src_exp=*/nullptr,
        /*different_weights_for_height=*/true);
    conv = std::make_unique<ConvWaveMatrix>(std::move(conv_wave_matrix));
  } else {
    return absl::UnimplementedError("no supported conv");
  }

  TensorDescriptor weights_i4_td = GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = src_tensor_desc;
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));

  descriptor_with_shape = dst_tensor_desc;
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  MetalSpatialTensor weights_i4_tensor;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_i4_td, &weights_i4_tensor));

  MetalSpatialTensor weights_scale_tensor;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &weights_scale_tensor));

  MetalSpatialTensor weights_zero_point_tensor;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &weights_zero_point_tensor));

  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  const int64_t flops_per_element = weights_i4.shape.i * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const uint64_t src_bytes = src.GetMemorySizeInBytes();
  const uint64_t dst_bytes = dst.GetMemorySizeInBytes();
  const uint64_t weight_bytes = weights_i4.shape.DimensionsProduct() / 2;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_i4_tensor, 1));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_scale_tensor, 2));
  if (use_zero_point) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_zero_point_tensor, 3));
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Giops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status ConvolutionSi8Wi4PerfTest(const BHWC& src_shape, int dst_channels) {
  Environment env;
  const bool dequantize = false;
  const bool batched_weights = true;
  const int weights_h = batched_weights ? src_shape.h : 1;
  const DataType float_type = DataType::kFloat16;
  const DataType src_type = DataType::kInt8;
  const DataType dst_type = DataType::kInt32;

  BHWC dst_shape = src_shape;
  dst_shape.c = dst_channels;

  const int src_channels = src_shape.c;

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i4;
  weights_i4.shape = OHWI(dst_channels, weights_h, 1, src_channels);
  weights_i4.data.resize(weights_i4.shape.DimensionsProduct());
  FillRandomInt8(absl::MakeSpan(weights_i4.data), -8, 7);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scales;
  weights_scales.shape = OHWI(dst_channels, weights_h, 1, 1);
  weights_scales.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scales.data), 0.01f, 1.0f);

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zero_point;
  weights_zero_point.shape = weights_scales.shape;
  weights_zero_point.data.resize(weights_scales.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zero_point.data));

  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_tensor_desc{src_type, TensorStorageType::kBuffer, layout,
                                   TensorDescriptor::PhysicalLayout1D::kDHWBCC4};
  TensorDescriptor dst_tensor_desc{dst_type, TensorStorageType::kBuffer, layout};

  WeightsDescription weights_desc =
      GetFullyConnectedInt4WeightsDesc(env.GetInfo(), weights_i4.shape);

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_i4.shape;
  external_weights.scale = nullptr;
  external_weights.zero_point = nullptr;

  if (!SupportsConvAppleMPP(env.GetInfo(), external_weights)) {
    return absl::UnimplementedError("no supported conv");
  }

  auto conv_apple_mpp = CreateConvAppleMPPInt8(src_tensor_desc, dst_tensor_desc, external_weights);

  std::unique_ptr<GPUOperation> conv = std::make_unique<ConvAppleMPP>(std::move(conv_apple_mpp));

  TensorDescriptor src_params_td;
  TensorDescriptor weights_scale_td;
  TensorDescriptor weights_zero_point_td;
  TensorDescriptor weights_sum_i_td;
  if (dequantize) {
    ml_drift::TensorFloat32 src_params;
    src_params.shape = BHWC(src_shape.b, src_shape.h, src_shape.w, 3);
    src_params.data.resize(src_params.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(src_params.data), 0.01f, 1.0f);
    src_params_td = TensorDescriptor{DataType::kFloat32, TensorStorageType::kBuffer, layout};
    src_params_td.UploadData(src_params);

    weights_scale_td = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_scales, float_type);
    weights_zero_point_td =
        ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_zero_point, float_type);

    auto weights_sum_i = GetWeightsAccumulatedInputChannels(weights_i4);
    weights_sum_i_td = CreateConstantLinearTensorDescriptor(env.GetInfo(), weights_sum_i);

    TensorDescriptor dequant_dst = {float_type, dst_tensor_desc.GetStorageType(),
                                    dst_tensor_desc.GetLayout()};
    auto dequant_op = CreateDequantization(weights_i4.shape, env.GetInfo(), dst_tensor_desc,
                                           dequant_dst, src_params_td, weights_sum_i_td,
                                           weights_scale_td, &weights_zero_point_td);
    dst_tensor_desc = dequant_dst;
    ABSL_RETURN_IF_ERROR(conv->AddOperation(env.GetInfo(), &dequant_op));
  }

  TensorDescriptor weights_i4_td = GetTensorDescriptorForWeightsLayout(weights_i4, weights_desc);

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = src_tensor_desc;
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));

  descriptor_with_shape = dst_tensor_desc;
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  MetalSpatialTensor weights_i4_tensor;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_i4_td, &weights_i4_tensor));

  MetalSpatialTensor src_params_tensor;
  MetalSpatialTensor weights_scale_tensor;
  MetalSpatialTensor weights_zero_point_tensor;
  MetalSpatialTensor weights_sum_i_tensor;
  if (dequantize) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), src_params_td, &src_params_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_scale_td, &weights_scale_tensor));
    ABSL_RETURN_IF_ERROR(
        CreateTensor(env.device(), weights_zero_point_td, &weights_zero_point_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_sum_i_td, &weights_sum_i_tensor));
  }
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  const int64_t flops_per_element = weights_i4.shape.i * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const uint64_t src_bytes = src.GetMemorySizeInBytes();
  const uint64_t dst_bytes = dst.GetMemorySizeInBytes();
  const uint64_t weight_bytes = weights_i4.shape.DimensionsProduct() / 2;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_i4_tensor, 1));
  if (dequantize) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src_params_tensor, 2));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_sum_i_tensor, 3));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_scale_tensor, 4));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_zero_point_tensor, 5));
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * (src_bytes + weight_bytes) * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Giops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status ConvMoEPerfTest(int seq_size, int src_channels, int dst_channels, int num_experts,
                             int num_active_experts, DataType weights_type) {
  Environment env;
  const auto& gpu_info = env.GetInfo();

  const BHWC src_shape = BHWC(1, 1, seq_size * num_active_experts, src_channels);
  OperationDef op_def;
  auto data_type = DataType::kFloat16;
  Layout layout = Layout::kHWC;
  auto storage_type = TensorStorageType::kBuffer;
  TensorDescriptor src_tensor_desc{data_type, storage_type, layout};

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;
  TensorDescriptor dst_tensor_desc{data_type, storage_type, layout};

  op_def.src_tensors.push_back(src_tensor_desc);
  op_def.dst_tensors.push_back(dst_tensor_desc);

  const bool is_quantized = SizeInBitsOf(weights_type) < 16;

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_f32;
  weights_f32.shape = OHWI(dst_channels, num_experts, 1, src_shape.c);
  if (!is_quantized) {
    weights_f32.data.resize(weights_f32.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(weights_f32.data));
  }

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, num_experts, 1, src_shape.c);
  if (is_quantized) {
    weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
    FillRandomQuantizedWeights(weights_type, absl::MakeSpan(weights_i8.data));
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = OHWI(dst_channels, num_experts, 1, 1);
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scale.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
  weights_zp.shape = OHWI(dst_channels, num_experts, 1, 1);
  weights_zp.data.resize(weights_zp.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zp.data));

  WeightsDescription weights_desc;
  std::vector<TensorDescriptor> weights_gpu;
  if (weights_type == DataType::kFloat16 || weights_type == DataType::kFloat32) {
    weights_desc.type = weights_type;
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    weights_desc.output_group_size = DivideRoundUp(weights_f32.shape.o, 4);
    weights_gpu = GetTensorDescriptorsForWeightsLayout(weights_f32, weights_desc);
  } else if (weights_type == DataType::kInt8) {
    weights_desc = GetFullyConnectedInt8WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt4) {
    weights_desc = GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt2) {
    weights_desc = GetFullyConnectedInt2WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  }

  std::vector<MetalSpatialTensor> weights_tensors(weights_gpu.size());
  for (int i = 0; i < weights_gpu.size(); ++i) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i], &weights_tensors[i]));
  }

  TensorDescriptor scale_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_scale, data_type);
  TensorDescriptor zp_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_zp, data_type);

  MetalSpatialTensor scale_tensor;
  MetalSpatialTensor zp_tensor;
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensor));
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights_f32.shape;
  if (is_quantized) {
    external_weights.scale_zp_shape = weights_scale.shape;
    external_weights.scale = &scale_desc;
    external_weights.zero_point = &zp_desc;
  }

  std::unique_ptr<GPUOperation> conv;
  ConvRuntimeCheckDesc::PackedGroups packed_groups;
  packed_groups.params_offset = 0;
  packed_groups.num_groups = num_experts;
  packed_groups.max_group_size = seq_size;
  ConvRuntimeCheckDesc runtime_check;
  runtime_check.packed_groups = packed_groups;
  if (SupportsConvAppleMPP(gpu_info, external_weights)) {
    auto conv_apple_mpp = CreateConvAppleMPPExternalWeights(
        op_def.src_tensors[0], op_def.dst_tensors[0], external_weights,
        /*bias=*/nullptr,
        /*src_exp=*/nullptr, /*different_weights_for_height=*/true, runtime_check);
    conv = std::make_unique<ConvAppleMPP>(std::move(conv_apple_mpp));
  } else if (SupportsConvWaveMatrix(gpu_info, CalculationsPrecision::kF16, external_weights)) {
    auto conv_wave_matrix = CreateConvWaveMatrixExternalWeights(
        op_def, CalculationsPrecision::kF16, dst_shape, external_weights, gpu_info,
        /*bias=*/nullptr,
        /*src_exp=*/nullptr, /*different_weights_for_height=*/true, runtime_check);
    conv = std::make_unique<ConvWaveMatrix>(std::move(conv_wave_matrix));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        auto conv_fc,
        CreateFullyConnectedExternalWeights(
            gpu_info, CalculationsPrecision::kF16, op_def.src_tensors[0], op_def.dst_tensors[0],
            external_weights, /*bias=*/nullptr, &dst_shape, /*src_exp=*/nullptr, runtime_check));
    conv = std::make_unique<FullyConnected>(std::move(conv_fc));
  }

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  TensorInt32 active_expert_ids =
      GenerateGroupIds(BHWC(1, 1, seq_size, num_active_experts), num_experts);

  auto [groups_map, groups_sizes] = GroupsMapReference(active_expert_ids, num_experts);
  auto [packed_groups_map, groups_offsets] = PackedGroupsMapReference(groups_map, groups_sizes);

  std::vector<int32_t> runtime_params_cpu(num_experts * 2, 0);
  for (int i = 0; i < num_experts; ++i) {
    runtime_params_cpu[i] = groups_sizes.data[i];
    runtime_params_cpu[num_experts + i] = groups_offsets.data[i];
  }
  MetalSpatialTensor runtime_params;
  TensorDescriptor runtime_params_td(DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
  runtime_params_td.SetBHWCShape(BHWC(1, 1, 1, num_experts * 2));
  runtime_params_td.UploadData(runtime_params_cpu.data());
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), runtime_params_td, &runtime_params));

  std::cout << "Src size(BHWC) - " << src_shape.b << "x" << src_shape.h << "x" << src_shape.w << "x"
            << src_shape.c << std::endl;
  std::cout << "Dst size(BHWC) - " << dst_shape.b << "x" << dst_shape.h << "x" << dst_shape.w << "x"
            << dst_shape.c << std::endl;

  ABSL_RETURN_IF_ERROR(conv->AssembleCode(gpu_info));

  const int64_t flops_count = 2.0 * dst_shape.DimensionsProduct() * weights_f32.shape.i;

  const uint64_t src_bytes = src.GetMemorySizeInBytes();
  const uint64_t dst_bytes = dst.GetMemorySizeInBytes();
  const uint64_t weight_bytes =
      weights_f32.shape.DimensionsProduct() * SizeInBitsOf(weights_type) / 8;
  const uint64_t scale_bytes = scale_tensor.GetMemorySizeInBytes();

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  int index = 0;
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, index++));
  for (int i = 0; i < weights_tensors.size(); ++i) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_tensors[i], index++));
  }
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensor, index++));
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensor, index++));
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&runtime_params, index++));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    uint64_t bytes_read = src_bytes + weight_bytes;
    if (is_quantized) {
      bytes_read += scale_bytes * 2;
    }
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), GFlops - " << gflops_real << ", Bandwidth - "
              << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read << "(GB/s), Write - "
              << gbs_write << "(GB/s)" << std::endl;
  }

  return absl::OkStatus();
}

absl::Status ConvSoftmaxConvPerfTest(const BHWC& src_shape, int interm_channels, int dst_channels) {
  const auto precision = CalculationsPrecision::kF16;
  const int resolved_dst_ch = dst_channels > 0 ? dst_channels : src_shape.c;
  const Layout layout = src_shape.b > 1 ? Layout::kBHWC : Layout::kHWC;
  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});

  const BHWC dst_shape(src_shape.b, src_shape.h, src_shape.w, resolved_dst_ch);
  ABSL_RETURN_IF_ERROR(
      TestConvSoftmaxConvPerformance(dst_shape, src_shape.c, interm_channels, op_def, precision));

  return absl::OkStatus();
}

absl::Status BatchedMatMulSoftmaxBatchedMatMulPerfTest(const BHWC& src_shape,
                                                       int interm_ch,
                                                       bool use_multiple_weights) {
  const auto precision = CalculationsPrecision::kF16;
  const DataType data_type = DeduceDataTypeFromPrecision(precision);
  const auto storage_type = TensorStorageType::kBuffer;

  const auto dst_shape = src_shape;
  const int dst_ch = dst_shape.c;
  const OHWI b_shape(interm_ch, src_shape.h, 1, src_shape.c);
  const OHWI c_shape(dst_ch, src_shape.h, 1, interm_ch);

  // Same runtime check as the LLM decode attention: the int32 runtime params tensor holds the
  // number of active interm channels at index 2. Half of the cache is active.
  constexpr int kNumRuntimeParams = 5;
  constexpr int kIntermEndChIndex = 2;
  const int interm_end_ch = interm_ch / 2;
  const int effective_interm_ch = interm_end_ch;

  Environment env;
  const GpuInfo& gpu_info = env.GetInfo();

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  std::cout << "Interm size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << interm_ch
            << std::endl;

  const int element_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const int64_t conv0_flops = static_cast<int64_t>(src_shape.h) * src_shape.w *
                              effective_interm_ch * src_shape.c * 2;
  const int64_t conv1_flops = static_cast<int64_t>(src_shape.h) * src_shape.w * dst_ch *
                              effective_interm_ch * 2;
  const int64_t flops_count = conv0_flops + conv1_flops;

  const int64_t dst_elements_alignedx4 =
      static_cast<int64_t>(dst_shape.w) * dst_shape.h * AlignByN(dst_shape.c, 4);
  const int64_t src_elements_alignedx4 =
      static_cast<int64_t>(src_shape.w) * src_shape.h * AlignByN(src_shape.c, 4);
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  const uint64_t weight_bytes =
      (static_cast<uint64_t>(effective_interm_ch) * src_shape.h * src_shape.c +
       static_cast<uint64_t>(dst_ch) * src_shape.h * effective_interm_ch) *
      element_size;

  std::cout << "Weight size: " << weight_bytes * 1e-6 << " MB" << std::endl;

  // Same hints as the LLM inference.
  ModelHints hints;
  hints.Add(ModelHints::kFastTuning);
  hints.Add(ModelHints::kNoWinogradOptimizations);
  hints.Add(ModelHints::kEnableHostMappedPointer);
  GpuModelBuilder builder(gpu_info, {.hints = hints, .storage = storage_type});
  CreateGpuModelInfo create_info = {
      .precision = precision, .storage_type = storage_type, .hints = hints};
  const auto a_tensor = builder.AddTensor(src_shape, data_type);
  TensorDescriptor params_desc(DataType::kInt32, TensorStorageType::kBuffer, Layout::kHWC);
  params_desc.SetBHWCShape(BHWC(1, 1, 1, kNumRuntimeParams));
  const auto params_tensor = builder.AddTensor(params_desc);

  auto add_external_weights = [&](const OHWI& shape, WeightsLayout layout,
                                  TensorDescriptor* gpu_desc) {
    const WeightsDescription desc = {
        .type = data_type, .layout = layout, .output_group_size = DivideRoundUp(shape.o, 4)};
    *gpu_desc = GetTensorDescriptorsForWeightsLayout(shape, desc)[0];
    UploadRandomTensorData(gpu_desc->GetBHWCShape(), gpu_desc);
    const auto handle = builder.AddTensor(*gpu_desc);
    create_info.external_mutable_tensors[handle.id] = handle.tensor_desc;
    return CreateExternalWeights(handle, desc, shape);
  };
  TensorDescriptor b_gpu_desc, c_gpu_desc;
  const GpuModelBuilder::Weights b_weights =
      add_external_weights(b_shape, WeightsLayout::kOSpatialIOGroupO4I4, &b_gpu_desc);
  const GpuModelBuilder::Weights c_weights =
      add_external_weights(c_shape, WeightsLayout::kOSpatialIOGroupI4O4, &c_gpu_desc);

  BatchedMatMulSoftmaxBatchedMatMulOptions options;
  options.runtime_check_tensor = params_tensor;
  options.interm_end_ch_index = kIntermEndChIndex;

  ABSL_ASSIGN_OR_RETURN(
      const auto dst_tensor,
      builder.BatchedMatMulSoftmaxBatchedMatMul(a_tensor, b_weights, c_weights, options));

  GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(
      builder.GetGpuModel({a_tensor.id, params_tensor.id}, {dst_tensor.id}, &gpu_model));

  InferenceContext inference_context;
  MetalSpatialTensor b_tensor, c_tensor;
  ABSL_RETURN_IF_ERROR(inference_context.InitFromGpuModel(create_info, &gpu_model, &env));
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), b_gpu_desc, &b_tensor));
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), c_gpu_desc, &c_tensor));
  ABSL_RETURN_IF_ERROR(inference_context.SetTensor(b_weights.weights.id, &b_tensor));
  ABSL_RETURN_IF_ERROR(inference_context.SetTensor(c_weights.weights.id, &c_tensor));

  TensorFloat32 src_cpu;
  src_cpu.shape = src_shape;
  src_cpu.data.resize(src_shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(src_cpu.data));
  ABSL_RETURN_IF_ERROR(inference_context.SetInputTensor(a_tensor.id, src_cpu));

  TensorInt32 params_cpu;
  params_cpu.shape = BHWC(1, 1, 1, kNumRuntimeParams);
  params_cpu.data.assign(kNumRuntimeParams, 0);
  params_cpu.data[kIntermEndChIndex] = interm_end_ch;
  ABSL_RETURN_IF_ERROR(inference_context.SetInputTensor(params_tensor.id, params_cpu));

  ProfilingInfo profiling_info;
  inference_context.Profile(env.device(), &profiling_info);
  std::cout << profiling_info.GetDetailedReport() << std::endl;

  const uint64_t bytes_read = src_bytes + weight_bytes;

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  auto benchmark_model = [&](int num_inferences, double* avg_time_ms) -> absl::Status {
    @autoreleasepool {
      id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      for (int j = 0; j < num_inferences; ++j) {
        inference_context.EncodeWithEncoder(encoder);
      }
      [encoder endEncoding];
      auto start = absl::Now();
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      auto end = absl::Now();
      if (command_buffer.status == MTLCommandBufferStatusError) {
        std::string err_msg = "Metal command buffer execution failed";
        if (command_buffer.error != nil) {
          err_msg += ": ";
          err_msg += [[command_buffer.error localizedDescription] UTF8String];
        }
        return absl::InternalError(err_msg);
      }
      *avg_time_ms =
          static_cast<double>((end - start) / absl::Nanoseconds(1)) / num_inferences * 1e-6;
      return absl::OkStatus();
    }
  };

  double warmup_time_ms = 0.0;
  ABSL_RETURN_IF_ERROR(benchmark_model(4, &warmup_time_ms));
  const int inferences_per_run =
      std::clamp(static_cast<int>(100.0 / std::max(warmup_time_ms, 1e-3)), 4, 5000);
  ABSL_RETURN_IF_ERROR(benchmark_model(inferences_per_run, &warmup_time_ms));

  const int single_weight_runs = use_multiple_weights ? 2 : 10;
  for (int i = 0; i < single_weight_runs; ++i) {
    double time_ms = 0.0;
    ABSL_RETURN_IF_ERROR(benchmark_model(inferences_per_run, &time_ms));
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms << "(ms), GFlops - "
              << gflops_real << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - "
              << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }
  b_tensor.Release();
  c_tensor.Release();

  // For testing weights reading from global memory. Often tensors can be cached
  // into some cache levels. This can lead to better bandwidth in test above
  // than theoretical or when reading from global memory. With this test we want
  // to test the weights reading from global memory.
  if (use_multiple_weights) {
    constexpr uint64_t kMinTotalWeightsBytes = 128ull * 1024 * 1024;
    const int kMultiplier =
        weight_bytes > 0
            ? std::max(1, static_cast<int>((kMinTotalWeightsBytes + weight_bytes - 1) /
                                           weight_bytes))
            : 1;
    std::vector<MetalSpatialTensor> b_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> c_tensors_multiple(kMultiplier);
    for (int k = 0; k < kMultiplier; ++k) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), b_gpu_desc, &b_tensors_multiple[k]));
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), c_gpu_desc, &c_tensors_multiple[k]));
    }
    std::cout << "Weight total size: " << weight_bytes * kMultiplier * 1e-6 << " MB" << std::endl;
    auto run_multi = [&](int num_inferences, double* avg_time_ms) -> absl::Status {
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < num_inferences; ++j) {
          int w_id = j % kMultiplier;
          ABSL_RETURN_IF_ERROR(
              inference_context.SetTensor(b_weights.weights.id, &b_tensors_multiple[w_id]));
          ABSL_RETURN_IF_ERROR(
              inference_context.SetTensor(c_weights.weights.id, &c_tensors_multiple[w_id]));
          inference_context.EncodeWithEncoder(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        if (command_buffer.status == MTLCommandBufferStatusError) {
          std::string err_msg = "Metal command buffer execution failed";
          if (command_buffer.error != nil) {
            err_msg += ": ";
            err_msg += [[command_buffer.error localizedDescription] UTF8String];
          }
          return absl::InternalError(err_msg);
        }
        *avg_time_ms =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / num_inferences * 1e-6;
        return absl::OkStatus();
      }
    };

    double multi_warmup_time_ms = 0.0;
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &multi_warmup_time_ms));
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &multi_warmup_time_ms));
    int inferences = static_cast<int>(100.0 / std::max(multi_warmup_time_ms, 1e-3));
    inferences =
        std::clamp(inferences, kMultiplier, std::max(kMultiplier, AlignByN(4096, kMultiplier)));
    inferences = AlignByN(inferences, kMultiplier);

    for (int i = 0; i < 6; ++i) {
      double time_ms = 0.0;
      ABSL_RETURN_IF_ERROR(run_multi(inferences, &time_ms));
      const double fps = 1000.0 / time_ms;
      const double gflops_real = fps * flops_count * 1e-9;
      const double gbs_read = fps * bytes_read * 1e-9;
      const double gbs_write = fps * dst_bytes * 1e-9;
      std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms
                << "(ms), GFlops - " << gflops_real << ", Bandwidth - " << gbs_read + gbs_write
                << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
                << std::endl;
    }
  }

  return absl::OkStatus();
}

absl::Status FullyConnectedOptimalWGSize(CalculationsPrecision precision, DataType weights_type,
                                         const BHWC& src_shape, int dst_channels,
                                         OHWI scale_zp_shape, bool sparse_2x4) {
  const bool use_zero_point = false;
  const OHWI weights_shape(dst_channels, scale_zp_shape.h, 1, src_shape.c / (sparse_2x4 ? 2 : 1));
  const bool is_quantized = SizeInBitsOf(weights_type) <= 8;
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = weights_shape;
  if (!is_quantized && !sparse_2x4) {
    weights.data.resize(weights.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(weights.data));
  }

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = weights_shape;
  if (is_quantized || sparse_2x4) {
    weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
    FillRandomQuantizedWeights(sparse_2x4 ? DataType::kInt4 : weights_type,
                               absl::MakeSpan(weights_i8.data));
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = scale_zp_shape;
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scale.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
  weights_zp.shape = scale_zp_shape;
  weights_zp.data.resize(weights_zp.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zp.data));

  Environment env;
  const GpuInfo& gpu_info = env.GetInfo();

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  const auto w_shape = weights.shape;

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;

  const int element_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  int64_t flops_per_element = w_shape.i * w_shape.h * w_shape.w * 2;
  if (scale_zp_shape.h > 1) {
    flops_per_element /= scale_zp_shape.h;
  }
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  int weight_element_bits = SizeInBitsOf(weights_type);
  if (sparse_2x4) {
    weight_element_bits += 2;
  }
  const uint64_t weight_bytes =
      static_cast<uint64_t>(weights.shape.DimensionsProduct()) * weight_element_bits / 8;
  const uint64_t bias_bytes = weights.shape.o * element_size;
  const uint64_t scale_bytes = scale_zp_shape.DimensionsProduct() * element_size;

  WeightsDescription weights_desc;
  std::vector<TensorDescriptor> weights_gpu;
  if (sparse_2x4) {
    weights_desc.type = DataType::kUint4;
    weights_desc.layout = WeightsLayout::kCustomGroups;
    weights_desc.group_sizes = {
        {Axis::kOutputChannels, 4},
        {Axis::kInputChannels, 2},
        {Axis::kOutputChannels, DivideRoundUp(weights_i8.shape.o, 4)},
        {Axis::kInputChannels, 0},
        {Axis::kOutputChannels, 0},
    };
    ml_drift::Tensor<OHWI, DataType::kUint8> weights_indices;
    weights_indices.shape = weights_i8.shape;
    weights_indices.data.resize(weights_indices.shape.DimensionsProduct());
    FillRandomUint8(absl::MakeSpan(weights_indices.data), 0, 3);

    const int elements_count = GetTotalElementsCountForLayout(weights_desc, weights_i8.shape);
    {
      std::vector<uint8_t> weights_data(elements_count / 2);
      RearrangeWeightsInt8AsUint4(weights_i8, weights_desc, absl::MakeSpan(weights_data),
                                  /*shift_value=*/8, /*pad_value=*/8u);

      TensorDescriptor weights_gpu_desc(DataType::kUint32, TensorStorageType::kBuffer,
                                        Layout::kLinear);
      weights_gpu_desc.SetBHWCShape(BHWC(1, 1, 1, weights_data.size()));
      weights_gpu_desc.UploadDataRaw(absl::MakeConstSpan(weights_data));
      weights_gpu.push_back(std::move(weights_gpu_desc));
    }
    {
      WeightsDescription indices_desc = weights_desc;
      indices_desc.type = DataType::kUint2;
      std::vector<uint8_t> weights_indices_data(elements_count / 4);
      RearrangeWeightsUint2(weights_indices, indices_desc, absl::MakeSpan(weights_indices_data));

      TensorDescriptor weights_indices_desc(DataType::kUint32, TensorStorageType::kBuffer,
                                            Layout::kLinear);
      weights_indices_desc.SetBHWCShape(BHWC(1, 1, 1, weights_indices_data.size()));
      weights_indices_desc.UploadDataRaw(absl::MakeConstSpan(weights_indices_data));
      weights_gpu.push_back(std::move(weights_indices_desc));
    }
  } else if (weights_type == DataType::kFloat16 || weights_type == DataType::kFloat32) {
    weights_desc.type = DeduceDataTypeFromPrecision(precision);
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    weights_desc.output_group_size = DivideRoundUp(weights.shape.o, 4);
    weights_gpu = GetTensorDescriptorsForWeightsLayout(weights, weights_desc);
  } else if (weights_type == DataType::kInt8) {
    weights_desc = GetFullyConnectedInt8WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt4) {
    weights_desc = GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt2) {
    weights_desc = GetFullyConnectedInt2WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  }
  weights.data.clear();
  weights.data.shrink_to_fit();
  weights_i8.data.clear();
  weights_i8.data.shrink_to_fit();

  std::vector<MetalSpatialTensor> weights_tensors(weights_gpu.size());
  for (int i = 0; i < weights_gpu.size(); ++i) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i], &weights_tensors[i]));
  }

  TensorDescriptor scale_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_scale, data_type);
  TensorDescriptor zp_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_zp, data_type);

  MetalSpatialTensor scale_tensor;
  MetalSpatialTensor zp_tensor;
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensor));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensor));
    }
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights.shape;
  if (is_quantized) {
    external_weights.scale_zp_shape = scale_zp_shape;
    external_weights.scale = &scale_desc;
    if (use_zero_point) {
      external_weights.zero_point = &zp_desc;
    }
  }

  std::vector<int3> wg_sizes;
  for (int y = 1; y <= 256; y *= 2) {
    for (int x = 256; x >= 1; x /= 2) {
      if (x * y >= 16 && x * y <= 256) {
        wg_sizes.push_back({x, y, 1});
      }
    }
  }
  std::vector<double> time_ms(wg_sizes.size());

  uint64_t bytes_read = src_bytes + weight_bytes + bias_bytes;
  if (is_quantized) {
    bytes_read += scale_bytes;
    if (use_zero_point) {
      bytes_read += scale_bytes;
    }
  }

  for (int i = 0; i < wg_sizes.size(); ++i) {
    std::unique_ptr<GPUOperation> conv;
    if (sparse_2x4) {
      conv = std::make_unique<FullyConnected>(CreateFullyConnectedInt4Sparse2x4(
          gpu_info, precision, op_def.src_tensors[0], op_def.dst_tensors[0], external_weights,
          /*bias=*/nullptr, &dst_shape, &wg_sizes[i]));
    } else {
      ABSL_ASSIGN_OR_RETURN(auto operation,
                            CreateFullyConnectedExternalWeights(
                                gpu_info, precision, op_def.src_tensors[0], op_def.dst_tensors[0],
                                external_weights, /*bias=*/nullptr, &dst_shape, /*src_exp=*/nullptr,
                                /*runtime_check=*/{}, &wg_sizes[i]));
      conv = std::make_unique<FullyConnected>(std::move(operation));
    }
    ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

    ComputeTask gpu_kernel;
    gpu_kernel.Init(std::move(conv));
    ABSL_RETURN_IF_ERROR(gpu_kernel.Compile(&env));
    int index = 0;
    ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&src, index++));
    for (int i = 0; i < weights_tensors.size(); ++i) {
      ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&weights_tensors[i], index++));
    }
    if (is_quantized) {
      ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&scale_tensor, index++));
      if (use_zero_point) {
        ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&zp_tensor, index++));
      }
    }
    ABSL_RETURN_IF_ERROR(gpu_kernel.SetDstTensor(&dst, 0));
    ABSL_RETURN_IF_ERROR(gpu_kernel.UpdateParams());

    time_ms[i] = absl::ToDoubleMilliseconds(gpu_kernel.GetTaskTime(command_queue));

    const bool kUseMultipleWeights = false;
    if (kUseMultipleWeights) {
      const int kMultiplier = 32;
      int inferences = 200.0 / time_ms[i];
      inferences = AlignByN(inferences, kMultiplier);
      std::vector<MetalSpatialTensor> weights_tensors_multiple(weights_gpu.size() * kMultiplier);
      std::vector<MetalSpatialTensor> scale_tensors_multiple(kMultiplier);
      std::vector<MetalSpatialTensor> zp_tensors_multiple(kMultiplier);
      for (int k = 0; k < kMultiplier; ++k) {
        for (int i = 0; i < weights_gpu.size(); ++i) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i],
                                            &weights_tensors_multiple[k * weights_gpu.size() + i]));
        }
        if (is_quantized) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensors_multiple[k]));
          if (use_zero_point) {
            ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensors_multiple[k]));
          }
        }
      }
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < inferences; ++j) {
          int w_id = j % kMultiplier;
          int index = 1;
          for (int k = 0; k < weights_gpu.size(); ++k) {
            ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(
                &weights_tensors_multiple[w_id * weights_gpu.size() + k], index++));
          }
          if (is_quantized) {
            ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&scale_tensors_multiple[w_id], index++));
            if (use_zero_point) {
              ABSL_RETURN_IF_ERROR(gpu_kernel.SetSrcTensor(&zp_tensors_multiple[w_id], index++));
            }
          }
          ABSL_RETURN_IF_ERROR(gpu_kernel.UpdateParams());
          gpu_kernel.Encode(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        double time_ms_local =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / inferences * 1e-6;
        time_ms[i] = time_ms_local;
      }
    }
    const double fps = 1000.0 / time_ms[i];
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << "WG size: " << wg_sizes[i].x << "x"
              << wg_sizes[i].y << " time - " << time_ms[i] << "(ms), GFlops - " << gflops_real
              << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read
              << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }

  double min_time_ms = 10000.0;
  int3 optimal_wg_size;
  for (int i = 0; i < wg_sizes.size(); ++i) {
    if (time_ms[i] < min_time_ms) {
      min_time_ms = time_ms[i];
      optimal_wg_size = wg_sizes[i];
    }
  }

  const double fps = 1000.0 / min_time_ms;
  const double gflops_real = fps * flops_count * 1e-9;
  const double gbs_read = fps * bytes_read * 1e-9;
  const double gbs_write = fps * dst_bytes * 1e-9;

  std::cout << std::endl
            << "Optimal WG size: " << optimal_wg_size.x << "x" << optimal_wg_size.y << std::fixed
            << std::setprecision(4) << " Time - " << min_time_ms << "(ms), GFlops - " << gflops_real
            << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - " << gbs_read
            << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl
            << std::endl;

  double sub_optimal_threshold = 5.0;  // in percents
  std::cout << std::fixed << std::setprecision(1) << "WG sizes close to optimal ("
            << sub_optimal_threshold << "%): " << std::setprecision(4) << std::endl;
  for (int i = 0; i < wg_sizes.size(); ++i) {
    const auto& wg_size = wg_sizes[i];
    if (time_ms[i] < min_time_ms * (1.0 + sub_optimal_threshold / 100.0)) {
      double scale = min_time_ms / time_ms[i];
      std::cout << "WG size: " << wg_size.x << "x" << wg_size.y << " - time: " << time_ms[i]
                << ", Bandwidth - " << (gbs_read + gbs_write) * scale << "(GB/s)" << std::endl;
    }
  }

  return absl::OkStatus();
}

absl::Status FullyConnectedPerfTest(CalculationsPrecision precision, DataType weights_type,
                                    const BHWC& src_shape, int dst_channels, OHWI scale_zp_shape,
                                    bool sparse_2x4, bool use_multiple_weights) {
  const bool use_zero_point = false;
  const OHWI weights_shape(dst_channels, scale_zp_shape.h, 1, src_shape.c / (sparse_2x4 ? 2 : 1));
  const bool is_quantized = SizeInBitsOf(weights_type) <= 8;
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = weights_shape;
  if (!is_quantized && !sparse_2x4) {
    weights.data.resize(weights.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(weights.data));
  }

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = weights_shape;
  if (is_quantized || sparse_2x4) {
    weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
    FillRandomQuantizedWeights(sparse_2x4 ? DataType::kInt4 : weights_type,
                               absl::MakeSpan(weights_i8.data));
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = scale_zp_shape;
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scale.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
  weights_zp.shape = scale_zp_shape;
  weights_zp.data.resize(weights_zp.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zp.data));

  Environment env;
  const GpuInfo& gpu_info = env.GetInfo();

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  auto storage_type = TensorStorageType::kBuffer;
  op_def.src_tensors.push_back({data_type, storage_type, layout});
  op_def.dst_tensors.push_back({data_type, storage_type, layout});

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  const auto w_shape = weights.shape;

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;

  const int element_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  int64_t flops_per_element = w_shape.i * w_shape.h * w_shape.w * 2;
  if (scale_zp_shape.h > 1) {
    flops_per_element /= scale_zp_shape.h;
  }
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  int weight_element_bits = SizeInBitsOf(weights_type);
  if (sparse_2x4) {
    weight_element_bits += 2;
  }
  const uint64_t weight_bytes =
      static_cast<uint64_t>(weights.shape.DimensionsProduct()) * weight_element_bits / 8;
  const uint64_t scale_bytes = scale_zp_shape.DimensionsProduct() * element_size;

  std::cout << "Weight size: " << weight_bytes * 1e-6 << " MB" << std::endl;

  WeightsDescription weights_desc;
  std::vector<TensorDescriptor> weights_gpu;
  if (sparse_2x4) {
    weights_desc.type = DataType::kUint4;
    weights_desc.layout = WeightsLayout::kCustomGroups;
    weights_desc.group_sizes = {
        {Axis::kOutputChannels, 4},
        {Axis::kInputChannels, 2},
        {Axis::kOutputChannels, DivideRoundUp(weights_i8.shape.o, 4)},
        {Axis::kInputChannels, 0},
        {Axis::kOutputChannels, 0},
    };
    ml_drift::Tensor<OHWI, DataType::kUint8> weights_indices;
    weights_indices.shape = weights_i8.shape;
    weights_indices.data.resize(weights_indices.shape.DimensionsProduct());
    FillRandomUint8(absl::MakeSpan(weights_indices.data), 0, 3);

    const int elements_count = GetTotalElementsCountForLayout(weights_desc, weights_i8.shape);
    {
      std::vector<uint8_t> weights_data(elements_count / 2);
      RearrangeWeightsInt8AsUint4(weights_i8, weights_desc, absl::MakeSpan(weights_data),
                                  /*shift_value=*/8, /*pad_value=*/8u);

      TensorDescriptor weights_gpu_desc(DataType::kUint32, TensorStorageType::kBuffer,
                                        Layout::kLinear);
      weights_gpu_desc.SetBHWCShape(BHWC(1, 1, 1, weights_data.size()));
      weights_gpu_desc.UploadDataRaw(absl::MakeConstSpan(weights_data));
      weights_gpu.push_back(std::move(weights_gpu_desc));
    }
    {
      WeightsDescription indices_desc = weights_desc;
      indices_desc.type = DataType::kUint2;
      std::vector<uint8_t> weights_indices_data(elements_count / 4);
      RearrangeWeightsUint2(weights_indices, indices_desc, absl::MakeSpan(weights_indices_data));

      TensorDescriptor weights_indices_desc(DataType::kUint32, TensorStorageType::kBuffer,
                                            Layout::kLinear);
      weights_indices_desc.SetBHWCShape(BHWC(1, 1, 1, weights_indices_data.size()));
      weights_indices_desc.UploadDataRaw(absl::MakeConstSpan(weights_indices_data));
      weights_gpu.push_back(std::move(weights_indices_desc));
    }
  } else if (weights_type == DataType::kFloat16 || weights_type == DataType::kFloat32) {
    weights_desc.type = DeduceDataTypeFromPrecision(precision);
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    weights_desc.output_group_size = DivideRoundUp(weights.shape.o, 4);
    weights_gpu = GetTensorDescriptorsForWeightsLayout(weights, weights_desc);
  } else if (weights_type == DataType::kInt8) {
    weights_desc = GetFullyConnectedInt8WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt4) {
    weights_desc = GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt2) {
    weights_desc = GetFullyConnectedInt2WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  }
  weights.data.clear();
  weights.data.shrink_to_fit();
  weights_i8.data.clear();
  weights_i8.data.shrink_to_fit();

  std::vector<MetalSpatialTensor> weights_tensors(weights_gpu.size());
  for (int i = 0; i < weights_gpu.size(); ++i) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i], &weights_tensors[i]));
  }

  TensorDescriptor scale_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_scale, data_type);
  TensorDescriptor zp_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_zp, data_type);

  MetalSpatialTensor scale_tensor;
  MetalSpatialTensor zp_tensor;
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensor));
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights.shape;
  if (is_quantized) {
    external_weights.scale_zp_shape = scale_zp_shape;
    external_weights.scale = &scale_desc;
    if (use_zero_point) {
      external_weights.zero_point = &zp_desc;
    }
  }

  std::unique_ptr<GPUOperation> conv;
  if (sparse_2x4) {
    conv = std::make_unique<FullyConnected>(CreateFullyConnectedInt4Sparse2x4(
        gpu_info, precision, op_def.src_tensors[0], op_def.dst_tensors[0], external_weights,
        /*bias=*/nullptr, &dst_shape));
  } else {
    ABSL_ASSIGN_OR_RETURN(auto operation,
                          CreateFullyConnectedExternalWeights(
                              gpu_info, precision, op_def.src_tensors[0], op_def.dst_tensors[0],
                              external_weights, /*bias=*/nullptr, &dst_shape));
    conv = std::make_unique<FullyConnected>(std::move(operation));
  }
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(gpu_info));
  std::cout << "WG size: " << conv->work_group_size_.x << "x" << conv->work_group_size_.y << "x"
            << conv->work_group_size_.z << std::endl;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  int index = 0;
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, index++));
  for (int i = 0; i < weights_tensors.size(); ++i) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_tensors[i], index++));
  }
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensor, index++));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensor, index++));
    }
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  uint64_t bytes_read = src_bytes + weight_bytes;
  if (is_quantized) {
    bytes_read += scale_bytes;
    if (use_zero_point) {
      bytes_read += scale_bytes;
    }
  }

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  absl::Duration min_duration = absl::InfiniteDuration();
  const int single_weight_runs = use_multiple_weights ? 2 : 10;
  for (int i = 0; i < single_weight_runs; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    min_duration = std::min(min_duration, gpu_task_time);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms << "(ms), GFlops - "
              << gflops_real << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - "
              << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }

  // For testing weights reading from global memory. Often tensors can be cached
  // into some cache levels. This can lead to better bandwidth in test above
  // than theoretical or when reading from global memory. With this test we want
  // to test the weights reading from global memory.
  if (use_multiple_weights) {
    weights_tensors.clear();
    constexpr uint64_t kMinTotalWeightsBytes = 128ull * 1024 * 1024;
    const int kMultiplier =
        weight_bytes > 0
            ? std::max(1, static_cast<int>((kMinTotalWeightsBytes + weight_bytes - 1) /
                                           weight_bytes))
            : 1;
    std::vector<MetalSpatialTensor> weights_tensors_multiple(weights_gpu.size() * kMultiplier);
    std::vector<MetalSpatialTensor> scale_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> zp_tensors_multiple(kMultiplier);
    for (int k = 0; k < kMultiplier; ++k) {
      for (int i = 0; i < weights_gpu.size(); ++i) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i],
                                          &weights_tensors_multiple[k * weights_gpu.size() + i]));
      }
      if (is_quantized) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensors_multiple[k]));
        if (use_zero_point) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensors_multiple[k]));
        }
      }
    }
    const size_t num_weights_tensors = weights_gpu.size();
    weights_gpu.clear();
    std::cout << "Weight total size: " << weight_bytes * kMultiplier * 1e-6 << " MB" << std::endl;
    auto run_multi = [&](int num_inferences, double* avg_time_ms) -> absl::Status {
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < num_inferences; ++j) {
          int w_id = j % kMultiplier;
          int index = 1;
          for (size_t k = 0; k < num_weights_tensors; ++k) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(
                &weights_tensors_multiple[w_id * num_weights_tensors + k], index++));
          }
          if (is_quantized) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensors_multiple[w_id], index++));
            if (use_zero_point) {
              ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensors_multiple[w_id], index++));
            }
          }
          ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());
          gpu_task.Encode(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        if (command_buffer.status == MTLCommandBufferStatusError) {
          std::string err_msg = "Metal command buffer execution failed";
          if (command_buffer.error != nil) {
            err_msg += ": ";
            err_msg += [[command_buffer.error localizedDescription] UTF8String];
          }
          return absl::InternalError(err_msg);
        }
        *avg_time_ms =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / num_inferences * 1e-6;
        return absl::OkStatus();
      }
    };

    double warmup_time_ms = absl::ToDoubleMilliseconds(min_duration);
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &warmup_time_ms));
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &warmup_time_ms));
    int inferences = static_cast<int>(100.0 / std::max(warmup_time_ms, 1e-3));
    inferences =
        std::clamp(inferences, kMultiplier, std::max(kMultiplier, AlignByN(4096, kMultiplier)));
    inferences = AlignByN(inferences, kMultiplier);

    for (int i = 0; i < 6; ++i) {
      double time_ms = 0.0;
      ABSL_RETURN_IF_ERROR(run_multi(inferences, &time_ms));
      const double fps = 1000.0 / time_ms;
      const double gflops_real = fps * flops_count * 1e-9;
      const double gbs_read = fps * bytes_read * 1e-9;
      const double gbs_write = fps * dst_bytes * 1e-9;
      std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms
                << "(ms), GFlops - " << gflops_real << ", Bandwidth - " << gbs_read + gbs_write
                << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
                << std::endl;
    }
  }

  return absl::OkStatus();
}

absl::Status FullyConnectedWeightsBatchIdsPerfTest(CalculationsPrecision precision,
                                                   DataType weights_type, const BHWC& src_shape,
                                                   int dst_channels, int batch_size,
                                                   int active_ids_size, OHWI scale_zp_shape) {
  const bool use_zero_point = false;
  const bool is_quantized =
      weights_type != DataType::kFloat16 && weights_type != DataType::kFloat32;
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = OHWI(dst_channels, batch_size, 1, src_shape.c);
  if (!is_quantized) {
    weights.data.resize(weights.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(weights.data));
  }

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, batch_size, 1, src_shape.c);
  if (is_quantized) {
    weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
    FillRandomQuantizedWeights(weights_type, absl::MakeSpan(weights_i8.data));
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = scale_zp_shape;
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scale.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
  weights_zp.shape = scale_zp_shape;
  weights_zp.data.resize(weights_zp.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zp.data));

  Environment env;
  const GpuInfo& gpu_info = env.GetInfo();

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  auto storage_type = TensorStorageType::kBuffer;
  op_def.src_tensors.push_back({data_type, storage_type, layout});
  op_def.dst_tensors.push_back({data_type, storage_type, layout});

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;
  dst_shape.h = active_ids_size;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  ml_drift::Tensor<BHWC, DataType::kInt32> ids_data;
  ids_data.shape = BHWC(1, 1, 1, active_ids_size);
  ids_data.data.resize(ids_data.shape.DimensionsProduct(), 0);
  for (int i = 0; i < active_ids_size; ++i) {
    ids_data.data[i] = i;  // rand() % batch_size;
  }
  TensorDescriptor ids_desc = TensorDescriptor(DataType::kInt32, storage_type, Layout::kHWC);
  TensorDescriptor ids_desc_with_data = ids_desc;
  ids_desc_with_data.SetBHWCShape(ids_data.shape);
  ids_desc_with_data.UploadData(ids_data);
  MetalSpatialTensor ids;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), ids_desc_with_data, &ids));

  const auto w_shape = weights.shape;

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;

  const int element_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const int64_t flops_per_element = w_shape.i * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  const uint64_t weight_bytes = weights.shape.DimensionsProduct() * SizeInBitsOf(weights_type) / 8;
  const uint64_t scale_bytes = scale_zp_shape.DimensionsProduct() * element_size;

  WeightsDescription weights_desc;
  std::vector<TensorDescriptor> weights_gpu;
  if (weights_type == DataType::kFloat16 || weights_type == DataType::kFloat32) {
    weights_desc.type = DeduceDataTypeFromPrecision(precision);
    weights_desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    weights_desc.output_group_size = DivideRoundUp(weights.shape.o, 4);
    weights_gpu = GetTensorDescriptorsForWeightsLayout(weights, weights_desc);
  } else if (weights_type == DataType::kInt8) {
    weights_desc = GetFullyConnectedInt8WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt4) {
    weights_desc = GetFullyConnectedInt4WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  } else if (weights_type == DataType::kInt2) {
    weights_desc = GetFullyConnectedInt2WeightsDesc(gpu_info, weights_i8.shape);
    weights_gpu.push_back(GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc));
  }
  weights.data.clear();
  weights.data.shrink_to_fit();
  weights_i8.data.clear();
  weights_i8.data.shrink_to_fit();

  std::vector<MetalSpatialTensor> weights_tensors(weights_gpu.size());
  for (int i = 0; i < weights_gpu.size(); ++i) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i], &weights_tensors[i]));
  }

  TensorDescriptor scale_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_scale, data_type);
  TensorDescriptor zp_desc = ScaleOrZeroPointToTensorDesc(gpu_info, weights_zp, data_type);

  MetalSpatialTensor scale_tensor;
  MetalSpatialTensor zp_tensor;
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensor));
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensor));
  }

  ExternalWeights external_weights;
  external_weights.desc = weights_desc;
  external_weights.shape = weights.shape;
  if (is_quantized) {
    external_weights.scale_zp_shape = scale_zp_shape;
    external_weights.scale = &scale_desc;
    if (use_zero_point) {
      external_weights.zero_point = &zp_desc;
    }
  }

  ABSL_ASSIGN_OR_RETURN(auto operation,
                        CreateFullyConnectedWeightsBatchIds(
                            gpu_info, precision, op_def.src_tensors[0], ids_desc,
                            op_def.dst_tensors[0], external_weights, nullptr, &dst_shape));
  std::unique_ptr<GPUOperation> conv = std::make_unique<FullyConnected>(std::move(operation));
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(gpu_info));
  std::cout << "WG size: " << conv->work_group_size_.x << "x" << conv->work_group_size_.y << "x"
            << conv->work_group_size_.z << std::endl;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));

  int index = 0;
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, index++));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&ids, index++));
  for (int i = 0; i < weights_tensors.size(); ++i) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_tensors[i], index++));
  }
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensor, index++));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensor, index++));
    }
  }
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  uint64_t bytes_read = src_bytes + weight_bytes * active_ids_size / batch_size;
  if (is_quantized) {
    bytes_read += scale_bytes * active_ids_size / batch_size;
    if (use_zero_point) {
      bytes_read += scale_bytes * active_ids_size / batch_size;
    }
  }

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  absl::Duration min_duration = absl::InfiniteDuration();
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    min_duration = std::min(min_duration, gpu_task_time);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms << "(ms), GFlops - "
              << gflops_real << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - "
              << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }

  const bool kUseMultipleWeights = true;
  if (kUseMultipleWeights) {
    const int kMultiplier = 32;
    int inferences = 1000.0 / absl::ToDoubleMilliseconds(min_duration);
    inferences = AlignByN(inferences, kMultiplier);
    std::vector<MetalSpatialTensor> weights_tensors_multiple(weights_gpu.size() * kMultiplier);
    std::vector<MetalSpatialTensor> scale_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> zp_tensors_multiple(kMultiplier);
    for (int k = 0; k < kMultiplier; ++k) {
      for (int i = 0; i < weights_gpu.size(); ++i) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_gpu[i],
                                          &weights_tensors_multiple[k * weights_gpu.size() + i]));
      }
      if (is_quantized) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensors_multiple[k]));
        if (use_zero_point) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensors_multiple[k]));
        }
      }
    }
    std::cout << "Weight total size: " << weight_bytes * kMultiplier * 1e-6 << " MB" << std::endl;
    for (int i = 0; i < 10; ++i) {
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < inferences; ++j) {
          int w_id = j % kMultiplier;
          int index = 2;  // Skip src and ids
          for (int k = 0; k < weights_gpu.size(); ++k) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(
                &weights_tensors_multiple[w_id * weights_gpu.size() + k], index++));
          }
          if (is_quantized) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensors_multiple[w_id], index++));
            if (use_zero_point) {
              ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensors_multiple[w_id], index++));
            }
          }
          ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());
          gpu_task.Encode(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        double time_ms =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / inferences * 1e-6;
        const double fps = 1000.0 / time_ms;
        const double gflops_real = fps * flops_count * 1e-9;
        const double gbs_read = fps * bytes_read * 1e-9;
        const double gbs_write = fps * dst_bytes * 1e-9;
        std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms
                  << "(ms), GFlops - " << gflops_real << ", Bandwidth - " << gbs_read + gbs_write
                  << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
                  << std::endl;
      }
    }
  }

  return absl::OkStatus();
}

absl::Status FullyConnectedOIPerfTest(const BHWC& src_shape, int dst_channels, int src_group_size,
                                      DataType weights_type, bool use_multiple_weights) {
  if (src_group_size <= 0) {
    src_group_size = src_shape.c;
  }
  const bool use_zero_point = false;

  Environment env;

  const OHWI weights_shape(dst_channels, 1, 1, src_shape.c);
  const bool is_quantized = SizeInBitsOf(weights_type) <= 8;

  Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = weights_shape;
  if (!is_quantized) {
    weights = MakeSyntheticTensor(weights_shape);
  }

  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = weights_shape;
  if (is_quantized) {
    weights_i8.data.resize(weights_shape.DimensionsProduct());
    FillRandomQuantizedWeights(weights_type, absl::MakeSpan(weights_i8.data));
  }

  OHWI scale_zp_shape(dst_channels, 1, 1, src_shape.c / src_group_size);
  auto weights_scales = MakeSyntheticTensor(scale_zp_shape);
  auto weights_zero_point = MakeSyntheticTensor(scale_zp_shape);

  OperationDef op_def;
  auto data_type = DataType::kFloat16;
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  auto storage_type = GetFastestStorageType(env.GetInfo());
  op_def.src_tensors.push_back({data_type, storage_type, layout});
  op_def.dst_tensors.push_back({data_type, storage_type, layout});

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;

  const int element_size = SizeOf(data_type);
  int weight_element_bits = element_size * 8;
  if (weights_type == DataType::kInt8) {
    weight_element_bits = 8;
  } else if (weights_type == DataType::kInt4) {
    weight_element_bits = 4;
  } else if (weights_type == DataType::kInt2) {
    weight_element_bits = 2;
  }
  const int64_t flops_per_element = src_shape.c * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  const uint64_t weight_bytes =
      static_cast<uint64_t>(weights_shape.DimensionsProduct()) * weight_element_bits / 8;
  const uint64_t scale_bytes = weights_scales.shape.DimensionsProduct() * element_size;

  std::cout << "Weight size: " << weight_bytes * 1e-6 << " MB" << std::endl;

  DataType type = op_def.src_tensors[0].GetDataType();
  auto scale_desc = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_scales, type);
  auto zero_point_desc = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_zero_point, type);

  ExternalWeights external_weights;
  external_weights.desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  external_weights.desc.output_group_size = 1;
  external_weights.shape = weights_shape;
  if (SizeInBitsOf(weights_type) <= 8) {
    external_weights.scale_zp_shape = weights_scales.shape;
    external_weights.scale = &scale_desc;
    if (use_zero_point) {
      external_weights.zero_point = &zero_point_desc;
    }
  }

  TensorDescriptor weights_desc;

  if (weights_type == DataType::kInt8) {
    external_weights.desc.type = DataType::kUint8;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    weights_desc = weights_desc_buffer;
  } else if (weights_type == DataType::kInt4) {
    external_weights.desc.type = DataType::kUint4;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    weights_desc = weights_desc_buffer;

    // int width = DivideRoundUp(weights_i8.shape.i, 4);
    // int height = DivideRoundUp(weights_i8.shape.o, 4);
    // weights_desc =
    //     CreateConstantHWVec4TensorDescriptor(DataType::UINT16, TensorStorageType::TEXTURE_2D,
    //     width,
    //                                          height, weights_desc_buffer.GetData().data());
    //  external_weights.desc.layout = WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4;
  } else if (weights_type == DataType::kInt2) {
    external_weights.desc.type = DataType::kUint2;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    weights_desc = weights_desc_buffer;

    // int width = DivideRoundUp(weights_i8.shape.i, 4);
    // int height = DivideRoundUp(weights_i8.shape.o, 4);
    // weights_desc =
    //     CreateConstantHWVec4TensorDescriptor(DataType::UINT8, TensorStorageType::TEXTURE_2D,
    //     width,
    //                                          height, weights_desc_buffer.GetData().data());
    // external_weights.desc.layout = WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4;
  } else {
    external_weights.desc.type = data_type;
    auto weights_descs = GetTensorDescriptorsForWeightsLayout(weights, external_weights.desc);
    weights_desc = weights_descs[0];
  }
  weights.data.clear();
  weights.data.shrink_to_fit();
  weights_i8.data.clear();
  weights_i8.data.shrink_to_fit();
  auto conv = std::make_unique<FullyConnectedOI>(
      CreateFullyConnectedOI(env.GetInfo(), CalculationsPrecision::kF16, op_def.src_tensors[0],
                             op_def.dst_tensors[0], external_weights));
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));
  std::cout << "WG size: " << conv->work_group_size_.x << "x" << conv->work_group_size_.y << "x"
            << conv->work_group_size_.z << std::endl;

  MetalSpatialTensor weights_gpu_tensor;
  MetalSpatialTensor scale_gpu_tensor;
  MetalSpatialTensor zero_point_gpu_tensor;

  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_desc, &weights_gpu_tensor));
  if (SizeInBitsOf(weights_type) <= 8) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_gpu_tensor));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zero_point_desc, &zero_point_gpu_tensor));
    }
  }

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_gpu_tensor, 1));
  if (SizeInBitsOf(weights_type) <= 8) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_gpu_tensor, 2));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zero_point_gpu_tensor, 3));
    }
  }
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  uint64_t bytes_read = src_bytes + weight_bytes;
  if (SizeInBitsOf(weights_type) <= 8) {
    bytes_read += scale_bytes;
    if (use_zero_point) {
      bytes_read += scale_bytes;
    }
  }

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  absl::Duration min_duration = absl::InfiniteDuration();
  const int single_weight_runs = use_multiple_weights ? 2 : 10;
  for (int i = 0; i < single_weight_runs; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    min_duration = std::min(min_duration, gpu_task_time);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms << "(ms), GFlops - "
              << gflops_real << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - "
              << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }

  if (use_multiple_weights) {
    weights_gpu_tensor = MetalSpatialTensor();
    constexpr uint64_t kMinTotalWeightsBytes = 128ull * 1024 * 1024;
    const int kMultiplier =
        weight_bytes > 0
            ? std::max(1, static_cast<int>((kMinTotalWeightsBytes + weight_bytes - 1) /
                                           weight_bytes))
            : 1;
    std::vector<MetalSpatialTensor> weights_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> scale_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> zp_tensors_multiple(kMultiplier);
    for (int k = 0; k < kMultiplier; ++k) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_desc, &weights_tensors_multiple[k]));
      if (is_quantized) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensors_multiple[k]));
        if (use_zero_point) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zero_point_desc, &zp_tensors_multiple[k]));
        }
      }
    }
    weights_desc = TensorDescriptor();
    std::cout << "Weight total size: " << weight_bytes * kMultiplier * 1e-6 << " MB" << std::endl;
    auto run_multi = [&](int num_inferences, double* avg_time_ms) -> absl::Status {
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < num_inferences; ++j) {
          int w_id = j % kMultiplier;
          ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_tensors_multiple[w_id], 1));
          if (is_quantized) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensors_multiple[w_id], 2));
            if (use_zero_point) {
              ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensors_multiple[w_id], 3));
            }
          }
          ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());
          gpu_task.Encode(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        if (command_buffer.status == MTLCommandBufferStatusError) {
          std::string err_msg = "Metal command buffer execution failed";
          if (command_buffer.error != nil) {
            err_msg += ": ";
            err_msg += [[command_buffer.error localizedDescription] UTF8String];
          }
          return absl::InternalError(err_msg);
        }
        *avg_time_ms =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / num_inferences * 1e-6;
        return absl::OkStatus();
      }
    };

    double warmup_time_ms = absl::ToDoubleMilliseconds(min_duration);
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &warmup_time_ms));
    ABSL_RETURN_IF_ERROR(run_multi(kMultiplier, &warmup_time_ms));
    int inferences = static_cast<int>(100.0 / std::max(warmup_time_ms, 1e-3));
    inferences =
        std::clamp(inferences, kMultiplier, std::max(kMultiplier, AlignByN(4096, kMultiplier)));
    inferences = AlignByN(inferences, kMultiplier);

    for (int i = 0; i < 6; ++i) {
      double time_ms = 0.0;
      ABSL_RETURN_IF_ERROR(run_multi(inferences, &time_ms));
      const double fps = 1000.0 / time_ms;
      const double gflops_real = fps * flops_count * 1e-9;
      const double gbs_read = fps * bytes_read * 1e-9;
      const double gbs_write = fps * dst_bytes * 1e-9;
      std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms
                << "(ms), GFlops - " << gflops_real << ", Bandwidth - " << gbs_read + gbs_write
                << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
                << std::endl;
    }
  }
  return absl::OkStatus();
}

absl::Status FullyConnectedOIWeightsBatchIdsPerfTest(CalculationsPrecision precision,
                                                     DataType weights_type, const BHWC& src_shape,
                                                     int dst_channels, int batch_size,
                                                     int active_ids_size, OHWI scale_zp_shape) {
  const bool use_zero_point = false;
  Environment env;

  const bool is_quantized =
      weights_type != DataType::kFloat16 && weights_type != DataType::kFloat32;

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights;
  weights.shape = OHWI(dst_channels, batch_size, 1, src_shape.c);
  if (!is_quantized) {
    weights.data.resize(weights.shape.DimensionsProduct());
    FillRandomFloat(absl::MakeSpan(weights.data));
  }

  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = OHWI(dst_channels, batch_size, 1, src_shape.c);
  if (is_quantized) {
    weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
    FillRandomQuantizedWeights(weights_type, absl::MakeSpan(weights_i8.data));
  }

  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_scale;
  weights_scale.shape = scale_zp_shape;
  weights_scale.data.resize(weights_scale.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_scale.data), 0.01f, 1.0f);
  ml_drift::Tensor<OHWI, DataType::kFloat32> weights_zp;
  weights_zp.shape = scale_zp_shape;
  weights_zp.data.resize(weights_zp.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(weights_zp.data));

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  auto storage_type = GetFastestStorageType(env.GetInfo());
  op_def.src_tensors.push_back({data_type, storage_type, layout});
  op_def.dst_tensors.push_back({data_type, storage_type, layout});

  auto dst_shape = src_shape;
  dst_shape.c = dst_channels;
  dst_shape.h = active_ids_size;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  ml_drift::Tensor<BHWC, DataType::kInt32> ids_data;
  ids_data.shape = BHWC(1, 1, 1, active_ids_size);
  ids_data.data.resize(ids_data.shape.DimensionsProduct(), 0);
  for (int i = 0; i < active_ids_size; ++i) {
    ids_data.data[i] = i;  // rand() % batch_size;
  }
  TensorDescriptor ids_desc = TensorDescriptor(DataType::kInt32, storage_type, Layout::kHWC);
  TensorDescriptor ids_desc_with_data = ids_desc;
  ids_desc_with_data.SetBHWCShape(ids_data.shape);
  ids_desc_with_data.UploadData(ids_data);

  MetalSpatialTensor ids;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), ids_desc_with_data, &ids));
  ABSL_RETURN_IF_ERROR(ids.UploadDescriptorData(ids_desc_with_data, env.device()));

  ExternalWeights external_weights;
  external_weights.desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
  external_weights.desc.output_group_size = 1;
  external_weights.shape = weights.shape;

  TensorDescriptor weights_desc;

  if (weights_type == DataType::kInt8) {
    external_weights.desc.type = DataType::kUint8;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    int width = DivideRoundUp(weights_i8.shape.i, 4);
    int height = DivideRoundUp(weights_i8.shape.o, 4);
    weights_desc =
        CreateConstantHWVec4TensorDescriptor(DataType::kUint32, TensorStorageType::kTexture2D,
                                             width, height, weights_desc_buffer.GetData().data());

    external_weights.desc.layout = WeightsLayout::k2DX4I4YIsSpatialIAndXIsOOGroupO4;
  } else if (weights_type == DataType::kInt4) {
    external_weights.desc.type = DataType::kUint4;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    weights_desc = weights_desc_buffer;
  } else if (weights_type == DataType::kInt2) {
    external_weights.desc.type = DataType::kUint2;
    TensorDescriptor weights_desc_buffer =
        GetTensorDescriptorForWeightsLayout(weights_i8, external_weights.desc);
    weights_desc = weights_desc_buffer;
  } else {
    external_weights.desc.type = data_type;
    auto weights_descs = GetTensorDescriptorsForWeightsLayout(weights, external_weights.desc);
    weights_desc = weights_descs[0];
  }

  MetalSpatialTensor weights_gpu_tensor;
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_desc, &weights_gpu_tensor));

  TensorDescriptor scale_desc =
      ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_scale, data_type);
  TensorDescriptor zp_desc = ScaleOrZeroPointToTensorDesc(env.GetInfo(), weights_zp, data_type);

  MetalSpatialTensor scale_tensor;
  MetalSpatialTensor zp_tensor;
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensor));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensor));
    }
  }

  if (is_quantized) {
    external_weights.scale_zp_shape = scale_zp_shape;
    external_weights.scale = &scale_desc;
    if (use_zero_point) {
      external_weights.zero_point = &zp_desc;
    }
  }

  auto operation = CreateFullyConnectedOIWeightsBatchIds(
      env.GetInfo(), precision, op_def.src_tensors[0], ids_desc, op_def.dst_tensors[0],
      external_weights, nullptr, &dst_shape);
  std::unique_ptr<GPUOperation> conv = std::make_unique<FullyConnectedOI>(std::move(operation));
  ABSL_RETURN_IF_ERROR(conv->AssembleCode(env.GetInfo()));

  ComputeTask gpu_task;
  gpu_task.Init(std::move(conv));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));

  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&ids, 1));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_gpu_tensor, 2));
  if (is_quantized) {
    ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensor, 3));
    if (use_zero_point) {
      ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensor, 4));
    }
  }
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  const int element_size = precision == CalculationsPrecision::kF32 ? 4 : 2;
  const int64_t flops_per_element = weights.shape.i * 2;
  const int64_t dst_elements = dst.Width() * dst.Height() * dst.Channels();
  const int64_t flops_count = dst_elements * flops_per_element;

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * element_size;
  const uint64_t src_bytes = src_elements_alignedx4 * element_size;
  const uint64_t weight_bytes = weights.shape.DimensionsProduct() * SizeInBitsOf(weights_type) / 8;
  const uint64_t scale_bytes = scale_zp_shape.DimensionsProduct() * element_size;

  uint64_t bytes_read = src_bytes + weight_bytes * active_ids_size / batch_size;
  if (is_quantized) {
    bytes_read += scale_bytes * active_ids_size / batch_size;
    if (use_zero_point) {
      bytes_read += scale_bytes * active_ids_size / batch_size;
    }
  }

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  absl::Duration min_duration = absl::InfiniteDuration();
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    min_duration = std::min(min_duration, gpu_task_time);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gflops_real = fps * flops_count * 1e-9;
    const double gbs_read = fps * bytes_read * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms << "(ms), GFlops - "
              << gflops_real << ", Bandwidth - " << gbs_read + gbs_write << "(GB/s), Read - "
              << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)" << std::endl;
  }

  const bool kUseMultipleWeights = false;
  if (kUseMultipleWeights) {
    const int kMultiplier = 32;
    double min_duration_ms = absl::ToDoubleMilliseconds(min_duration);
    int inferences = 1000.0 / min_duration_ms;
    inferences = AlignByN(inferences, kMultiplier);
    std::vector<MetalSpatialTensor> weights_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> scale_tensors_multiple(kMultiplier);
    std::vector<MetalSpatialTensor> zp_tensors_multiple(kMultiplier);
    for (int k = 0; k < kMultiplier; ++k) {
      ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), weights_desc, &weights_tensors_multiple[k]));
      if (is_quantized) {
        ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), scale_desc, &scale_tensors_multiple[k]));
        if (use_zero_point) {
          ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), zp_desc, &zp_tensors_multiple[k]));
        }
      }
    }
    std::cout << "Weight total size: " << weight_bytes * kMultiplier * 1e-6 << " MB" << std::endl;
    for (int i = 0; i < 10; ++i) {
      @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        for (int j = 0; j < inferences; ++j) {
          int w_id = j % kMultiplier;
          ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&weights_tensors_multiple[w_id], 2));
          if (is_quantized) {
            ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&scale_tensors_multiple[w_id], 3));
            if (use_zero_point) {
              ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&zp_tensors_multiple[w_id], 4));
            }
          }
          ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());
          gpu_task.Encode(encoder);
        }
        [encoder endEncoding];
        auto start = absl::Now();
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        auto end = absl::Now();
        double time_ms =
            static_cast<double>((end - start) / absl::Nanoseconds(1)) / inferences * 1e-6;
        const double fps = 1000.0 / time_ms;
        const double gflops_real = fps * flops_count * 1e-9;
        const double gbs_read = fps * bytes_read * 1e-9;
        const double gbs_write = fps * dst_bytes * 1e-9;
        std::cout << std::fixed << std::setprecision(4) << " Time - " << time_ms
                  << "(ms), GFlops - " << gflops_real << ", Bandwidth - " << gbs_read + gbs_write
                  << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
                  << std::endl;
      }
    }
  }

  return absl::OkStatus();
}

absl::Status AddScalarTest(const BHWC& shape, const DataType& data_type) {
  Environment env;
  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  ElementwiseAttributes attr;
  attr.param = 0.5f;
  auto add = std::make_unique<GPUOperation>(
      CreateElementwise(env.GetInfo(), op_def, OperationType::kAdd, attr));

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  ABSL_RETURN_IF_ERROR(add->AssembleCode(env.GetInfo()));

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * SizeOf(data_type);
  const uint64_t src_bytes = src_elements_alignedx4 * SizeOf(data_type);

  std::cout << "Size(HWC) - " << shape.h << "x" << shape.w << "x" << shape.c << std::endl;
  std::cout << "Size MB - " << src_bytes * 1e-6 << std::endl;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(add));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);

    const double fps = 1000.0 / time_ms;
    const double gbs_read = fps * src_bytes * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << i << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Bandwidth - " << gbs_read + gbs_write
              << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
              << std::endl;
  }

  return absl::OkStatus();
}

absl::Status WinogradForwardTest(const BHWC& src_shape, const DataType& data_type) {
  Environment env;
  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  Padding2D padding;
  padding.prepended = HW(1, 1);
  padding.appended = HW(1, 1);
  const int kTileSize = 6;
  auto operation = std::make_unique<Winograd3x3TiledXForward>(
      CreateWinograd3x3TiledXForward(env.GetInfo(), op_def, padding, kTileSize));
  // auto operation = std::make_unique<Winograd4x4To36>(CreateWinograd4x4To36(op_def, padding,
  // env.GetInfo()));

  BHWC dst_shape = src_shape;
  const int tile_size_outer = kTileSize;
  const int tile_size_inner = tile_size_outer - 2;
  const int tiles_x = DivideRoundUp(src_shape.w, tile_size_inner);
  const int tiles_y = DivideRoundUp(src_shape.h, tile_size_inner);
  dst_shape.h = tile_size_outer * tile_size_outer;
  dst_shape.w = tiles_x * tiles_y;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  ABSL_RETURN_IF_ERROR(operation->AssembleCode(env.GetInfo()));

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * SizeOf(data_type);
  const uint64_t src_bytes = src_elements_alignedx4 * SizeOf(data_type);

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Size MB - " << src_bytes * 1e-6 << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  std::cout << "Size MB - " << dst_bytes * 1e-6 << std::endl;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(operation));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);

    const double fps = 1000.0 / time_ms;
    const double gbs_read = fps * src_bytes * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << i << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Bandwidth - " << gbs_read + gbs_write
              << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
              << std::endl;
  }
  return absl::OkStatus();
}

absl::Status WinogradBackwardTest(const BHWC& dst_shape, const DataType& data_type) {
  Environment env;
  OperationDef op_def;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, Layout::kHWC});
  Tensor<Linear, DataType::kFloat32> biases;
  biases.shape = Linear(dst_shape.c);
  biases.data.resize(biases.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(biases.data));
  const int kTileSize = 6;
  auto operation = std::make_unique<Winograd3x3TiledXBackward>(
      CreateWinograd3x3TiledXBackward(env.GetInfo(), op_def, biases, kTileSize));
  // auto operation = std::make_unique<Winograd36To4x4>(CreateWinograd36To4x4(op_def, biases));

  BHWC src_shape = dst_shape;
  const int tile_size_outer = kTileSize;
  const int tile_size_inner = tile_size_outer - 2;
  const int tiles_x = DivideRoundUp(dst_shape.w, tile_size_inner);
  const int tiles_y = DivideRoundUp(dst_shape.h, tile_size_inner);
  src_shape.h = tile_size_outer * tile_size_outer;
  src_shape.w = tiles_x * tiles_y;

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  ABSL_RETURN_IF_ERROR(operation->AssembleCode(env.GetInfo()));

  const int64_t dst_elements_alignedx4 = dst.Width() * dst.Height() * dst.Slices() * 4;
  const int64_t src_elements_alignedx4 = src.Width() * src.Height() * src.Slices() * 4;
  const uint64_t dst_bytes = dst_elements_alignedx4 * SizeOf(data_type);
  const uint64_t src_bytes = src_elements_alignedx4 * SizeOf(data_type);

  std::cout << "Dst size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Size MB - " << src_bytes * 1e-6 << std::endl;
  std::cout << "Src size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;
  std::cout << "Size MB - " << dst_bytes * 1e-6 << std::endl;

  ComputeTask gpu_task;
  gpu_task.Init(std::move(operation));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 10; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);

    const double fps = 1000.0 / time_ms;
    const double gbs_read = fps * src_bytes * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << i << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Bandwidth - " << gbs_read + gbs_write
              << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
              << std::endl;
  }
  return absl::OkStatus();
}

absl::Status DepthwiseConvPerfTest(CalculationsPrecision precision, const BHWC& src_shape,
                                   const HW& kernel_size, const HW& strides, const HW& dilation) {
  DepthwiseConvolution2DAttributes attr;
  attr.padding.prepended = HW(kernel_size.h / 2, kernel_size.w / 2);
  attr.padding.appended = HW(kernel_size.h / 2, kernel_size.w / 2);
  attr.strides = HW(1, 1);
  attr.dilations = HW(1, 1);
  auto& attr_weights = attr.weights.emplace<Tensor<OHWI, DataType::kFloat32>>();
  attr_weights.shape = OHWI(1, kernel_size.h, kernel_size.w, src_shape.c);
  attr_weights.data.resize(attr_weights.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(attr_weights.data));
  attr.bias.shape = Linear(src_shape.c);
  attr.bias.data.resize(attr.bias.shape.DimensionsProduct());
  FillRandomFloat(absl::MakeSpan(attr.bias.data));

  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  op_def.src_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});
  op_def.dst_tensors.push_back({data_type, TensorStorageType::kBuffer, layout});

  ABSL_RETURN_IF_ERROR(TestDepthwiseConvPerformance(attr, src_shape, op_def, precision));

  return absl::OkStatus();
}

absl::Status QuantizationPerfTest(const BHWC& src_shape, DataType src_type, PackedType dst_type,
                                  bool calculate_sum) {
  Environment env;

  Layout layout = src_shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor src_tensor_desc{src_type, TensorStorageType::kBuffer, layout};
  TensorDescriptor dst_tensor_desc{ToSpatialTensorType(dst_type), TensorStorageType::kBuffer,
                                   layout};
  TensorDescriptor& params_tensor_desc = src_tensor_desc;
  BHWC params_shape = src_shape;
  params_shape.c = calculate_sum ? 3 : 2;
  BHWC dst_shape = GetShapeForPackedType(src_shape, dst_type);

  OperationDef op_def;
  op_def.src_tensors.push_back(src_tensor_desc);
  op_def.dst_tensors.push_back(dst_tensor_desc);
  op_def.dst_tensors.push_back(params_tensor_desc);
  auto quant_op = CreateQuantization(op_def, dst_type, env.GetInfo(), src_shape, calculate_sum);

  MetalSpatialTensor src, dst, params;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(src_shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));
  descriptor_with_shape = op_def.dst_tensors[1];
  descriptor_with_shape.SetBHWCShape(params_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &params));

  std::cout << "Src size(HWC) - " << src_shape.h << "x" << src_shape.w << "x" << src_shape.c
            << std::endl;
  std::cout << "Dst size(HWC) - " << dst_shape.h << "x" << dst_shape.w << "x" << dst_shape.c
            << std::endl;

  ABSL_RETURN_IF_ERROR(quant_op->AssembleCode(env.GetInfo()));

  const uint64_t dst_bytes = dst.GetMemorySizeInBytes() + params.GetMemorySizeInBytes();
  const uint64_t src_bytes = src.GetMemorySizeInBytes();

  ComputeTask gpu_task;
  gpu_task.Init(std::move(quant_op));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&params, 1));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 5; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    double time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gbs_read = fps * src_bytes * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(2) << "(ms), Bandwidth - " << gbs_read + gbs_write
              << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
              << std::endl;
  }

  return absl::OkStatus();
}

absl::Status SoftmaxPerfTest(const BHWC& shape, bool reduce_only) {
  Environment env;
  const auto precision = CalculationsPrecision::kF16;
  OperationDef op_def;
  auto data_type = DeduceDataTypeFromPrecision(precision);
  auto storage_type = TensorStorageType::kBuffer;
  Layout layout = shape.b == 1 ? Layout::kHWC : Layout::kBHWC;
  TensorDescriptor tensor_desc{data_type, storage_type, layout};
  ABSL_RETURN_IF_ERROR(tensor_desc.UpdateToSupportedStorageType(env.GetInfo(), shape));
  op_def.src_tensors.push_back(tensor_desc);
  op_def.dst_tensors.push_back(tensor_desc);

  std::unique_ptr<GPUOperation> softmax;
  if (reduce_only) {
    // softmax = std::make_unique<Softmax1x1>(CreateSoftmax1x1Reduce(
    //    op_def, env.GetInfo(), shape));

    softmax = std::make_unique<Softmax>(CreateSoftmaxReduce(op_def, env.GetInfo(), shape));
  } else {
    // softmax = std::make_unique<Softmax1x1>(
    //    CreateSoftmax1x1(op_def, env.GetInfo(), shape));

    softmax = std::make_unique<Softmax>(CreateSoftmax(op_def, env.GetInfo(), shape));
  }

  MetalSpatialTensor src, dst;
  TensorDescriptor descriptor_with_shape = op_def.src_tensors[0];
  UploadRandomTensorData(shape, &descriptor_with_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &src));
  descriptor_with_shape = op_def.dst_tensors[0];
  BHWC dst_shape = shape;
  if (reduce_only) {
    dst_shape.c = 2;
  }
  descriptor_with_shape.SetBHWCShape(dst_shape);
  ABSL_RETURN_IF_ERROR(CreateTensor(env.device(), descriptor_with_shape, &dst));

  std::cout << "Src shape - " << ToString(shape) << std::endl;
  std::cout << "Dst shape - " << ToString(dst_shape) << std::endl;

  ABSL_RETURN_IF_ERROR(softmax->AssembleCode(env.GetInfo()));

  const uint64_t src_bytes = src.GetMemorySizeInBytes();
  const uint64_t dst_bytes = dst.GetMemorySizeInBytes();

  ComputeTask gpu_task;
  gpu_task.Init(std::move(softmax));
  ABSL_RETURN_IF_ERROR(gpu_task.Compile(&env));
  ABSL_RETURN_IF_ERROR(gpu_task.SetSrcTensor(&src, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.SetDstTensor(&dst, 0));
  ABSL_RETURN_IF_ERROR(gpu_task.UpdateParams());

  id<MTLCommandQueue> command_queue = [env.device() newCommandQueue];
  for (int i = 0; i < 5; ++i) {
    absl::Duration gpu_task_time = gpu_task.GetTaskTime(command_queue);
    const auto time_ms = absl::ToDoubleMilliseconds(gpu_task_time);
    const double fps = 1000.0 / time_ms;
    const double gbs_read = fps * src_bytes * 1e-9;
    const double gbs_write = fps * dst_bytes * 1e-9;
    std::cout << std::fixed << std::setprecision(3) << "  Time - " << time_ms
              << std::setprecision(3) << "(ms), Bandwidth - " << gbs_read + gbs_write
              << "(GB/s), Read - " << gbs_read << "(GB/s), Write - " << gbs_write << "(GB/s)"
              << std::endl;
  }

  return absl::OkStatus();
}
}  // namespace metal
}  // namespace ml_drift
