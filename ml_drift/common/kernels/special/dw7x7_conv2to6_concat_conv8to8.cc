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

#include "ml_drift/common/kernels/special/dw7x7_conv2to6_concat_conv8to8.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/flops_util.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/subgraph_matcher.h"
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/qcom_thin_filter_desc.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"

namespace ml_drift {
namespace {

bool IsConvKernelXis1(const Convolution2DAttributes& conv_attr) {
  return conv_attr.GetWeightsShape().w == 1 && conv_attr.dilations.w == 1 &&
         conv_attr.strides.w == 1 && conv_attr.padding.prepended.w == 0 &&
         conv_attr.padding.appended.w == 0;
}
bool IsConvKernelYis1(const Convolution2DAttributes& conv_attr) {
  return conv_attr.GetWeightsShape().h == 1 && conv_attr.dilations.h == 1 &&
         conv_attr.strides.h == 1 && conv_attr.padding.prepended.h == 0 &&
         conv_attr.padding.appended.h == 0;
}

bool IsConv1x1(const Convolution2DAttributes& conv_attr) {
  return IsConvKernelXis1(conv_attr) && IsConvKernelYis1(conv_attr);
}

bool HoldsFloatWeights(const Convolution2DAttributes& attr) {
  return std::holds_alternative<Tensor<OHWI, DataType::kFloat32>>(attr.weights);
}

bool IsSupportedDw7x7(const DepthwiseConvolution2DAttributes& attr) {
  const OHWI& shape = attr.GetWeightsShape();
  return HoldsFloatWeights(attr) && attr.groups == 1 &&
         attr.bias.data.size() >= 2 && shape.w == 7 && shape.h == 7 &&
         shape.i == 2 && shape.o == 1 && attr.strides.w == 2 &&
         attr.strides.h == 2 && attr.dilations.w == 1 &&
         attr.dilations.h == 1 && attr.padding.prepended.w == 2 &&
         attr.padding.prepended.h == 2;
}

bool IsSupportedConv1x1(const Convolution2DAttributes& attr, int in_channels,
                        int out_channels) {
  const OHWI& shape = attr.GetWeightsShape();
  return HoldsFloatWeights(attr) && attr.groups == 1 && IsConv1x1(attr) &&
         shape.i == in_channels && shape.o == out_channels &&
         static_cast<int>(attr.bias.data.size()) >= out_channels;
}

bool HasLinearFloat32Alpha(const PReLUAttributes& attr, int min_channels) {
  const auto* alpha =
      std::get_if<Tensor<Linear, DataType::kFloat32>>(&attr.alpha);
  return alpha != nullptr &&
         static_cast<int>(alpha->data.size()) >= min_channels;
}

bool IsSupportedMaxPool2x2(const Pooling2DAttributes& attr) {
  return attr.type == PoolingType::kMax && !attr.output_indices &&
         attr.kernel.w == 2 && attr.kernel.h == 2 && attr.strides.w == 2 &&
         attr.strides.h == 2 && attr.padding.prepended.w == 0 &&
         attr.padding.prepended.h == 0;
}

bool IsChannelConcat(const ConcatAttributes& attr) {
  return attr.axis == Axis::kChannels;
}

struct DW7x7Pattern {
  SubgraphPattern pattern;
  PatternTensor src;
  PatternOp dw;
  PatternOp conv1;
  PatternOp prelu1;
  PatternOp pooling;
  PatternOp concat;
  PatternOp conv2;
  PatternOp prelu2;
};

const DW7x7Pattern& GetDW7x7Pattern() {
  static const DW7x7Pattern* const kInstance = []() {
    auto* p = new DW7x7Pattern();
    PatternBuilder b;
    p->src = b.Input("src");
    p->dw = b.Op("dw", OperationType::kDepthwiseConvolution, {p->src},
                 MatchAttr<DepthwiseConvolution2DAttributes>(IsSupportedDw7x7));
    p->conv1 = b.Op("conv1", OperationType::kConvolution2D, {p->dw.output},
                    MatchAttr<Convolution2DAttributes>(
                        [](const Convolution2DAttributes& attr) {
                          return IsSupportedConv1x1(attr, 2, 6);
                        }));
    p->prelu1 =
        b.Op("prelu1", OperationType::kPrelu, {p->conv1.output},
             MatchAttr<PReLUAttributes>([](const PReLUAttributes& attr) {
               return HasLinearFloat32Alpha(attr, 6);
             }));
    p->pooling = b.Op("pooling", OperationType::kPooling2D, {p->src},
                      MatchAttr<Pooling2DAttributes>(IsSupportedMaxPool2x2));
    p->concat = b.Op("concat", OperationType::kConcat,
                     {p->prelu1.output, p->pooling.output},
                     MatchAttr<ConcatAttributes>(IsChannelConcat));
    p->conv2 = b.Op("conv2", OperationType::kConvolution2D, {p->concat.output},
                    MatchAttr<Convolution2DAttributes>(
                        [](const Convolution2DAttributes& attr) {
                          return IsSupportedConv1x1(attr, 8, 8);
                        }));
    p->prelu2 =
        b.Op("prelu2", OperationType::kPrelu, {p->conv2.output},
             MatchAttr<PReLUAttributes>([](const PReLUAttributes& attr) {
               return HasLinearFloat32Alpha(attr, 8);
             }));
    b.AllowExternalUse(p->concat.output);
    b.AllowExternalUse(p->prelu2.output);
    b.SetAnchor(p->dw);
    p->pattern = b.Build();
    return p;
  }();
  return *kInstance;
}

std::string GenerateConvolutionCode(const OperationDef& op_def) {
  std::string c;
  c += R"(

#define CONV(R, SRC, i) \
  R += SRC.x * constants[i + 0]; \
  R += SRC.y * constants[i + 1]; \
  R += SRC.z * constants[i + 2]; \
  R += SRC.w * constants[i + 3];

MAIN_FUNCTION($0) {

  __constant Type* constants = args.weights.GetPtr();

  int X = get_global_id(0);
  int Y = get_global_id(1);

  if (X >= args.dst_0.Width() || Y >= args.dst_0.Height()) return;

  int2 int_coord = (int2)(X * 2 + 1, Y * 2 + 1);
  float2 float_coord = convert_float2(int_coord);

  Type c0, c1;

  SType2 dw = constants[0].xy;
  c0.xy = constants[0].zw;
  c0.zw = constants[1].xy;
  c1.xy = constants[1].zw;

  dw.x += qcom_convolve_imageh(args.src.GetHandle(), smp_zero, float_coord, args.f7x7_0.GetHandle()).x;
  dw.y += qcom_convolve_imageh(args.src.GetHandle(), smp_zero, float_coord, args.f7x7_1.GetHandle()).y;
  Type t0 = qcom_read_imageh_2x2(args.src.GetHandle(), smp_zero, float_coord, 0);
  Type t1 = qcom_read_imageh_2x2(args.src.GetHandle(), smp_zero, float_coord, 1);
  c0.x += dw.x * constants[2].x + dw.y * constants[2].y;
  c0.y += dw.x * constants[2].z + dw.y * constants[2].w;
  c0.z += dw.x * constants[3].x + dw.y * constants[3].y;
  c0.w += dw.x * constants[3].z + dw.y * constants[3].w;
  c1.x += dw.x * constants[4].x + dw.y * constants[4].y;
  c1.y += dw.x * constants[4].z + dw.y * constants[4].w;
  c0 = max(c0, ucl::Init<Type>(0.0)) + min(c0, ucl::Init<Type>(0.0)) * constants[5];
  c1.xy = max(c1.xy, ucl::Init<SType2>(0.0)) + min(c1.xy, ucl::Init<SType2>(0.0)) * constants[6].xy;

  c1.z = max(max(t0.x, t0.y), max(t0.z, t0.w));
  c1.w = max(max(t1.x, t1.y), max(t1.z, t1.w));

  args.dst_0.Write(c0, X, Y, 0);
  args.dst_0.Write(c1, X, Y, 1);

if (X < args.dst_0.Width() + 1) {
  t0 = constants[7];
  t1 = constants[8];

  CONV(t0, c0, 9);
  CONV(t1, c0, 13);
  CONV(t0, c1, 17);
  CONV(t1, c1, 21);

  t0 = max(t0, ucl::Init<Type>(0.0)) + min(t0, ucl::Init<Type>(0.0)) * constants[25];
  t1 = max(t1, ucl::Init<Type>(0.0)) + min(t1, ucl::Init<Type>(0.0)) * constants[26];

  args.dst_1.Write(t0, X, Y, 0);
  args.dst_1.Write(t1, X, Y, 1);
}
}
  )";
  const DataType type = op_def.src_tensors[0].GetDataType();
  absl::StrReplaceAll(
      {{"SType", ToUclDataType(type, 1)}, {"Type", ToUclDataType(type, 4)}},
      &c);
  return c;
}

void UploadWeights(const std::vector<float>& constants, DataType data_type,
                   GPUOperation* op) {
  BufferDescriptor desc;
  desc.element_type = data_type;
  desc.element_size = 4;
  desc.memory_type = MemoryType::kConstant;
  desc.size = SizeOf(data_type) * constants.size();
  desc.data.resize(desc.size);

  if (data_type == DataType::kFloat32) {
    memcpy(desc.data.data(), constants.data(), desc.size);
  } else {
    half* gpu_data_half = reinterpret_cast<half*>(desc.data.data());
    for (int i = 0; i < constants.size(); ++i) {
      gpu_data_half[i] = constants[i];
    }
  }
  op->args_.AddObject("weights",
                      std::make_unique<BufferDescriptor>(std::move(desc)));
}

void CreateFilterDataFromDepthwiseWeights(
    const DepthwiseConvolution2DAttributes& dw_attr, int dst_group,
    int src_layer, std::vector<uint8_t>* result) {
  const auto& weights = GetFloatWeights(dw_attr);
  result->resize(weights.shape.h * weights.shape.w * sizeof(half));
  half* gpu_data = reinterpret_cast<half*>(result->data());
  for (int y = 0; y < weights.shape.h; ++y) {
    for (int x = 0; x < weights.shape.w; ++x) {
      const int f_index = y * weights.shape.w + x;
      const int index = weights.shape.LinearIndex({dst_group, y, x, src_layer});
      gpu_data[f_index] = weights.data[index];
    }
  }
}

}  // namespace

bool IsDW7x7Conv2To6ConcatConv8to8Supported(const GpuInfo& gpu_info) {
  return gpu_info.SupportsExtension("cl_qcom_accelerated_image_ops");
}

GPUOperation CreateDW7x7Conv2To6ConcatConv8to8(
    const OperationDef& definition,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& conv2to6, const PReLUAttributes& prelu0,
    const Convolution2DAttributes& conv8to8, const PReLUAttributes& prelu1) {
  std::vector<float> constants;
  constants.reserve(2);
  for (int i = 0; i < 2; ++i) {
    constants.push_back(dw_attr.bias.data[i]);
  }

  for (int i = 0; i < 6; ++i) {
    constants.push_back(conv2to6.bias.data[i]);
  }
  const auto& conv2to6_weights_data = GetFloatWeights(conv2to6).data;
  for (int i = 0; i < 12; ++i) {
    constants.push_back(conv2to6_weights_data[i]);
  }

  auto alpha0 = std::get_if<Tensor<Linear, DataType::kFloat32>>(&prelu0.alpha);
  for (int i = 0; i < 6; ++i) {
    constants.push_back(alpha0->data[i]);
  }
  constants.push_back(0.0);
  constants.push_back(0.0);

  for (int i = 0; i < 8; ++i) {
    constants.push_back(conv8to8.bias.data[i]);
  }

  const auto& conv8to8_weights = GetFloatWeights(conv8to8);
  for (int s = 0; s < 2; ++s) {
    for (int d = 0; d < 2; ++d) {
      float4 filters[4];
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          const int src_ch = s * 4 + j;
          const int dst_ch = d * 4 + i;
          const int f_index =
              conv8to8_weights.shape.LinearIndex({dst_ch, 0, 0, src_ch});
          filters[i][j] = conv8to8_weights.data[f_index];
        }
      }
      float4 filters_new[4];
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          filters_new[i][j] = filters[j][i];
        }
      }
      for (int i = 0; i < 4; ++i) {
        constants.push_back(filters_new[i].x);
        constants.push_back(filters_new[i].y);
        constants.push_back(filters_new[i].z);
        constants.push_back(filters_new[i].w);
      }
    }
  }

  auto alpha1 = std::get_if<Tensor<Linear, DataType::kFloat32>>(&prelu1.alpha);
  for (int i = 0; i < 8; ++i) {
    constants.push_back(alpha1->data[i]);
  }

  GPUOperation result;
  result.AddSrcTensor("src", definition.src_tensors[0]);
  result.AddDstTensor("dst_0", definition.dst_tensors[0]);
  result.AddDstTensor("dst_1", definition.dst_tensors[1]);
  result.code_ = GenerateConvolutionCode(definition);
  result.tensor_to_grid_ = TensorToGrid::kWBToX_HDToY_ZIs1;

  const OHWI& weights_shape = dw_attr.GetWeightsShape();
  QcomThinFilterDescriptor f0_desc;
  f0_desc.kernel_size_x = weights_shape.w;
  f0_desc.kernel_size_y = weights_shape.h;
  CreateFilterDataFromDepthwiseWeights(dw_attr, 0, 0, &f0_desc.data);
  QcomThinFilterDescriptor f1_desc;
  f1_desc.kernel_size_x = weights_shape.w;
  f1_desc.kernel_size_y = weights_shape.h;
  CreateFilterDataFromDepthwiseWeights(dw_attr, 0, 1, &f1_desc.data);

  result.args_.AddObject(
      "f7x7_0", std::make_unique<QcomThinFilterDescriptor>(std::move(f0_desc)));
  result.args_.AddObject(
      "f7x7_1", std::make_unique<QcomThinFilterDescriptor>(std::move(f1_desc)));
  UploadWeights(constants, definition.src_tensors[0].GetDataType(), &result);
  return result;
}

namespace {

absl::Status TryDW7x7Conv2To6ConcatConv8to8Impl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  if (!IsDW7x7Conv2To6ConcatConv8to8Supported(gpu_info)) {
    return absl::NotFoundError("DW7x7Conv2To6ConcatConv8to8 not suitable.");
  }

  const DW7x7Pattern& p = GetDW7x7Pattern();
  const OperationType first_type = view.OpType(first_op_id);
  PatternOp anchor;
  if (first_type == OperationType::kDepthwiseConvolution) {
    anchor = p.dw;
  } else if (first_type == OperationType::kPooling2D) {
    anchor = p.pooling;
  } else {
    return absl::NotFoundError("DW7x7Conv2To6ConcatConv8to8 not suitable.");
  }

  const std::optional<SubgraphMatch> match =
      p.pattern.Match(view, anchor, first_op_id, is_consumed);
  if (!match.has_value()) {
    return absl::NotFoundError("DW7x7Conv2To6ConcatConv8to8 not suitable.");
  }

  const GraphView::TensorId src_id = *match->Tensor(p.src);
  const GraphView::TensorId dw_out_id = *match->Tensor(p.dw.output);
  const GraphView::TensorId conv1_out_id = *match->Tensor(p.conv1.output);
  const GraphView::TensorId concat_out_id = *match->Tensor(p.concat.output);
  const GraphView::TensorId conv2_out_id = *match->Tensor(p.conv2.output);
  const GraphView::TensorId prelu2_out_id = *match->Tensor(p.prelu2.output);

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src_id)));
  if (model_builder->GetConvPrecision(src_handle.tensor_desc.GetDataType()) !=
          CalculationsPrecision::kF16 ||
      src_handle.tensor_desc.GetStorageType() !=
          TensorStorageType::kSingleTexture2D) {
    return absl::NotFoundError("DW7x7Conv2To6ConcatConv8to8 not suitable.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle out0_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(concat_out_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle out1_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(prelu2_out_id)));

  OperationDef op_def;
  op_def.src_tensors.push_back(src_handle.tensor_desc);
  op_def.dst_tensors.push_back(out0_handle.tensor_desc);
  op_def.dst_tensors.push_back(out1_handle.tensor_desc);

  const auto* dw_attr =
      match->Attr<DepthwiseConvolution2DAttributes>(view, p.dw);
  const auto* conv1_attr = match->Attr<Convolution2DAttributes>(view, p.conv1);
  const auto* prelu1_attr = match->Attr<PReLUAttributes>(view, p.prelu1);
  const auto* conv2_attr = match->Attr<Convolution2DAttributes>(view, p.conv2);
  const auto* prelu2_attr = match->Attr<PReLUAttributes>(view, p.prelu2);

  GPUOperation op = CreateDW7x7Conv2To6ConcatConv8to8(
      op_def, *dw_attr, *conv1_attr, *prelu1_attr, *conv2_attr, *prelu2_attr);
  op.flops_ = GetDepthwiseConvolutionFlops(view.TensorShape(dw_out_id),
                                           dw_attr->GetWeightsShape());
  op.flops_ += GetConvolutionFlops(view.TensorShape(conv1_out_id),
                                   conv1_attr->GetWeightsShape());
  op.flops_ += GetConvolutionFlops(view.TensorShape(conv2_out_id),
                                   conv2_attr->GetWeightsShape());

  model_builder->AddGpuOperation(
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(src_id)},
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(concat_out_id),
          static_cast<GpuModelBuilder::ValueId>(prelu2_out_id)},
      std::make_unique<GPUOperation>(std::move(op)),
      "dw7x7->conv1x1->pooling->conv1x1");

  *matched_ops = match->matched_ops();
  return absl::OkStatus();
}

}  // namespace

absl::Status TryDW7x7Conv2To6ConcatConv8to8(
    const GpuInfo& gpu_info, const GraphFloat32& graph, NodeId first_node_id,
    const std::set<NodeId>& consumed_nodes,
    std::set<NodeId>* new_consumed_nodes, GpuModelBuilder* model_builder) {
  GraphFloat32View view(graph);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryDW7x7Conv2To6ConcatConv8to8Impl(
      gpu_info, view, first_node_id,
      [&](GraphView::OpId op_id) {
        return consumed_nodes.find(static_cast<NodeId>(op_id)) !=
               consumed_nodes.end();
      },
      model_builder, &matched_ops));
  for (const GraphView::OpId op_id : matched_ops) {
    new_consumed_nodes->insert(static_cast<NodeId>(op_id));
  }
  return absl::OkStatus();
}

absl::Status TryDW7x7Conv2To6ConcatConv8to8(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder) {
  IrModelView view(ir_model);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryDW7x7Conv2To6ConcatConv8to8Impl(
      gpu_info, view, first_op_id,
      [&](GraphView::OpId op_id) {
        return consumed_ops.contains(static_cast<ir::IrOpId>(op_id));
      },
      model_builder, &matched_ops));
  for (const GraphView::OpId op_id : matched_ops) {
    new_consumed_ops->insert(static_cast<ir::IrOpId>(op_id));
  }
  return absl::OkStatus();
}

}  // namespace ml_drift
