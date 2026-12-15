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

#include "ml_drift/common/kernels/special/mbconv_fuser_util.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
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
#include "ml_drift/common/task/buffer_desc.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/wave_memory_util.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/tensor_handle.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {

bool IsConv1x1Stride1(const Convolution2DAttributes& conv_attr) {
  const OHWI& w = conv_attr.GetWeightsShape();
  return w.w == 1 && w.h == 1 && conv_attr.dilations == HW(1, 1) &&
         conv_attr.strides == HW(1, 1) &&
         conv_attr.padding.prepended == HW(0, 0) &&
         conv_attr.padding.appended == HW(0, 0) && conv_attr.groups == 1;
}

bool IsFloatConv1x1Stride1(const Convolution2DAttributes& attr) {
  return HoldsFloat32Weights(attr) && IsConv1x1Stride1(attr);
}

void AppendDW3x3WeightsSlice(const Tensor<OHWI, DataType::kFloat32>& dw_w,
                             int slice, std::vector<float>* out) {
  for (int ky = 0; ky < 3; ++ky) {
    for (int kx = 0; kx < 3; ++kx) {
      for (int l = 0; l < 4; ++l) {
        const int ch = slice * 4 + l;
        out->push_back(ch < dw_w.shape.i
                           ? dw_w.data[dw_w.shape.LinearIndex({0, ky, kx, ch})]
                           : 0.0f);
      }
    }
  }
}

MatchedTensor MakeMatchedTensor(const GraphView& view,
                                GraphView::TensorId tid) {
  return MatchedTensor{static_cast<GpuModelBuilder::ValueId>(tid),
                       view.TensorShape(tid)};
}

bool IsExternalInputReady(
    const GraphView& view, GraphView::TensorId tid,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) {
  const std::optional<GraphView::OpId> prod = view.Producer(tid);
  if (!prod.has_value()) {
    return true;
  }
  return is_consumed(*prod) || view.OpType(*prod) == OperationType::kConstant;
}

bool IsNonLeakyRelu(const ReLUAttributes& attr) { return attr.alpha == 0.0f; }

bool IsSupportedMBConvDw(const DepthwiseConvolution2DAttributes& attr) {
  const OHWI& w = attr.GetWeightsShape();
  return HoldsFloat32Weights(attr) && attr.groups == 1 && w.o == 1 &&
         attr.dilations == HW(1, 1) && attr.strides == HW(1, 1) &&
         ((w.w == 3 && w.h == 3) || (w.w == 5 && w.h == 5));
}

struct MBConvPattern {
  SubgraphPattern pattern;
  PatternTensor src;
  PatternTensor extra_skip;
  PatternOp resize;
  PatternOp conv1;
  PatternOp relu1;
  PatternOp dw;
  PatternOp relu2;
  PatternOp conv2;
  PatternOp add_ext;
  PatternOp add_self;
};

MBConvPattern* BuildMBConvPattern(bool has_resize, bool has_self_skip,
                                  bool has_extra_skip) {
  auto* p = new MBConvPattern();
  PatternBuilder b;
  p->src = b.Input("src");
  PatternTensor conv1_in = p->src;
  if (has_resize) {
    p->resize = b.Op("resize", OperationType::kResize, {p->src},
                     MatchAttr<Resize2DAttributes>(
                         [](const Resize2DAttributes&) { return true; }));
    conv1_in = p->resize.output;
  }
  p->conv1 = b.Op("conv1", OperationType::kConvolution2D, {conv1_in},
                  MatchAttr<Convolution2DAttributes>(IsFloatConv1x1Stride1));
  p->relu1 = b.OptionalOp("relu1", OperationType::kRelu, p->conv1.output,
                          MatchAttr<ReLUAttributes>(IsNonLeakyRelu));
  p->dw =
      b.Op("dw", OperationType::kDepthwiseConvolution, {p->relu1.output},
           MatchAttr<DepthwiseConvolution2DAttributes>(IsSupportedMBConvDw));
  p->relu2 = b.OptionalOp("relu2", OperationType::kRelu, p->dw.output,
                          MatchAttr<ReLUAttributes>(IsNonLeakyRelu));
  p->conv2 = b.Op("conv2", OperationType::kConvolution2D, {p->relu2.output},
                  MatchAttr<Convolution2DAttributes>(IsFloatConv1x1Stride1));
  if (has_self_skip) {
    PatternTensor skip_lhs = p->conv2.output;
    if (has_extra_skip) {
      p->extra_skip = b.Input("extra_skip");
      p->add_ext = b.CommutativeOp("add_ext", OperationType::kAdd,
                                   p->conv2.output, p->extra_skip);
      skip_lhs = p->add_ext.output;
    }
    p->add_self =
        b.CommutativeOp("add_self", OperationType::kAdd, skip_lhs, conv1_in);
  }
  b.SetAnchor(has_resize ? p->resize : p->conv1);
  p->pattern = b.Build();
  return p;
}

const MBConvPattern& GetMBConvPattern(bool has_resize, bool has_self_skip,
                                      bool has_extra_skip) {
  if (has_resize) {
    if (has_self_skip && has_extra_skip) {
      static const MBConvPattern* const kP =
          BuildMBConvPattern(true, true, true);
      return *kP;
    }
    if (has_self_skip) {
      static const MBConvPattern* const kP =
          BuildMBConvPattern(true, true, false);
      return *kP;
    }
    static const MBConvPattern* const kP =
        BuildMBConvPattern(true, false, false);
    return *kP;
  }
  if (has_self_skip) {
    static const MBConvPattern* const kP =
        BuildMBConvPattern(false, true, false);
    return *kP;
  }
  static const MBConvPattern* const kP =
      BuildMBConvPattern(false, false, false);
  return *kP;
}

}  // namespace

std::vector<int3> FusedSpatialOp::GetPossibleKernelWorkGroups(
    TuningType tuning_type, const GpuInfo& gpu_info,
    const KernelInfo& kernel_info) const {
  if (tune_work_group_) {
    return GPUOperation::GetPossibleKernelWorkGroups(tuning_type, gpu_info,
                                                     kernel_info);
  }
  return {work_group_size_};
}

int3 FusedSpatialOp::GetGridSize() const {
  if (tune_work_group_) {
    const int gx = DivideRoundUp(dst_[0]->Width(), thread_block_.x);
    const int gy = DivideRoundUp(dst_[0]->Height(), thread_block_.y);
    const int gz = tile_z_ > 0 ? DivideRoundUp(dst_[0]->Slices(), tile_z_) : 1;
    return int3(gx, gy, gz);
  }
  const int workgroups_x = DivideRoundUp(dst_[0]->Width(), tile_size_.x);
  const int workgroups_y = DivideRoundUp(dst_[0]->Height(), tile_size_.y);
  const int workgroups_z =
      tile_z_ > 0 ? DivideRoundUp(dst_[0]->Slices(), tile_z_) : 1;
  return int3(workgroups_x * work_group_size_.x,
              workgroups_y * work_group_size_.y,
              workgroups_z * work_group_size_.z);
}

bool HoldsFloat32Weights(const Convolution2DAttributes& attr) {
  return std::holds_alternative<Tensor<OHWI, DataType::kFloat32>>(attr.weights);
}

bool IsBilinearResize2x(const Resize2DAttributes* resize_attr,
                        const BHWC& src_shape, const BHWC& dst_shape) {
  return resize_attr != nullptr &&
         resize_attr->type == SamplingType::kBilinear &&
         !resize_attr->align_corners && resize_attr->half_pixel_centers &&
         dst_shape.w == src_shape.w * 2 && dst_shape.h == src_shape.h * 2;
}

absl::Status RunGraphViewFuser(const GpuInfo& gpu_info,
                               const GraphFloat32& graph, NodeId first_node_id,
                               const std::set<NodeId>& consumed_nodes,
                               std::set<NodeId>* new_consumed_nodes,
                               GpuModelBuilder* model_builder,
                               GraphViewFuserFn impl) {
  GraphFloat32View view(graph);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(impl(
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

absl::Status RunGraphViewFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder, GraphViewFuserFn impl) {
  IrModelView view(ir_model);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(impl(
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

void CopyFloatsToDataType(DataType data_type, const std::vector<float>& src,
                          std::vector<uint8_t>* dst) {
  dst->resize(SizeOf(data_type) * src.size());
  if (data_type == DataType::kFloat32) {
    const auto* src_bytes = reinterpret_cast<const uint8_t*>(src.data());
    std::copy_n(src_bytes, dst->size(), dst->data());
  } else {
    half* out = reinterpret_cast<half*>(dst->data());
    for (size_t i = 0; i < src.size(); ++i) {
      out[i] = src[i];
    }
  }
}

void AddVec4WeightsBuffer(absl::string_view name, DataType data_type,
                          const std::vector<float>& data,
                          MemoryType memory_type,
                          bool add_max_constant_size_attr, Arguments* args) {
  BufferDescriptor desc;
  desc.element_type = data_type;
  desc.element_size = 4;
  desc.memory_type = memory_type;
  desc.size = SizeOf(data_type) * data.size();
  if (memory_type == MemoryType::kConstant && add_max_constant_size_attr) {
    desc.attributes.push_back(
        absl::StrCat("max_constant_size((", desc.size, "))"));
  }
  CopyFloatsToDataType(data_type, data, &desc.data);
  args->AddObject(std::string(name),
                  std::make_unique<BufferDescriptor>(std::move(desc)));
}

void AddF16GlobalWeightsBuffer(absl::string_view name,
                               const std::vector<float>& data,
                               Arguments* args) {
  AddVec4WeightsBuffer(name, DataType::kFloat16, data, MemoryType::kGlobal,
                       /*add_max_constant_size_attr=*/false, args);
}

std::string AddConstantOrGlobalVec4Buffer(
    absl::string_view name, DataType data_type, const std::vector<float>& data,
    int max_constant_bytes, bool add_max_constant_size_attr, Arguments* args) {
  const size_t bytes = SizeOf(data_type) * data.size();
  const bool use_constant = static_cast<int>(bytes) <= max_constant_bytes;
  AddVec4WeightsBuffer(
      name, data_type, data,
      use_constant ? MemoryType::kConstant : MemoryType::kGlobal,
      add_max_constant_size_attr, args);
  return use_constant ? "__constant" : "__global";
}

void AddWaveMemoryWeightsBuffer(const GpuInfo& gpu_info, absl::string_view name,
                                DataType data_type,
                                const std::vector<float>& data,
                                Arguments* args) {
  BufferDescriptor desc = GetBufferDescForWaveMemoryUpload(gpu_info, data_type);
  desc.size = SizeOf(data_type) * data.size();
  CopyFloatsToDataType(data_type, data, &desc.data);
  args->AddObject(std::string(name),
                  std::make_unique<BufferDescriptor>(std::move(desc)));
}

void AddPaddedBiasTensor(const GpuInfo& gpu_info, absl::string_view name,
                         DataType data_type,
                         const Tensor<Linear, DataType::kFloat32>& bias,
                         int num_channels, Arguments* args) {
  Tensor<Linear, DataType::kFloat32> padded;
  padded.shape = Linear(AlignByN(num_channels, 4));
  padded.data.assign(padded.shape.v, 0.0f);
  const float* bias_data = bias.Data();
  const int bias_n = static_cast<int>(bias.size());
  for (int i = 0; i < std::min(num_channels, bias_n); ++i) {
    padded.data[i] = bias_data[i];
  }
  TensorDescriptor td =
      CreateConstantLinearTensorDescriptor(gpu_info, data_type, padded);
  args->AddObject(std::string(name),
                  std::make_unique<TensorDescriptor>(std::move(td)));
}

void PackWaveMatrixBlock8x16(const Tensor<OHWI, DataType::kFloat32>& w,
                             int base_i, int base_o, std::vector<float>* out) {
  const float* w_data = w.Data();
  for (int i_blk = 0; i_blk < 2; ++i_blk) {
    const int start_i = base_i + i_blk * 4;
    for (int i1 = 0; i1 < 2; ++i1) {
      for (int o1 = 0; o1 < 8; ++o1) {
        for (int i0 = 0; i0 < 2; ++i0) {
          for (int o0 = 0; o0 < 2; ++o0) {
            const int i_ch = start_i + i0 * 2 + i1;
            const int o_ch = base_o + o1 * 2 + o0;
            const float val =
                (o_ch < w.shape.o && i_ch < w.shape.i)
                    ? w_data[w.shape.LinearIndex({o_ch, 0, 0, i_ch})]
                    : 0.0f;
            out->push_back(val);
          }
        }
      }
    }
  }
}

void Pack4x4WeightBlock(const Tensor<OHWI, DataType::kFloat32>& w, int c_in,
                        int c_out, int s, int d, float scale,
                        bool use_img_matmul, float* out16) {
  const float* w_data = w.Data();
  auto get_w = [&](int o_ch, int i_ch) -> float {
    if (o_ch < c_out && i_ch < c_in) {
      return w_data[w.shape.LinearIndex({o_ch, 0, 0, i_ch})] * scale;
    }
    return 0.0f;
  };
  if (use_img_matmul) {
    int idx = 0;
    for (int o1 = 0; o1 < 2; ++o1) {
      for (int i1 = 0; i1 < 2; ++i1) {
        for (int o0 = 0; o0 < 2; ++o0) {
          for (int i0 = 0; i0 < 2; ++i0) {
            out16[idx++] = get_w(d * 4 + o1 * 2 + o0, s * 4 + i1 * 2 + i0);
          }
        }
      }
    }
  } else {
    int idx = 0;
    for (int ci = 0; ci < 4; ++ci) {
      for (int l = 0; l < 4; ++l) {
        out16[idx++] = get_w(d * 4 + l, s * 4 + ci);
      }
    }
  }
}

std::string EmitMatMul4x4PowerVR(absl::string_view acc, absl::string_view src,
                                 absl::string_view w_ptr, int off,
                                 bool use_img_matmul,
                                 absl::string_view indent) {
  if (use_img_matmul) {
    return absl::Substitute(
        R"($0$1.xy = img_matmul_half2_acc_1x2_2x2h($2, (__local half8*)($3 + $4), $1.xy);
$0$1.zw = img_matmul_half2_acc_1x2_2x2h($2, (__local half8*)($3 + $5), $1.zw);
)",
        indent, acc, src, w_ptr, off, off + 2);
  }
  return absl::Substitute(
      "$0$1 += $2[$3] * $4.x + $2[$5] * $4.y + $2[$6] * $4.z + $2[$7] * "
      "$4.w;\n",
      indent, acc, w_ptr, off + 0, src, off + 1, off + 2, off + 3);
}

CompactMBConvWeightsLayout ComputeCompactMBConvLayout(int src_slices, int kw,
                                                      int kh, int dst_slices,
                                                      bool align_stride_4) {
  CompactMBConvWeightsLayout layout;
  layout.c1_off = 2;
  layout.dw_off = layout.c1_off + 4 * src_slices;
  layout.c2_off = layout.dw_off + kw * kh;
  layout.slice_stride = layout.c2_off + 4 * dst_slices;
  if (align_stride_4) {
    layout.slice_stride = AlignByN(layout.slice_stride, 4);
  }
  return layout;
}

std::vector<float> PackCompactMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, float c1_scale,
    const CompactMBConvWeightsLayout& layout) {
  const OHWI& c1_s = c1_attr.GetWeightsShape();
  const OHWI& dw_s = dw_attr.GetWeightsShape();
  const OHWI& c2_s = c2_attr.GetWeightsShape();
  const int c_in = c1_s.i;
  const int c_mid = c1_s.o;
  const int c_out = c2_s.o;
  const int src_slices = DivideRoundUp(c_in, 4);
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int dst_slices = DivideRoundUp(c_out, 4);

  const auto& c1_w = GetFloatWeights(c1_attr);
  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto& c2_w = GetFloatWeights(c2_attr);
  const float* c1_w_data = c1_w.Data();
  const float* dw_w_data = dw_w.Data();
  const float* c2_w_data = c2_w.Data();
  const float* c1_b = c1_attr.bias.Data();
  const int c1_b_n = static_cast<int>(c1_attr.bias.size());
  const float* dw_b = dw_attr.bias.Data();
  const int dw_b_n = static_cast<int>(dw_attr.bias.size());

  std::vector<float> packed(mid_slices * layout.slice_stride * 4, 0.0f);
  for (int ms = 0; ms < mid_slices; ++ms) {
    const int base = ms * layout.slice_stride;
    for (int l = 0; l < 4; ++l) {
      int ch = ms * 4 + l;
      if (ch < c1_b_n) {
        packed[(base + 0) * 4 + l] = c1_b[ch] * c1_scale;
      }
      if (ch < dw_b_n) {
        packed[(base + 1) * 4 + l] = dw_b[ch];
      }
    }
    int off = base + layout.c1_off;
    for (int s = 0; s < src_slices; ++s) {
      for (int ch_i = 0; ch_i < 4; ++ch_i) {
        int in_ch = s * 4 + ch_i;
        for (int l = 0; l < 4; ++l) {
          int mid_ch = ms * 4 + l;
          if (in_ch < c_in && mid_ch < c_mid) {
            packed[off * 4 + l] =
                c1_w_data[c1_s.LinearIndex({mid_ch, 0, 0, in_ch})] * c1_scale;
          }
        }
        off += 1;
      }
    }
    off = base + layout.dw_off;
    for (int ky = 0; ky < dw_s.h; ++ky) {
      for (int kx = 0; kx < dw_s.w; ++kx) {
        for (int l = 0; l < 4; ++l) {
          int mid_ch = ms * 4 + l;
          if (mid_ch < c_mid) {
            packed[off * 4 + l] =
                dw_w_data[dw_s.LinearIndex({0, ky, kx, mid_ch})];
          }
        }
        off += 1;
      }
    }
    off = base + layout.c2_off;
    for (int d = 0; d < dst_slices; ++d) {
      for (int ch_m = 0; ch_m < 4; ++ch_m) {
        int mid_ch = ms * 4 + ch_m;
        for (int l = 0; l < 4; ++l) {
          int out_ch = d * 4 + l;
          if (mid_ch < c_mid && out_ch < c_out) {
            packed[off * 4 + l] =
                c2_w_data[c2_s.LinearIndex({out_ch, 0, 0, mid_ch})];
          }
        }
        off += 1;
      }
    }
  }
  return packed;
}

SequentialMBConvLayout ComputeSequentialMBConvLayout(
    int src_slices, int mid_slices, int kw, int kh, int dst_slices,
    bool align_header_and_c1, bool align_dw_rows, bool pad_dw_kx1_gap) {
  SequentialMBConvLayout l;
  l.header_vec4 = align_header_and_c1 ? AlignByN(dst_slices, 2) : dst_slices;
  l.c1_w_off = align_header_and_c1 ? 2 : 1;
  l.dw_rel_off = l.c1_w_off + 4 * src_slices;
  l.dw_w_off = align_dw_rows ? (l.dw_rel_off + 2) : (l.dw_rel_off + 1);
  l.dw_row_stride = align_dw_rows ? AlignByN(kw, 2) : kw;
  l.c2_rel_off = l.dw_w_off + kh * l.dw_row_stride;
  l.slice_stride = l.c2_rel_off + 4 * dst_slices;
  l.total_vec4 = l.header_vec4 + mid_slices * l.slice_stride;
  l.pad_dw_kx1_gap = pad_dw_kx1_gap;
  return l;
}

std::vector<float> PackSequentialMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes* c2_attr, const SequentialMBConvLayout& l) {
  std::vector<float> packed(l.total_vec4 * 4, 0.0f);
  float* dst = packed.data();
  const OHWI& c1_s = c1_attr.GetWeightsShape();
  const OHWI& dw_s = dw_attr.GetWeightsShape();
  const int c_in = c1_s.i;
  const int c_mid = c1_s.o;
  const int src_slices = DivideRoundUp(c_in, 4);
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int c_out = c2_attr != nullptr ? c2_attr->GetWeightsShape().o : 0;
  const int dst_slices = DivideRoundUp(c_out, 4);

  if (c2_attr != nullptr) {
    const float* c2_b = c2_attr->bias.Data();
    const int c2_b_n = static_cast<int>(c2_attr->bias.size());
    for (int o = 0; o < c_out; ++o) {
      if (o < c2_b_n) {
        dst[o] = c2_b[o];
      }
    }
  }
  const auto& c1_w = GetFloatWeights(c1_attr);
  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto* c2_w = c2_attr != nullptr ? &GetFloatWeights(*c2_attr) : nullptr;
  const float* c1_w_data = c1_w.Data();
  const float* dw_w_data = dw_w.Data();
  const float* c2_w_data = c2_w != nullptr ? c2_w->Data() : nullptr;
  const float* c1_b = c1_attr.bias.Data();
  const int c1_b_n = static_cast<int>(c1_attr.bias.size());
  const float* dw_b = dw_attr.bias.Data();
  const int dw_b_n = static_cast<int>(dw_attr.bias.size());
  const OHWI c2_s =
      c2_attr != nullptr ? c2_attr->GetWeightsShape() : OHWI(0, 0, 0, 0);

  for (int ms = 0; ms < mid_slices; ++ms) {
    const int sb = l.header_vec4 + ms * l.slice_stride;
    for (int lane = 0; lane < 4; ++lane) {
      const int ch = ms * 4 + lane;
      if (ch < c1_b_n) {
        dst[sb * 4 + lane] = c1_b[ch];
      }
    }
    int vec_off = sb + l.c1_w_off;
    for (int s = 0; s < src_slices; ++s) {
      for (int ch_i = 0; ch_i < 4; ++ch_i) {
        const int in_ch = s * 4 + ch_i;
        for (int lane = 0; lane < 4; ++lane) {
          const int mid_ch = ms * 4 + lane;
          if (in_ch < c_in && mid_ch < c_mid) {
            dst[vec_off * 4 + lane] =
                c1_w_data[c1_s.LinearIndex({mid_ch, 0, 0, in_ch})];
          }
        }
        ++vec_off;
      }
    }
    for (int lane = 0; lane < 4; ++lane) {
      const int ch = ms * 4 + lane;
      if (ch < dw_b_n) {
        dst[(sb + l.dw_rel_off) * 4 + lane] = dw_b[ch];
      }
    }
    for (int ky = 0; ky < dw_s.h; ++ky) {
      vec_off = sb + l.dw_w_off + ky * l.dw_row_stride;
      for (int kx = 0; kx < dw_s.w; ++kx) {
        const int kx_slot = (l.pad_dw_kx1_gap && kx >= 1) ? (kx + 1) : kx;
        for (int lane = 0; lane < 4; ++lane) {
          const int mid_ch = ms * 4 + lane;
          if (mid_ch < c_mid) {
            dst[(vec_off + kx_slot) * 4 + lane] =
                dw_w_data[dw_s.LinearIndex({0, ky, kx, mid_ch})];
          }
        }
      }
    }
    if (c2_w_data != nullptr) {
      vec_off = sb + l.c2_rel_off;
      for (int d = 0; d < dst_slices; ++d) {
        for (int ch_m = 0; ch_m < 4; ++ch_m) {
          const int mid_ch = ms * 4 + ch_m;
          for (int lane = 0; lane < 4; ++lane) {
            const int out_ch = d * 4 + lane;
            if (mid_ch < c_mid && out_ch < c_out) {
              dst[vec_off * 4 + lane] =
                  c2_w_data[c2_s.LinearIndex({out_ch, 0, 0, mid_ch})];
            }
          }
          ++vec_off;
        }
      }
    }
  }
  return packed;
}

PowerVRCxtMBConvLayout ComputePowerVRCxtMBConvLayout(int src_slices,
                                                     int mid_slices,
                                                     int dst_slices) {
  PowerVRCxtMBConvLayout l;
  l.header_vec4 = AlignByN(dst_slices, 2);
  l.c1_w_off = 2;
  l.dw_rel_off = l.c1_w_off + 4 * src_slices;
  l.dw_w_off = l.dw_rel_off + 1;
  l.c2_rel_off = AlignByN(l.dw_w_off + 9, 2);
  l.slice_stride = AlignByN(l.c2_rel_off + 4 * dst_slices, 2);
  l.total_vec4 = l.header_vec4 + mid_slices * l.slice_stride;
  return l;
}

std::vector<float> PackPowerVRCxtMBConvWeights(
    const Convolution2DAttributes& c1_attr,
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, bool use_img_matmul,
    const PowerVRCxtMBConvLayout& l) {
  std::vector<float> packed(l.total_vec4 * 4, 0.0f);
  float* dst = packed.data();
  const OHWI& c1_s = c1_attr.GetWeightsShape();
  const OHWI& dw_s = dw_attr.GetWeightsShape();
  const OHWI& c2_s = c2_attr.GetWeightsShape();
  const int c_in = c1_s.i;
  const int c_mid = c1_s.o;
  const int c_out = c2_s.o;
  const int src_slices = DivideRoundUp(c_in, 4);
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int dst_slices = DivideRoundUp(c_out, 4);

  const float* c2_b = c2_attr.bias.Data();
  const int c2_b_n = static_cast<int>(c2_attr.bias.size());
  for (int o = 0; o < c_out; ++o) {
    if (o < c2_b_n) {
      dst[o] = c2_b[o];
    }
  }
  const auto& c1_w = GetFloatWeights(c1_attr);
  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto& c2_w = GetFloatWeights(c2_attr);
  const float* dw_w_data = dw_w.Data();
  const float* c1_b = c1_attr.bias.Data();
  const int c1_b_n = static_cast<int>(c1_attr.bias.size());
  const float* dw_b = dw_attr.bias.Data();
  const int dw_b_n = static_cast<int>(dw_attr.bias.size());
  for (int ms = 0; ms < mid_slices; ++ms) {
    const int base = l.header_vec4 + ms * l.slice_stride;
    for (int lane = 0; lane < 4; ++lane) {
      const int ch = ms * 4 + lane;
      if (ch < c1_b_n) {
        dst[base * 4 + lane] = c1_b[ch];
      }
    }
    for (int s = 0; s < src_slices; ++s) {
      Pack4x4WeightBlock(c1_w, c_in, c_mid, s, ms, 1.0f, use_img_matmul,
                         &dst[(base + l.c1_w_off + s * 4) * 4]);
    }
    for (int lane = 0; lane < 4; ++lane) {
      const int ch = ms * 4 + lane;
      if (ch < dw_b_n) {
        dst[(base + l.dw_rel_off) * 4 + lane] = dw_b[ch];
      }
    }
    for (int ky = 0; ky < 3; ++ky) {
      for (int kx = 0; kx < 3; ++kx) {
        const int off = base + l.dw_w_off + ky * 3 + kx;
        for (int lane = 0; lane < 4; ++lane) {
          const int mid_ch = ms * 4 + lane;
          if (mid_ch < c_mid) {
            dst[off * 4 + lane] =
                dw_w_data[dw_s.LinearIndex({0, ky, kx, mid_ch})];
          }
        }
      }
    }
    for (int d = 0; d < dst_slices; ++d) {
      Pack4x4WeightBlock(c2_w, c_mid, c_out, ms, d, 1.0f, use_img_matmul,
                         &dst[(base + l.c2_rel_off + d * 4) * 4]);
    }
  }
  return packed;
}

void AppendLinearFloats(const Tensor<Linear, DataType::kFloat32>& t, int count,
                        std::vector<float>* out) {
  const int n = static_cast<int>(t.data.size());
  for (int i = 0; i < count; ++i) {
    out->push_back(i < n ? t.data[i] : 0.0f);
  }
}

void AppendDWSlice(const DepthwiseConvolution2DAttributes& dw_attr, int slice,
                   std::vector<float>* out) {
  const auto& dw_w = GetFloatWeights(dw_attr);
  const int bias_n = static_cast<int>(dw_attr.bias.data.size());
  for (int l = 0; l < 4; ++l) {
    const int ch = slice * 4 + l;
    out->push_back(ch < bias_n ? dw_attr.bias.data[ch] : 0.0f);
  }
  AppendDW3x3WeightsSlice(dw_w, slice, out);
}

std::string EmitConv4(absl::string_view acc, absl::string_view src,
                      absl::string_view w_name, int base,
                      absl::string_view indent) {
  return absl::Substitute(
      "$0$1 += $2.x * $3[$4] + $2.y * $3[$5] + $2.z * $3[$6] + $2.w * "
      "$3[$7];\n",
      indent, acc, src, w_name, base + 0, base + 1, base + 2, base + 3);
}

void EmitMaliInt4MultiPixelConv1(int c_in, int src_slices, int c1_w_off,
                                 absl::Span<const std::string> mv_names,
                                 absl::Span<const std::string> in_prefixes,
                                 absl::string_view indent, std::string* code) {
  static constexpr const char* kComps[4] = {".x", ".y", ".z", ".w"};
  for (int s = 0; s < src_slices; ++s) {
    const std::string ss = std::to_string(s);
    const int off = c1_w_off + s * 4;
    for (int pair = 0; pair < 2; ++pair) {
      const int ch0 = pair * 2;
      const int ch1 = pair * 2 + 1;
      if (s * 4 + ch0 >= c_in) continue;
      absl::SubstituteAndAppend(code, "$0{\n", indent);
      if (s * 4 + ch1 < c_in) {
        absl::SubstituteAndAppend(
            code, R"($0  int4 w01 = ((__global const int4*)(w + $1))[0];
$0  half4 wc0 = as_half4(w01.xy);
)",
            indent, off + ch0);
        for (size_t i = 0; i < mv_names.size(); ++i) {
          absl::SubstituteAndAppend(code, "$0  $1 = fma(wc0, $2$3$4, $1);\n",
                                    indent, mv_names[i], in_prefixes[i], ss,
                                    kComps[ch0]);
        }
        absl::SubstituteAndAppend(code, "$0  half4 wc1 = as_half4(w01.zw);\n",
                                  indent);
        for (size_t i = 0; i < mv_names.size(); ++i) {
          absl::SubstituteAndAppend(code, "$0  $1 = fma(wc1, $2$3$4, $1);\n",
                                    indent, mv_names[i], in_prefixes[i], ss,
                                    kComps[ch1]);
        }
      } else {
        absl::SubstituteAndAppend(code, "$0  half4 wc = w[$1];\n", indent,
                                  off + ch0);
        for (size_t i = 0; i < mv_names.size(); ++i) {
          absl::SubstituteAndAppend(code, "$0  $1 = fma(wc, $2$3$4, $1);\n",
                                    indent, mv_names[i], in_prefixes[i], ss,
                                    kComps[ch0]);
        }
      }
      absl::SubstituteAndAppend(code, "$0}\n", indent);
    }
  }
}

void EmitMaliInt4SinglePixelConv1(int c_in, int src_slices, int c1_w_off,
                                  absl::string_view mv_name,
                                  absl::string_view in_prefix,
                                  absl::string_view indent, std::string* code) {
  static constexpr const char* kComps[4] = {".x", ".y", ".z", ".w"};
  for (int s = 0; s < src_slices; ++s) {
    const std::string ss = std::to_string(s);
    const int off = c1_w_off + s * 4;
    for (int pair = 0; pair < 2; ++pair) {
      const int ch0 = pair * 2;
      const int ch1 = pair * 2 + 1;
      if (s * 4 + ch0 >= c_in) continue;
      if (s * 4 + ch1 < c_in) {
        absl::SubstituteAndAppend(code, R"($0{
$0  int4 w01 = ((__global const int4*)(w + $1))[0];
$0  $2 = fma(as_half4(w01.xy), $3$4$5, $2);
$0  $2 = fma(as_half4(w01.zw), $3$4$6, $2);
$0}
)",
                                  indent, off + ch0, mv_name, in_prefix, ss,
                                  kComps[ch0], kComps[ch1]);
      } else {
        absl::SubstituteAndAppend(code, "$0$1 = fma(w[$2], $3$4$5, $1);\n",
                                  indent, mv_name, off + ch0, in_prefix, ss,
                                  kComps[ch0]);
      }
    }
  }
}

void EmitMaliScalarW4Conv1(int c_in, int src_slices, int c1_w_off,
                           absl::Span<const std::string> mv_names,
                           absl::Span<const std::string> in_prefixes,
                           absl::string_view indent, std::string* code) {
  for (int s = 0; s < src_slices; ++s) {
    const std::string ss = std::to_string(s);
    const int off = c1_w_off + s * 4;
    absl::SubstituteAndAppend(code, "$0{\n", indent);
    if (s * 4 + 0 < c_in) {
      absl::SubstituteAndAppend(code, "$0  half4 w0 = w[$1];\n", indent,
                                off + 0);
    }
    if (s * 4 + 1 < c_in) {
      absl::SubstituteAndAppend(code, "$0  half4 w1 = w[$1];\n", indent,
                                off + 1);
    }
    if (s * 4 + 2 < c_in) {
      absl::SubstituteAndAppend(code, "$0  half4 w2 = w[$1];\n", indent,
                                off + 2);
    }
    if (s * 4 + 3 < c_in) {
      absl::SubstituteAndAppend(code, "$0  half4 w3 = w[$1];\n", indent,
                                off + 3);
    }
    for (size_t i = 0; i < mv_names.size(); ++i) {
      const std::string iv = absl::StrCat(in_prefixes[i], ss);
      if (s * 4 + 0 < c_in) {
        absl::SubstituteAndAppend(code, "$0  $1 += $2.x * w0;\n", indent,
                                  mv_names[i], iv);
      }
      if (s * 4 + 1 < c_in) {
        absl::SubstituteAndAppend(code, "$0  $1 += $2.y * w1;\n", indent,
                                  mv_names[i], iv);
      }
      if (s * 4 + 2 < c_in) {
        absl::SubstituteAndAppend(code, "$0  $1 += $2.z * w2;\n", indent,
                                  mv_names[i], iv);
      }
      if (s * 4 + 3 < c_in) {
        absl::SubstituteAndAppend(code, "$0  $1 += $2.w * w3;\n", indent,
                                  mv_names[i], iv);
      }
    }
    absl::SubstituteAndAppend(code, "$0}\n", indent);
  }
}

std::vector<float> PackWaveDWConv1x1Weights(
    const DepthwiseConvolution2DAttributes& dw_attr,
    const Convolution2DAttributes& c2_attr, int s_out, int wave_cache_size) {
  const OHWI& dw_s = dw_attr.GetWeightsShape();
  const OHWI& c2_s = c2_attr.GetWeightsShape();
  const int c_mid = dw_s.i;
  const int c_out = c2_s.o;
  const int mid_slices = DivideRoundUp(c_mid, 4);
  const int dst_slices = DivideRoundUp(c_out, 4);
  const int grid_z = DivideRoundUp(dst_slices, s_out);
  const auto& dw_w = GetFloatWeights(dw_attr);
  const auto& c2_w = GetFloatWeights(c2_attr);

  std::vector<float> packed(grid_z * mid_slices * wave_cache_size * 4, 0.0f);
  for (int zg = 0; zg < grid_z; ++zg) {
    for (int ms = 0; ms < mid_slices; ++ms) {
      int base = (zg * mid_slices + ms) * wave_cache_size;
      for (int l = 0; l < 4; ++l) {
        int ch = ms * 4 + l;
        if (ch < dw_attr.bias.shape.v) {
          packed[base * 4 + l] = dw_attr.bias.data[ch];
        }
      }
      int off = base + 1;
      for (int ky = 0; ky < dw_s.h; ++ky) {
        for (int kx = 0; kx < dw_s.w; ++kx) {
          for (int l = 0; l < 4; ++l) {
            int ch = ms * 4 + l;
            if (ch < c_mid) {
              packed[off * 4 + l] =
                  dw_w.data[dw_s.LinearIndex({0, ky, kx, ch})];
            }
          }
          off += 1;
        }
      }
      for (int ds = 0; ds < s_out; ++ds) {
        int d = zg * s_out + ds;
        for (int ch_m = 0; ch_m < 4; ++ch_m) {
          int mid_ch = ms * 4 + ch_m;
          for (int l = 0; l < 4; ++l) {
            int out_ch = d * 4 + l;
            if (mid_ch < c_mid && out_ch < c_out) {
              packed[off * 4 + l] =
                  c2_w.data[c2_s.LinearIndex({out_ch, 0, 0, mid_ch})];
            }
          }
          off += 1;
        }
      }
    }
  }
  return packed;
}

void RegisterActivationArgs(const ReLUAttributes* relu_attr,
                            absl::string_view prefix, DataType data_type,
                            Arguments* args) {
  if (relu_attr == nullptr) return;
  args->AddFloat(absl::StrCat(prefix, "_min"), relu_attr->activation_min,
                 data_type);
  if (relu_attr->activation_max != 0.0f) {
    args->AddFloat(absl::StrCat(prefix, "_max"), relu_attr->activation_max,
                   data_type);
  }
}

std::string EmitActivation(const GpuInfo& gpu_info,
                           const ReLUAttributes* relu_attr,
                           absl::string_view var_name, absl::string_view prefix,
                           ActivationStyle style, absl::string_view indent) {
  if (relu_attr == nullptr) return "";
  if (style == ActivationStyle::kHalf4MaliFastZero && gpu_info.IsMali() &&
      gpu_info.IsApiOpenCl() &&
      (gpu_info.mali_info.IsValhallGen3() ||
       gpu_info.mali_info.IsValhallGen4() || IsMaliV5(gpu_info)) &&
      relu_attr->activation_min == 0.0f) {
    if (relu_attr->activation_max == 0.0f) {
      return absl::Substitute("$0$1 = max($1, (half4)(0.0f));\n", indent,
                              var_name);
    }
    if (relu_attr->activation_max == 6.0f) {
      return absl::Substitute(
          "$0$1 = min(max($1, (half4)(0.0f)), (half4)(6.0f));\n", indent,
          var_name);
    }
    return absl::Substitute(
        "$0$1 = min(max($1, (half4)(0.0f)), (half4)(args.$2_max));\n", indent,
        var_name, prefix);
  }
  absl::string_view open_cast = "(Type)(";
  if (style == ActivationStyle::kUclInit) {
    open_cast = "ucl::Init<Type>(";
  } else if (style == ActivationStyle::kHalf4 ||
             style == ActivationStyle::kHalf4MaliFastZero) {
    open_cast = "(half4)(";
  }
  if (relu_attr->activation_max != 0.0f) {
    return absl::Substitute(
        "$0$1 = clamp($1, $2args.$3_min), $2args.$3_max));\n", indent, var_name,
        open_cast, prefix);
  }
  return absl::Substitute("$0$1 = max($1, $2args.$3_min));\n", indent, var_name,
                          open_cast, prefix);
}

std::string FinalizeCodeTypeAliases(const std::string& code,
                                    DataType data_type) {
  const std::string vec4_t = ToUclDataType(data_type, 4);
  const std::string scal_t = ToUclDataType(data_type, 1);
  return absl::StrReplaceAll(
      code, {{"Type", vec4_t}, {"SType", scal_t}, {"Scalar", scal_t}});
}

bool CanPreScaleConv1Weights(const GpuInfo& gpu_info,
                             const Convolution2DAttributes& conv1_attr) {
  const auto* w_f32 =
      std::get_if<Tensor<OHWI, DataType::kFloat32>>(&conv1_attr.weights);
  if (w_f32 == nullptr) {
    return false;
  }
  WeightsManager weights_manager;
  return !weights_manager.ShouldOffloadPreparationToGPU(
      gpu_info, w_f32->shape, WeightsManager::TargetWeightsType::kStandard);
}

HalfResScaledConvResult EmitHalfResScaledConv1(
    const TensorHandle& src_handle, const Convolution2DAttributes& conv1_attr,
    GpuModelBuilder* model_builder) {
  if (!CanPreScaleConv1Weights(model_builder->gpu_info(), conv1_attr)) {
    return {model_builder->Convolution(src_handle, conv1_attr),
            /*pre_scaled_16=*/false};
  }
  Convolution2DAttributes scaled_conv1_attr = conv1_attr;
  auto* w_f32 =
      std::get_if<Tensor<OHWI, DataType::kFloat32>>(&scaled_conv1_attr.weights);
  if (w_f32 != nullptr) {
    const float* src_w = w_f32->Data();
    const size_t w_size = w_f32->size();
    std::vector<float> scaled_w(w_size);
    for (size_t i = 0; i < w_size; ++i) {
      scaled_w[i] = src_w[i] * 0.0625f;
    }
    w_f32->data = std::move(scaled_w);
    w_f32->spanned_data = {};
    w_f32->id = -1;

    const float* src_b = scaled_conv1_attr.bias.Data();
    const size_t b_size = scaled_conv1_attr.bias.size();
    std::vector<float> scaled_b(b_size);
    for (size_t i = 0; i < b_size; ++i) {
      scaled_b[i] = src_b[i] * 0.0625f;
    }
    scaled_conv1_attr.bias.data = std::move(scaled_b);
    scaled_conv1_attr.bias.spanned_data = {};
    scaled_conv1_attr.bias.id = -1;
    return {model_builder->Convolution(src_handle, scaled_conv1_attr),
            /*pre_scaled_16=*/true};
  }
  return {model_builder->Convolution(src_handle, conv1_attr),
          /*pre_scaled_16=*/false};
}

absl::Status MatchMBConv(const GraphView& view, GraphView::OpId first_op_id,
                         absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
                         bool allow_extra_skip, MatchedMBConv* out) {
  *out = MatchedMBConv{};
  const OperationType first_type = view.OpType(first_op_id);
  const bool is_resize = (first_type == OperationType::kResize);
  if (!is_resize && first_type != OperationType::kConvolution2D) {
    return absl::NotFoundError("MBConv not start.");
  }

  auto try_variant = [&](bool has_self_skip, bool has_extra_skip) -> bool {
    const MBConvPattern& p =
        GetMBConvPattern(is_resize, has_self_skip, has_extra_skip);
    const std::optional<SubgraphMatch> match = p.pattern.Match(
        view, is_resize ? p.resize : p.conv1, first_op_id, is_consumed);
    if (!match.has_value()) {
      return false;
    }

    const GraphView::TensorId src_tid = *match->Tensor(p.src);
    const GraphView::TensorId conv1_in_tid =
        is_resize ? *match->Tensor(p.resize.output) : src_tid;
    const GraphView::TensorId conv2_out_tid = *match->Tensor(p.conv2.output);
    const BHWC conv1_in_shape = view.TensorShape(conv1_in_tid);
    const BHWC conv2_out_shape = view.TensorShape(conv2_out_tid);
    if (has_self_skip && conv1_in_shape != conv2_out_shape) {
      return false;
    }

    std::optional<MatchedTensor> extra_skip;
    if (has_extra_skip) {
      const GraphView::TensorId ext_tid = *match->Tensor(p.extra_skip);
      if (!IsExternalInputReady(view, ext_tid, is_consumed) ||
          view.TensorShape(ext_tid) != conv2_out_shape) {
        return false;
      }
      extra_skip = MakeMatchedTensor(view, ext_tid);
    }

    const auto* conv1_attr =
        match->Attr<Convolution2DAttributes>(view, p.conv1);
    const auto* dw_attr =
        match->Attr<DepthwiseConvolution2DAttributes>(view, p.dw);
    const auto* conv2_attr =
        match->Attr<Convolution2DAttributes>(view, p.conv2);
    const OHWI& c1_w = conv1_attr->GetWeightsShape();
    const OHWI& dw_w = dw_attr->GetWeightsShape();
    const OHWI& c2_w = conv2_attr->GetWeightsShape();
    const GraphView::TensorId final_tid =
        has_self_skip ? *match->Tensor(p.add_self.output) : conv2_out_tid;
    const BHWC final_shape = view.TensorShape(final_tid);
    if (c1_w.o != dw_w.i || c1_w.o != c2_w.i || c1_w.o % 4 != 0 ||
        conv1_in_shape.b != 1 || final_shape.b != 1) {
      return false;
    }

    out->matched_ops = match->matched_ops();
    const GraphView::OpId conv2_id = *match->Op(p.conv2);
    out->conv2_match_index = static_cast<size_t>(
        std::find(out->matched_ops.begin(), out->matched_ops.end(), conv2_id) -
        out->matched_ops.begin());
    out->resize_attr =
        is_resize ? match->Attr<Resize2DAttributes>(view, p.resize) : nullptr;
    out->conv1_attr = conv1_attr;
    out->relu1_attr = match->Attr<ReLUAttributes>(view, p.relu1);
    out->dw_attr = dw_attr;
    out->relu2_attr = match->Attr<ReLUAttributes>(view, p.relu2);
    out->conv2_attr = conv2_attr;
    out->external_input = MakeMatchedTensor(view, src_tid);
    out->conv1_input = MakeMatchedTensor(view, conv1_in_tid);
    out->dw_input = MakeMatchedTensor(view, *match->Tensor(p.relu1.output));
    out->dw_output = MakeMatchedTensor(view, *match->Tensor(p.dw.output));
    out->conv2_input = MakeMatchedTensor(view, *match->Tensor(p.relu2.output));
    out->conv2_output = MakeMatchedTensor(view, conv2_out_tid);
    out->final_output = MakeMatchedTensor(view, final_tid);
    out->extra_skip_input = extra_skip;
    out->has_self_skip = has_self_skip;
    return true;
  };

  if (try_variant(/*has_self_skip=*/true, /*has_extra_skip=*/false)) {
    return absl::OkStatus();
  }
  if (is_resize && allow_extra_skip &&
      try_variant(/*has_self_skip=*/true, /*has_extra_skip=*/true)) {
    return absl::OkStatus();
  }
  if (try_variant(/*has_self_skip=*/false, /*has_extra_skip=*/false)) {
    return absl::OkStatus();
  }
  return absl::NotFoundError("MBConv pattern mismatch.");
}

}  // namespace ml_drift
