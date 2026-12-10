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

#include "ml_drift/common/kernels/special/concat_conv.h"

#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/flops_util.h"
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
#include "ml_drift/common/task/compiler_options.h"
#include "ml_drift/common/task/gpu_object_desc.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/task/tuning_type.h"
#include "ml_drift/common/task/work_group_picking.h"
#include "ml_drift/common/tensor.h"
#include "ml_drift/common/types.h"
#include "ml_drift/common/util.h"

namespace ml_drift {
namespace {
std::string GetCode(const int2& block_size, DataType type, bool dummy_checks) {
  std::string c;
  c += "  MAIN_FUNCTION($0) {\n";
  c += "  int X = ucl::GetGlobalId<0>() * " + std::to_string(block_size.x) +
       ";\n";
  c += "  int Y = ucl::GetGlobalId<1>() * " + std::to_string(block_size.y) +
       ";\n";
  for (int by = 0; by < block_size.y; ++by) {
    for (int bx = 0; bx < block_size.x; ++bx) {
      c += "  Type r_x" + std::to_string(bx) + "_y" + std::to_string(by) +
           " = ucl::Init<Type>(0.0f);\n";
    }
  }
  c += "  int src_x, src_y;\n";
  for (int bx = 0; bx < block_size.x + 2; ++bx) {
    c += "  Type src" + std::to_string(bx) + ";\n";
  }
  for (int by = 0; by < block_size.y + 2; ++by) {
    c += "  src_y = Y - 1 + " + std::to_string(by) + ";\n";
    if (dummy_checks) {
      c += "  if (src_y >= " + std::to_string(by - 10) + ") {\n";
    }
    for (int bx = 0; bx < block_size.x + 2; ++bx) {
      c += "  src_x = X - 1 + " + std::to_string(bx) + ";\n";
      c += "  src" + std::to_string(bx) +
           ".x = args.src_tensor0.Read(src_x, src_y, 0).x;\n";
      c += "  src" + std::to_string(bx) +
           ".y = args.src_tensor1.Read(src_x, src_y, 0).x;\n";
      c += "  src" + std::to_string(bx) +
           ".z = args.src_tensor2.Read(src_x, src_y, 0).x;\n";
    }
    for (int bx = 0; bx < block_size.x; ++bx) {
      for (int ky = 0; ky < 3; ++ky) {
        int dst_idy = by - ky;
        if (dst_idy < 0 || dst_idy >= block_size.y) {
          continue;
        }
        for (int kx = 0; kx < 3; ++kx) {
          const std::string rname =
              "r_x" + std::to_string(bx) + "_y" + std::to_string(dst_idy);
          const std::string sname = "src" + std::to_string(bx + kx);
          const int w_id = ky * 3 + kx;
          c += "  " + rname + " += " + sname + ".x * args.weights.Read(" +
               std::to_string(w_id * 3 + 0) + ");\n";
          c += "  " + rname + " += " + sname + ".y * args.weights.Read(" +
               std::to_string(w_id * 3 + 1) + ");\n";
          c += "  " + rname + " += " + sname + ".z * args.weights.Read(" +
               std::to_string(w_id * 3 + 2) + ");\n";
        }
      }
    }
    if (dummy_checks) {
      c += "  }\n";
    }
  }
  c += "  Type bias_val = args.bias.Read(0);\n";
  for (int by = 0; by < block_size.y; ++by) {
    for (int bx = 0; bx < block_size.x; ++bx) {
      const std::string rname =
          "r_x" + std::to_string(bx) + "_y" + std::to_string(by);
      const std::string xname = "X + " + std::to_string(bx);
      const std::string yname = "Y + " + std::to_string(by);
      c += "  if (" + xname + " < args.dst_tensor.Width() && " + yname +
           " < args.dst_tensor.Height()) {\n";
      c += "    " + rname + " += bias_val;\n";
      c += "    args.dst_tensor.Write(" + rname + ", " + xname + ", " + yname +
           ", 0);\n";
      c += "  }\n";
    }
  }
  c += "}\n";
  return absl::StrReplaceAll(c, {{"Type", ToUclDataType(type, 4)}});
}

void AddConstantsGpuBuffer(const GpuInfo& gpu_info, DataType data_type,
                           const std::vector<float>& weights, Arguments* args) {
  BufferDescriptor desc;
  desc.element_type = data_type;
  desc.element_size = 4;
  desc.memory_type = gpu_info.IsMali() || gpu_info.IsBroadcom() ||
                             gpu_info.IsLlvmPipe() || gpu_info.IsAMD()
                         ? MemoryType::kGlobal
                         : MemoryType::kConstant;
  desc.size = SizeOf(data_type) * weights.size();
  desc.data.resize(desc.size);

  if (data_type == DataType::kFloat32) {
    memcpy(desc.data.data(), weights.data(), desc.size);
  } else {
    half* gpu_data_half = reinterpret_cast<half*>(desc.data.data());
    for (int i = 0; i < weights.size(); ++i) {
      gpu_data_half[i] = weights[i];
    }
  }
  args->AddObject("weights",
                  std::make_unique<BufferDescriptor>(std::move(desc)));
}

bool IsSupportedConcat(const GraphView& view, GraphView::OpId op_id) {
  const auto* attr = view.Attr<ConcatAttributes>(op_id);
  if (attr == nullptr || attr->axis != Axis::kChannels) {
    return false;
  }
  const std::vector<GraphView::TensorId> inputs = view.OpInputs(op_id);
  return inputs.size() == 3 && view.TensorShape(inputs[0]).c == 1 &&
         view.TensorShape(inputs[1]).c == 1 &&
         view.TensorShape(inputs[2]).c == 1;
}

bool IsSupportedConv(const Convolution2DAttributes& attr) {
  return attr.groups == 1 && attr.GetWeightsShape() == OHWI(4, 3, 3, 3) &&
         attr.strides == HW(1, 1) && attr.dilations == HW(1, 1) &&
         attr.padding.prepended == HW(1, 1) &&
         attr.padding.appended == HW(1, 1);
}

struct ConcatConvPattern {
  SubgraphPattern pattern;
  PatternTensor src0;
  PatternTensor src1;
  PatternTensor src2;
  PatternOp concat;
  PatternOp conv;
};

const ConcatConvPattern& GetConcatConvPattern() {
  static const ConcatConvPattern* const kInstance = []() {
    auto* p = new ConcatConvPattern();
    PatternBuilder b;
    p->src0 = b.Input("src0");
    p->src1 = b.Input("src1");
    p->src2 = b.Input("src2");
    p->concat = b.Op("concat", OperationType::kConcat,
                     {p->src0, p->src1, p->src2}, IsSupportedConcat);
    p->conv = b.Op("conv", OperationType::kConvolution2D, {p->concat.output},
                   MatchAttr<Convolution2DAttributes>(IsSupportedConv));
    b.SetAnchor(p->concat);
    p->pattern = b.Build();
    return p;
  }();
  return *kInstance;
}

}  // namespace

class ConcatConv : public GPUOperation {
 public:
  explicit ConcatConv(int2 block_size) : block_size_(block_size) {}
  std::vector<int3> GetPossibleKernelWorkGroups(
      TuningType tuning_type, const GpuInfo& gpu_info,
      const KernelInfo& kernel_info) const override {
    return GetPossibleWorkGroups(tuning_type, gpu_info, kernel_info,
                                 grid_size_);
  }
  int3 GetGridSize() const override {
    int grid_x = DivideRoundUp(dst_[0]->Width(), block_size_.x);
    int grid_y = DivideRoundUp(dst_[0]->Height(), block_size_.y);
    return int3(grid_x, grid_y, 1);
  }

  // Move only
  ConcatConv(ConcatConv&& kernel) = default;
  ConcatConv& operator=(ConcatConv&& kernel) = default;
  ConcatConv(const ConcatConv&) = delete;
  ConcatConv& operator=(const ConcatConv&) = delete;

 private:
  int2 block_size_;
};

bool IsConcatConvRecommended(const GpuInfo& gpu_info) {
  const bool is_apple_recommended = gpu_info.IsApple();
  const bool is_adreno_recommended =
      gpu_info.IsAdreno() &&
      gpu_info.adreno_info.generation >= AdrenoInfo::Generation::kGen6;
  const bool is_amd_recommended = gpu_info.IsAMD();
  const bool is_mali_recommended =
      gpu_info.IsMali() &&
      gpu_info.mali_info.generation >= MaliInfo::Gen::kValhallV2;
  const bool is_powervr_recommended = gpu_info.IsPowerVR();
  return is_apple_recommended || is_adreno_recommended || is_amd_recommended ||
         is_mali_recommended || is_powervr_recommended;
}

namespace {

absl::Status TryConcatConvImpl(
    const GpuInfo& gpu_info, const GraphView& view, GraphView::OpId first_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed,
    GpuModelBuilder* model_builder, std::vector<GraphView::OpId>* matched_ops) {
  if (!IsConcatConvRecommended(gpu_info)) {
    return absl::NotFoundError("ConcatConv not suitable.");
  }

  const ConcatConvPattern& p = GetConcatConvPattern();
  const std::optional<SubgraphMatch> match =
      p.pattern.Match(view, p.concat, first_op_id, is_consumed);
  if (!match.has_value()) {
    return absl::NotFoundError("ConcatConv not suitable.");
  }

  const GraphView::TensorId src0_id = *match->Tensor(p.src0);
  const GraphView::TensorId src1_id = *match->Tensor(p.src1);
  const GraphView::TensorId src2_id = *match->Tensor(p.src2);
  const GraphView::TensorId conv_out_id = *match->Tensor(p.conv.output);
  const GraphView::OpId concat_id = *match->Op(p.concat);
  const GraphView::OpId conv_id = *match->Op(p.conv);

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src0_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src0_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src1_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src1_id)));
  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle src2_handle,
      model_builder->GetTensor(static_cast<GpuModelBuilder::ValueId>(src2_id)));
  const auto& src0_td = src0_handle.tensor_desc;
  const auto& src1_td = src1_handle.tensor_desc;
  const auto& src2_td = src2_handle.tensor_desc;
  if (!src0_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src0_td.SupportsZeroClamp(Axis::kHeight, gpu_info) ||
      !src1_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src1_td.SupportsZeroClamp(Axis::kHeight, gpu_info) ||
      !src2_td.SupportsZeroClamp(Axis::kWidth, gpu_info) ||
      !src2_td.SupportsZeroClamp(Axis::kHeight, gpu_info)) {
    return absl::NotFoundError("ConcatConv not suitable.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const GpuModelBuilder::TensorHandle dst_handle,
      model_builder->GetTensor(
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)));

  OperationDef op_def;
  op_def.src_tensors.push_back(src0_td);
  op_def.src_tensors.push_back(src1_td);
  op_def.src_tensors.push_back(src2_td);
  op_def.dst_tensors.push_back(dst_handle.tensor_desc);

  const auto* conv_attr = match->Attr<Convolution2DAttributes>(view, p.conv);
  const auto& conv_weights = GetFloatWeights(*conv_attr);

  const DataType data_type = op_def.src_tensors[0].GetDataType();
  const int2 block_size = int2(2, 2);
  ConcatConv operation(block_size);
  std::vector<float> weights_reordered(4 * 3 * 3 * 3);
  for (int i = 0; i < 3; ++i) {
    for (int ky = 0; ky < 3; ++ky) {
      for (int kx = 0; kx < 3; ++kx) {
        for (int o = 0; o < 4; ++o) {
          int w_index = conv_weights.shape.LinearIndex({o, ky, kx, i});
          float w_val = conv_weights.data[w_index];
          weights_reordered[((ky * 3 + kx) * 3 + i) * 4 + o] = w_val;
        }
      }
    }
  }
  AddConstantsGpuBuffer(gpu_info, data_type, weights_reordered,
                        &operation.args_);
  TensorDescriptor bias_tensor_desc = CreateConstantLinearTensorDescriptor(
      gpu_info, data_type, conv_attr->bias);
  operation.args_.AddObject(
      "bias", std::make_unique<TensorDescriptor>(std::move(bias_tensor_desc)));
  operation.AddSrcTensor("src_tensor0", op_def.src_tensors[0]);
  operation.AddSrcTensor("src_tensor1", op_def.src_tensors[1]);
  operation.AddSrcTensor("src_tensor2", op_def.src_tensors[2]);
  operation.AddDstTensor("dst_tensor", op_def.dst_tensors[0]);
  // on some devices we need to add dummy checks for better performance.
  const bool dummy_checks = gpu_info.IsMali();
  operation.code_ = GetCode(block_size, data_type, dummy_checks);
  operation.flops_ =
      GetConvolutionFlops(view.TensorShape(conv_out_id), conv_weights.shape);
  if (gpu_info.IsMali() || gpu_info.IsPowerVR()) {
    operation.compiler_options_.push_back(CompilerOptions::kClFastRelaxedMath);
  }
  const std::string op_name =
      absl::StrCat("convolution_2d (+ concat input) ", concat_id, " ", conv_id);
  model_builder->AddGpuOperation(
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(src0_id),
          static_cast<GpuModelBuilder::ValueId>(src1_id),
          static_cast<GpuModelBuilder::ValueId>(src2_id)},
      std::vector<GpuModelBuilder::ValueId>{
          static_cast<GpuModelBuilder::ValueId>(conv_out_id)},
      std::make_unique<ConcatConv>(std::move(operation)), op_name);

  *matched_ops = match->matched_ops();
  return absl::OkStatus();
}

}  // namespace

absl::Status TryConcatConv(const GpuInfo& gpu_info, const GraphFloat32& graph,
                           NodeId first_node_id,
                           const std::set<NodeId>& consumed_nodes,
                           std::set<NodeId>* new_consumed_nodes,
                           GpuModelBuilder* model_builder) {
  GraphFloat32View view(graph);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryConcatConvImpl(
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

absl::Status TryConcatConv(const GpuInfo& gpu_info, const ir::IrModel& ir_model,
                           ir::IrOpId first_op_id,
                           const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
                           absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
                           GpuModelBuilder* model_builder) {
  IrModelView view(ir_model);
  std::vector<GraphView::OpId> matched_ops;
  ABSL_RETURN_IF_ERROR(TryConcatConvImpl(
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
