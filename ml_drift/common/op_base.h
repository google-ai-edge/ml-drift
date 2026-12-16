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

#ifndef ML_DRIFT_COMMON_OP_BASE_H_
#define ML_DRIFT_COMMON_OP_BASE_H_

#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "ml_drift/common/demangle.h"
#include "ml_drift/common/op_attrs.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/tensor_handle.h"

namespace ml_drift {

class GpuModelBuilder;

template <typename Derived>
class OpBase;

// Non-templated base interface used by OpRegistry and GpuModelBuilder.
class OpBaseImpl {
 public:
  virtual ~OpBaseImpl() = default;

  virtual absl::Status InvokeBuild(
      GpuModelBuilder& graph, const std::vector<TensorHandle>& inputs,
      const OpAttrs& raw_attrs, std::vector<TensorHandle>& outputs) const = 0;

 protected:
  // Appends a new operation to the provided GpuModelBuilder graph. This helper:
  // - Instantiates the underlying GPUOperation
  // - Infers the operation name
  // - Attaches `attrs` so auto-bound shader arguments are populated when
  //   Build() succeeds
  // - Stages it in the graph's pending execution context
  //
  // graph: Model builder graph to append the new operation to.
  // attrs: Configuration attributes for the operation.
  // returns: Pointer to the newly allocated and staged GPUOperation.
  template <typename BuilderType>
  GPUOperation* AppendNewOp(BuilderType& graph, const OpAttrs& attrs) const {
    auto op_ptr = std::make_unique<GPUOperation>();
    auto* raw_op = op_ptr.get();

    std::string op_name = ml_drift::Demangle(typeid(*this).name());

    attrs.AttachTo(raw_op);

    graph.AddGpuOperation(std::vector<ValueId>{}, std::vector<ValueId>{},
                          std::move(op_ptr), op_name);

    return raw_op;
  }

  // Appends a linkable elementwise operation to the provided GpuModelBuilder
  // graph. Prefer this over `AppendNewOp` for 1- or 2-input elementwise ops:
  // unlike a standalone kernel, you only provide the per-4-channel math body
  // in `code`, and ML Drift handles:
  // - Kernel boilerplate (`MAIN_FUNCTION`, thread IDs, batch/depth unpacking,
  //   bounds checks) and dispatch grid sizing (`kWBToX_HDToY_SToZ`)
  // - Registering `srcs` and `dst` and generating tensor `.Read()`/`.Write()`
  //   calls (no `AddSrcTensor`/`AddDstTensor` needed)
  // - Broadcasting `srcs[1]` automatically when `srcs.size() > 1` and `code`
  //   references `in2_value` (`kLinear`, size-1 dims, and tiled dims)
  // - Marking the op linkable so `MergeNodes` can fuse it into adjacent kernels
  //   (with automatic `args.<name>` renaming across fused ops)
  // - Inferring the operation name and attaching `attrs` for shader
  //   auto-binding
  //
  // Inside `code`, `in_value`, optional `in2_value`, and `out_value` are
  // pre-declared 4-channel vectors (e.g., `float4`, `half4`), `MLD_OP_ATTR`
  // fields are bound as `args.<name>`, and `X_COORD`/`Y_COORD`/`Z_COORD`/
  // `S_COORD`/`B_COORD` are available if position info is needed. Do not write
  // `MAIN_FUNCTION` or reference `args.src_tensor`/`args.dst_tensor`, as `code`
  // may be inlined into another kernel during fusion. See `op_api.h` for the
  // full guide and an example.
  //
  // Requires `1 <= srcs.size() <= 2`.
  //
  // graph: Model builder graph to append the new operation to.
  // attrs: Configuration attributes for the operation.
  // srcs:  1 or 2 input tensor handles (`srcs[0]` aligns 1:1 with `dst`;
  //        `srcs[1]`, if present, is broadcast automatically when needed).
  // dst:   Output tensor handle (allocated via `graph.AddTensors(...)`).
  // code:  UCL elementwise snippet computing `out_value`.
  // returns: Pointer to the newly allocated and staged GPUOperation (e.g., to
  //          set `flops_` or attach manual shader args).
  template <typename BuilderType>
  GPUOperation* AppendNewElementwiseOp(BuilderType& graph, const OpAttrs& attrs,
                                       const std::vector<TensorHandle>& srcs,
                                       const TensorHandle& dst,
                                       std::string code) const {
    ABSL_CHECK(!srcs.empty() && srcs.size() <= 2)
        << "AppendNewElementwiseOp requires 1 or 2 source tensors";
    OperationDef op_def;
    op_def.src_tensors.reserve(srcs.size());
    for (const auto& src : srcs) {
      op_def.src_tensors.push_back(src.tensor_desc);
    }
    op_def.dst_tensors.push_back(dst.tensor_desc);

    ElementwiseDescriptor op_desc;
    op_desc.code = std::move(code);

    GPUOperation op =
        srcs.size() == 2
            ? CreateGpuOperation(op_def, std::move(op_desc),
                                 srcs[1].tensor_desc.GetBHWDCShape(),
                                 dst.tensor_desc.GetBHWDCShape())
            : CreateGpuOperation(op_def, std::move(op_desc));
    auto op_ptr = std::make_unique<GPUOperation>(std::move(op));
    auto* raw_op = op_ptr.get();

    attrs.AttachTo(raw_op);

    std::string op_name = ml_drift::Demangle(typeid(*this).name());
    graph.AddGpuOperation(srcs, {dst}, std::move(op_ptr), op_name);

    return raw_op;
  }

  template <typename BuilderType>
  void AddSrcTensor(BuilderType& graph, GPUOperation* op, std::string_view name,
                    const TensorHandle& handle) const {
    graph.AddSrcTensor(op, name, handle);
  }

  template <typename BuilderType>
  void AddSrcBuffer(BuilderType& graph, GPUOperation* op, std::string_view name,
                    const TensorHandle& handle, int element_size = 1) const {
    graph.AddSrcBuffer(op, name, handle, element_size);
  }

  template <typename BuilderType>
  void AddDstTensor(BuilderType& graph, GPUOperation* op, std::string_view name,
                    const TensorHandle& handle) const {
    graph.AddDstTensor(op, name, handle);
  }

  template <typename BuilderType>
  void AddDstBuffer(BuilderType& graph, GPUOperation* op, std::string_view name,
                    const TensorHandle& handle, int element_size = 1) const {
    graph.AddDstBuffer(op, name, handle, element_size);
  }

 private:
  template <typename Derived>
  friend class OpBase;

  OpBaseImpl() = default;
};

namespace internal {

// True iff `Derived` declares exactly
//   absl::Status Build(GpuModelBuilder&, const std::vector<TensorHandle>&,
//                      Derived::Attrs&, std::vector<TensorHandle>&) const;
// as an accessible member. Used by MLD_REGISTER_OP to report a wrong Build
// signature at the registration line.
template <typename Derived, typename = void>
struct HasExpectedBuild : std::false_type {};

template <typename Derived>
struct HasExpectedBuild<Derived, std::void_t<decltype(&Derived::Build)>>
    : std::is_same<decltype(&Derived::Build),
                   absl::Status (Derived::*)(
                       GpuModelBuilder&, const std::vector<TensorHandle>&,
                       typename Derived::Attrs&, std::vector<TensorHandle>&)
                       const> {};

}  // namespace internal

// CRTP base class for custom GPU operations (`class MyOp : public
// OpBase<MyOp>`). Subclasses optionally declare `Attrs` via
// `MLD_OP_ATTRS(...)`, implement a non-virtual `Build()` method with the
// signature below (verified at compile time by `MLD_REGISTER_OP`), and pass
// `attrs` to `AppendNewOp` or `AppendNewElementwiseOp` to attach auto-bound
// shader arguments:
//
//   absl::Status Build(GpuModelBuilder& graph,
//                      const std::vector<TensorHandle>& inputs,
//                      Attrs& attrs,
//                      std::vector<TensorHandle>& outputs) const;
//
// See `op_api.h` for the full operation authoring guide, attribute rules, and
// usage example.
template <typename Derived>
class OpBase : public OpBaseImpl {
 public:
  // Attribute type for ops that do not use MLD_OP_ATTRS. A nested
  // `struct Attrs` declared in Derived hides this alias.
  using Attrs = OpAttrs;

  absl::Status InvokeBuild(GpuModelBuilder& graph,
                           const std::vector<TensorHandle>& inputs,
                           const OpAttrs& raw_attrs,
                           std::vector<TensorHandle>& outputs) const final {
    // This body is instantiated once Derived is complete (when its vtable is
    // emitted in MLD_REGISTER_OP), so this names Derived's nested struct if
    // one exists.
    using DerivedAttrs = typename Derived::Attrs;
    DerivedAttrs attrs;
    absl::Status status = attrs.Parse(raw_attrs);
    if (!status.ok()) {
      return absl::Status(
          status.code(),
          absl::StrCat(ml_drift::Demangle(typeid(Derived).name()), ": ",
                       status.message()));
    }
    status =
        static_cast<const Derived*>(this)->Build(graph, inputs, attrs, outputs);
    if (status.ok()) {
      attrs.BindShaderArgs();
    }
    return status;
  }
};

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_OP_BASE_H_
