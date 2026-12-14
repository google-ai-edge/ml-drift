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

#ifndef ML_DRIFT_COMMON_OP_API_H_
#define ML_DRIFT_COMMON_OP_API_H_

// Umbrella header and authoring guide for the ML Drift operation framework.
//
// Core Components
// ---------------
// - OpBase<Self> (op_base.h): CRTP base class for custom GPU operations.
//   Subclasses implement `Build()` to stage one or more kernels onto a
//   `GpuModelBuilder` graph via helpers such as `AppendNewOp` and
//   `AppendNewElementwiseOp`:
//     absl::Status Build(GpuModelBuilder& graph,
//                        const std::vector<TensorHandle>& inputs,
//                        Attrs& attrs,
//                        std::vector<TensorHandle>& outputs) const;
//
// - OpAttrs / MLD_OP_ATTRS (op_attrs.h): Strongly-typed graph-construction
//   parameters declared inside an op class, with automatic shader binding for
//   supported types. Ops without attributes omit `MLD_OP_ATTRS` (`Attrs` then
//   aliases the empty `OpAttrs`).
//
// - OpRegistry / MLD_REGISTER_OP (op_registry.h): Global operation registry.
//   Place `MLD_REGISTER_OP(MyOp)` at namespace scope in the `.cc` file after
//   the class definition; it also verifies `Build()` at compile time.
//
// - GpuModelBuilder::AppendOp (gpu_model_builder.h): Caller entry point that
//   instantiates a registered op, parses its attributes, and runs `Build()`:
//     graph.AppendOp("MyOp", {x}, {{"scale", 0.5f}, {"axis", Axis::kWidth}});
//
// Attributes & Shader Auto-Binding
// --------------------------------
// Declare attributes once inside the op class (before `Build()`) using
// `MLD_OP_ATTRS(...)` with `MLD_OP_ATTR` or `MLD_OP_ATTR_NO_BIND`:
//
//   Declaration                            Caller key  Shader `args.<name>`
//   -------------------------------------  ----------  ----------------------
//   MLD_OP_ATTR(T, name, default)          "name"      auto-bound (scalar T)
//   MLD_OP_ATTR_NO_BIND(T, name, default)  "name"      not auto-bound (any T)
//
// - Shader auto-binding (`MLD_OP_ATTR`): Passing `attrs` to `AppendNewOp` or
//   `AppendNewElementwiseOp` attaches it to that kernel. `MLD_OP_ATTR` fields
//   are automatically bound to `args.<name>` in the shader. Currently supported
//   auto-bound types `T` are scalars:
//     - `int`/`int32_t`
//     - `unsigned int`/`uint32_t`
//     - `float`
//     - `half`
//     - `bool` (uploaded as `int` 0/1)
// - Opting out (`MLD_OP_ATTR_NO_BIND`): Parses and validates `"name"` into
//   `attrs.<name>` without automatic shader binding. Any copy-assignable C++
//   type `T` is allowed.
// - Validation: Omitted keys take their declared defaults. Unknown
//   keys or type mismatches fail `AppendOp` with `InvalidArgumentError` before
//   `Build()` runs.
// - Mutable attributes: `attrs` can be modified in `Build()`; any edits to
//   `MLD_OP_ATTR` fields take effect because final values are bound to
//   `args.<name>` upon successful return of `Build()`.
//
// Lifecycle of an AppendOp Call
// -----------------------------
//   AppendOp(name, inputs, {key: value, ...})
//     -> OpRegistry instantiates MyOp
//     -> MyOp::Attrs is constructed and parsed from the caller's map
//     -> MyOp::Build(graph, inputs, attrs, outputs) runs
//     -> MLD_OP_ATTR fields on `attrs` are written to attached GPUOperations
//     -> outputs are returned to the caller
//
// Elementwise Operations (`AppendNewElementwiseOp`)
// -------------------------------------------------
// Prefer `AppendNewElementwiseOp` over `AppendNewOp` whenever an op maps
// element-by-element from 1 or 2 inputs (`srcs`) to 1 output (`dst`). Unlike a
// standalone `AppendNewOp` kernel, you only write the per-4-channel math body
// -- ML Drift generates the rest and marks the op linkable so `MergeNodes` can
// fuse it into adjacent kernels without intermediate global-memory round trips.
//
// Handled automatically for you:
// - Kernel boilerplate: `MAIN_FUNCTION($0)`, `ucl::GetGlobalId`, batch/depth
//   unpacking (`SetBatchRef`), and out-of-bounds guards.
// - Dispatch grid sizing (`TensorToGrid::kWBToX_HDToY_SToZ`, derived from
//   `dst`).
// - Tensor registration & I/O: no `AddSrcTensor`/`AddDstTensor` and no manual
//   `.Read()`/`.Write()` calls for `srcs` or `dst`.
// - Second-input broadcasting: if `srcs.size() > 1` and `code` references
//   `in2_value`, `srcs[1]` is loaded automatically, including `Layout::kLinear`
//   tensors, size-1 dims (with single-channel `.x` splatted to `.y/.z/.w`),
//   and tiled dims (`coord % dim`). `srcs[0]` aligns 1:1 with `dst`.
// - Kernel fusion & arg renaming: ops can fuse into a preceding producer (e.g.,
//   conv / `fc1x1`) or elementwise op, and `args.<name>` symbols are renamed
//   automatically so fused ops never collide.
//
// Available inside the `code` snippet (value variables are pre-declared
// 4-channel slice vectors matching each tensor's dtype, e.g., `float4`,
// `half4`):
// - `in_value`:  current 4-channel vector from `srcs[0]` (or upstream fused
//                producer output in registers).
// - `in2_value`: current 4-channel vector from `srcs[1]` (when present and
//                referenced in `code`; broadcast automatically if smaller).
// - `out_value`: pre-declared 4-channel output vector to assign to.
// - `args.<name>`: auto-bound `MLD_OP_ATTR` scalars (plus any args added
//                manually to the returned `GPUOperation*`).
// - `X_COORD`, `Y_COORD`, `Z_COORD`, `S_COORD`, `B_COORD`: optional coordinate
//                placeholders (W, H, D, C/4 slice, B), valid both standalone
//                and when fused.
//
// In `Build()`, validate inputs/attrs, allocate outputs via
// `graph.AddTensors(...)`, call `AppendNewElementwiseOp(...)`, and optionally
// set `op->flops_` or extra `op->args_` on the returned op. Avoid writing
// `MAIN_FUNCTION` or referencing `args.src_tensor`/`args.dst_tensor` in `code`:
// the snippet may be inlined into another kernel during fusion, so use
// `ToUclDataType(dst.tensor_desc.GetDataType(), 4)` for output casts.
//
// Example 1: Standalone Custom Kernel (`AppendNewOp`)
// ---------------------------------------------------
// #include "ml_drift/common/op_api.h"
// #include "ml_drift/common/shape.h"
//
// namespace custom_ns {
// class MyCustomOp : public ::ml_drift::OpBase<MyCustomOp> {
//  public:
//   MLD_OP_ATTRS(
//       MLD_OP_ATTR(float, scale, 1.0f);  // -> shader args.scale
//       MLD_OP_ATTR_NO_BIND(::ml_drift::Axis, axis,
//                           ::ml_drift::Axis::kWidth);  // not auto-bound
//   )
//
//   absl::Status Build(
//       ::ml_drift::GpuModelBuilder& graph,
//       const std::vector<::ml_drift::GpuModelBuilder::TensorHandle>& inputs,
//       Attrs& attrs,
//       std::vector<::ml_drift::GpuModelBuilder::TensorHandle>& outputs)
//       const {
//     std::string read_coords;
//     if (attrs.axis == ::ml_drift::Axis::kWidth) {
//       read_coords = "args.dst.Width() - 1 - X, Y, S";
//     } else if (attrs.axis == ::ml_drift::Axis::kHeight) {
//       read_coords = "X, args.dst.Height() - 1 - Y, S";
//     } else {
//       return absl::UnimplementedError("Unsupported axis.");
//     }
//
//     auto* op = AppendNewOp(graph, attrs);
//     AddSrcTensor(graph, op, "src", inputs[0]);
//     outputs = graph.AddTensors({inputs[0].tensor_desc});
//     AddDstTensor(graph, op, "dst", outputs[0]);
//
//     const auto& dst_shape = outputs[0].tensor_desc.GetBHWCShape();
//     op->SetGridSize(int3(dst_shape.w * dst_shape.b, dst_shape.h,
//                          (dst_shape.c + 3) / 4));
//     op->code_ =
//         "MAIN_FUNCTION($0) {\n"
//         "  int X = ucl::GetGlobalId<0>();\n"
//         "  int Y = ucl::GetGlobalId<1>();\n"
//         "  int S = ucl::GetGlobalId<2>();\n"
//         "  if (X >= args.dst.Width() || Y >= args.dst.Height() ||\n"
//         "      S >= args.dst.Slices()) return;\n"
//         "  args.dst::type val = args.src.Read(" + read_coords + ");\n"
//         "  val *= ucl::Convert<args.dst::scalar_type>(args.scale);\n"
//         "  args.dst.Write(val, X, Y, S);\n"
//         "}";
//     return absl::OkStatus();
//   }
// };
//
// // Registration must happen in a namespace context where the generated
// // variable name is valid (i.e. without colons like custom_ns::MyCustomOp).
// MLD_REGISTER_OP(MyCustomOp);
//
// Example 2: Linkable Elementwise Op (`AppendNewElementwiseOp`)
// -------------------------------------------------------------
// // Compare with Example 1: no MAIN_FUNCTION, grid size, thread IDs, bounds
// // checks, AddSrcTensor/AddDstTensor, or .Read()/.Write() calls.
// class ScaleAdd : public ::ml_drift::OpBase<ScaleAdd> {
//  public:
//   MLD_OP_ATTRS(
//       MLD_OP_ATTR(float, scale, 1.0f);  // -> shader args.scale
//       MLD_OP_ATTR(float, bias, 0.0f);   // -> shader args.bias
//   )
//
//   absl::Status Build(
//       ::ml_drift::GpuModelBuilder& graph,
//       const std::vector<::ml_drift::GpuModelBuilder::TensorHandle>& inputs,
//       Attrs& attrs,
//       std::vector<::ml_drift::GpuModelBuilder::TensorHandle>& outputs)
//       const {
//     outputs = graph.AddTensors({inputs[0].tensor_desc});
//     const std::string dst_type =
//         ::ml_drift::ToUclDataType(outputs[0].tensor_desc.GetDataType(), 4);
//     AppendNewElementwiseOp(
//         graph, attrs, inputs, outputs[0],
//         "float4 x = ucl::Convert<float4>(in_value);\n"
//         "float4 y = ucl::Convert<float4>(in2_value);\n"
//         "float4 res = x * ucl::Init<float4>(args.scale) + y +\n"
//         "             ucl::Init<float4>(args.bias);\n"
//         "out_value = ucl::Convert<" + dst_type + ">(res);");
//     return absl::OkStatus();
//   }
// };
// MLD_REGISTER_OP(ScaleAdd);
// }  // namespace custom_ns

#include "absl/status/status.h"         // IWYU pragma: export
#include "ml_drift/common/data_type.h"  // IWYU pragma: export
#include "ml_drift/common/gpu_model_builder.h"  // IWYU pragma: export
#include "ml_drift/common/op_attrs.h"     // IWYU pragma: export
#include "ml_drift/common/op_base.h"      // IWYU pragma: export
#include "ml_drift/common/op_registry.h"  // IWYU pragma: export
#include "ml_drift/common/task/gpu_operation.h"  // IWYU pragma: export
#include "ml_drift/common/types.h"  // IWYU pragma: export

#endif  // ML_DRIFT_COMMON_OP_API_H_
