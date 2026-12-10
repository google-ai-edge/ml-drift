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

#ifndef ML_DRIFT_COMMON_SUBGRAPH_MATCHER_H_
#define ML_DRIFT_COMMON_SUBGRAPH_MATCHER_H_

#include <any>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/types/span.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"

namespace ml_drift {

// Read-only graph adapter unifying GraphFloat32 and ir::IrModel so subgraph
// matchers can be written once and run on either representation.
class GraphView {
 public:
  using OpId = uint64_t;
  using TensorId = uint64_t;

  virtual ~GraphView() = default;

  virtual bool HasOp(OpId op_id) const = 0;
  virtual OperationType OpType(OpId op_id) const = 0;
  virtual const std::any* RawAttr(OpId op_id) const = 0;

  virtual std::vector<TensorId> OpInputs(OpId op_id) const = 0;
  virtual std::vector<TensorId> OpOutputs(OpId op_id) const = 0;

  virtual std::optional<OpId> Producer(TensorId tensor_id) const = 0;
  // Returns live consumer op IDs in deterministic order.
  virtual std::vector<OpId> Consumers(TensorId tensor_id) const = 0;

  virtual BHWC TensorShape(TensorId tensor_id) const = 0;
  virtual bool IsGraphInput(TensorId tensor_id) const = 0;
  virtual bool IsGraphOutput(TensorId tensor_id) const = 0;

  virtual std::vector<OpId> AllOps() const = 0;

  // Null-safe typed attribute lookup. Returns nullptr if the op does not exist
  // or its stored attribute does not hold `T`.
  template <typename T>
  const T* Attr(OpId op_id) const {
    const std::any* raw = RawAttr(op_id);
    return raw == nullptr ? nullptr : std::any_cast<T>(raw);
  }
};

// Non-owning GraphView backed by a GraphFloat32.
class GraphFloat32View final : public GraphView {
 public:
  explicit GraphFloat32View(const GraphFloat32& graph) : graph_(graph) {}

  bool HasOp(OpId op_id) const override;
  OperationType OpType(OpId op_id) const override;
  const std::any* RawAttr(OpId op_id) const override;

  std::vector<TensorId> OpInputs(OpId op_id) const override;
  std::vector<TensorId> OpOutputs(OpId op_id) const override;

  std::optional<OpId> Producer(TensorId tensor_id) const override;
  std::vector<OpId> Consumers(TensorId tensor_id) const override;

  BHWC TensorShape(TensorId tensor_id) const override;
  bool IsGraphInput(TensorId tensor_id) const override;
  bool IsGraphOutput(TensorId tensor_id) const override;

  std::vector<OpId> AllOps() const override;

 private:
  const GraphFloat32& graph_;
};

// Non-owning GraphView backed by an ir::IrModel.
class IrModelView final : public GraphView {
 public:
  explicit IrModelView(const ir::IrModel& model) : model_(model) {}

  bool HasOp(OpId op_id) const override;
  OperationType OpType(OpId op_id) const override;
  const std::any* RawAttr(OpId op_id) const override;

  std::vector<TensorId> OpInputs(OpId op_id) const override;
  std::vector<TensorId> OpOutputs(OpId op_id) const override;

  std::optional<OpId> Producer(TensorId tensor_id) const override;
  std::vector<OpId> Consumers(TensorId tensor_id) const override;

  BHWC TensorShape(TensorId tensor_id) const override;
  bool IsGraphInput(TensorId tensor_id) const override;
  bool IsGraphOutput(TensorId tensor_id) const override;

  std::vector<OpId> AllOps() const override;

 private:
  const ir::IrModel& model_;
};

// Predicate evaluated on a candidate graph op during pattern matching.
using OpPredicate = std::function<bool(const GraphView&, GraphView::OpId)>;

// Convenience wrapper that safely extracts an attribute of type `AttrT` and
// applies `predicate`. Returns false if the attribute is missing or of a
// different type.
template <typename AttrT, typename Fn>
OpPredicate MatchAttr(Fn&& predicate) {
  return [pred = std::forward<Fn>(predicate)](const GraphView& view,
                                              GraphView::OpId op_id) -> bool {
    const AttrT* attr = view.Attr<AttrT>(op_id);
    return attr != nullptr && pred(*attr);
  };
}

// Handle to a tensor placeholder or op output inside a PatternBuilder.
struct PatternTensor {
  int index = -1;

  bool valid() const { return index >= 0; }
  bool operator==(const PatternTensor& other) const {
    return index == other.index;
  }
  bool operator!=(const PatternTensor& other) const {
    return index != other.index;
  }
};

// Handle to a single-output operation node inside a PatternBuilder.
struct PatternOp {
  int index = -1;
  PatternTensor output;

  bool valid() const { return index >= 0; }
  bool operator==(const PatternOp& other) const { return index == other.index; }
  bool operator!=(const PatternOp& other) const { return index != other.index; }
};

// Self-contained result of a successful SubgraphPattern match.
class SubgraphMatch {
 public:
  SubgraphMatch() = default;

  // All matched graph op IDs (in pattern op order; for RepeatedOp chains, in
  // input-to-output order).
  const std::vector<GraphView::OpId>& matched_ops() const {
    return matched_ops_;
  }

  // Returns the graph op ID bound to `op` (or the first matched op for a
  // RepeatedOp), or std::nullopt if absent / unknown.
  std::optional<GraphView::OpId> Op(PatternOp op) const;
  std::optional<GraphView::OpId> Op(std::string_view name) const;

  // Returns all graph op IDs bound to `op` in input-to-output order.
  absl::Span<const GraphView::OpId> Ops(PatternOp op) const;
  absl::Span<const GraphView::OpId> Ops(std::string_view name) const;

  // Returns the graph tensor ID bound to `tensor`, or std::nullopt if unknown.
  std::optional<GraphView::TensorId> Tensor(PatternTensor tensor) const;
  std::optional<GraphView::TensorId> Tensor(std::string_view name) const;

  // Null-safe typed attribute lookup for a matched pattern op.
  template <typename AttrT>
  const AttrT* Attr(const GraphView& view, PatternOp op) const {
    const std::optional<GraphView::OpId> id = Op(op);
    return id.has_value() ? view.Attr<AttrT>(*id) : nullptr;
  }

  template <typename AttrT>
  const AttrT* Attr(const GraphView& view, std::string_view name) const {
    const std::optional<GraphView::OpId> id = Op(name);
    return id.has_value() ? view.Attr<AttrT>(*id) : nullptr;
  }

 private:
  friend class SubgraphPattern;

  std::vector<GraphView::OpId> matched_ops_;
  std::vector<std::vector<GraphView::OpId>> bound_ops_;
  std::vector<GraphView::TensorId> bound_tensors_;
  absl::flat_hash_map<std::string, int> op_name_to_idx_;
  absl::flat_hash_map<std::string, int> tensor_name_to_idx_;
};

// Compiled declarative DAG subgraph pattern.
//
// Matching automatically enforces universal fusion-safety invariants:
//   1. No matched op is already consumed (`is_consumed(op_id) == false`).
//   2. Distinct pattern ops map to distinct graph ops.
//   3. External `Input()` placeholders bind to tensors produced outside the
//      matched subgraph (no self-loops on internal intermediates).
//   4. Every tensor produced by a matched op is treated as internal (hidden)
//      unless explicitly marked with `AllowExternalUse()` or a leaf output of
//      the pattern. Internal tensors must not be graph outputs and must not
//      have any consumers outside the matched subgraph.
//   5. The matched op set is convex in the DAG (collapsing it into a single
//      fused op cannot introduce a cycle).
class SubgraphPattern {
 public:
  SubgraphPattern() = default;

  // Matches starting from the pattern's default anchor (set via
  // PatternBuilder::SetAnchor, or the first required op if unset).
  std::optional<SubgraphMatch> Match(const GraphView& view,
                                     GraphView::OpId anchor_op_id) const;
  std::optional<SubgraphMatch> Match(
      const GraphView& view, GraphView::OpId anchor_op_id,
      absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const;

  // Matches starting from an explicit required pattern op as anchor. Supports
  // traversing both upstream and downstream from any required op in the
  // pattern.
  std::optional<SubgraphMatch> Match(const GraphView& view, PatternOp anchor,
                                     GraphView::OpId anchor_op_id) const;
  std::optional<SubgraphMatch> Match(
      const GraphView& view, PatternOp anchor, GraphView::OpId anchor_op_id,
      absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const;

  std::optional<SubgraphMatch> Match(const GraphView& view,
                                     std::string_view anchor_name,
                                     GraphView::OpId anchor_op_id) const;
  std::optional<SubgraphMatch> Match(
      const GraphView& view, std::string_view anchor_name,
      GraphView::OpId anchor_op_id,
      absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const;

  // Scans the graph using the default anchor and returns all mutually disjoint
  // valid matches.
  std::vector<SubgraphMatch> FindAllMatches(const GraphView& view) const;
  std::vector<SubgraphMatch> FindAllMatches(
      const GraphView& view,
      absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const;

 private:
  friend class PatternBuilder;
  class Matcher;

  enum class OpKind {
    kRequired,
    kOptional,
    kRepeated,
  };

  struct ConsumerEdge {
    int op_idx = -1;
    int input_slot = -1;
  };

  struct TensorNode {
    std::string name;
    int producer_op = -1;  // -1 for external Input() placeholders.
    bool allow_external_use = false;
    std::vector<ConsumerEdge> consumers;
  };

  struct OpNode {
    std::string name;
    OpKind kind = OpKind::kRequired;
    std::optional<OperationType> op_type;
    std::vector<int> input_tensors;
    int output_tensor = -1;
    bool commutative = false;
    int min_count = 1;
    int max_count = 1;
    OpPredicate predicate;
  };

  std::optional<SubgraphMatch> MatchFromIndex(
      const GraphView& view, int anchor_idx, GraphView::OpId anchor_op_id,
      absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const;

  std::vector<TensorNode> tensors_;
  std::vector<OpNode> ops_;
  absl::flat_hash_map<std::string, int> op_name_to_idx_;
  absl::flat_hash_map<std::string, int> tensor_name_to_idx_;
  int default_anchor_op_ = -1;
  bool is_connected_ = false;
};

// Builder for constructing a SubgraphPattern declaratively.
class PatternBuilder {
 public:
  // Declares an external boundary input tensor.
  PatternTensor Input(std::string_view name = "");

  // Declares a required single-output op with fixed input ordering.
  PatternOp Op(std::string_view name, OperationType op_type,
               std::vector<PatternTensor> inputs,
               OpPredicate predicate = nullptr);

  // Declares a required single-output op matching any OperationType (typically
  // filtered via `predicate`).
  PatternOp AnyOp(std::string_view name, std::vector<PatternTensor> inputs,
                  OpPredicate predicate = nullptr);

  // Declares a required single-output binary op whose two inputs may match in
  // either order.
  PatternOp CommutativeOp(std::string_view name, OperationType op_type,
                          PatternTensor lhs, PatternTensor rhs,
                          OpPredicate predicate = nullptr);

  // Declares an optional unary op (0 or 1 occurrence). When absent, its output
  // tensor aliases `input`. Greedy longest-first with backtracking.
  PatternOp OptionalOp(std::string_view name, OperationType op_type,
                       PatternTensor input, OpPredicate predicate = nullptr);

  // Declares a repeated chain of `min_count`..`max_count` consecutive unary ops
  // of `op_type` (e.g., QDQ* chains). When 0 ops match, its output aliases
  // `input`. Greedy longest-first with backtracking.
  PatternOp RepeatedOp(std::string_view name, OperationType op_type,
                       PatternTensor input, OpPredicate predicate = nullptr,
                       int min_count = 0, int max_count = 8);

  // Marks an op output tensor as exposed (allowed to be a graph output and/or
  // consumed outside the matched subgraph). Leaf op outputs with no downstream
  // pattern ops are automatically exposed; call this for interior tensors that
  // are also emitted as fused kernel outputs.
  void AllowExternalUse(PatternTensor tensor);

  // Assigns a lookup name to an existing pattern tensor (such as an op output).
  void NameTensor(PatternTensor tensor, std::string_view name);

  // Sets the default anchor op used by FindAllMatches() and anchorless Match().
  // Must be a required op.
  void SetAnchor(PatternOp op);

  // Compiles and returns the SubgraphPattern.
  SubgraphPattern Build();

 private:
  PatternOp AddOpNode(std::string_view name, SubgraphPattern::OpKind kind,
                      std::optional<OperationType> op_type,
                      std::vector<PatternTensor> inputs, bool commutative,
                      int min_count, int max_count, OpPredicate predicate);

  SubgraphPattern pattern_;
};

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_SUBGRAPH_MATCHER_H_
