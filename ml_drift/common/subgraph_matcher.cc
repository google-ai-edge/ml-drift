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

#include "ml_drift/common/subgraph_matcher.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <limits>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/absl_check.h"
#include "absl/types/span.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"

namespace ml_drift {
namespace {

bool FitsNodeId(GraphView::OpId op_id) {
  return op_id <= std::numeric_limits<NodeId>::max();
}

bool FitsValueId(GraphView::TensorId tensor_id) {
  return tensor_id <= std::numeric_limits<ValueId>::max();
}

// Verifies that collapsing `matched_ops` into a single supernode does not
// create a cycle in the DAG. Equivalently, no directed path exists in `view`
// from any external consumer of `matched_ops` to any external producer of
// `matched_ops`.
bool IsConvexSubgraph(const GraphView& view,
                      const absl::flat_hash_set<GraphView::OpId>& matched_ops) {
  absl::flat_hash_set<GraphView::OpId> external_producers;
  absl::flat_hash_set<GraphView::OpId> external_consumers;

  for (const GraphView::OpId op_id : matched_ops) {
    for (const GraphView::TensorId in_tid : view.OpInputs(op_id)) {
      const std::optional<GraphView::OpId> prod = view.Producer(in_tid);
      if (prod.has_value() && !matched_ops.contains(*prod)) {
        external_producers.insert(*prod);
      }
    }
    for (const GraphView::TensorId out_tid : view.OpOutputs(op_id)) {
      for (const GraphView::OpId consumer : view.Consumers(out_tid)) {
        if (!matched_ops.contains(consumer)) {
          external_consumers.insert(consumer);
        }
      }
    }
  }

  if (external_producers.empty() || external_consumers.empty()) {
    return true;
  }

  for (const GraphView::OpId consumer : external_consumers) {
    if (external_producers.contains(consumer)) {
      return false;
    }
  }

  absl::flat_hash_set<GraphView::OpId> fwd_visited = external_consumers;
  absl::flat_hash_set<GraphView::OpId> bwd_visited = external_producers;
  std::queue<GraphView::OpId> fwd_queue;
  std::queue<GraphView::OpId> bwd_queue;
  for (const GraphView::OpId op_id : external_consumers) {
    fwd_queue.push(op_id);
  }
  for (const GraphView::OpId op_id : external_producers) {
    bwd_queue.push(op_id);
  }

  while (!fwd_queue.empty() && !bwd_queue.empty()) {
    if (fwd_queue.size() <= bwd_queue.size()) {
      const GraphView::OpId u = fwd_queue.front();
      fwd_queue.pop();
      for (const GraphView::TensorId out_tid : view.OpOutputs(u)) {
        for (const GraphView::OpId v : view.Consumers(out_tid)) {
          if (matched_ops.contains(v) || bwd_visited.contains(v)) {
            return false;
          }
          if (fwd_visited.insert(v).second) {
            fwd_queue.push(v);
          }
        }
      }
    } else {
      const GraphView::OpId u = bwd_queue.front();
      bwd_queue.pop();
      for (const GraphView::TensorId in_tid : view.OpInputs(u)) {
        const std::optional<GraphView::OpId> p = view.Producer(in_tid);
        if (!p.has_value()) {
          continue;
        }
        if (matched_ops.contains(*p) || fwd_visited.contains(*p)) {
          return false;
        }
        if (bwd_visited.insert(*p).second) {
          bwd_queue.push(*p);
        }
      }
    }
  }
  return true;
}

}  // namespace

// --- GraphFloat32View ---

bool GraphFloat32View::HasOp(OpId op_id) const {
  return FitsNodeId(op_id) &&
         graph_.GetNode(static_cast<NodeId>(op_id)) != nullptr;
}

OperationType GraphFloat32View::OpType(OpId op_id) const {
  if (!FitsNodeId(op_id)) {
    return OperationType::kUnknown;
  }
  const Node* node = graph_.GetNode(static_cast<NodeId>(op_id));
  if (node == nullptr) {
    return OperationType::kUnknown;
  }
  return OperationTypeFromString(node->operation.type);
}

const std::any* GraphFloat32View::RawAttr(OpId op_id) const {
  if (!FitsNodeId(op_id)) {
    return nullptr;
  }
  const Node* node = graph_.GetNode(static_cast<NodeId>(op_id));
  return node == nullptr ? nullptr : &node->operation.attributes;
}

std::vector<GraphView::TensorId> GraphFloat32View::OpInputs(OpId op_id) const {
  if (!FitsNodeId(op_id)) {
    return {};
  }
  const std::vector<Value*> inputs =
      graph_.FindInputs(static_cast<NodeId>(op_id));
  std::vector<TensorId> result;
  result.reserve(inputs.size());
  for (const Value* value : inputs) {
    if (value != nullptr) {
      result.push_back(value->id);
    }
  }
  return result;
}

std::vector<GraphView::TensorId> GraphFloat32View::OpOutputs(OpId op_id) const {
  if (!FitsNodeId(op_id)) {
    return {};
  }
  const std::vector<Value*> outputs =
      graph_.FindOutputs(static_cast<NodeId>(op_id));
  std::vector<TensorId> result;
  result.reserve(outputs.size());
  for (const Value* value : outputs) {
    if (value != nullptr) {
      result.push_back(value->id);
    }
  }
  return result;
}

std::optional<GraphView::OpId> GraphFloat32View::Producer(
    TensorId tensor_id) const {
  if (!FitsValueId(tensor_id)) {
    return std::nullopt;
  }
  const Node* producer = graph_.FindProducer(static_cast<ValueId>(tensor_id));
  if (producer == nullptr) {
    return std::nullopt;
  }
  return producer->id;
}

std::vector<GraphView::OpId> GraphFloat32View::Consumers(
    TensorId tensor_id) const {
  if (!FitsValueId(tensor_id)) {
    return {};
  }
  const std::vector<Node*> consumers =
      graph_.FindConsumers(static_cast<ValueId>(tensor_id));
  std::vector<OpId> result;
  result.reserve(consumers.size());
  for (const Node* consumer : consumers) {
    if (consumer != nullptr) {
      result.push_back(consumer->id);
    }
  }
  return result;
}

BHWC GraphFloat32View::TensorShape(TensorId tensor_id) const {
  if (!FitsValueId(tensor_id)) {
    return BHWC();
  }
  const Value* value = graph_.GetValue(static_cast<ValueId>(tensor_id));
  return value == nullptr ? BHWC() : value->tensor.shape;
}

bool GraphFloat32View::IsGraphInput(TensorId tensor_id) const {
  return FitsValueId(tensor_id) &&
         graph_.IsGraphInput(static_cast<ValueId>(tensor_id));
}

bool GraphFloat32View::IsGraphOutput(TensorId tensor_id) const {
  return FitsValueId(tensor_id) &&
         graph_.IsGraphOutput(static_cast<ValueId>(tensor_id));
}

std::vector<GraphView::OpId> GraphFloat32View::AllOps() const {
  const std::vector<Node*> nodes = graph_.nodes();
  std::vector<OpId> result;
  result.reserve(nodes.size());
  for (const Node* node : nodes) {
    if (node != nullptr) {
      result.push_back(node->id);
    }
  }
  return result;
}

// --- IrModelView ---

bool IrModelView::HasOp(OpId op_id) const {
  return model_.op(static_cast<ir::IrOpId>(op_id)) != nullptr;
}

OperationType IrModelView::OpType(OpId op_id) const {
  const ir::IrOp* op = model_.op(static_cast<ir::IrOpId>(op_id));
  return op == nullptr ? OperationType::kUnknown
                       : OperationTypeFromString(op->name);
}

const std::any* IrModelView::RawAttr(OpId op_id) const {
  const ir::IrOp* op = model_.op(static_cast<ir::IrOpId>(op_id));
  return op == nullptr ? nullptr : &op->attr;
}

std::vector<GraphView::TensorId> IrModelView::OpInputs(OpId op_id) const {
  const ir::IrOp* op = model_.op(static_cast<ir::IrOpId>(op_id));
  if (op == nullptr) {
    return {};
  }
  return std::vector<TensorId>(op->inputs.begin(), op->inputs.end());
}

std::vector<GraphView::TensorId> IrModelView::OpOutputs(OpId op_id) const {
  const ir::IrOp* op = model_.op(static_cast<ir::IrOpId>(op_id));
  if (op == nullptr) {
    return {};
  }
  return std::vector<TensorId>(op->outputs.begin(), op->outputs.end());
}

std::optional<GraphView::OpId> IrModelView::Producer(TensorId tensor_id) const {
  const ir::IrTensor* tensor =
      model_.tensor(static_cast<ir::IrTensorId>(tensor_id));
  if (tensor == nullptr || !tensor->producer.has_value()) {
    return std::nullopt;
  }
  const ir::IrOp* prod = model_.op(*tensor->producer);
  if (prod == nullptr) {
    return std::nullopt;
  }
  return prod->id;
}

std::vector<GraphView::OpId> IrModelView::Consumers(TensorId tensor_id) const {
  const ir::IrTensor* tensor =
      model_.tensor(static_cast<ir::IrTensorId>(tensor_id));
  if (tensor == nullptr) {
    return {};
  }
  std::vector<OpId> result;
  result.reserve(tensor->consumers.size());
  for (const ir::IrOpId consumer_id : tensor->consumers) {
    if (model_.op(consumer_id) != nullptr) {
      result.push_back(consumer_id);
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

BHWC IrModelView::TensorShape(TensorId tensor_id) const {
  const ir::IrTensor* tensor =
      model_.tensor(static_cast<ir::IrTensorId>(tensor_id));
  return tensor == nullptr ? BHWC() : tensor->desc.GetBHWCShape();
}

bool IrModelView::IsGraphInput(TensorId tensor_id) const {
  return model_.IsGraphInput(static_cast<ir::IrTensorId>(tensor_id));
}

bool IrModelView::IsGraphOutput(TensorId tensor_id) const {
  return model_.IsGraphOutput(static_cast<ir::IrTensorId>(tensor_id));
}

std::vector<GraphView::OpId> IrModelView::AllOps() const {
  const auto& ops = model_.ops();
  std::vector<OpId> result;
  result.reserve(ops.size());
  for (const auto& op : ops) {
    if (op != nullptr) {
      result.push_back(op->id);
    }
  }
  return result;
}

// --- SubgraphMatch ---

std::optional<GraphView::OpId> SubgraphMatch::Op(PatternOp op) const {
  if (!op.valid() || static_cast<size_t>(op.index) >= bound_ops_.size() ||
      bound_ops_[op.index].empty()) {
    return std::nullopt;
  }
  return bound_ops_[op.index].front();
}

std::optional<GraphView::OpId> SubgraphMatch::Op(std::string_view name) const {
  const auto it = op_name_to_idx_.find(name);
  if (it == op_name_to_idx_.end()) {
    return std::nullopt;
  }
  const int idx = it->second;
  if (bound_ops_[idx].empty()) {
    return std::nullopt;
  }
  return bound_ops_[idx].front();
}

absl::Span<const GraphView::OpId> SubgraphMatch::Ops(PatternOp op) const {
  if (!op.valid() || static_cast<size_t>(op.index) >= bound_ops_.size()) {
    return {};
  }
  return absl::MakeConstSpan(bound_ops_[op.index]);
}

absl::Span<const GraphView::OpId> SubgraphMatch::Ops(
    std::string_view name) const {
  const auto it = op_name_to_idx_.find(name);
  if (it == op_name_to_idx_.end()) {
    return {};
  }
  return absl::MakeConstSpan(bound_ops_[it->second]);
}

std::optional<GraphView::TensorId> SubgraphMatch::Tensor(
    PatternTensor tensor) const {
  if (!tensor.valid() ||
      static_cast<size_t>(tensor.index) >= bound_tensors_.size()) {
    return std::nullopt;
  }
  return bound_tensors_[tensor.index];
}

std::optional<GraphView::TensorId> SubgraphMatch::Tensor(
    std::string_view name) const {
  const auto it = tensor_name_to_idx_.find(name);
  if (it == tensor_name_to_idx_.end()) {
    return std::nullopt;
  }
  return bound_tensors_[it->second];
}

// --- SubgraphPattern matching engine ---

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, GraphView::OpId anchor_op_id) const {
  return MatchFromIndex(view, default_anchor_op_, anchor_op_id,
                        [](GraphView::OpId) { return false; });
}

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, GraphView::OpId anchor_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const {
  return MatchFromIndex(view, default_anchor_op_, anchor_op_id, is_consumed);
}

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, PatternOp anchor,
    GraphView::OpId anchor_op_id) const {
  return MatchFromIndex(view, anchor.index, anchor_op_id,
                        [](GraphView::OpId) { return false; });
}

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, PatternOp anchor, GraphView::OpId anchor_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const {
  return MatchFromIndex(view, anchor.index, anchor_op_id, is_consumed);
}

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, std::string_view anchor_name,
    GraphView::OpId anchor_op_id) const {
  return Match(view, anchor_name, anchor_op_id,
               [](GraphView::OpId) { return false; });
}

std::optional<SubgraphMatch> SubgraphPattern::Match(
    const GraphView& view, std::string_view anchor_name,
    GraphView::OpId anchor_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const {
  const auto it = op_name_to_idx_.find(anchor_name);
  if (it == op_name_to_idx_.end()) {
    return std::nullopt;
  }
  return MatchFromIndex(view, it->second, anchor_op_id, is_consumed);
}

std::vector<SubgraphMatch> SubgraphPattern::FindAllMatches(
    const GraphView& view) const {
  return FindAllMatches(view, [](GraphView::OpId) { return false; });
}

std::vector<SubgraphMatch> SubgraphPattern::FindAllMatches(
    const GraphView& view,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const {
  std::vector<SubgraphMatch> matches;
  if (!is_connected_ || default_anchor_op_ < 0 ||
      static_cast<size_t>(default_anchor_op_) >= ops_.size()) {
    return matches;
  }
  const std::optional<OperationType> anchor_type =
      ops_[default_anchor_op_].op_type;
  absl::flat_hash_set<GraphView::OpId> claimed;
  const auto is_unavailable = [&](GraphView::OpId op_id) {
    return is_consumed(op_id) || claimed.contains(op_id);
  };

  for (const GraphView::OpId op_id : view.AllOps()) {
    if (is_unavailable(op_id)) {
      continue;
    }
    if (anchor_type.has_value() && view.OpType(op_id) != *anchor_type) {
      continue;
    }
    std::optional<SubgraphMatch> match =
        MatchFromIndex(view, default_anchor_op_, op_id, is_unavailable);
    if (match.has_value()) {
      claimed.insert(match->matched_ops().begin(), match->matched_ops().end());
      matches.push_back(std::move(*match));
    }
  }
  return matches;
}

class SubgraphPattern::Matcher {
 public:
  Matcher(const GraphView& view, const SubgraphPattern& pattern,
          absl::FunctionRef<bool(GraphView::OpId)> is_consumed)
      : view_(view),
        pattern_(pattern),
        is_consumed_(is_consumed),
        bound_tensors_(pattern.tensors_.size()),
        op_bound_(pattern.ops_.size(), false),
        bound_ops_(pattern.ops_.size()) {}

  std::optional<SubgraphMatch> Run(int anchor_idx,
                                   GraphView::OpId anchor_op_id) {
    if (!TryMatchRequiredOp(anchor_idx, anchor_op_id)) {
      return std::nullopt;
    }
    SubgraphMatch match;
    match.bound_ops_ = std::move(bound_ops_);
    match.matched_ops_.reserve(used_graph_ops_.size());
    for (const auto& op_ids : match.bound_ops_) {
      match.matched_ops_.insert(match.matched_ops_.end(), op_ids.begin(),
                                op_ids.end());
    }
    match.bound_tensors_.reserve(bound_tensors_.size());
    for (const std::optional<GraphView::TensorId>& tid : bound_tensors_) {
      match.bound_tensors_.push_back(tid.value());
    }
    match.op_name_to_idx_ = pattern_.op_name_to_idx_;
    match.tensor_name_to_idx_ = pattern_.tensor_name_to_idx_;
    return match;
  }

 private:
  bool TryBindTensor(int tensor_idx, GraphView::TensorId g_tid,
                     std::vector<int>& newly_bound) {
    if (bound_tensors_[tensor_idx].has_value()) {
      return *bound_tensors_[tensor_idx] == g_tid;
    }
    bound_tensors_[tensor_idx] = g_tid;
    newly_bound.push_back(tensor_idx);
    return true;
  }

  void UndoTensors(const std::vector<int>& newly_bound) {
    for (const int idx : newly_bound) {
      bound_tensors_[idx].reset();
    }
  }

  bool OpMatchesBasics(const OpNode& p_op, GraphView::OpId g_op) const {
    if (!view_.HasOp(g_op) || is_consumed_(g_op) ||
        used_graph_ops_.contains(g_op)) {
      return false;
    }
    if (p_op.op_type.has_value() && view_.OpType(g_op) != *p_op.op_type) {
      return false;
    }
    if (view_.OpInputs(g_op).size() != p_op.input_tensors.size() ||
        view_.OpOutputs(g_op).size() != 1) {
      return false;
    }
    if (p_op.predicate && !p_op.predicate(view_, g_op)) {
      return false;
    }
    return true;
  }

  bool ValidateMatch() const {
    // 1. External Input() placeholders must be produced outside matched ops.
    for (size_t i = 0; i < pattern_.tensors_.size(); ++i) {
      if (pattern_.tensors_[i].producer_op != -1) {
        continue;
      }
      if (!bound_tensors_[i].has_value()) {
        return false;
      }
      const std::optional<GraphView::OpId> prod =
          view_.Producer(*bound_tensors_[i]);
      if (prod.has_value() && used_graph_ops_.contains(*prod)) {
        return false;
      }
    }

    // 2. Collect exposed graph tensors (marked AllowExternalUse or leaf).
    absl::flat_hash_set<GraphView::TensorId> exposed_tensors;
    for (size_t i = 0; i < pattern_.tensors_.size(); ++i) {
      if (pattern_.tensors_[i].allow_external_use &&
          bound_tensors_[i].has_value()) {
        exposed_tensors.insert(*bound_tensors_[i]);
      }
    }

    // 3. Every non-exposed output of every matched op must stay internal.
    for (const GraphView::OpId op_id : used_graph_ops_) {
      for (const GraphView::TensorId out_tid : view_.OpOutputs(op_id)) {
        if (exposed_tensors.contains(out_tid)) {
          continue;
        }
        if (view_.IsGraphOutput(out_tid)) {
          return false;
        }
        for (const GraphView::OpId consumer : view_.Consumers(out_tid)) {
          if (!used_graph_ops_.contains(consumer)) {
            return false;
          }
        }
      }
    }

    // 4. Matched op set must be convex in the DAG (cycle-free fusion).
    return IsConvexSubgraph(view_, used_graph_ops_);
  }

  bool TryMatchRequiredOp(int op_idx, GraphView::OpId g_op) {
    const OpNode& p_op = pattern_.ops_[op_idx];
    if (!OpMatchesBasics(p_op, g_op)) {
      return false;
    }
    const std::vector<GraphView::TensorId> g_inputs = view_.OpInputs(g_op);
    const GraphView::TensorId g_output = view_.OpOutputs(g_op)[0];

    auto try_binding =
        [&](absl::Span<const GraphView::TensorId> ordered_inputs) -> bool {
      std::vector<int> newly_bound;
      newly_bound.reserve(ordered_inputs.size() + 1);
      for (size_t i = 0; i < ordered_inputs.size(); ++i) {
        if (!TryBindTensor(p_op.input_tensors[i], ordered_inputs[i],
                           newly_bound)) {
          UndoTensors(newly_bound);
          return false;
        }
      }
      if (!TryBindTensor(p_op.output_tensor, g_output, newly_bound)) {
        UndoTensors(newly_bound);
        return false;
      }

      op_bound_[op_idx] = true;
      bound_ops_[op_idx] = {g_op};
      used_graph_ops_.insert(g_op);
      ++num_bound_ops_;

      if (Search()) {
        return true;
      }

      --num_bound_ops_;
      used_graph_ops_.erase(g_op);
      bound_ops_[op_idx].clear();
      op_bound_[op_idx] = false;
      UndoTensors(newly_bound);
      return false;
    };

    if (try_binding(g_inputs)) {
      return true;
    }
    if (p_op.commutative && g_inputs.size() == 2 &&
        g_inputs[0] != g_inputs[1]) {
      const GraphView::TensorId swapped[2] = {g_inputs[1], g_inputs[0]};
      if (try_binding(swapped)) {
        return true;
      }
    }
    return false;
  }

  bool MatchChainUpstream(int op_idx, GraphView::TensorId out_tid) {
    const OpNode& p_op = pattern_.ops_[op_idx];
    std::vector<GraphView::TensorId> chain_tensors = {out_tid};
    std::vector<GraphView::OpId> rev_ops;
    absl::flat_hash_set<GraphView::OpId> chain_seen;

    while (static_cast<int>(rev_ops.size()) < p_op.max_count) {
      const std::optional<GraphView::OpId> prod =
          view_.Producer(chain_tensors.back());
      if (!prod.has_value() || chain_seen.contains(*prod) ||
          !OpMatchesBasics(p_op, *prod)) {
        break;
      }
      chain_seen.insert(*prod);
      rev_ops.push_back(*prod);
      chain_tensors.push_back(view_.OpInputs(*prod)[0]);
    }

    // Try longest valid chain first (greedy), backtracking down to min_count.
    for (int k = static_cast<int>(rev_ops.size()); k >= p_op.min_count; --k) {
      std::vector<int> newly_bound;
      if (!TryBindTensor(p_op.input_tensors[0], chain_tensors[k],
                         newly_bound)) {
        continue;
      }
      std::vector<GraphView::OpId> chain_ops;
      chain_ops.reserve(k);
      for (int i = k - 1; i >= 0; --i) {
        chain_ops.push_back(rev_ops[i]);
        used_graph_ops_.insert(rev_ops[i]);
      }
      bound_ops_[op_idx] = std::move(chain_ops);
      op_bound_[op_idx] = true;
      ++num_bound_ops_;

      if (Search()) {
        return true;
      }

      --num_bound_ops_;
      op_bound_[op_idx] = false;
      for (const GraphView::OpId id : bound_ops_[op_idx]) {
        used_graph_ops_.erase(id);
      }
      bound_ops_[op_idx].clear();
      UndoTensors(newly_bound);
    }
    return false;
  }

  bool MatchChainDownstream(int op_idx, GraphView::TensorId cur_tid,
                            std::vector<GraphView::OpId>& cur_chain) {
    const OpNode& p_op = pattern_.ops_[op_idx];
    const int cur_len = static_cast<int>(cur_chain.size());

    // Try extending further first (greedy longest-first).
    if (cur_len < p_op.max_count &&
        (cur_len == 0 || !view_.IsGraphOutput(cur_tid))) {
      for (const GraphView::OpId consumer : view_.Consumers(cur_tid)) {
        if (!OpMatchesBasics(p_op, consumer)) {
          continue;
        }
        const GraphView::TensorId next_tid = view_.OpOutputs(consumer)[0];
        used_graph_ops_.insert(consumer);
        cur_chain.push_back(consumer);
        if (MatchChainDownstream(op_idx, next_tid, cur_chain)) {
          return true;
        }
        cur_chain.pop_back();
        used_graph_ops_.erase(consumer);
      }
    }

    if (cur_len >= p_op.min_count) {
      std::vector<int> newly_bound;
      if (TryBindTensor(p_op.output_tensor, cur_tid, newly_bound)) {
        bound_ops_[op_idx] = cur_chain;
        op_bound_[op_idx] = true;
        ++num_bound_ops_;
        if (Search()) {
          return true;
        }
        --num_bound_ops_;
        op_bound_[op_idx] = false;
        bound_ops_[op_idx].clear();
        UndoTensors(newly_bound);
      }
    }
    return false;
  }

  bool Search() {
    if (num_bound_ops_ == static_cast<int>(pattern_.ops_.size())) {
      return ValidateMatch();
    }

    // Priority 1: Unbound required op whose output tensor is already bound
    // (at most 1 producer candidate -> O(1), zero branching).
    for (int i = 0; i < static_cast<int>(pattern_.ops_.size()); ++i) {
      const OpNode& p_op = pattern_.ops_[i];
      if (!op_bound_[i] && p_op.kind == OpKind::kRequired &&
          bound_tensors_[p_op.output_tensor].has_value()) {
        const std::optional<GraphView::OpId> prod =
            view_.Producer(*bound_tensors_[p_op.output_tensor]);
        if (!prod.has_value()) {
          return false;
        }
        return TryMatchRequiredOp(i, *prod);
      }
    }

    // Priority 2: Unbound optional/repeated op whose output tensor is bound.
    for (int i = 0; i < static_cast<int>(pattern_.ops_.size()); ++i) {
      const OpNode& p_op = pattern_.ops_[i];
      if (!op_bound_[i] && p_op.kind != OpKind::kRequired &&
          bound_tensors_[p_op.output_tensor].has_value()) {
        return MatchChainUpstream(i, *bound_tensors_[p_op.output_tensor]);
      }
    }

    // Priority 3: Unbound required op with a bound input tensor, choosing the
    // minimum-fanout consumer list (MRV heuristic).
    int best_op = -1;
    std::vector<GraphView::OpId> best_consumers;
    for (int i = 0; i < static_cast<int>(pattern_.ops_.size()); ++i) {
      const OpNode& p_op = pattern_.ops_[i];
      if (op_bound_[i] || p_op.kind != OpKind::kRequired) {
        continue;
      }
      for (const int in_t : p_op.input_tensors) {
        if (!bound_tensors_[in_t].has_value()) {
          continue;
        }
        std::vector<GraphView::OpId> consumers =
            view_.Consumers(*bound_tensors_[in_t]);
        if (best_op == -1 || consumers.size() < best_consumers.size()) {
          best_op = i;
          best_consumers = std::move(consumers);
        }
      }
    }
    if (best_op != -1) {
      for (const GraphView::OpId candidate : best_consumers) {
        if (TryMatchRequiredOp(best_op, candidate)) {
          return true;
        }
      }
      return false;
    }

    // Priority 4: Unbound optional/repeated op whose input tensor is bound.
    for (int i = 0; i < static_cast<int>(pattern_.ops_.size()); ++i) {
      const OpNode& p_op = pattern_.ops_[i];
      if (!op_bound_[i] && p_op.kind != OpKind::kRequired &&
          bound_tensors_[p_op.input_tensors[0]].has_value()) {
        std::vector<GraphView::OpId> cur_chain;
        return MatchChainDownstream(i, *bound_tensors_[p_op.input_tensors[0]],
                                    cur_chain);
      }
    }

    return false;
  }

  const GraphView& view_;
  const SubgraphPattern& pattern_;
  absl::FunctionRef<bool(GraphView::OpId)> is_consumed_;

  std::vector<std::optional<GraphView::TensorId>> bound_tensors_;
  std::vector<bool> op_bound_;
  std::vector<std::vector<GraphView::OpId>> bound_ops_;
  absl::flat_hash_set<GraphView::OpId> used_graph_ops_;
  int num_bound_ops_ = 0;
};

std::optional<SubgraphMatch> SubgraphPattern::MatchFromIndex(
    const GraphView& view, int anchor_idx, GraphView::OpId anchor_op_id,
    absl::FunctionRef<bool(GraphView::OpId)> is_consumed) const {
  if (!is_connected_ || anchor_idx < 0 ||
      static_cast<size_t>(anchor_idx) >= ops_.size() ||
      ops_[anchor_idx].kind != OpKind::kRequired) {
    return std::nullopt;
  }
  if (!view.HasOp(anchor_op_id) || is_consumed(anchor_op_id)) {
    return std::nullopt;
  }

  Matcher matcher(view, *this, is_consumed);
  return matcher.Run(anchor_idx, anchor_op_id);
}

// --- PatternBuilder ---

PatternTensor PatternBuilder::Input(std::string_view name) {
  const int idx = static_cast<int>(pattern_.tensors_.size());
  SubgraphPattern::TensorNode node;
  node.name = std::string(name);
  node.producer_op = -1;
  pattern_.tensors_.push_back(std::move(node));
  if (!name.empty()) {
    const auto [it, inserted] =
        pattern_.tensor_name_to_idx_.emplace(std::string(name), idx);
    ABSL_QCHECK(inserted) << "Duplicate pattern tensor name: " << name;
  }
  return PatternTensor{idx};
}

PatternOp PatternBuilder::Op(std::string_view name, OperationType op_type,
                             std::vector<PatternTensor> inputs,
                             OpPredicate predicate) {
  return AddOpNode(name, SubgraphPattern::OpKind::kRequired, op_type,
                   std::move(inputs), /*commutative=*/false, /*min_count=*/1,
                   /*max_count=*/1, std::move(predicate));
}

PatternOp PatternBuilder::AnyOp(std::string_view name,
                                std::vector<PatternTensor> inputs,
                                OpPredicate predicate) {
  return AddOpNode(name, SubgraphPattern::OpKind::kRequired, std::nullopt,
                   std::move(inputs), /*commutative=*/false, /*min_count=*/1,
                   /*max_count=*/1, std::move(predicate));
}

PatternOp PatternBuilder::CommutativeOp(std::string_view name,
                                        OperationType op_type,
                                        PatternTensor lhs, PatternTensor rhs,
                                        OpPredicate predicate) {
  return AddOpNode(name, SubgraphPattern::OpKind::kRequired, op_type,
                   {lhs, rhs}, /*commutative=*/true, /*min_count=*/1,
                   /*max_count=*/1, std::move(predicate));
}

PatternOp PatternBuilder::OptionalOp(std::string_view name,
                                     OperationType op_type, PatternTensor input,
                                     OpPredicate predicate) {
  return AddOpNode(name, SubgraphPattern::OpKind::kOptional, op_type, {input},
                   /*commutative=*/false, /*min_count=*/0, /*max_count=*/1,
                   std::move(predicate));
}

PatternOp PatternBuilder::RepeatedOp(std::string_view name,
                                     OperationType op_type, PatternTensor input,
                                     OpPredicate predicate, int min_count,
                                     int max_count) {
  ABSL_QCHECK_GE(min_count, 0);
  ABSL_QCHECK_GE(max_count, min_count);
  return AddOpNode(name, SubgraphPattern::OpKind::kRepeated, op_type, {input},
                   /*commutative=*/false, min_count, max_count,
                   std::move(predicate));
}

void PatternBuilder::AllowExternalUse(PatternTensor tensor) {
  ABSL_QCHECK(tensor.valid() &&
              static_cast<size_t>(tensor.index) < pattern_.tensors_.size());
  pattern_.tensors_[tensor.index].allow_external_use = true;
}

void PatternBuilder::NameTensor(PatternTensor tensor, std::string_view name) {
  ABSL_QCHECK(tensor.valid() &&
              static_cast<size_t>(tensor.index) < pattern_.tensors_.size());
  ABSL_QCHECK(!name.empty());
  pattern_.tensors_[tensor.index].name = std::string(name);
  const auto [it, inserted] =
      pattern_.tensor_name_to_idx_.emplace(std::string(name), tensor.index);
  ABSL_QCHECK(inserted) << "Duplicate pattern tensor name: " << name;
}

void PatternBuilder::SetAnchor(PatternOp op) {
  ABSL_QCHECK(op.valid() &&
              static_cast<size_t>(op.index) < pattern_.ops_.size());
  ABSL_QCHECK(pattern_.ops_[op.index].kind ==
              SubgraphPattern::OpKind::kRequired)
      << "Pattern anchor must be a required op.";
  pattern_.default_anchor_op_ = op.index;
}

PatternOp PatternBuilder::AddOpNode(std::string_view name,
                                    SubgraphPattern::OpKind kind,
                                    std::optional<OperationType> op_type,
                                    std::vector<PatternTensor> inputs,
                                    bool commutative, int min_count,
                                    int max_count, OpPredicate predicate) {
  const int op_idx = static_cast<int>(pattern_.ops_.size());
  const int out_tensor_idx = static_cast<int>(pattern_.tensors_.size());

  SubgraphPattern::OpNode op_node;
  op_node.name = std::string(name);
  op_node.kind = kind;
  op_node.op_type = op_type;
  op_node.input_tensors.reserve(inputs.size());
  for (int slot = 0; slot < static_cast<int>(inputs.size()); ++slot) {
    const PatternTensor in = inputs[slot];
    ABSL_QCHECK(in.valid() &&
                static_cast<size_t>(in.index) < pattern_.tensors_.size());
    op_node.input_tensors.push_back(in.index);
    pattern_.tensors_[in.index].consumers.push_back({op_idx, slot});
  }
  op_node.output_tensor = out_tensor_idx;
  op_node.commutative = commutative;
  op_node.min_count = min_count;
  op_node.max_count = max_count;
  op_node.predicate = std::move(predicate);

  SubgraphPattern::TensorNode out_tensor;
  out_tensor.producer_op = op_idx;

  pattern_.ops_.push_back(std::move(op_node));
  pattern_.tensors_.push_back(std::move(out_tensor));

  if (!name.empty()) {
    const auto [it, inserted] =
        pattern_.op_name_to_idx_.emplace(std::string(name), op_idx);
    ABSL_QCHECK(inserted) << "Duplicate pattern op name: " << name;
  }

  return PatternOp{op_idx, PatternTensor{out_tensor_idx}};
}

SubgraphPattern PatternBuilder::Build() {
  // Leaf outputs (produced by a pattern op with no downstream pattern consumer)
  // are automatically exposed as fused subgraph outputs.
  for (SubgraphPattern::TensorNode& tensor : pattern_.tensors_) {
    if (tensor.producer_op >= 0 && tensor.consumers.empty()) {
      tensor.allow_external_use = true;
    }
  }

  // Pick default anchor as the first required op if none was explicitly set.
  if (pattern_.default_anchor_op_ < 0) {
    for (int i = 0; i < static_cast<int>(pattern_.ops_.size()); ++i) {
      if (pattern_.ops_[i].kind == SubgraphPattern::OpKind::kRequired) {
        pattern_.default_anchor_op_ = i;
        break;
      }
    }
  }

  // Check connectivity of all ops from the default anchor over the undirected
  // bipartite op-tensor graph.
  pattern_.is_connected_ = false;
  if (pattern_.default_anchor_op_ >= 0) {
    std::vector<bool> visited_op(pattern_.ops_.size(), false);
    std::vector<bool> visited_tensor(pattern_.tensors_.size(), false);
    std::queue<int> op_queue;
    visited_op[pattern_.default_anchor_op_] = true;
    op_queue.push(pattern_.default_anchor_op_);
    int visited_op_count = 1;

    auto visit_tensor = [&](int t_idx) {
      if (visited_tensor[t_idx]) {
        return;
      }
      visited_tensor[t_idx] = true;
      const SubgraphPattern::TensorNode& tn = pattern_.tensors_[t_idx];
      if (tn.producer_op >= 0 && !visited_op[tn.producer_op]) {
        visited_op[tn.producer_op] = true;
        ++visited_op_count;
        op_queue.push(tn.producer_op);
      }
      for (const SubgraphPattern::ConsumerEdge& edge : tn.consumers) {
        if (!visited_op[edge.op_idx]) {
          visited_op[edge.op_idx] = true;
          ++visited_op_count;
          op_queue.push(edge.op_idx);
        }
      }
    };

    while (!op_queue.empty()) {
      const int cur = op_queue.front();
      op_queue.pop();
      const SubgraphPattern::OpNode& op = pattern_.ops_[cur];
      for (const int in_t : op.input_tensors) {
        visit_tensor(in_t);
      }
      visit_tensor(op.output_tensor);
    }

    pattern_.is_connected_ =
        visited_op_count == static_cast<int>(pattern_.ops_.size());
  }

  SubgraphPattern built = std::move(pattern_);
  pattern_ = SubgraphPattern();
  return built;
}

}  // namespace ml_drift
