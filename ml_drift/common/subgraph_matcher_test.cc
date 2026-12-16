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

#include <any>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/operations.h"
#include "ml_drift/common/shape.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::UnorderedElementsAre;

// Adapters so every generic matcher test runs identically against both
// GraphFloat32View and IrModelView.
class GraphFloat32Harness {
 public:
  GraphView::TensorId AddInput(const BHWC& shape = BHWC(1, 4, 4, 4)) {
    Value* v = graph_.NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v->id;
  }

  std::pair<GraphView::OpId, GraphView::TensorId> AddOp(
      OperationType type, const std::vector<GraphView::TensorId>& inputs,
      std::any attr = {}, const BHWC& out_shape = BHWC(1, 4, 4, 4)) {
    Node* node = graph_.NewNode();
    node->operation.type = ToString(type);
    node->operation.attributes = std::move(attr);
    for (const GraphView::TensorId in_id : inputs) {
      graph_.AddConsumer(node->id, static_cast<ValueId>(in_id));
    }
    Value* out = graph_.NewValue();
    out->tensor.type = DataType::kFloat32;
    out->tensor.shape = out_shape;
    graph_.SetProducer(node->id, out->id);
    return {node->id, out->id};
  }

  void MarkOutput(GraphView::TensorId tid) {
    graph_.AddKnownGraphOutput(graph_.GetValue(static_cast<ValueId>(tid)));
  }

  std::unique_ptr<GraphView> View() const {
    return std::make_unique<GraphFloat32View>(graph_);
  }

 private:
  GraphFloat32 graph_;
};

class IrModelHarness {
 public:
  GraphView::TensorId AddInput(const BHWC& shape = BHWC(1, 4, 4, 4)) {
    ir::IrTensor* t = model_.add_tensor(DataType::kFloat32, shape);
    model_.add_input(t->id);
    return t->id;
  }

  std::pair<GraphView::OpId, GraphView::TensorId> AddOp(
      OperationType type, const std::vector<GraphView::TensorId>& inputs,
      std::any attr = {}, const BHWC& out_shape = BHWC(1, 4, 4, 4)) {
    ir::IrOp* op = model_.add_op();
    op->name = ToString(type);
    op->attr = std::move(attr);
    for (const GraphView::TensorId in_id : inputs) {
      model_.AddConsumer(static_cast<ir::IrTensorId>(in_id), op->id);
    }
    ir::IrTensor* out = model_.add_tensor(DataType::kFloat32, out_shape);
    model_.SetProducer(out->id, op->id);
    return {op->id, out->id};
  }

  void MarkOutput(GraphView::TensorId tid) {
    model_.add_output(static_cast<ir::IrTensorId>(tid));
  }

  std::unique_ptr<GraphView> View() const {
    return std::make_unique<IrModelView>(model_);
  }

 private:
  ir::IrModel model_;
};

template <typename HarnessT>
class SubgraphMatcherTypedTest : public ::testing::Test {
 protected:
  HarnessT harness_;
};

using GraphHarnesses = ::testing::Types<GraphFloat32Harness, IrModelHarness>;
TYPED_TEST_SUITE(SubgraphMatcherTypedTest, GraphHarnesses);

TYPED_TEST(SubgraphMatcherTypedTest, MatchesChainFromAnyAnchor) {
  const auto x = this->harness_.AddInput();
  const auto [conv, t1] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [relu, t2] = this->harness_.AddOp(OperationType::kRelu, {t1});
  const auto [pool, t3] = this->harness_.AddOp(OperationType::kPooling2D, {t2});
  this->harness_.MarkOutput(t3);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  const PatternOp p_relu = b.Op("relu", OperationType::kRelu, {p_conv.output});
  const PatternOp p_pool =
      b.Op("pool", OperationType::kPooling2D, {p_relu.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  for (const auto& [anchor, op_id] :
       std::vector<std::pair<PatternOp, GraphView::OpId>>{
           {p_conv, conv}, {p_relu, relu}, {p_pool, pool}}) {
    const std::optional<SubgraphMatch> match =
        pattern.Match(*view, anchor, op_id);
    ASSERT_TRUE(match.has_value());
    EXPECT_THAT(match->matched_ops(), ElementsAre(conv, relu, pool));
    EXPECT_THAT(match->Op("conv"), Optional(conv));
    EXPECT_THAT(match->Op("relu"), Optional(relu));
    EXPECT_THAT(match->Op("pool"), Optional(pool));
    EXPECT_THAT(match->Tensor("src"), Optional(x));
    EXPECT_THAT(match->Tensor(p_pool.output), Optional(t3));
  }
}

TYPED_TEST(SubgraphMatcherTypedTest, MatchesDiamondAndEnforcesSharedInput) {
  const auto x = this->harness_.AddInput();
  const auto y = this->harness_.AddInput();
  const auto [dw, dw_out] =
      this->harness_.AddOp(OperationType::kDepthwiseConvolution, {x});
  const auto [pool, pool_out] =
      this->harness_.AddOp(OperationType::kPooling2D, {x});
  const auto [concat, concat_out] =
      this->harness_.AddOp(OperationType::kConcat, {dw_out, pool_out});
  this->harness_.MarkOutput(concat_out);

  // Second diamond where pool uses a different input `y` instead of `x`.
  const auto [dw2, dw2_out] =
      this->harness_.AddOp(OperationType::kDepthwiseConvolution, {x});
  const auto [pool2, pool2_out] =
      this->harness_.AddOp(OperationType::kPooling2D, {y});
  const auto [concat2, concat2_out] =
      this->harness_.AddOp(OperationType::kConcat, {dw2_out, pool2_out});
  this->harness_.MarkOutput(concat2_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_dw =
      b.Op("dw", OperationType::kDepthwiseConvolution, {src});
  const PatternOp p_pool = b.Op("pool", OperationType::kPooling2D, {src});
  const PatternOp p_concat =
      b.Op("concat", OperationType::kConcat, {p_dw.output, p_pool.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  const auto valid_match = pattern.Match(*view, p_dw, dw);
  ASSERT_TRUE(valid_match.has_value());
  EXPECT_THAT(valid_match->matched_ops(),
              UnorderedElementsAre(dw, pool, concat));
  EXPECT_THAT(valid_match->Tensor(src), Optional(x));

  // Matching from the pool branch or concat anchor works too.
  EXPECT_TRUE(pattern.Match(*view, p_pool, pool).has_value());
  EXPECT_TRUE(pattern.Match(*view, p_concat, concat).has_value());

  // Separate inputs `x` and `y` must NOT match shared-input diamond.
  EXPECT_FALSE(pattern.Match(*view, p_dw, dw2).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_concat, concat2).has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest, NonCommutativeOpEnforcesOperandOrder) {
  const auto x = this->harness_.AddInput();
  const auto y = this->harness_.AddInput();
  const auto [relu, relu_out] = this->harness_.AddOp(OperationType::kRelu, {x});
  const auto [concat_ab, out_ab] =
      this->harness_.AddOp(OperationType::kConcat, {relu_out, y});
  this->harness_.MarkOutput(out_ab);

  const auto [relu2, relu2_out] =
      this->harness_.AddOp(OperationType::kRelu, {x});
  const auto [concat_ba, out_ba] =
      this->harness_.AddOp(OperationType::kConcat, {y, relu2_out});
  this->harness_.MarkOutput(out_ba);

  PatternBuilder b;
  const PatternTensor in_a = b.Input("a");
  const PatternTensor in_b = b.Input("b");
  const PatternOp p_relu = b.Op("relu", OperationType::kRelu, {in_a});
  const PatternOp p_concat =
      b.Op("concat", OperationType::kConcat, {p_relu.output, in_b});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  EXPECT_TRUE(pattern.Match(*view, p_relu, relu).has_value());
  EXPECT_TRUE(pattern.Match(*view, p_concat, concat_ab).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_relu, relu2).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_concat, concat_ba).has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest, CommutativeOpMatchesEitherOperandOrder) {
  const auto x = this->harness_.AddInput();
  const auto skip = this->harness_.AddInput();

  // Order 1: Add(resize_out, skip)
  const auto [resize1, r1_out] =
      this->harness_.AddOp(OperationType::kResize, {x});
  const auto [add1, a1_out] =
      this->harness_.AddOp(OperationType::kAdd, {r1_out, skip});
  this->harness_.MarkOutput(a1_out);

  // Order 2: Add(skip, resize_out)
  const auto [resize2, r2_out] =
      this->harness_.AddOp(OperationType::kResize, {x});
  const auto [add2, a2_out] =
      this->harness_.AddOp(OperationType::kAdd, {skip, r2_out});
  this->harness_.MarkOutput(a2_out);

  PatternBuilder b;
  const PatternTensor in_x = b.Input("x");
  const PatternTensor in_skip = b.Input("skip");
  const PatternOp p_resize = b.Op("resize", OperationType::kResize, {in_x});
  const PatternOp p_add =
      b.CommutativeOp("add", OperationType::kAdd, p_resize.output, in_skip);
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  for (const auto& [r_id, a_id] :
       std::vector<std::pair<GraphView::OpId, GraphView::OpId>>{
           {resize1, add1}, {resize2, add2}}) {
    const auto m_down = pattern.Match(*view, p_resize, r_id);
    ASSERT_TRUE(m_down.has_value());
    EXPECT_THAT(m_down->Op(p_add), Optional(a_id));
    EXPECT_THAT(m_down->Tensor(in_skip), Optional(skip));

    // Upstream from commutative Add must also match both orders.
    const auto m_up = pattern.Match(*view, p_add, a_id);
    ASSERT_TRUE(m_up.has_value());
    EXPECT_THAT(m_up->Op(p_resize), Optional(r_id));
    EXPECT_THAT(m_up->Tensor(in_skip), Optional(skip));
  }
}

TYPED_TEST(SubgraphMatcherTypedTest, OptionalOpMatchesPresentAndAbsent) {
  const auto x = this->harness_.AddInput();
  // Graph 1: Conv -> Relu -> Pool
  const auto [conv1, c1_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [relu1, r1_out] =
      this->harness_.AddOp(OperationType::kRelu, {c1_out});
  const auto [pool1, p1_out] =
      this->harness_.AddOp(OperationType::kPooling2D, {r1_out});
  this->harness_.MarkOutput(p1_out);

  // Graph 2: Conv -> Pool (no Relu)
  const auto [conv2, c2_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [pool2, p2_out] =
      this->harness_.AddOp(OperationType::kPooling2D, {c2_out});
  this->harness_.MarkOutput(p2_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  const PatternOp p_relu =
      b.OptionalOp("relu", OperationType::kRelu, p_conv.output);
  const PatternOp p_pool =
      b.Op("pool", OperationType::kPooling2D, {p_relu.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();

  // Present case (downstream and upstream).
  for (const auto& [anchor, id] :
       std::vector<std::pair<PatternOp, GraphView::OpId>>{{p_conv, conv1},
                                                          {p_pool, pool1}}) {
    const auto m = pattern.Match(*view, anchor, id);
    ASSERT_TRUE(m.has_value());
    EXPECT_THAT(m->matched_ops(), ElementsAre(conv1, relu1, pool1));
    EXPECT_THAT(m->Op(p_relu), Optional(relu1));
    EXPECT_THAT(m->Tensor(p_relu.output), Optional(r1_out));
  }

  // Absent case (downstream and upstream).
  for (const auto& [anchor, id] :
       std::vector<std::pair<PatternOp, GraphView::OpId>>{{p_conv, conv2},
                                                          {p_pool, pool2}}) {
    const auto m = pattern.Match(*view, anchor, id);
    ASSERT_TRUE(m.has_value());
    EXPECT_THAT(m->matched_ops(), ElementsAre(conv2, pool2));
    EXPECT_EQ(m->Op(p_relu), std::nullopt);
    EXPECT_THAT(m->Ops(p_relu), IsEmpty());
    EXPECT_THAT(m->Tensor(p_relu.output), Optional(c2_out));
  }
}

TYPED_TEST(SubgraphMatcherTypedTest,
           OptionalLeafBacktracksWhenIntermediateEscapes) {
  const auto x = this->harness_.AddInput();
  const auto [conv, conv_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [relu, relu_out] =
      this->harness_.AddOp(OperationType::kRelu, {conv_out});
  const auto [ext, ext_out] =
      this->harness_.AddOp(OperationType::kExp, {conv_out});
  this->harness_.MarkOutput(relu_out);
  this->harness_.MarkOutput(ext_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  const PatternOp p_relu =
      b.OptionalOp("relu", OperationType::kRelu, p_conv.output);
  const SubgraphPattern pattern = b.Build();

  // Fusing relu would hide conv_out which is also consumed by ext; backtracking
  // skips the optional relu so conv_out stays exposed.
  const auto view = this->harness_.View();
  const auto match = pattern.Match(*view, p_conv, conv);
  ASSERT_TRUE(match.has_value());
  EXPECT_THAT(match->matched_ops(), ElementsAre(conv));
  EXPECT_EQ(match->Op(p_relu), std::nullopt);
  EXPECT_THAT(match->Tensor(p_relu.output), Optional(conv_out));
}

TYPED_TEST(SubgraphMatcherTypedTest, RepeatedOpMatchesZeroOneAndMultiple) {
  const auto x = this->harness_.AddInput();

  // 0 QDQs: Resize -> Conv
  const auto [r0, r0_out] = this->harness_.AddOp(OperationType::kResize, {x});
  const auto [c0, c0_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {r0_out});
  this->harness_.MarkOutput(c0_out);

  // 2 QDQs: Resize -> QDQ -> QDQ -> Conv
  const auto [r2, r2_out] = this->harness_.AddOp(OperationType::kResize, {x});
  const auto [q1, q1_out] =
      this->harness_.AddOp(OperationType::kQuantizeAndDequantize, {r2_out});
  const auto [q2, q2_out] =
      this->harness_.AddOp(OperationType::kQuantizeAndDequantize, {q1_out});
  const auto [c2, c2_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {q2_out});
  this->harness_.MarkOutput(c2_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_resize = b.Op("resize", OperationType::kResize, {src});
  const PatternOp p_qdq = b.RepeatedOp(
      "qdq", OperationType::kQuantizeAndDequantize, p_resize.output);
  const PatternOp p_conv =
      b.Op("conv", OperationType::kConvolution2D, {p_qdq.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();

  // 0 QDQs from both anchors.
  for (const auto& [anchor, id] :
       std::vector<std::pair<PatternOp, GraphView::OpId>>{{p_resize, r0},
                                                          {p_conv, c0}}) {
    const auto m = pattern.Match(*view, anchor, id);
    ASSERT_TRUE(m.has_value());
    EXPECT_THAT(m->Ops(p_qdq), IsEmpty());
    EXPECT_THAT(m->matched_ops(), ElementsAre(r0, c0));
  }

  // 2 QDQs from both anchors (must preserve input->output order [q1, q2]).
  for (const auto& [anchor, id] :
       std::vector<std::pair<PatternOp, GraphView::OpId>>{{p_resize, r2},
                                                          {p_conv, c2}}) {
    const auto m = pattern.Match(*view, anchor, id);
    ASSERT_TRUE(m.has_value());
    EXPECT_THAT(m->Ops(p_qdq), ElementsAre(q1, q2));
    EXPECT_THAT(m->matched_ops(), ElementsAre(r2, q1, q2, c2));
  }
}

TYPED_TEST(SubgraphMatcherTypedTest,
           RejectsHiddenIntermediateWithExternalConsumerOrGraphOutput) {
  const auto x = this->harness_.AddInput();

  // Case 1: hidden intermediate has an external consumer.
  const auto [c1, c1_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [r1, r1_out] =
      this->harness_.AddOp(OperationType::kRelu, {c1_out});
  const auto [ext, ext_out] =
      this->harness_.AddOp(OperationType::kExp, {c1_out});
  this->harness_.MarkOutput(r1_out);
  this->harness_.MarkOutput(ext_out);

  // Case 2: hidden intermediate is itself a graph output.
  const auto [c2, c2_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [r2, r2_out] =
      this->harness_.AddOp(OperationType::kRelu, {c2_out});
  this->harness_.MarkOutput(c2_out);
  this->harness_.MarkOutput(r2_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  b.Op("relu", OperationType::kRelu, {p_conv.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  EXPECT_FALSE(pattern.Match(*view, p_conv, c1).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_conv, c2).has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest,
           AllowExternalUsePermitsExposedInteriorOutputAndBacktracksConsumers) {
  const auto x = this->harness_.AddInput();
  const auto [conv, conv_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  // Register external consumer BEFORE relu so consumers[0] is NOT relu.
  const auto [ext, ext_out] =
      this->harness_.AddOp(OperationType::kExp, {conv_out});
  const auto [relu, relu_out] =
      this->harness_.AddOp(OperationType::kRelu, {conv_out});
  this->harness_.MarkOutput(conv_out);
  this->harness_.MarkOutput(ext_out);
  this->harness_.MarkOutput(relu_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  const PatternOp p_relu = b.Op("relu", OperationType::kRelu, {p_conv.output});
  b.AllowExternalUse(p_conv.output);
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  const auto match = pattern.Match(*view, p_conv, conv);
  ASSERT_TRUE(match.has_value());
  EXPECT_THAT(match->matched_ops(), ElementsAre(conv, relu));
  EXPECT_THAT(match->Tensor(p_conv.output), Optional(conv_out));
  EXPECT_THAT(match->Tensor(p_relu.output), Optional(relu_out));
}

TYPED_TEST(SubgraphMatcherTypedTest, RejectsAlreadyConsumedOp) {
  const auto x = this->harness_.AddInput();
  const auto [conv, conv_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [relu, relu_out] =
      this->harness_.AddOp(OperationType::kRelu, {conv_out});
  this->harness_.MarkOutput(relu_out);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  b.Op("relu", OperationType::kRelu, {p_conv.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  // Anchor consumed -> rejected.
  EXPECT_FALSE(pattern
                   .Match(*view, p_conv, conv,
                          [&](GraphView::OpId id) { return id == conv; })
                   .has_value());
  // Downstream op consumed -> rejected.
  EXPECT_FALSE(pattern
                   .Match(*view, p_conv, conv,
                          [&](GraphView::OpId id) { return id == relu; })
                   .has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest,
           RejectsInternalTensorBoundToExternalInput) {
  const auto x = this->harness_.AddInput();
  const auto [conv, conv_out] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [relu, relu_out] =
      this->harness_.AddOp(OperationType::kRelu, {conv_out});
  // Add consumes both relu_out and internal conv_out; an external
  // Input("other") must not bind to conv_out (produced inside the match).
  const auto [add, add_out] =
      this->harness_.AddOp(OperationType::kAdd, {relu_out, conv_out});
  this->harness_.MarkOutput(add_out);

  PatternBuilder b;
  const PatternTensor in_x = b.Input("x");
  const PatternTensor in_other = b.Input("other");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {in_x});
  b.AllowExternalUse(p_conv.output);
  const PatternOp p_relu = b.Op("relu", OperationType::kRelu, {p_conv.output});
  b.Op("add", OperationType::kAdd, {p_relu.output, in_other});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  EXPECT_FALSE(pattern.Match(*view, p_conv, conv).has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest, RejectsNonConvexSubgraphCycle) {
  const auto x = this->harness_.AddInput();

  // 1-hop external path: conv -> t1 -> ext -> ext_out, add(t1, ext_out).
  // Fusing {conv, add} would create cycle F -> ext -> F.
  const auto [conv1, t1] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [ext1, ext1_out] = this->harness_.AddOp(OperationType::kExp, {t1});
  const auto [add1, add1_out] =
      this->harness_.AddOp(OperationType::kAdd, {t1, ext1_out});
  this->harness_.MarkOutput(add1_out);

  // 2-hop external path: conv -> t2 -> e1 -> e2 -> e2_out, add(t2, e2_out).
  const auto [conv2, t2] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [e1, e1_out] = this->harness_.AddOp(OperationType::kExp, {t2});
  const auto [e2, e2_out] = this->harness_.AddOp(OperationType::kLog, {e1_out});
  const auto [add2, add2_out] =
      this->harness_.AddOp(OperationType::kAdd, {t2, e2_out});
  this->harness_.MarkOutput(add2_out);

  // Control (convex): conv -> t3 -> ext -> (out), add(t3, x).
  const auto [conv3, t3] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [ext3, ext3_out] = this->harness_.AddOp(OperationType::kExp, {t3});
  const auto [add3, add3_out] =
      this->harness_.AddOp(OperationType::kAdd, {t3, x});
  this->harness_.MarkOutput(ext3_out);
  this->harness_.MarkOutput(add3_out);

  PatternBuilder b;
  const PatternTensor in_x = b.Input("x");
  const PatternTensor in_other = b.Input("other");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {in_x});
  b.AllowExternalUse(p_conv.output);
  b.Op("add", OperationType::kAdd, {p_conv.output, in_other});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  EXPECT_FALSE(pattern.Match(*view, p_conv, conv1).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_conv, conv2).has_value());
  EXPECT_TRUE(pattern.Match(*view, p_conv, conv3).has_value());
}

TYPED_TEST(SubgraphMatcherTypedTest, FindAllMatchesReturnsDisjointMatches) {
  const auto x = this->harness_.AddInput();
  const auto [c1, t1] =
      this->harness_.AddOp(OperationType::kConvolution2D, {x});
  const auto [r1, t2] = this->harness_.AddOp(OperationType::kRelu, {t1});
  const auto [c2, t3] =
      this->harness_.AddOp(OperationType::kConvolution2D, {t2});
  const auto [r2, t4] = this->harness_.AddOp(OperationType::kRelu, {t3});
  this->harness_.MarkOutput(t4);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  b.Op("relu", OperationType::kRelu, {p_conv.output});
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  const std::vector<SubgraphMatch> matches = pattern.FindAllMatches(*view);
  ASSERT_EQ(matches.size(), 2);
  EXPECT_THAT(matches[0].matched_ops(), ElementsAre(c1, r1));
  EXPECT_THAT(matches[1].matched_ops(), ElementsAre(c2, r2));
}

TYPED_TEST(SubgraphMatcherTypedTest, MatchAttrSafelyRejectsMissingOrWrongAttr) {
  const auto x = this->harness_.AddInput();
  // Op with empty std::any attribute.
  const auto [empty_attr_op, t1] =
      this->harness_.AddOp(OperationType::kRelu, {x});
  this->harness_.MarkOutput(t1);
  // Op with wrong attribute type (ConcatAttributes on a Relu).
  const auto [wrong_attr_op, t2] =
      this->harness_.AddOp(OperationType::kRelu, {x}, ConcatAttributes{});
  this->harness_.MarkOutput(t2);
  // Op with matching ReLUAttributes.
  ReLUAttributes relu_attr;
  relu_attr.activation_max = 6.0f;
  const auto [good_op, t3] =
      this->harness_.AddOp(OperationType::kRelu, {x}, relu_attr);
  this->harness_.MarkOutput(t3);

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_relu =
      b.Op("relu", OperationType::kRelu, {src},
           MatchAttr<ReLUAttributes>([](const ReLUAttributes& attr) {
             return attr.activation_max == 6.0f;
           }));
  const SubgraphPattern pattern = b.Build();

  const auto view = this->harness_.View();
  EXPECT_FALSE(pattern.Match(*view, p_relu, empty_attr_op).has_value());
  EXPECT_FALSE(pattern.Match(*view, p_relu, wrong_attr_op).has_value());
  EXPECT_TRUE(pattern.Match(*view, p_relu, good_op).has_value());
}

TEST(SubgraphMatcherIrModelTest, HandlesTombstonedOpsAndTensorsSafely) {
  ir::IrModel model;
  ir::IrTensor* x = model.add_tensor(DataType::kFloat32, BHWC(1, 4, 4, 4));
  model.add_input(x->id);

  ir::IrOp* dead_relu = model.add_op();
  dead_relu->name = ToString(OperationType::kRelu);
  model.AddConsumer(x->id, dead_relu->id);
  ir::IrTensor* dead_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 4, 4, 4));
  model.SetProducer(dead_out->id, dead_relu->id);

  ir::IrOp* conv = model.add_op();
  conv->name = ToString(OperationType::kConvolution2D);
  model.AddConsumer(dead_out->id, conv->id);
  ir::IrTensor* conv_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 4, 4, 4));
  model.SetProducer(conv_out->id, conv->id);

  ir::IrOp* relu = model.add_op();
  relu->name = ToString(OperationType::kRelu);
  model.AddConsumer(conv_out->id, relu->id);
  ir::IrTensor* relu_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 4, 4, 4));
  model.SetProducer(relu_out->id, relu->id);
  model.add_output(relu_out->id);

  const ir::IrOpId dead_relu_id = dead_relu->id;
  const ir::IrTensorId dead_out_id = dead_out->id;
  ABSL_ASSERT_OK(model.RemoveSimpleOp(dead_relu_id));

  PatternBuilder b;
  const PatternTensor src = b.Input("src");
  const PatternOp p_conv = b.Op("conv", OperationType::kConvolution2D, {src});
  b.Op("relu", OperationType::kRelu, {p_conv.output});
  const SubgraphPattern pattern = b.Build();

  IrModelView view(model);
  // Tombstoned IDs must safely return empty/nullopt rather than crash.
  EXPECT_FALSE(view.HasOp(dead_relu_id));
  EXPECT_EQ(view.Producer(dead_out_id), std::nullopt);
  EXPECT_THAT(view.Consumers(dead_out_id), IsEmpty());

  const std::vector<SubgraphMatch> matches = pattern.FindAllMatches(view);
  ASSERT_EQ(matches.size(), 1);
  EXPECT_THAT(matches[0].matched_ops(), ElementsAre(conv->id, relu->id));
}

}  // namespace
}  // namespace ml_drift
