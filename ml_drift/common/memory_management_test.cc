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

#include "ml_drift/common/memory_management.h"

#include <cstddef>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/status.h"
#include "ml_drift/common/memory_management/types.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/types.h"

namespace ml_drift {
namespace {

using ::testing::ElementsAre;

TEST(Model, EmptyAssignment) {
  ObjectsAssignment<size_t> objects_assignment;
  OffsetsAssignment result = ObjectsToOffsets(objects_assignment);
  EXPECT_TRUE(result.offsets.empty());
  EXPECT_EQ(result.total_size, 0);
}

TEST(Model, OneObjectAssignment) {
  ObjectsAssignment<size_t> objects_assignment;
  objects_assignment.object_sizes = {16};
  objects_assignment.object_ids = {0};
  OffsetsAssignment result = ObjectsToOffsets(objects_assignment);
  EXPECT_EQ(result.total_size, 16);
  EXPECT_THAT(result.offsets, ElementsAre(0));

  objects_assignment.object_ids = {0, 0, 0};
  result = ObjectsToOffsets(objects_assignment);
  EXPECT_EQ(result.total_size, 16);
  EXPECT_THAT(result.offsets, ElementsAre(0, 0, 0));
}

TEST(Model, ManyObjectsAssignment) {
  ObjectsAssignment<size_t> objects_assignment;
  objects_assignment.object_sizes = {16, 8, 32, 32, 4, 16};
  objects_assignment.object_ids = {2, 0, 2, 1, 3, 3, 1, 5};
  OffsetsAssignment result = ObjectsToOffsets(objects_assignment);
  EXPECT_THAT(result.offsets, ElementsAre(24, 0, 24, 16, 56, 56, 16, 92));
}

TEST(Model, EmptyRecords) {
  ObjectsAssignment<size_t> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors({}, MemoryStrategy::kNaive, &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  ABSL_ASSERT_OK(AssignObjectsToTensors({}, MemoryStrategy::kEquality, &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  ABSL_ASSERT_OK(
      AssignObjectsToTensors({}, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  ABSL_ASSERT_OK(
      AssignObjectsToTensors({}, MemoryStrategy::kMinCostFlow, &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  ABSL_ASSERT_OK(AssignObjectsToTensors({}, MemoryStrategy::kGreedyByBreadth,
                                   &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  ABSL_ASSERT_OK(
      AssignObjectsToTensors({}, MemoryStrategy::kGreedyBySize, &assignment));
  EXPECT_TRUE(assignment.object_ids.empty());
  EXPECT_TRUE(assignment.object_sizes.empty());

  OffsetsAssignment offsets_assignment;
  ABSL_ASSERT_OK(AssignOffsetsToTensors({}, MemoryStrategy::kGreedyBySize,
                                   &offsets_assignment));
  EXPECT_TRUE(offsets_assignment.offsets.empty());
  EXPECT_EQ(offsets_assignment.total_size, 0);
}

TEST(Model, OneRecord) {
  std::vector<TensorUsageRecord<size_t>> usage_records{
      {/*size=*/16, /*first=*/0, /*last=*/1}};

  ObjectsAssignment<size_t> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kMinCostFlow,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyByBreadth, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16));

  OffsetsAssignment offsets_assignment;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &offsets_assignment));
  EXPECT_THAT(offsets_assignment.offsets, ElementsAre(0));
  EXPECT_EQ(offsets_assignment.total_size, 16);
}

TEST(Model, ChainRecords) {
  std::vector<TensorUsageRecord<size_t>> usage_records{
      {/*size=*/16, /*first=*/0, /*last=*/1},
      {/*size=*/8, /*first=*/1, /*last=*/2},
      {/*size=*/64, /*first=*/2, /*last=*/3},
      {/*size=*/32, /*first=*/3, /*last=*/4},
      {/*size=*/8, /*first=*/4, /*last=*/5},
  };

  ObjectsAssignment<size_t> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16, 8, 64, 32, 8));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 1));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(16, 8, 64, 32));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kMinCostFlow,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 1, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 32));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 1, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 32));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyByBreadth, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 1, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 32));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 1, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 32));

  OffsetsAssignment offsets_assignment;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &offsets_assignment));
  EXPECT_THAT(offsets_assignment.offsets, ElementsAre(0, 64, 0, 64, 0));
  EXPECT_EQ(offsets_assignment.total_size, 96);
}

TEST(Model, ComplexRecords) {
  std::vector<TensorUsageRecord<size_t>> usage_records{
      {/*size=*/32, /*first=*/0, /*last=*/1},
      {/*size=*/32, /*first=*/1, /*last=*/4},
      {/*size=*/8, /*first=*/2, /*last=*/5},
      {/*size=*/16, /*first=*/3, /*last=*/5},
      {/*size=*/8, /*first=*/4, /*last=*/5},
      {/*size=*/64, /*first=*/5, /*last=*/7},
      {/*size=*/8, /*first=*/6, /*last=*/8},
      {/*size=*/8, /*first=*/7, /*last=*/8},
      {/*size=*/16, /*first=*/8, /*last=*/9}};

  ObjectsAssignment<size_t> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(32, 32, 8, 16, 8, 64, 8, 8, 16));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 4, 2, 3));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(32, 32, 8, 16, 8, 64));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kMinCostFlow,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 0, 3, 1, 3, 2, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(32, 64, 8, 8));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 2, 3, 1, 3, 2, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(32, 64, 16, 8));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyByBreadth, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 4, 2, 1, 3, 0, 2, 3, 1));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 16, 8, 8, 32));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(1, 0, 2, 1, 3, 0, 1, 2, 0));
  EXPECT_THAT(assignment.object_sizes, ElementsAre(64, 32, 8, 8));

  OffsetsAssignment offsets_assignment;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(usage_records, MemoryStrategy::kGreedyBySize,
                                   &offsets_assignment));
  EXPECT_THAT(offsets_assignment.offsets,
              ElementsAre(0, 32, 80, 64, 88, 0, 64, 72, 0));
  EXPECT_EQ(offsets_assignment.total_size, 96);
}

TEST(Model, BHWCRecords) {
  std::vector<TensorUsageRecord<BHWC>> usage_records{
      {/*size=*/BHWC(1, 1, 2, 8), /*first=*/0, /*last=*/1},
      {/*size=*/BHWC(1, 1, 2, 8), /*first=*/1, /*last=*/2},
      {/*size=*/BHWC(1, 1, 1, 16), /*first=*/2, /*last=*/4},
      {/*size=*/BHWC(1, 1, 2, 8), /*first=*/3, /*last=*/5},
      {/*size=*/BHWC(1, 1, 8, 2), /*first=*/4, /*last=*/5},
      {/*size=*/BHWC(1, 1, 2, 8), /*first=*/5, /*last=*/7},
      {/*size=*/BHWC(1, 16, 1, 1), /*first=*/6, /*last=*/8},
      {/*size=*/BHWC(16, 1, 1, 1), /*first=*/7, /*last=*/8},
      {/*size=*/BHWC(1, 1, 1, 16), /*first=*/8, /*last=*/9}};

  ObjectsAssignment<BHWC> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(
      assignment.object_sizes,
      ElementsAre(BHWC(1, 1, 2, 8), BHWC(1, 1, 2, 8), BHWC(1, 1, 1, 16),
                  BHWC(1, 1, 2, 8), BHWC(1, 1, 8, 2), BHWC(1, 1, 2, 8),
                  BHWC(1, 16, 1, 1), BHWC(16, 1, 1, 1), BHWC(1, 1, 1, 16)));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 1, 3, 0, 4, 5, 2));
  EXPECT_THAT(
      assignment.object_sizes,
      ElementsAre(BHWC(1, 1, 2, 8), BHWC(1, 1, 2, 8), BHWC(1, 1, 1, 16),
                  BHWC(1, 1, 8, 2), BHWC(1, 16, 1, 1), BHWC(16, 1, 1, 1)));
}

TEST(Model, UInt2Records) {
  std::vector<TensorUsageRecord<uint2>> usage_records{
      {/*size=*/uint2(2, 8), /*first=*/0, /*last=*/1},
      {/*size=*/uint2(2, 8), /*first=*/1, /*last=*/2},
      {/*size=*/uint2(1, 12), /*first=*/2, /*last=*/4},
      {/*size=*/uint2(2, 8), /*first=*/3, /*last=*/5},
      {/*size=*/uint2(8, 2), /*first=*/4, /*last=*/5},
      {/*size=*/uint2(2, 8), /*first=*/5, /*last=*/7},
      {/*size=*/uint2(1, 8), /*first=*/6, /*last=*/8},
      {/*size=*/uint2(2, 8), /*first=*/7, /*last=*/8},
      {/*size=*/uint2(4, 1), /*first=*/8, /*last=*/9}};

  ObjectsAssignment<uint2> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint2(2, 8), uint2(2, 8), uint2(1, 12), uint2(2, 8),
                          uint2(8, 2), uint2(2, 8), uint2(1, 8), uint2(2, 8),
                          uint2(4, 1)));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 0, 3, 1, 4, 0, 5));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint2(2, 8), uint2(2, 8), uint2(1, 12), uint2(8, 2),
                          uint2(1, 8), uint2(4, 1)));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 0, 3, 1, 2, 0, 3));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint2(2, 8), uint2(2, 8), uint2(1, 12), uint2(8, 2)));
}

TEST(Model, UInt3Records) {
  std::vector<TensorUsageRecord<uint3>> usage_records{
      {/*size=*/uint3(1, 2, 8), /*first=*/0, /*last=*/1},
      {/*size=*/uint3(4, 3, 2), /*first=*/1, /*last=*/2},
      {/*size=*/uint3(1, 1, 1), /*first=*/2, /*last=*/4},
      {/*size=*/uint3(2, 4, 1), /*first=*/3, /*last=*/5},
      {/*size=*/uint3(2, 2, 2), /*first=*/4, /*last=*/5},
      {/*size=*/uint3(8, 1, 2), /*first=*/5, /*last=*/7},
      {/*size=*/uint3(1, 2, 1), /*first=*/6, /*last=*/8},
      {/*size=*/uint3(1, 1, 1), /*first=*/7, /*last=*/8},
      {/*size=*/uint3(2, 2, 2), /*first=*/8, /*last=*/9}};

  ObjectsAssignment<uint3> assignment;
  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kNaive,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint3(1, 2, 8), uint3(4, 3, 2), uint3(1, 1, 1),
                          uint3(2, 4, 1), uint3(2, 2, 2), uint3(8, 1, 2),
                          uint3(1, 2, 1), uint3(1, 1, 1), uint3(2, 2, 2)));

  ABSL_ASSERT_OK(AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                                   &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 2, 3, 4, 5, 6, 2, 4));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint3(1, 2, 8), uint3(4, 3, 2), uint3(1, 1, 1),
                          uint3(2, 4, 1), uint3(2, 2, 2), uint3(8, 1, 2),
                          uint3(1, 2, 1)));

  ABSL_ASSERT_OK(AssignObjectsToTensors(
      usage_records, MemoryStrategy::kGreedyInOrder, &assignment));
  EXPECT_THAT(assignment.object_ids, ElementsAre(0, 1, 0, 2, 1, 3, 2, 0, 1));
  EXPECT_THAT(assignment.object_sizes,
              ElementsAre(uint3(1, 2, 8), uint3(4, 3, 2), uint3(2, 4, 1),
                          uint3(8, 1, 2)));
}

TEST(Model, OffsetAssignmentWithAlignment) {
  std::vector<TensorUsageRecord<size_t>> usage_records{
      {/*size=*/16, /*first=*/0, /*last=*/1},
      {/*size=*/8, /*first=*/1, /*last=*/2},
      {/*size=*/64, /*first=*/2, /*last=*/3},
      {/*size=*/32, /*first=*/3, /*last=*/4},
      {/*size=*/8, /*first=*/4, /*last=*/5},
  };

  OffsetsAssignment offsets_assignment;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(
      usage_records, MemoryStrategy::kGreedyBySize, &offsets_assignment,
      /*base_addr_align_bytes=*/128));
  EXPECT_THAT(offsets_assignment.offsets, ElementsAre(0, 128, 0, 128, 0));
  EXPECT_EQ(offsets_assignment.total_size, 160);
}

TEST(Model, EqualityAssignmentWithReallocationGraph) {
  // t0 [0,1], t1 [1,3] (branch A); t2 [2,3] (independent branch B);
  // t3 [4,5] (strictly after branch A, not branch B).
  const UsageGraph reallocation_graph = {
      /*0=*/{3},
      /*1=*/{},
      /*2=*/{},
      /*3=*/{0},
  };

  // size_t uses EqualityAssignmentWithHash.
  std::vector<TensorUsageRecord<size_t>> hash_records{
      {16, 0, 1}, {16, 1, 3}, {16, 2, 3}, {16, 4, 5}};
  ObjectsAssignment<size_t> hash_seq;
  ABSL_ASSERT_OK(AssignObjectsToTensors(hash_records, MemoryStrategy::kEquality,
                                   &hash_seq));
  EXPECT_EQ(hash_seq.object_ids[2], hash_seq.object_ids[0]);

  ObjectsAssignment<size_t> hash_par;
  ABSL_ASSERT_OK(AssignObjectsToTensors(hash_records, MemoryStrategy::kEquality,
                                   &hash_par, &reallocation_graph));
  EXPECT_NE(hash_par.object_ids[2], hash_par.object_ids[0]);
  EXPECT_EQ(hash_par.object_ids[3], hash_par.object_ids[0]);

  const UsageGraph bad_graph = {{}};
  EXPECT_TRUE(absl::IsInvalidArgument(AssignObjectsToTensors(
      hash_records, MemoryStrategy::kEquality, &hash_par, &bad_graph)));

  // uint2 uses EqualityAssignment (unhashable path).
  std::vector<TensorUsageRecord<uint2>> eq_records{{uint2(4, 4), 0, 1},
                                                   {uint2(4, 4), 1, 3},
                                                   {uint2(4, 4), 2, 3},
                                                   {uint2(4, 4), 4, 5}};
  ObjectsAssignment<uint2> eq_seq;
  ABSL_ASSERT_OK(
      AssignObjectsToTensors(eq_records, MemoryStrategy::kEquality, &eq_seq));
  EXPECT_EQ(eq_seq.object_ids[2], eq_seq.object_ids[0]);

  ObjectsAssignment<uint2> eq_par;
  ABSL_ASSERT_OK(AssignObjectsToTensors(eq_records, MemoryStrategy::kEquality,
                                   &eq_par, &reallocation_graph));
  EXPECT_NE(eq_par.object_ids[2], eq_par.object_ids[0]);
  EXPECT_EQ(eq_par.object_ids[3], eq_par.object_ids[0]);
  EXPECT_TRUE(absl::IsInvalidArgument(AssignObjectsToTensors(
      eq_records, MemoryStrategy::kEquality, &eq_par, &bad_graph)));
}

TEST(Model, GreedyBySizeWithReallocationGraph) {
  // t0 [0,1], t1 [1,3] (branch A); t2 [2,3] (independent branch B);
  // t3 [4,5] (strictly after branch A, not branch B).
  const UsageGraph reallocation_graph = {
      /*0=*/{3},
      /*1=*/{},
      /*2=*/{},
      /*3=*/{0},
  };
  std::vector<TensorUsageRecord<size_t>> records{
      {32, 0, 1}, {16, 1, 3}, {32, 2, 3}, {24, 4, 5}};

  ObjectsAssignment<size_t> seq;
  ABSL_ASSERT_OK(AssignObjectsToTensors(records, MemoryStrategy::kGreedyBySize,
                                   &seq));
  EXPECT_EQ(seq.object_ids[2], seq.object_ids[0]);

  ObjectsAssignment<size_t> par;
  ABSL_ASSERT_OK(AssignObjectsToTensors(records, MemoryStrategy::kGreedyBySize,
                                   &par, &reallocation_graph));
  EXPECT_NE(par.object_ids[2], par.object_ids[0]);
  EXPECT_EQ(par.object_ids[3], par.object_ids[0]);

  const UsageGraph bad_graph = {{}};
  EXPECT_TRUE(absl::IsInvalidArgument(AssignObjectsToTensors(
      records, MemoryStrategy::kGreedyBySize, &par, &bad_graph)));

  // Pairwise invalidation: t0 (64) gets obj 0 first, then closer t1 (32) joins
  // obj 0; t2 (64) is compatible with t0 but NOT t1, so t1 joining obj 0 must
  // invalidate obj 0 for t2.
  const UsageGraph pairwise_graph = {
      /*0=*/{1, 2},
      /*1=*/{0},
      /*2=*/{0},
  };
  std::vector<TensorUsageRecord<size_t>> pairwise_records{
      {64, 0, 1}, {32, 2, 3}, {64, 4, 5}};
  ObjectsAssignment<size_t> pairwise;
  ABSL_ASSERT_OK(AssignObjectsToTensors(
      pairwise_records, MemoryStrategy::kGreedyBySize, &pairwise,
      &pairwise_graph));
  EXPECT_EQ(pairwise.object_ids[1], pairwise.object_ids[0]);
  EXPECT_NE(pairwise.object_ids[2], pairwise.object_ids[0]);
  EXPECT_NE(pairwise.object_ids[2], pairwise.object_ids[1]);

  // Offset assignment respects reallocation_graph as well.
  OffsetsAssignment off_seq;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(records, MemoryStrategy::kGreedyBySize,
                                   &off_seq, /*base_addr_align_bytes=*/1));
  EXPECT_EQ(off_seq.offsets[2], off_seq.offsets[0]);

  OffsetsAssignment off_par;
  ABSL_ASSERT_OK(AssignOffsetsToTensors(records, MemoryStrategy::kGreedyBySize,
                                   &off_par, /*base_addr_align_bytes=*/1,
                                   &reallocation_graph));
  EXPECT_NE(off_par.offsets[2], off_par.offsets[0]);
  EXPECT_GE(off_par.total_size, 80);
  EXPECT_EQ(off_par.offsets[3], off_par.offsets[0]);
  EXPECT_TRUE(absl::IsInvalidArgument(AssignOffsetsToTensors(
      records, MemoryStrategy::kGreedyBySize, &off_par,
      /*base_addr_align_bytes=*/1, &bad_graph)));
}

}  // namespace
}  // namespace ml_drift
