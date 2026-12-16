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

#include <vector>

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/shape.h"

namespace ml_drift {
namespace {

// Builds `concat(srcs, axis)` with GpuModelBuilder, checks the dst shape and
// assembles the GPU model (which generates the kernel code).
void BuildAndCheckConcat(const std::vector<BHWDC>& src_shapes, Axis axis,
                         const BHWDC& expected_dst_shape) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kWebGpu;
  GpuModelBuilder builder(gpu_info, {});

  std::vector<GpuModelBuilder::TensorHandle> srcs;
  std::vector<ValueId> src_ids;
  for (const BHWDC& shape : src_shapes) {
    srcs.push_back(builder.AddTensor(shape, DataType::kFloat32));
    src_ids.push_back(srcs.back().id);
  }

  GpuModelBuilder::TensorHandle dst = builder.Concat(srcs, axis);

  // The dst must keep the Depth axis of the inputs.
  EXPECT_EQ(dst.tensor_desc.GetBHWDCShape(), expected_dst_shape);
  EXPECT_EQ(dst.tensor_desc.HasAxis(Axis::kDepth), expected_dst_shape.d > 1);

  // GetGpuModel() calls AssembleCode(). Before the fix this failed with
  // "Unable to parse sc coord for Channels axis" for rank-5 inputs, because
  // the concat kernel read 5D src tensors with 4D (X, Y, S) coordinates.
  GpuModel gpu_model;
  const std::vector<ValueId> dst_ids = {dst.id};
  ABSL_EXPECT_OK(builder.GetGpuModel(src_ids, dst_ids, &gpu_model));
}

// Reduced from DETR's sine position embedding:
//   stack([sin(pos[..., 0::2]), cos(pos[..., 1::2])], dim=4)
// i.e. [1,7,7,64,1] ++ [1,7,7,64,1] -> [1,7,7,64,2] on the last axis.
TEST(GpuModelBuilderConcatTest, Rank5ConcatOnChannels) {
  BuildAndCheckConcat({BHWDC(1, 7, 7, 64, 1), BHWDC(1, 7, 7, 64, 1)},
                      Axis::kChannels, BHWDC(1, 7, 7, 64, 2));
}

TEST(GpuModelBuilderConcatTest, Rank5BatchedConcatOnChannels) {
  BuildAndCheckConcat({BHWDC(2, 3, 4, 5, 3), BHWDC(2, 3, 4, 5, 6)},
                      Axis::kChannels, BHWDC(2, 3, 4, 5, 9));
}

TEST(GpuModelBuilderConcatTest, Rank5ConcatOnDepth) {
  BuildAndCheckConcat({BHWDC(1, 3, 4, 2, 5), BHWDC(1, 3, 4, 3, 5)},
                      Axis::kDepth, BHWDC(1, 3, 4, 5, 5));
}

TEST(GpuModelBuilderConcatTest, Rank5ConcatOnWidth) {
  BuildAndCheckConcat({BHWDC(1, 3, 4, 2, 5), BHWDC(1, 3, 6, 2, 5)},
                      Axis::kWidth, BHWDC(1, 3, 10, 2, 5));
}

// Regression guard: 4D concat behaves as before (no Depth axis on dst).
TEST(GpuModelBuilderConcatTest, Rank4ConcatOnChannelsUnchanged) {
  BuildAndCheckConcat({BHWDC(1, 7, 7, 1, 3), BHWDC(1, 7, 7, 1, 5)},
                      Axis::kChannels, BHWDC(1, 7, 7, 1, 8));
}

}  // namespace
}  // namespace ml_drift
