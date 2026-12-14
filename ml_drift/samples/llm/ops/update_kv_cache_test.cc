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

#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/op_attrs.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/tensor_handle.h"

namespace ml_drift {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TensorHandle AddTensor(GpuModelBuilder& builder, DataType data_type,
                       TensorStorageType storage_type, Layout layout,
                       const BHWC& shape) {
  TensorDescriptor desc(data_type, storage_type, layout);
  desc.SetBHWCShape(shape);
  return builder.AddTensor(desc);
}

int AlignedCacheElements(int batch_size, int head_size, int cache_size) {
  return ((head_size + 3) / 4 * 4) * ((cache_size + 3) / 4 * 4) * batch_size;
}

struct UpdateKVCacheTestInputs {
  TensorHandle src_k;
  TensorHandle src_v;
  TensorHandle params;
  TensorHandle cache_k;
  TensorHandle cache_v;

  std::vector<TensorHandle> AsVector() const {
    return {src_k, src_v, params, cache_k, cache_v};
  }
};

UpdateKVCacheTestInputs MakeValidInputs(GpuModelBuilder& builder,
                                        int batch_size = 2, int seq_len = 3,
                                        int head_size = 12,
                                        int cache_size = 16) {
  const int cache_elements =
      AlignedCacheElements(batch_size, head_size, cache_size);
  return UpdateKVCacheTestInputs{
      .src_k =
          AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                    Layout::kBHWC, BHWC(1, batch_size, seq_len, head_size)),
      .src_v =
          AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                    Layout::kBHWC, BHWC(1, batch_size, seq_len, head_size)),
      .params = AddTensor(builder, DataType::kInt32, TensorStorageType::kBuffer,
                          Layout::kLinear, BHWC(1, 1, 1, 4)),
      .cache_k =
          AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                    Layout::kLinear, BHWC(1, 1, 1, cache_elements)),
      .cache_v =
          AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                    Layout::kLinear, BHWC(1, 1, 1, cache_elements)),
  };
}

OpAttrs MakeValidAttrs(int batch_size = 2, int head_size = 12,
                       int cache_size = 16, int global_cache_size = 32) {
  return OpAttrs{
      {"cache_size", cache_size}, {"global_cache_size", global_cache_size},
      {"batch_size", batch_size}, {"head_size", head_size},
      {"token_offset_index", 0},  {"active_tokens_index", 1},
  };
}

TEST(UpdateKVCacheTest, BuildsOpWithExpectedOutputsBindingsAndArgs) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  auto outputs_or =
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs());
  ASSERT_THAT(outputs_or, IsOk());
  ASSERT_EQ(outputs_or->size(), 2);
  EXPECT_EQ((*outputs_or)[0].id, inputs.cache_k.id);
  EXPECT_EQ((*outputs_or)[1].id, inputs.cache_v.id);

  const auto& op = builder.GetLastGpuOperation();
  ASSERT_NE(op, nullptr);
  EXPECT_THAT(op->GetSrcTensorsNames(),
              ElementsAre("src_k", "src_v", "params"));
  EXPECT_THAT(op->GetDstTensorsNames(), ElementsAre("cache_k", "cache_v"));
  const auto& ints = op->args_.GetIntValues();
  EXPECT_EQ(ints.at("cache_size").value, 16);
  EXPECT_EQ(ints.at("global_cache_size").value, 32);
  EXPECT_EQ(ints.at("batch_size").value, 2);
  EXPECT_EQ(ints.at("head_size").value, 12);
}

TEST(UpdateKVCacheTest, RejectsWrongInputCount) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  EXPECT_THAT(builder.AppendOp(
                  "UpdateKVCache",
                  {inputs.src_k, inputs.src_v, inputs.params, inputs.cache_k},
                  MakeValidAttrs()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

struct NonPositiveAttrCase {
  std::string name;
  int cache_size = 16;
  int global_cache_size = 32;
  int batch_size = 2;
  int head_size = 12;
};

class UpdateKVCacheNonPositiveAttrTest
    : public ::testing::TestWithParam<NonPositiveAttrCase> {};

TEST_P(UpdateKVCacheNonPositiveAttrTest, RejectsNonPositiveAttribute) {
  const NonPositiveAttrCase& tc = GetParam();
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(),
                       MakeValidAttrs(tc.batch_size, tc.head_size,
                                      tc.cache_size, tc.global_cache_size)),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidDims, UpdateKVCacheNonPositiveAttrTest,
    ::testing::Values(
        NonPositiveAttrCase{.name = "ZeroCacheSize", .cache_size = 0},
        NonPositiveAttrCase{.name = "ZeroGlobalCacheSize",
                            .global_cache_size = 0},
        NonPositiveAttrCase{.name = "ZeroBatchSize", .batch_size = 0},
        NonPositiveAttrCase{.name = "ZeroHeadSize", .head_size = 0}),
    [](const ::testing::TestParamInfo<NonPositiveAttrCase>& info) {
      return info.param.name;
    });

TEST(UpdateKVCacheTest, RejectsNonInt32ParamsBuffer) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);
  inputs.params =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kLinear, BHWC(1, 1, 1, 4));

  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(UpdateKVCacheTest, RejectsOutOfRangeParamIndices) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  EXPECT_THAT(builder.AppendOp("UpdateKVCache", inputs.AsVector(),
                               {{"cache_size", 16},
                                {"global_cache_size", 32},
                                {"batch_size", 2},
                                {"head_size", 12},
                                {"token_offset_index", -1},
                                {"active_tokens_index", 1}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(builder.AppendOp("UpdateKVCache", inputs.AsVector(),
                               {{"cache_size", 16},
                                {"global_cache_size", 32},
                                {"batch_size", 2},
                                {"head_size", 12},
                                {"token_offset_index", 0},
                                {"active_tokens_index", 4}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(UpdateKVCacheTest, RejectsIncompatibleSrcShapes) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  // Batch != 1 is unsupported because the shader reads batch 0 only.
  inputs.src_k =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kBHWC, BHWC(2, 2, 3, 12));
  inputs.src_v = inputs.src_k;
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // src_k.h < batch_size.
  inputs = MakeValidInputs(builder);
  inputs.src_k =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kBHWC, BHWC(1, 1, 3, 12));
  inputs.src_v = inputs.src_k;
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // src_k.c > head_size.
  inputs = MakeValidInputs(builder);
  inputs.src_k =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kBHWC, BHWC(1, 2, 3, 16));
  inputs.src_v = inputs.src_k;
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Mismatched src_k and src_v shapes.
  inputs = MakeValidInputs(builder);
  inputs.src_v =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kBHWC, BHWC(1, 2, 2, 12));
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(UpdateKVCacheTest, RejectsNonLinearOrUndersizedCaches) {
  GpuModelBuilder builder;
  UpdateKVCacheTestInputs inputs = MakeValidInputs(builder);

  inputs.cache_k =
      AddTensor(builder, DataType::kFloat32, TensorStorageType::kBuffer,
                Layout::kBHWC, BHWC(1, 1, 1, AlignedCacheElements(2, 12, 16)));
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  inputs = MakeValidInputs(builder);
  inputs.cache_k = AddTensor(
      builder, DataType::kFloat32, TensorStorageType::kBuffer, Layout::kLinear,
      BHWC(1, 1, 1, AlignedCacheElements(2, 12, 16) - 4));
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));

  inputs = MakeValidInputs(builder);
  inputs.cache_v = AddTensor(
      builder, DataType::kFloat32, TensorStorageType::kBuffer, Layout::kLinear,
      BHWC(1, 1, 1, AlignedCacheElements(2, 12, 16) - 4));
  EXPECT_THAT(
      builder.AppendOp("UpdateKVCache", inputs.AsVector(), MakeValidAttrs()),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace ml_drift
