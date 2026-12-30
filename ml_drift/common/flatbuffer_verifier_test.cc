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

#include "ml_drift/common/flatbuffer_verifier.h"

#include <cstddef>
#include <vector>

#include "gtest/gtest.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/verifier.h"
#include "ml_drift/common/gpu_model_generated.h"

namespace ml_drift {
namespace {

TEST(GetFlatbufferVerifierOptionsTest, ScalesMaxTablesWithBufferSize) {
  EXPECT_EQ(GetFlatbufferVerifierOptions(1024).max_tables,
            flatbuffers::Verifier::Options().max_tables);
  EXPECT_EQ(GetFlatbufferVerifierOptions(40'000'000).max_tables, 10'000'000u);
}

TEST(GetFlatbufferVerifierOptionsTest, VerifiesMoreTablesThanDefault) {
  const size_t num_tables = flatbuffers::Verifier::Options().max_tables + 100;
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<data::TensorDescWithId>> tensors;
  tensors.reserve(num_tables);
  for (size_t i = 0; i < num_tables; ++i) {
    tensors.push_back(data::CreateTensorDescWithId(builder));
  }
  const auto tensors_fb = builder.CreateVector(tensors);
  data::GpuModelBuilder model_builder(builder);
  model_builder.add_tensors(tensors_fb);
  builder.Finish(model_builder.Finish());

  flatbuffers::Verifier default_verifier(builder.GetBufferPointer(),
                                         builder.GetSize());
  EXPECT_FALSE(default_verifier.VerifyBuffer<data::GpuModel>(nullptr));

  flatbuffers::Verifier verifier(
      builder.GetBufferPointer(), builder.GetSize(),
      GetFlatbufferVerifierOptions(builder.GetSize()));
  EXPECT_TRUE(verifier.VerifyBuffer<data::GpuModel>(nullptr));
}

}  // namespace
}  // namespace ml_drift
