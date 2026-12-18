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

#include "ml_drift/webgpu/memory_manager.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/webgpu/environment.h"
#include "ml_drift/webgpu/spatial_tensor.h"
#include "ml_drift/webgpu/webgpu_headers.h"

namespace ml_drift {
namespace webgpu {
namespace {

using ::testing::HasSubstr;

const void* GetBackingHandle(const SpatialTensor* tensor) {
  return tensor->GetBufferHandle()
             ? static_cast<const void*>(tensor->GetBufferHandle().Get())
             : static_cast<const void*>(tensor->GetTextureHandle().Get());
}

TEST(MemoryManagerTest, BufferAllocationFailureReturnsResourceExhausted) {
  Environment env(wgpu::BackendType::Null);
  ABSL_ASSERT_OK(env.Initialize({}));

  // Dawn's Null backend enforces a 512 MiB device memory cap while reporting a
  // 128 MiB maxStorageBufferBindingSize. Five simultaneously live 120 MiB
  // intermediate buffers fit per-buffer limits individually while exceeding the
  // 512 MiB device cap on the fifth allocation, triggering wgpu::ErrorType::
  // OutOfMemory without allocating host memory.
  GpuModel model;
  TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                        Layout::kBHWC);
  desc.SetBHWCShape(BHWC(1, 1, 1024, 30 * 1024));  // 120 MiB
  ASSERT_LE(desc.GetMemorySizeInBytes(), env.GetInfo().GetMaxBufferSize());

  auto& node = model.nodes.emplace_back();
  for (ValueId id = 1; id <= 5; ++id) {
    model.tensors[id] = desc;
    node.inputs.push_back(id);
  }

  MemoryManager memory_manager;
  ExternalTensorsInfo ext_tensors;
  std::vector<std::unique_ptr<SpatialTensor>> temp_tensors;
  absl::StatusOr<MemoryManager::ModelId> model_id =
      memory_manager.AllocateMemory(env, model, ext_tensors, temp_tensors);
  EXPECT_GT(env.GetDeviceUnhandledErrorsOutOfMemoryCount(), 0);
  EXPECT_TRUE(absl::IsResourceExhausted(model_id.status()))
      << model_id.status();
  EXPECT_THAT(model_id.status().message(), HasSubstr("out of memory"));
}

TEST(MemoryManagerTest, RejectsIntermediateBufferLargerThanMaxBufferSize) {
  Environment env(wgpu::BackendType::Null);
  ABSL_ASSERT_OK(env.Initialize({}));

  // Four F32 channels take 16 bytes per element, so this tensor is 16 bytes
  // larger than the largest buffer the device can bind.
  const uint64_t max_buffer_size = env.GetInfo().GetMaxBufferSize();
  const uint64_t width = max_buffer_size / 16 + 1;
  ASSERT_LE(width, uint64_t{std::numeric_limits<int>::max()});
  GpuModel model;
  TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                        Layout::kBHWC);
  desc.SetBHWCShape(BHWC(1, 1, static_cast<int>(width), 4));
  ASSERT_GT(desc.GetMemorySizeInBytes(), max_buffer_size);

  auto& node = model.nodes.emplace_back();
  model.tensors[1] = desc;
  node.inputs.push_back(1);

  MemoryManager memory_manager;
  ExternalTensorsInfo ext_tensors;
  std::vector<std::unique_ptr<SpatialTensor>> temp_tensors;
  absl::StatusOr<MemoryManager::ModelId> model_id =
      memory_manager.AllocateMemory(env, model, ext_tensors, temp_tensors);
  EXPECT_TRUE(absl::IsResourceExhausted(model_id.status()))
      << model_id.status();
  EXPECT_THAT(model_id.status().message(), HasSubstr("max buffer size"));
}

TEST(MemoryManagerTest, ParallelExecutionAvoidsCrossBranchAliasing) {
  Environment env(wgpu::BackendType::Null);
  ABSL_ASSERT_OK(env.Initialize({}));

  for (TensorStorageType storage :
       {TensorStorageType::kBuffer, TensorStorageType::kTexture2D}) {
    // Two independent branches sharing input 0:
    //   op0: 0 -> 10, op1: 10 -> 1 (out)
    //   op2: 0 -> 20, op3: 20 -> 2 (out)
    // Output ValueIds (1, 2) intentionally precede intermediate ids (10, 20).
    GpuModel model;
    TensorDescriptor desc(DataType::kFloat32, storage, Layout::kBHWC);
    desc.SetBHWCShape(BHWC(1, 4, 4, 4));
    for (ValueId id : {0, 1, 2, 10, 20}) {
      model.tensors[id] = desc;
    }
    model.input_ids_and_refs = {{0, 0}};
    model.output_ids_and_refs = {{1, 1}, {2, 2}};

    auto add_node = [&](std::vector<ValueId> in, std::vector<ValueId> out) {
      auto& n = model.nodes.emplace_back();
      n.inputs = std::move(in);
      n.outputs = std::move(out);
    };
    add_node({0}, {10});
    add_node({10}, {1});
    add_node({0}, {20});
    add_node({20}, {2});

    ExternalTensorsInfo ext_tensors;
    std::vector<std::unique_ptr<SpatialTensor>> temp_seq;
    MemoryManager seq_mm;
    absl::StatusOr<MemoryManager::ModelId> seq_id =
        seq_mm.AllocateMemory(env, model, ext_tensors, temp_seq);
    ABSL_ASSERT_OK(seq_id.status());
    EXPECT_EQ(GetBackingHandle(seq_mm.GetSpatialTensor({*seq_id, 10})),
              GetBackingHandle(seq_mm.GetSpatialTensor({*seq_id, 20})));

    std::vector<std::unique_ptr<SpatialTensor>> temp_par;
    MemoryManager par_mm;
    absl::StatusOr<MemoryManager::ModelId> par_id =
        par_mm.AllocateMemory(env, model, ext_tensors, temp_par,
                              MemoryManager::ExecutionMode::kParallel);
    ABSL_ASSERT_OK(par_id.status());
    EXPECT_NE(GetBackingHandle(par_mm.GetSpatialTensor({*par_id, 10})),
              GetBackingHandle(par_mm.GetSpatialTensor({*par_id, 20})));
  }
}

TEST(MemoryManagerTest,
     ParallelExecutionReusesAlongRawChainAndRespectsOptionalTags) {
  Environment env(wgpu::BackendType::Null);
  ABSL_ASSERT_OK(env.Initialize({}));

  auto build_chain = [&](bool optional_middle) {
    // Mixed buffer -> texture -> buffer chain (input 0 is a texture so tensor
    // 10 is the only candidate buffer for tensor 12):
    //   op0: 0(tex) -> 10(buf), op1: 10(buf) -> 11(tex), op2: 11(tex) ->
    //   12(buf)
    GpuModel model;
    TensorDescriptor buf_desc(DataType::kFloat32, TensorStorageType::kBuffer,
                              Layout::kBHWC);
    buf_desc.SetBHWCShape(BHWC(1, 4, 4, 4));
    TensorDescriptor tex_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                              Layout::kBHWC);
    tex_desc.SetBHWCShape(BHWC(1, 4, 4, 4));
    model.tensors[0] = tex_desc;
    model.tensors[10] = buf_desc;
    model.tensors[11] = tex_desc;
    model.tensors[12] = buf_desc;
    model.input_ids_and_refs = {{0, 0}};
    model.output_ids_and_refs = {{12, 12}};

    auto& op0 = model.nodes.emplace_back();
    op0.inputs = {0};
    op0.outputs = {10};
    auto& op1 = model.nodes.emplace_back();
    op1.inputs = {10};
    op1.outputs = {11};
    if (optional_middle) {
      op1.optional_tag.insert(1);
    }
    auto& op2 = model.nodes.emplace_back();
    op2.inputs = {11};
    op2.outputs = {12};
    return model;
  };

  ExternalTensorsInfo ext_tensors;
  {
    GpuModel model = build_chain(/*optional_middle=*/false);
    MemoryManager mm;
    std::vector<std::unique_ptr<SpatialTensor>> temp;
    absl::StatusOr<MemoryManager::ModelId> id = mm.AllocateMemory(
        env, model, ext_tensors, temp, MemoryManager::ExecutionMode::kParallel);
    ABSL_ASSERT_OK(id.status());
    EXPECT_EQ(GetBackingHandle(mm.GetSpatialTensor({*id, 0})),
              GetBackingHandle(mm.GetSpatialTensor({*id, 11})));
    EXPECT_EQ(GetBackingHandle(mm.GetSpatialTensor({*id, 10})),
              GetBackingHandle(mm.GetSpatialTensor({*id, 12})));
  }
  {
    GpuModel model = build_chain(/*optional_middle=*/true);
    MemoryManager mm;
    std::vector<std::unique_ptr<SpatialTensor>> temp;
    absl::StatusOr<MemoryManager::ModelId> id = mm.AllocateMemory(
        env, model, ext_tensors, temp, MemoryManager::ExecutionMode::kParallel);
    ABSL_ASSERT_OK(id.status());
    EXPECT_NE(GetBackingHandle(mm.GetSpatialTensor({*id, 10})),
              GetBackingHandle(mm.GetSpatialTensor({*id, 12})));
  }
}

}  // namespace
}  // namespace webgpu
}  // namespace ml_drift
