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

#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/kernels/fully_connected.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/gpu_operation.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/types.h"

namespace ml_drift {
namespace {

// 64 compute units select the 256 work-item branches on Intel and desktop GPUs.
constexpr int kComputeUnits = 64;

GpuInfo GetGpuInfo(const std::string& description, GpuApi api,
                   int max_work_group_total_size) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, api, &gpu_info);
  if (api == GpuApi::kMetal) {
    gpu_info.metal_info.max_work_group_size_x = max_work_group_total_size;
    gpu_info.metal_info.max_work_group_size_y = max_work_group_total_size;
    gpu_info.metal_info.max_work_group_size_z = max_work_group_total_size;
  } else {
    gpu_info.opencl_info.compute_units_count = kComputeUnits;
    gpu_info.opencl_info.max_work_group_size_x = 1024;
    gpu_info.opencl_info.max_work_group_size_y = 1024;
    gpu_info.opencl_info.max_work_group_size_z = 64;
    gpu_info.opencl_info.max_work_group_total_size = max_work_group_total_size;
  }
  return gpu_info;
}

int3 FullyConnectedWorkGroup(const GpuInfo& gpu_info, DataType weights_type,
                             int output_channels) {
  OperationDef op_def;
  op_def.src_tensors.push_back(
      {DataType::kFloat32, TensorStorageType::kBuffer, Layout::kHWC});
  op_def.src_tensors.push_back(
      {weights_type, TensorStorageType::kBuffer, Layout::kHWC});
  op_def.dst_tensors.push_back(
      {DataType::kFloat32, TensorStorageType::kBuffer, Layout::kHWC});
  auto op = CreateFullyConnectedWeightsAreSpatialTensor(
      gpu_info, op_def, CalculationsPrecision::kF32,
      OHWI(output_channels, 1, 1, 64));
  EXPECT_THAT(op.status(), absl_testing::IsOk());
  return op.ok() ? op->work_group_size_ : int3(0, 0, 0);
}

int TotalSize(const int3& wg) { return wg.x * wg.y * wg.z; }

bool IsPowerOfTwo(int value) { return value > 0 && (value & (value - 1)) == 0; }

// Expects a work group above 32 work items without a limit, and one within a
// limit of 32 and of 48 with a power-of-two Y, which the reduction needs.
void ExpectWithinLimit(const std::string& description, GpuApi api) {
  for (const DataType weights_type : {DataType::kFloat32, DataType::kInt8}) {
    for (const int output_channels : {16, 4096}) {
      SCOPED_TRACE(testing::Message()
                   << ToString(weights_type) << " x " << output_channels);
      const int3 unlimited = FullyConnectedWorkGroup(
          GetGpuInfo(description, api, 1024), weights_type, output_channels);
      ASSERT_GT(TotalSize(unlimited), 32);
      for (const int limit : {32, 48}) {
        SCOPED_TRACE(limit);
        const int3 limited = FullyConnectedWorkGroup(
            GetGpuInfo(description, api, limit), weights_type, output_channels);
        EXPECT_GT(TotalSize(limited), 0);
        EXPECT_LE(TotalSize(limited), limit);
        EXPECT_TRUE(IsPowerOfTwo(limited.y)) << limited.y;
      }
    }
  }
}

TEST(FullyConnectedWorkGroupTest, AdrenoStaysWithinLimit) {
  ASSERT_TRUE(GetGpuInfo("Adreno (TM) 830", GpuApi::kOpenCl, 1024).IsAdreno());
  ExpectWithinLimit("Adreno (TM) 830", GpuApi::kOpenCl);
}

TEST(FullyConnectedWorkGroupTest, IntelStaysWithinLimit) {
  ASSERT_TRUE(GetGpuInfo("Intel(R) Graphics", GpuApi::kOpenCl, 1024).IsIntel());
  ExpectWithinLimit("Intel(R) Graphics", GpuApi::kOpenCl);
}

TEST(FullyConnectedWorkGroupTest, AppleOpenClStaysWithinLimit) {
  ASSERT_TRUE(GetGpuInfo("Apple M1", GpuApi::kOpenCl, 1024).IsApple());
  ExpectWithinLimit("Apple M1", GpuApi::kOpenCl);
}

TEST(FullyConnectedWorkGroupTest, AppleMetalStaysWithinLimit) {
  const GpuInfo gpu_info = GetGpuInfo("Apple M1", GpuApi::kMetal, 1024);
  ASSERT_TRUE(gpu_info.IsApple() && gpu_info.IsApiMetal());
  ExpectWithinLimit("Apple M1", GpuApi::kMetal);
}

}  // namespace
}  // namespace ml_drift
