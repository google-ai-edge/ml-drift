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

GpuInfo GetAdrenoInfo(int max_work_group_total_size) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription("Adreno (TM) 830", GpuApi::kOpenCl,
                                  &gpu_info);
  gpu_info.opencl_info.max_work_group_size_x = 1024;
  gpu_info.opencl_info.max_work_group_size_y = 1024;
  gpu_info.opencl_info.max_work_group_size_z = 64;
  gpu_info.opencl_info.max_work_group_total_size = max_work_group_total_size;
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

// 192 is CL_KERNEL_WORK_GROUP_SIZE of an int8 FullyConnected on Adreno 830;
// 12 is below its Y size.
TEST(FullyConnectedWorkGroupTest, AdrenoStaysWithinLoweredLimit) {
  ASSERT_TRUE(GetAdrenoInfo(1024).IsAdreno());
  for (const DataType weights_type : {DataType::kFloat32, DataType::kInt8}) {
    for (const int output_channels : {16, 4096}) {
      SCOPED_TRACE(testing::Message()
                   << ToString(weights_type) << " x " << output_channels);
      const int3 unlimited = FullyConnectedWorkGroup(
          GetAdrenoInfo(1024), weights_type, output_channels);
      ASSERT_GT(TotalSize(unlimited), 48);
      for (const int limit : {12, 48, 192}) {
        SCOPED_TRACE(limit);
        const int3 limited = FullyConnectedWorkGroup(
            GetAdrenoInfo(limit), weights_type, output_channels);
        EXPECT_GT(TotalSize(limited), 0);
        EXPECT_LE(TotalSize(limited), limit);
        EXPECT_TRUE(IsPowerOfTwo(limited.y)) << limited.y;
      }
    }
  }
}

}  // namespace
}  // namespace ml_drift
