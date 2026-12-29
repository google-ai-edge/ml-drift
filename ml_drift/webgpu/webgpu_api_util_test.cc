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

#include "ml_drift/webgpu/webgpu_api_util.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <utility>

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "ml_drift/webgpu/instance.h"
#include "ml_drift/webgpu/webgpu_headers.h"

namespace ml_drift {
namespace webgpu {
namespace {

// Dropping all handles in this context (at scope exit) triggers Dawn's
// EventManager shutdown and invokes any remaining tracked callbacks.
struct NullWebGpuContext {
  std::atomic<int> uncaptured_error_count{0};
  wgpu::Instance instance;
  wgpu::Adapter adapter;
  wgpu::Device device;
  wgpu::Queue queue;

  bool Init(bool enable_timed_wait_any) {
    wgpu::InstanceDescriptor instance_desc = {};
    static constexpr auto kTimedWaitAny =
        wgpu::InstanceFeatureName::TimedWaitAny;
    if (enable_timed_wait_any) {
      instance_desc.requiredFeatureCount = 1;
      instance_desc.requiredFeatures = &kTimedWaitAny;
    }
    instance = wgpu::CreateInstance(&instance_desc);
    if (!instance) {
      return false;
    }

    wgpu::RequestAdapterOptions options = {};
    options.backendType = wgpu::BackendType::Null;
    wgpu::RequestAdapterStatus adapter_status =
        wgpu::RequestAdapterStatus::Error;
    instance.RequestAdapter(&options, wgpu::CallbackMode::AllowSpontaneous,
                            [&](wgpu::RequestAdapterStatus status,
                                wgpu::Adapter a, wgpu::StringView) {
                              adapter_status = status;
                              adapter = std::move(a);
                            });
    if (adapter_status != wgpu::RequestAdapterStatus::Success || !adapter) {
      return false;
    }

    wgpu::DeviceDescriptor device_desc = {};
    device_desc.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous,
        [](const wgpu::Device&, wgpu::DeviceLostReason, wgpu::StringView) {});
    device_desc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView,
           std::atomic<int>* error_count) {
          error_count->fetch_add(1, std::memory_order_relaxed);
        },
        &uncaptured_error_count);
    device = adapter.CreateDevice(&device_desc);
    if (!device) {
      return false;
    }
    queue = device.GetQueue();
    return static_cast<bool>(queue);
  }
};

wgpu::Buffer CreateBuffer(const wgpu::Device& device, wgpu::BufferUsage usage,
                          uint64_t size) {
  wgpu::BufferDescriptor desc = {};
  desc.usage = usage;
  desc.size = size;
  return device.CreateBuffer(&desc);
}

ABSL_ATTRIBUTE_NOINLINE absl::Status CallMapBufferAndWait(
    const wgpu::Device& device, const wgpu::Buffer& buffer, wgpu::MapMode mode,
    uint64_t offset, uint64_t size, absl::Duration timeout) {
  return MapBufferAndWait(device, buffer, mode, offset, size, timeout);
}

ABSL_ATTRIBUTE_NOINLINE absl::Status CallReadDataFromBuffer(
    const wgpu::Device& device, const wgpu::Queue& queue,
    const wgpu::Buffer& buffer, uint64_t data_size, void* data_ptr) {
  return ReadDataFromBuffer(device, queue, buffer, data_size, data_ptr);
}

ABSL_ATTRIBUTE_NOINLINE absl::Status CallReadDataFromTexture(
    const wgpu::Device& device, const wgpu::Queue& queue,
    const wgpu::Texture& texture, int bytes_per_pixel, int width, int height,
    int depth, void* data_ptr) {
  return ReadDataFromTexture(device, queue, texture, bytes_per_pixel, width,
                             height, depth, data_ptr);
}

ABSL_ATTRIBUTE_NOINLINE absl::Status CallWaitUntilCompleted(
    const wgpu::Queue& queue, const wgpu::Device& device,
    absl::Duration timeout) {
  return WaitUntilCompleted(queue, device, timeout);
}

ABSL_ATTRIBUTE_NOINLINE absl::Status CallCallbackFutureWait(
    const wgpu::Queue& queue, const wgpu::Device& device,
    absl::Duration timeout, bool& on_failure_called) {
  auto future = Instance::CallbackFuture<wgpu::QueueWorkDoneStatus>::Issue(
      [&](auto&& cb) {
        return queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                         std::forward<decltype(cb)>(cb));
      });
  return future
      .Wait(device, timeout, [&](wgpu::Future) { on_failure_called = true; })
      .status();
}

TEST(WebGpuApiUtilTest,
     ReadDataFromMapReadBufferWaitFailureDoesNotUseAfterReturn) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  wgpu::Buffer buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, 16);
  ASSERT_TRUE(buffer);

  std::array<uint32_t, 4> output = {};
  const absl::Status status = CallReadDataFromBuffer(
      ctx.device, ctx.queue, buffer, sizeof(output), output.data());
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(buffer.GetMapState(), wgpu::BufferMapState::Unmapped);
}

TEST(WebGpuApiUtilTest,
     ReadDataFromCopySrcBufferWaitFailureDoesNotUseAfterReturn) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  wgpu::Buffer buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst, 16);
  ASSERT_TRUE(buffer);

  std::array<uint32_t, 4> output = {};
  const absl::Status status = CallReadDataFromBuffer(
      ctx.device, ctx.queue, buffer, sizeof(output), output.data());
  EXPECT_FALSE(status.ok());
}

TEST(WebGpuApiUtilTest, ReadDataFromTextureWaitFailureDoesNotUseAfterReturn) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  wgpu::TextureDescriptor desc = {};
  desc.usage = wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
  desc.dimension = wgpu::TextureDimension::e2D;
  desc.size = {4, 1, 1};
  desc.format = wgpu::TextureFormat::RGBA8Uint;
  wgpu::Texture texture = ctx.device.CreateTexture(&desc);
  ASSERT_TRUE(texture);

  std::array<uint8_t, 16> output = {};
  const absl::Status status = CallReadDataFromTexture(
      ctx.device, ctx.queue, texture, /*bytes_per_pixel=*/4, /*width=*/4,
      /*height=*/1, /*depth=*/1, output.data());
  EXPECT_FALSE(status.ok());
}

TEST(WebGpuApiUtilTest, WaitUntilCompletedWaitFailureDoesNotUseAfterReturn) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  const absl::Status status =
      CallWaitUntilCompleted(ctx.queue, ctx.device, absl::Seconds(1));
  EXPECT_FALSE(status.ok());
}

TEST(WebGpuApiUtilTest, ReadDataFromBufferAndWaitUntilCompletedSucceed) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  const std::array<uint32_t, 4> input = {1, 2, 3, 4};

  wgpu::Buffer copy_src_buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
      sizeof(input));
  ASSERT_TRUE(copy_src_buffer);
  WriteDataToBuffer(ctx.queue, copy_src_buffer, sizeof(input), input.data());

  wgpu::Buffer map_read_buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      sizeof(input));
  ASSERT_TRUE(map_read_buffer);
  WriteDataToBuffer(ctx.queue, map_read_buffer, sizeof(input), input.data());

  EXPECT_TRUE(
      WaitUntilCompleted(ctx.queue, ctx.device, absl::Seconds(10)).ok());

  std::array<uint32_t, 4> output_from_copy_src = {};
  // Dawn's Null backend does not execute GPU CopyBufferToBuffer commands, so
  // only verify that the readback completes cleanly.
  EXPECT_TRUE(ReadDataFromBuffer(ctx.device, ctx.queue, copy_src_buffer,
                                 sizeof(output_from_copy_src),
                                 output_from_copy_src.data())
                  .ok());

  std::array<uint32_t, 4> output_from_map_read = {};
  EXPECT_TRUE(ReadDataFromBuffer(ctx.device, ctx.queue, map_read_buffer,
                                 sizeof(output_from_map_read),
                                 output_from_map_read.data())
                  .ok());
  EXPECT_EQ(output_from_map_read, input);
  EXPECT_EQ(map_read_buffer.GetMapState(), wgpu::BufferMapState::Unmapped);
}

TEST(WebGpuApiUtilTest, MapBufferAndWaitCancelsPendingMapOnFailure) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  wgpu::Buffer buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, 16);
  ASSERT_TRUE(buffer);

  const absl::Status status =
      CallMapBufferAndWait(ctx.device, buffer, wgpu::MapMode::Read,
                           /*offset=*/0, /*size=*/16, absl::Seconds(1));
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(buffer.GetMapState(), wgpu::BufferMapState::Unmapped);
}

TEST(WebGpuApiUtilTest, CallbackFutureSplitIssueAndWaitWorks) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  auto f0 = Instance::CallbackFuture<wgpu::QueueWorkDoneStatus>::Issue(
      [&](auto&& cb) {
        return ctx.queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                             std::forward<decltype(cb)>(cb));
      });
  auto f1 = Instance::CallbackFuture<wgpu::QueueWorkDoneStatus>::Issue(
      [&](auto&& cb) {
        return ctx.queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                             std::forward<decltype(cb)>(cb));
      });

  const absl::StatusOr<Instance::CallbackResult<wgpu::QueueWorkDoneStatus>> r0 =
      f0.Wait(ctx.device, absl::Seconds(10));
  ASSERT_TRUE(r0.ok()) << r0.status();
  EXPECT_EQ(r0->status, wgpu::QueueWorkDoneStatus::Success);

  const absl::StatusOr<Instance::CallbackResult<wgpu::QueueWorkDoneStatus>> r1 =
      f1.Wait(ctx.device, absl::Seconds(10));
  ASSERT_TRUE(r1.ok()) << r1.status();
  EXPECT_EQ(r1->status, wgpu::QueueWorkDoneStatus::Success);
}

TEST(WebGpuApiUtilTest, CallbackFutureWaitFailureDoesNotUseAfterReturn) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/false));

  bool on_failure_called = false;
  EXPECT_FALSE(CallCallbackFutureWait(ctx.queue, ctx.device, absl::Seconds(1),
                                      on_failure_called)
                   .ok());
  EXPECT_TRUE(on_failure_called);
}

TEST(WebGpuApiUtilTest, ReadDataFromBufferRejectsInvalidUsage) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  wgpu::Buffer buffer =
      CreateBuffer(ctx.device, wgpu::BufferUsage::CopyDst, 16);
  ASSERT_TRUE(buffer);

  std::array<uint32_t, 4> output = {};
  const absl::Status status = ReadDataFromBuffer(ctx.device, ctx.queue, buffer,
                                                 sizeof(output), output.data());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(ctx.uncaptured_error_count.load(std::memory_order_relaxed), 0);
}

TEST(WebGpuApiUtilTest, ReadDataFromBufferRepeatedCopySrcReadbacksSucceed) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  wgpu::Buffer copy_src_buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst, 64);
  ASSERT_TRUE(copy_src_buffer);

  std::array<uint8_t, 64> output = {};
  for (int i = 0; i < 64; ++i) {
    const absl::Status status = ReadDataFromBuffer(
        ctx.device, ctx.queue, copy_src_buffer, output.size(), output.data());
    ASSERT_TRUE(status.ok()) << "iteration " << i << ": " << status;
  }

  // Also verify non-4-byte-aligned readback size exercises aligned staging
  // buffer creation and cleanup cleanly.
  std::array<uint8_t, 6> unaligned_output = {};
  EXPECT_TRUE(ReadDataFromBuffer(ctx.device, ctx.queue, copy_src_buffer,
                                 unaligned_output.size(),
                                 unaligned_output.data())
                  .ok());
  EXPECT_EQ(ctx.uncaptured_error_count.load(std::memory_order_relaxed), 0);
}

TEST(WebGpuApiUtilTest, ReadDataFromTextureSucceedsAndRepeatsCleanly) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  wgpu::TextureDescriptor desc = {};
  desc.usage = wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
  desc.dimension = wgpu::TextureDimension::e2D;
  desc.size = {4, 2, 1};
  desc.format = wgpu::TextureFormat::RGBA8Uint;
  wgpu::Texture texture = ctx.device.CreateTexture(&desc);
  ASSERT_TRUE(texture);

  std::array<uint8_t, 32> output = {};
  for (int i = 0; i < 32; ++i) {
    const absl::Status status = ReadDataFromTexture(
        ctx.device, ctx.queue, texture, /*bytes_per_pixel=*/4, /*width=*/4,
        /*height=*/2, /*depth=*/1, output.data());
    ASSERT_TRUE(status.ok()) << "iteration " << i << ": " << status;
  }
  EXPECT_EQ(ctx.uncaptured_error_count.load(std::memory_order_relaxed), 0);
}

TEST(WebGpuApiUtilTest,
     ReadDataFromBufferAndTextureFailCleanlyWhenDeviceDestroyed) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  wgpu::Buffer copy_src_buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst, 16);
  ASSERT_TRUE(copy_src_buffer);

  wgpu::TextureDescriptor desc = {};
  desc.usage = wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
  desc.dimension = wgpu::TextureDimension::e2D;
  desc.size = {4, 1, 1};
  desc.format = wgpu::TextureFormat::RGBA8Uint;
  wgpu::Texture texture = ctx.device.CreateTexture(&desc);
  ASSERT_TRUE(texture);

  ctx.device.Destroy();

  std::array<uint32_t, 4> buf_output = {};
  const absl::Status buf_status =
      ReadDataFromBuffer(ctx.device, ctx.queue, copy_src_buffer,
                         sizeof(buf_output), buf_output.data());
  EXPECT_EQ(buf_status.code(), absl::StatusCode::kInternal) << buf_status;

  std::array<uint8_t, 16> tex_output = {};
  const absl::Status tex_status = ReadDataFromTexture(
      ctx.device, ctx.queue, texture, /*bytes_per_pixel=*/4, /*width=*/4,
      /*height=*/1, /*depth=*/1, tex_output.data());
  EXPECT_EQ(tex_status.code(), absl::StatusCode::kInternal) << tex_status;
}

TEST(WebGpuApiUtilTest, ReadDataFromMapReadBufferDoesNotDestroyCallerBuffer) {
  NullWebGpuContext ctx;
  ASSERT_TRUE(ctx.Init(/*enable_timed_wait_any=*/true));

  const std::array<uint32_t, 4> input = {10, 20, 30, 40};
  wgpu::Buffer map_read_buffer = CreateBuffer(
      ctx.device, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      sizeof(input));
  ASSERT_TRUE(map_read_buffer);
  WriteDataToBuffer(ctx.queue, map_read_buffer, sizeof(input), input.data());
  ASSERT_TRUE(
      WaitUntilCompleted(ctx.queue, ctx.device, absl::Seconds(10)).ok());

  for (int i = 0; i < 2; ++i) {
    std::array<uint32_t, 4> output = {};
    const absl::Status status = ReadDataFromBuffer(
        ctx.device, ctx.queue, map_read_buffer, sizeof(output), output.data());
    ASSERT_TRUE(status.ok()) << "iteration " << i << ": " << status;
    EXPECT_EQ(output, input);
  }
  EXPECT_EQ(ctx.uncaptured_error_count.load(std::memory_order_relaxed), 0);
}

}  // namespace
}  // namespace webgpu
}  // namespace ml_drift
