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

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/debugging/leak_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/executor.h"
#include "ml_drift/common/util.h"
#include "ml_drift/webgpu/instance.h"
#include "ml_drift/webgpu/webgpu_headers.h"  // IWYU pragma: keep

#ifdef __EMSCRIPTEN__

#include <emscripten.h>
#include <emscripten/bind.h>
#include <emscripten/em_macros.h>

EM_JS_DEPS(read_buffer_data_js_deps, "$stringToUTF8")

// Copies `buffer_handle` to `data_ptr`; returns 0 or non-zero with `error_msg`
// (catches JS errors because -fno-exceptions Wasm skips destructors).
// clang-format off
EM_ASYNC_JS(int, ReadBufferDataJs,
            (WGPUBuffer buffer_handle, void* data_ptr, char* error_msg,
             int error_msg_size), {
              try {
                const gpuReadBuffer = WebGPU.getJsObject(buffer_handle);
                if (!gpuReadBuffer) {
                  stringToUTF8("WebGPU buffer handle is invalid.",
                               error_msg >>> 0, error_msg_size);
                  return 1;
                }
                await gpuReadBuffer.mapAsync(GPUMapMode.READ);
                try {
                  const arrayBuffer = gpuReadBuffer.getMappedRange();
                  const u8view = new Uint8Array(arrayBuffer);
                  HEAPU8.set(u8view, data_ptr >>> 0);
                } finally {
                  gpuReadBuffer.unmap();
                }
                return 0;
              } catch (e) {
                const message =
                    (e && e.message) ? String(e.message) : (e ? String(e) : "");
                stringToUTF8(message || "Failed to read WebGPU buffer.",
                             error_msg >>> 0, error_msg_size);
                return 1;
              }
            });

// clang-format on
#endif  // __EMSCRIPTEN__

namespace ml_drift {
namespace webgpu {
namespace {

absl::Status ReadDataFromMappableBuffer(const wgpu::Device& device,
                                        const wgpu::Queue& queue,
                                        const wgpu::Buffer& mappable_buffer,
                                        uint64_t data_size, void* data_ptr) {
#ifdef __EMSCRIPTEN__
  char error_msg[512];
  error_msg[0] = '\0';
  if (ReadBufferDataJs(mappable_buffer.Get(), data_ptr, error_msg,
                       static_cast<int>(sizeof(error_msg))) != 0) {
    return absl::InternalError(
        error_msg[0] != '\0' ? error_msg : "Failed to read WebGPU buffer.");
  }
#else   // __EMSCRIPTEN__
  const uint64_t aligned_size = AlignByN(data_size, 4);
  ABSL_RETURN_IF_ERROR(MapBufferAndWait(device, mappable_buffer,
                                        wgpu::MapMode::Read, /*offset=*/0,
                                        aligned_size, absl::Seconds(120)));

  const void* buf_cpu_ptr =
      mappable_buffer.GetConstMappedRange(0, aligned_size);
  bool mapping_success = buf_cpu_ptr;
  if (mapping_success) {
    std::memcpy(data_ptr, buf_cpu_ptr, data_size);
  }
  mappable_buffer.Unmap();
  if (!mapping_success) {
    return absl::InternalError("Buffer mapping failed.");
  }
#endif  // __EMSCRIPTEN__
  return absl::OkStatus();
}

}  // namespace

absl::Status MapBufferAndWait(const wgpu::Device& device,
                              const wgpu::Buffer& buffer, wgpu::MapMode mode,
                              uint64_t offset, uint64_t size,
                              absl::Duration timeout) {
  const bool was_unmapped =
      buffer.GetMapState() == wgpu::BufferMapState::Unmapped;
  auto cancel_pending_map = [&](wgpu::Future future) {
    if (was_unmapped && buffer.GetMapState() == wgpu::BufferMapState::Pending) {
      buffer.Unmap();
      if (future.id != 0) {
        wgpu::FutureWaitInfo wait_info = {};
        wait_info.future = future;
        Instance::Get(device).WaitAny(1u, &wait_info, /*timeoutNS=*/0);
      }
    }
  };
  ABSL_ASSIGN_OR_RETURN(
      auto result, Instance::WaitForCallbackResult<wgpu::MapAsyncStatus>(
                       device,
                       [&](auto&& cb) {
                         return buffer.MapAsync(mode, offset, size,
                                                wgpu::CallbackMode::WaitAnyOnly,
                                                std::forward<decltype(cb)>(cb));
                       },
                       timeout, cancel_pending_map));
  if (result.status != wgpu::MapAsyncStatus::Success) {
    return absl::InternalError(
        result.message.empty()
            ? absl::StrCat("MapAsync error: ", static_cast<int>(result.status))
            : result.message);
  }
  return absl::OkStatus();
}

absl::Status ReadDataFromBuffer(const wgpu::Device& device,
                                const wgpu::Queue& queue,
                                const wgpu::Buffer& buffer, uint64_t data_size,
                                void* data_ptr) {
  wgpu::BufferUsage usages = buffer.GetUsage();
  if (usages & wgpu::BufferUsage::MapRead) {
    return ReadDataFromMappableBuffer(device, queue, buffer, data_size,
                                      data_ptr);
  }
  if (!(usages & wgpu::BufferUsage::CopySrc)) {
    return absl::InvalidArgumentError(
        "wgpu::Buffer must be created with BufferUsage::MapRead or "
        "BufferUsage::CopySrc");
  }
  const uint64_t aligned_size = AlignByN(data_size, 4);
  wgpu::BufferDescriptor temp_desc = {
      .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      .size = aligned_size,
  };
  wgpu::Buffer temp_mappable_buf = device.CreateBuffer(&temp_desc);

  wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
  encoder.CopyBufferToBuffer(buffer, 0, temp_mappable_buf, 0, aligned_size);
  wgpu::CommandBuffer cb = encoder.Finish();
  queue.Submit(1, &cb);

  absl::Status status = ReadDataFromMappableBuffer(
      device, queue, temp_mappable_buf, data_size, data_ptr);
  // Release the GPU buffer eagerly; dropping the handle in Emscripten does not
  // invoke GPUBuffer.destroy().
  temp_mappable_buf.Destroy();
  return status;
}

absl::Status ReadDataFromTexture(const wgpu::Device& device,
                                 const wgpu::Queue& queue,
                                 const wgpu::Texture& texture,
                                 int bytes_per_pixel, int width, int height,
                                 int depth, void* data_ptr) {
  const int bytes_per_row = bytes_per_pixel * width;
  // from spec: "texelCopyBufferInfo.bytesPerRow must be a multiple of 256."
  const uint64_t bytes_per_row_aligned = AlignByN(bytes_per_row, 256);
  const uint64_t data_size_aligned = height * depth * bytes_per_row_aligned;
  wgpu::BufferDescriptor temp_desc = {
      .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      .size = data_size_aligned,
  };
  wgpu::Buffer temp_buf = device.CreateBuffer(&temp_desc);

  wgpu::Extent3D copy_size;
  copy_size.width = width;
  copy_size.height = height;
  copy_size.depthOrArrayLayers = depth;
  wgpu::TexelCopyTextureInfo src = {};
  src.texture = texture;
  src.aspect = wgpu::TextureAspect::All;
  wgpu::TexelCopyBufferInfo dst = {};
  dst.layout.offset = 0;
  dst.layout.bytesPerRow = bytes_per_row_aligned;
  dst.layout.rowsPerImage = height;
  dst.buffer = temp_buf;
  wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
  encoder.CopyTextureToBuffer(&src, &dst, &copy_size);
  wgpu::CommandBuffer cb = encoder.Finish();
  queue.Submit(1, &cb);

  std::vector<uint8_t> data_aligned(data_size_aligned, 0);
  absl::Status status = ReadDataFromMappableBuffer(
      device, queue, temp_buf, data_size_aligned, data_aligned.data());
  // Release the GPU buffer eagerly; dropping the handle in Emscripten does not
  // invoke GPUBuffer.destroy().
  temp_buf.Destroy();
  ABSL_RETURN_IF_ERROR(status);

  for (int r = 0; r < height * depth; ++r) {
    memcpy(reinterpret_cast<uint8_t*>(data_ptr) + r * bytes_per_row,
           data_aligned.data() + r * bytes_per_row_aligned, bytes_per_row);
  }
  return absl::OkStatus();
}

void WriteDataToBuffer(const wgpu::Queue& queue, const wgpu::Buffer& buffer,
                       const uint64_t data_size, const void* data_ptr) {
  if (data_size % 4 != 0) {
    ABSL_LOG(WARNING) << "Data size is not a multiple of 4 in "
                         "WriteDataToBuffer. WebGPU requires 4-byte alignment.";
  }
  queue.WriteBuffer(buffer, /*bufferOffset=*/0, data_ptr,
                    AlignByN(data_size, 4));
}

void WriteDataToTexture(const wgpu::Queue& queue, const wgpu::Texture& texture,
                        int bytes_per_pixel, int width, int height, int depth,
                        const void* data_ptr) {
  wgpu::TexelCopyTextureInfo destination = {};
  destination.texture = texture;
  destination.aspect = wgpu::TextureAspect::All;

  wgpu::TexelCopyBufferLayout data_layout;
  data_layout.offset = 0;
  data_layout.bytesPerRow = bytes_per_pixel * width;
  data_layout.rowsPerImage = height;

  wgpu::Extent3D write_size;
  write_size.width = width;
  write_size.height = height;
  write_size.depthOrArrayLayers = depth;

  size_t data_size = width * height * depth * bytes_per_pixel;
  queue.WriteTexture(&destination, data_ptr, data_size, &data_layout,
                     &write_size);
}

absl::Status WaitUntilCompleted(const wgpu::Queue& queue,
                                const wgpu::Device& device,
                                absl::Duration timeout) {
  ABSL_ASSIGN_OR_RETURN(
      auto result, Instance::WaitForCallbackResult<wgpu::QueueWorkDoneStatus>(
                       device,
                       [&](auto&& cb) {
                         return queue.OnSubmittedWorkDone(
                             wgpu::CallbackMode::WaitAnyOnly,
                             std::forward<decltype(cb)>(cb));
                       },
                       timeout));
  return VerifyQueueWorkDoneStatus(result.status);
}

wgpu::ShaderModule CreateComputeShaderModule(const wgpu::Device& device,
                                             const std::string& src) {
  wgpu::ShaderSourceWGSL wgsl;
  wgsl.code = src.c_str();
  wgpu::ShaderModuleDescriptor descriptor;
  descriptor.nextInChain = &wgsl;
  return device.CreateShaderModule(&descriptor);
}

ComputePipelineHolder::ComputePipelineHolder(
    const wgpu::Device& device, const std::string& code,
    const std::vector<wgpu::ConstantEntry>& pipeline_constants,
    const std::string& entry_point_name, const wgpu::PipelineLayout& layout,
    Executor* executor, bool async_create_call)
    : async_create_call_(async_create_call) {
  thread_data_->code = code;
  thread_data_->start = absl::Now();
  auto create_pipeline = [thread_data = thread_data_, device, code,
                          pipeline_constants, entry_point_name, layout
  // Automated tools complain about unused lambda captures, so we define around
  // this last captured argument for non-web platforms. The auto-formatting
  // tools then result in the odd spacing below.
#ifdef __EMSCRIPTEN__
                          ,
                          async_create_call] {
#else
  ] {
    {
      absl::MutexLock lock(thread_data->mutex);
      if (thread_data->state != ThreadData::State::kUnstarted) {
        return;
      }
      thread_data->state = ThreadData::State::kRunning;
    }
#endif  // __EMSCRIPTEN__
    auto add_debug = [&](const std::string& step) {
      absl::StrAppend(&thread_data->debug_str, step, ": ",
                      absl::Now() - thread_data->start, ", ");
    };
    add_debug("Start");
    wgpu::ComputePipelineDescriptor descriptor = {
        .layout = layout,
        .compute =
            {
                .module = CreateComputeShaderModule(device, code),
                .entryPoint = entry_point_name.c_str(),
                .constantCount = pipeline_constants.size(),
                .constants = pipeline_constants.data(),
            },
    };
    add_debug("Done ShaderModule");

#ifdef __EMSCRIPTEN__
    if (async_create_call) {
      thread_data->pipeline_future = device.CreateComputePipelineAsync(
          &descriptor, wgpu::CallbackMode::WaitAnyOnly,
          [thread_data](wgpu::CreatePipelineAsyncStatus status,
                        wgpu::ComputePipeline pipeline,
                        wgpu::StringView message) {
            if (status != wgpu::CreatePipelineAsyncStatus::Success) {
              thread_data->pipeline = absl::InternalError(std::string(message));
              return;
            }
            thread_data->pipeline = pipeline;
          });
      if (!thread_data->pipeline_future.id) {
        thread_data->pipeline = absl::InternalError(
            "Failed to asynchronously create compute pipeline.");
      }
    } else {
      thread_data->pipeline = device.CreateComputePipeline(&descriptor);
    }
#else
    {  // Leaks on Nvidia sometimes.
      absl::LeakCheckDisabler disabler;
      thread_data->pipeline = device.CreateComputePipeline(&descriptor);
    }
    add_debug("Done Pipeline");

    absl::MutexLock lock(thread_data->mutex);
    thread_data->state = ThreadData::State::kDone;
#endif  // __EMSCRIPTEN__
  };
  thread_data_->fn = create_pipeline;
  if (executor) {
    executor->Schedule(std::move(create_pipeline));
  } else {
    create_pipeline();
  }
}

ComputePipelineHolder::~ComputePipelineHolder() {
  // Wait for the callback here to ensure it's not called with the destructed
  // object.
  Get().IgnoreError();
}

absl::StatusOr<wgpu::ComputePipeline> ComputePipelineHolder::Get() const {
#ifndef __EMSCRIPTEN__
  // Check if the function has been scheduled yet, and if not run on the main
  // thread. This helps the case where many shader compiles may be scheduled
  // before this one, but the result of this pipeline is needed now.
  bool run_on_main_thread = false;
  {
    absl::MutexLock lock(thread_data_->mutex);
    run_on_main_thread = thread_data_->state == ThreadData::State::kUnstarted;
  }
  if (run_on_main_thread) {
    thread_data_->fn();
  }
  thread_data_->fn = {};
  {
    absl::MutexLock lock(thread_data_->mutex);
    auto done = [this] {
      thread_data_->mutex.AssertHeld();
      return thread_data_->state == ThreadData::State::kDone;
    };
    if (!thread_data_->mutex.AwaitWithTimeout(absl::Condition(&done),
                                              absl::Seconds(120))) {
      return absl::AbortedError(absl::StrCat(
          "The 120 second timeout was reached while waiting for pipeline. ",
          "Shader size: ", thread_data_->code.size(),
          ", total time: ", (absl::Now() - thread_data_->start), " timing: ",
          thread_data_->debug_str, ", source: ", thread_data_->code));
    }
  }
#else
  if (async_create_call_ && thread_data_->pipeline_future.id) {
    ABSL_RETURN_IF_ERROR(
        Instance::Wait(thread_data_->pipeline_future, absl::Seconds(120)));
    thread_data_->pipeline_future.id = 0;
  }
#endif  // !__EMSCRIPTEN__
  return thread_data_->pipeline;
}

absl::StatusOr<std::unique_ptr<ComputePipelineHolder>> CreateComputePipeline(
    const wgpu::Device& device, const std::string& code,
    const std::vector<wgpu::ConstantEntry>& pipeline_constants,
    const std::string& entry_point_name, const wgpu::PipelineLayout& layout,
    Executor* executor, bool async_create_call) {
  return std::make_unique<ComputePipelineHolder>(
      device, code, pipeline_constants, entry_point_name, layout, executor,
      async_create_call);
}

wgpu::TextureFormat DataTypeToTextureFormat(DataType data_type,
                                            int channels_count) {
  if (channels_count == 1) {
    switch (data_type) {
      case DataType::kFloat32:
        return wgpu::TextureFormat::R32Float;
      case DataType::kFloat16:
        return wgpu::TextureFormat::R16Float;
      case DataType::kUint32:
        return wgpu::TextureFormat::R32Uint;
      case DataType::kBfloat16:
      case DataType::kUint16:
        return wgpu::TextureFormat::R16Uint;
      case DataType::kUint8:
        return wgpu::TextureFormat::R8Uint;
      case DataType::kInt32:
        return wgpu::TextureFormat::R32Sint;
      case DataType::kInt16:
        return wgpu::TextureFormat::R16Sint;
      case DataType::kInt8:
        return wgpu::TextureFormat::R8Sint;
      case DataType::kBool:
        return wgpu::TextureFormat::R8Uint;
      default:
        return wgpu::TextureFormat::Undefined;
    }
  } else if (channels_count == 2) {
    switch (data_type) {
      case DataType::kFloat32:
        return wgpu::TextureFormat::RG32Float;
      case DataType::kFloat16:
        return wgpu::TextureFormat::RG16Float;
      case DataType::kUint32:
        return wgpu::TextureFormat::RG32Uint;
      case DataType::kBfloat16:
      case DataType::kUint16:
        return wgpu::TextureFormat::RG16Uint;
      case DataType::kUint8:
        return wgpu::TextureFormat::RG8Uint;
      case DataType::kInt32:
        return wgpu::TextureFormat::RG32Sint;
      case DataType::kInt16:
        return wgpu::TextureFormat::RG16Sint;
      case DataType::kInt8:
        return wgpu::TextureFormat::RG8Sint;
      case DataType::kBool:
        return wgpu::TextureFormat::RG8Uint;
      default:
        return wgpu::TextureFormat::Undefined;
    }
  } else if (channels_count == 3) {
    return wgpu::TextureFormat::Undefined;
  } else if (channels_count == 4) {
    switch (data_type) {
      case DataType::kFloat32:
        return wgpu::TextureFormat::RGBA32Float;
      case DataType::kFloat16:
        return wgpu::TextureFormat::RGBA16Float;
      case DataType::kUint32:
        return wgpu::TextureFormat::RGBA32Uint;
      case DataType::kBfloat16:
      case DataType::kUint16:
        return wgpu::TextureFormat::RGBA16Uint;
      case DataType::kUint8:
        return wgpu::TextureFormat::RGBA8Uint;
      case DataType::kInt32:
        return wgpu::TextureFormat::RGBA32Sint;
      case DataType::kInt16:
        return wgpu::TextureFormat::RGBA16Sint;
      case DataType::kInt8:
        return wgpu::TextureFormat::RGBA8Sint;
      case DataType::kBool:
        return wgpu::TextureFormat::RGBA8Uint;
      default:
        return wgpu::TextureFormat::Undefined;
    }
  }
  return wgpu::TextureFormat::Undefined;
}

absl::Status VerifyQueueWorkDoneStatus(wgpu::QueueWorkDoneStatus status) {
  switch (status) {
    case wgpu::QueueWorkDoneStatus::Success:
      return absl::OkStatus();
    case wgpu::QueueWorkDoneStatus::CallbackCancelled:
      return absl::InternalError(
          "wgpu::QueueWorkDoneStatus::CallbackCancelled");
    default:
      return absl::InternalError(
          absl::StrCat("Unknown wgpu::QueueWorkDoneStatus", (int)status));
  }
}

}  // namespace webgpu
}  // namespace ml_drift
