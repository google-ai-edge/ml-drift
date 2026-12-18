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

#include "ml_drift/metal/environment.h"

#include <TargetConditionals.h>

#if TARGET_OS_OSX
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/port.h>

#include <cstdint>
#else
#include <sys/utsname.h>
#endif

#include <string>

#include "absl/strings/match.h"
#include "ml_drift/common/data_type.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/metal/common.h"

namespace ml_drift {
namespace metal {
namespace {
#if TARGET_OS_OSX
// Queries the exact Apple Silicon GPU core count from IOKit for `device`, or
// returns -1 if unavailable (e.g., restricted sandbox or non-Apple GPU).
int QueryAppleGpuCoreCount(id<MTLDevice> device) {
  if (device == nil) {
    return -1;
  }
  if (@available(macOS 10.13, *)) {
    CFMutableDictionaryRef matching = IORegistryEntryIDMatching([device registryID]);
    if (matching == nullptr) {
      return -1;
    }
    mach_port_t main_port = MACH_PORT_NULL;
    if (@available(macOS 12.0, *)) {
      main_port = kIOMainPortDefault;
    }
    // IOServiceGetMatchingService consumes one reference on `matching`.
    const io_service_t service = IOServiceGetMatchingService(main_port, matching);
    if (service == IO_OBJECT_NULL) {
      return -1;
    }
    int core_count = -1;
    CFTypeRef prop =
        IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (prop != nullptr) {
      if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int32_t value = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &value) &&
            value > 0) {
          core_count = static_cast<int>(value);
        }
      }
      CFRelease(prop);
    }
    IOObjectRelease(service);
    return core_count;
  }
  return -1;
}
#endif  // TARGET_OS_OSX

AppleInfo::Family GetAppleGpuFamily(id<MTLDevice> device, AppleInfo::Family default_family) {
  if (@available(macOS 10.15, iOS 13.0, tvOS 13.0, *)) {
    for (int family = static_cast<int>(AppleInfo::Family::kApple10);
         family >= static_cast<int>(AppleInfo::Family::kApple1); --family) {
      const MTLGPUFamily mtl_family =
          static_cast<MTLGPUFamily>(static_cast<NSInteger>(MTLGPUFamilyApple1) + family - 1);
      if ([device supportsFamily:mtl_family]) {
        return static_cast<AppleInfo::Family>(family);
      }
    }
  }
  return default_family;
}

GpuInfo CreateGpuInfoFromMetalDevice(id<MTLDevice> device) {
  GpuInfo gpu_info;
  if (device == nil) {
    gpu_info.gpu_api = GpuApi::kMetal;
    return gpu_info;
  }
  const char* utf8_name = [[device name] UTF8String];
  const std::string device_name = utf8_name != nullptr ? utf8_name : "";
  GetGpuInfoFromDeviceDescription(device_name, GpuApi::kMetal, &gpu_info);
  gpu_info.metal_info.is_simulator = absl::StrContainsIgnoreCase(device_name, "simulator");
  gpu_info.metal_info.is_paravirtual = absl::StrContainsIgnoreCase(device_name, "paravirtual");

  // MTLSimDevice caps supportsFamily: at MTLGPUFamilyApple2. Skipping the query
  // keeps Simulator on its kApple1 fallback instead of moving to kApple2.
  if (gpu_info.IsApple() && gpu_info.apple_info.gpu_type == AppleGpu::kUnknown &&
      !gpu_info.metal_info.is_simulator) {
    gpu_info.apple_info.gpu_family = GetAppleGpuFamily(device, gpu_info.apple_info.gpu_family);
  }

#if TARGET_OS_OSX
  if (gpu_info.IsApple()) {
    const int core_count = QueryAppleGpuCoreCount(device);
    if (core_count > 0) {
      gpu_info.apple_info.SetComputeUnits(core_count);
    }
  }
#else
  if (gpu_info.apple_info.gpu_type == AppleGpu::kA15) {
    struct utsname system_info;
    uname(&system_info);
    const std::string gadget_name(system_info.machine);
    // iPhone 13 mini(iPhone14,4) and iPhone 13(iPhone14,5) have A15 with 4 core
    // GPU.
    // In general A15 GPU has 5 cores.
    if (gadget_name == "iPhone14,4" || gadget_name == "iPhone14,5") {
      gpu_info.apple_info.SetComputeUnits(4);
    }
  }
#endif  // TARGET_OS_OSX

  const bool family_apple1_or_2 =
      gpu_info.IsApple() &&
      gpu_info.apple_info.IsFamilyOrLower(AppleInfo::Family::kApple2);
  gpu_info.metal_info.image2d_max_width =
      family_apple1_or_2 ? 1024 * 8 : 1024 * 16;
  gpu_info.metal_info.image2d_max_height =
      family_apple1_or_2 ? 1024 * 8 : 1024 * 16;
  gpu_info.metal_info.image_array_max_layers = 2048;
  gpu_info.metal_info.image3d_max_width = 2048;
  gpu_info.metal_info.image3d_max_height = 2048;
  gpu_info.metal_info.image3d_max_depth = 2048;

  if (@available(macOS 10.11, iOS 9.0, tvOS 9.0, *)) {
    MTLSize threadsPerGroup = [device maxThreadsPerThreadgroup];
    gpu_info.metal_info.max_work_group_size_x = threadsPerGroup.width;
    gpu_info.metal_info.max_work_group_size_y = threadsPerGroup.height;
    gpu_info.metal_info.max_work_group_size_z = threadsPerGroup.depth;
  } else {
    gpu_info.metal_info.max_work_group_size_x = 256;
    gpu_info.metal_info.max_work_group_size_y = 256;
    gpu_info.metal_info.max_work_group_size_z = 64;
  }

  if (@available(macOS 10.14, iOS 12.0, tvOS 12.0, *)) {
    gpu_info.metal_info.buffer_max_size = [device maxBufferLength];
  } else {
    // 256 MB
    gpu_info.metal_info.buffer_max_size = 256 * 1024 * 1024;
  }

  gpu_info.metal_info.language_version =
      ToMetalLanguageVersion(GetMaxSupportedMTLLanguageVersion(device));
  if (@available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
    gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  } else {
    gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs = false;
  }
  if (@available(macOS 26.4, iOS 26.4, tvOS 26.4, visionOS 26.4, *)) {
    gpu_info.metal_info.has_bugs_with_mpp = false;
  } else {
    gpu_info.metal_info.has_bugs_with_mpp = true;
  }

  if (gpu_info.metal_info.IsSIMDMatMulSupported() && gpu_info.IsApple() &&
      gpu_info.apple_info.IsSIMDMatMulSupported()) {
    gpu_info.wave_mat_mul_ops.push_back(WaveMatMulOpDescriptor{.m_size = 8,
                                                               .n_size = 8,
                                                               .k_size = 8,
                                                               .left_type = DataType::kFloat16,
                                                               .right_type = DataType::kFloat16,
                                                               .result_type = DataType::kFloat16});
    gpu_info.wave_mat_mul_ops.push_back(WaveMatMulOpDescriptor{.m_size = 8,
                                                               .n_size = 8,
                                                               .k_size = 8,
                                                               .left_type = DataType::kFloat32,
                                                               .right_type = DataType::kFloat32,
                                                               .result_type = DataType::kFloat32});
    if (gpu_info.metal_info.IsNativeBfloatSupported()) {
      gpu_info.wave_mat_mul_ops.push_back(
          WaveMatMulOpDescriptor{.m_size = 8,
                                 .n_size = 8,
                                 .k_size = 8,
                                 .left_type = DataType::kBfloat16,
                                 .right_type = DataType::kBfloat16,
                                 .result_type = DataType::kBfloat16});
    }
  }

  return gpu_info;
}
}  // namespace

Environment::Environment() : device_(MTLCreateSystemDefaultDevice()) {
  info_ = CreateGpuInfoFromMetalDevice(device_);
}
Environment::Environment(id<MTLDevice> device) : device_(device) {
  info_ = CreateGpuInfoFromMetalDevice(device_);
}

bool Environment::IsLanguageVersion2orHigher() const {
  auto version = info_.metal_info.language_version;
  return version != MetalLanguageVersion::kMetal1_0 &&
         version != MetalLanguageVersion::kMetal1_1 &&
         version != MetalLanguageVersion::kMetal1_2;
}

}  // namespace metal
}  // namespace ml_drift
