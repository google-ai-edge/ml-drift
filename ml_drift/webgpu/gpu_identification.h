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

#ifndef ML_DRIFT_WEBGPU_GPU_IDENTIFICATION_H_
#define ML_DRIFT_WEBGPU_GPU_IDENTIFICATION_H_

#include <string>
#include <string_view>

// Identifies the GPU hardware behind a WebGPU adapter from the adapter info.
//
// WebGPU adapters, particularly in browsers, often report bucketed or generic
// identification strings. For example, Chrome reports every Apple Silicon GPU
// as vendor "apple", architecture "metal-3", and Safari reports "apple" in all
// four fields. IdentifyGpu() turns what the adapter reports into a description
// that GetGpuInfoFromDeviceDescription (common/gpu_info.h) parses into the
// right GpuInfo.
//
// This only parses the adapter info; it does not query the platform. On the
// web, hosts can report a more specific GPU by filling in the adapter info's
// device and description before handing the device to ML Drift, as the
// LiteRT-LM Web device setup does (setupDefaultWebGpuDevice in
// third_party/odml/litert_lm/js/packages/core/src/litertlm_web.ts).
//
// Only Apple GPUs are refined today; descriptions of other GPUs pass through
// unchanged.
//
// TODO: Extend to other vendors (for example Windows and Linux
// GPUs in browsers), and switch to WebGPU APIs if they start exposing this.

namespace ml_drift {
namespace webgpu {

// Identification strings reported by a WebGPU adapter (GPUAdapterInfo in
// browsers, wgpu::AdapterInfo in Dawn). The views only need to stay valid for
// the duration of the call they are passed to.
struct AdapterIdentity {
  std::string_view vendor;
  std::string_view architecture;
  std::string_view device;
  std::string_view description;
};

// Returns a description of the GPU behind `adapter`, suitable for
// GetGpuInfoFromDeviceDescription and as the platform description that keys
// serialized models.
//
// For Apple GPUs the result is always the canonical name of a single chip, as
// returned by GetAppleGpuDescription, so it contains no free text from the
// adapter: the chip named in the adapter info if it is an A11-or-later or
// M-series GPU (for example "apple m5 max" for native Dawn, or for Chrome with
// chrome://flags/#enable-webgpu-developer-features), and "apple m1" otherwise.
//
// For other GPUs, returns the adapter's vendor, architecture, device and
// description joined by spaces.
std::string IdentifyGpu(const AdapterIdentity& adapter);

// Implementation details, exposed for testing.
namespace gpu_identification_internal {

// Returns the canonical name (see GetAppleGpuDescription) of the Apple GPU
// named in `text`, matched case-insensitively, or an empty string if `text`
// names no Apple GPU that can run WebGPU. WebGPU requires an A11 or later, so
// older A-series names are rejected.
std::string FindAppleGpu(std::string_view text);

// Returns whether `adapter` is an Apple GPU. This is the case when the vendor
// is "apple", or when the vendor is empty and another field mentions "apple"
// (wgpu, used by Firefox, reports no vendor ID for Metal adapters).
bool IsAppleAdapter(const AdapterIdentity& adapter);

}  // namespace gpu_identification_internal
}  // namespace webgpu
}  // namespace ml_drift

#endif  // ML_DRIFT_WEBGPU_GPU_IDENTIFICATION_H_
