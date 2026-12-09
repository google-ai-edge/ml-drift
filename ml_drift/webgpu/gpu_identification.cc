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

#include "ml_drift/webgpu/gpu_identification.h"

#include <string>
#include <string_view>

#include "absl/log/absl_log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "ml_drift/common/gpu_info.h"

namespace ml_drift {
namespace webgpu {

std::string IdentifyGpu(const AdapterIdentity& adapter) {
  const std::string adapter_description =
      absl::StrCat(adapter.vendor, " ", adapter.architecture, " ",
                   adapter.device, " ", adapter.description);
  if (!gpu_identification_internal::IsAppleAdapter(adapter)) {
    return adapter_description;
  }

  std::string gpu =
      gpu_identification_internal::FindAppleGpu(adapter_description);
  if (gpu.empty()) {
    // Assume the oldest M-series GPU, which is what ML Drift has long assumed
    // for Chrome's bucketed Apple adapters. Hosts that know better report the
    // GPU in the adapter info (see gpu_identification.h).
    gpu = GetAppleGpuDescription(AppleGpu::kM1);
    ABSL_LOG(INFO) << "Apple GPU not identified from adapter info '"
                   << adapter_description << "'; assuming '" << gpu << "'";
  } else {
    ABSL_LOG(INFO) << "Apple GPU '" << gpu << "' identified from adapter info '"
                   << adapter_description << "'";
  }
  return gpu;
}

namespace gpu_identification_internal {

std::string FindAppleGpu(std::string_view text) {
  const AppleInfo apple_info(absl::AsciiStrToLower(text));
  if (!apple_info.IsBionic()) return "";
  return GetAppleGpuDescription(apple_info.gpu_type);
}

bool IsAppleAdapter(const AdapterIdentity& adapter) {
  if (!adapter.vendor.empty()) {
    return absl::EqualsIgnoreCase(adapter.vendor, "apple");
  }
  return absl::StrContainsIgnoreCase(adapter.architecture, "apple") ||
         absl::StrContainsIgnoreCase(adapter.device, "apple") ||
         absl::StrContainsIgnoreCase(adapter.description, "apple");
}

}  // namespace gpu_identification_internal
}  // namespace webgpu
}  // namespace ml_drift
