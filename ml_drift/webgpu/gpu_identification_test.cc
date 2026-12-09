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

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/gpu_info.h"

namespace ml_drift {
namespace webgpu {
namespace {

using gpu_identification_internal::FindAppleGpu;
using gpu_identification_internal::IsAppleAdapter;

AdapterIdentity Adapter(std::string_view vendor = "",
                        std::string_view architecture = "",
                        std::string_view device = "",
                        std::string_view description = "") {
  AdapterIdentity adapter;
  adapter.vendor = vendor;
  adapter.architecture = architecture;
  adapter.device = device;
  adapter.description = description;
  return adapter;
}

// Adapter info as reported by Chrome (Dawn) on Apple Silicon.
AdapterIdentity ChromeAppleAdapter() { return Adapter("apple", "metal-3"); }

// Adapter info as reported by Safari (WebKit) on any Apple device.
AdapterIdentity SafariAdapter() {
  return Adapter("apple", "apple", "apple", "apple");
}

AppleGpu ParseAppleGpu(const std::string& description) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, GpuApi::kWebGpu, &gpu_info);
  EXPECT_TRUE(gpu_info.IsApple()) << description;
  return gpu_info.apple_info.gpu_type;
}

TEST(FindAppleGpuTest, ReturnsCanonicalName) {
  EXPECT_EQ(FindAppleGpu("Apple M5 Max"), "apple m5 max");
  EXPECT_EQ(FindAppleGpu("ANGLE (Apple, ANGLE Metal Renderer: Apple M2, "
                         "Unspecified Version)"),
            "apple m2");
  EXPECT_EQ(FindAppleGpu("APPLE M4 MAX"), "apple m4 max");
}

TEST(FindAppleGpuTest, AcceptsModernAppleGpus) {
  EXPECT_EQ(FindAppleGpu("Apple A11"), "apple a11");
  EXPECT_EQ(FindAppleGpu("Apple A15"), "apple a15");
  EXPECT_EQ(FindAppleGpu("Apple A18 Pro"), "apple a18 pro");
  EXPECT_EQ(FindAppleGpu("Apple M5"), "apple m5");
}

TEST(FindAppleGpuTest, RejectsGpusOlderThanA11) {
  EXPECT_EQ(FindAppleGpu("Apple A7"), "");
  EXPECT_EQ(FindAppleGpu("Apple A9X"), "");
  EXPECT_EQ(FindAppleGpu("Apple A10"), "");
  EXPECT_EQ(FindAppleGpu("Apple A10X"), "");
}

TEST(FindAppleGpuTest, RejectsUnrecognizedText) {
  EXPECT_EQ(FindAppleGpu(""), "");
  EXPECT_EQ(FindAppleGpu("Apple GPU"), "");
  EXPECT_EQ(FindAppleGpu("apple metal-3"), "");
  EXPECT_EQ(FindAppleGpu("apple apple apple apple"), "");
  EXPECT_EQ(FindAppleGpu("NVIDIA GeForce RTX 4090"), "");
}

TEST(IsAppleAdapterTest, DetectsAppleAdapters) {
  EXPECT_TRUE(IsAppleAdapter(ChromeAppleAdapter()));
  EXPECT_TRUE(IsAppleAdapter(SafariAdapter()));
  EXPECT_TRUE(IsAppleAdapter(Adapter("Apple", "", "Apple M5")));
  EXPECT_TRUE(IsAppleAdapter(Adapter("", "", "Apple M1 Pro")));
}

TEST(IsAppleAdapterTest, RejectsOtherAdapters) {
  EXPECT_FALSE(IsAppleAdapter(Adapter()));
  EXPECT_FALSE(IsAppleAdapter(Adapter("nvidia", "ada")));
  EXPECT_FALSE(IsAppleAdapter(Adapter("intel", "", "", "apple")));
}

TEST(IdentifyGpuTest, NativeDawnBaseChipIsNotParsedAsM1) {
  const std::string description =
      IdentifyGpu(Adapter("apple", "metal-3", "Apple M5"));

  EXPECT_EQ(description, "apple m5");
  EXPECT_EQ(ParseAppleGpu(description), AppleGpu::kM5);
}

TEST(IdentifyGpuTest, UsesDeviceAndDescriptionFromHost) {
  // Chrome with chrome://flags/#enable-webgpu-developer-features, or a host
  // that fills in the adapter info.
  EXPECT_EQ(IdentifyGpu(Adapter("apple", "metal-3", "", "Apple M3 Pro")),
            "apple m3 pro");
  EXPECT_EQ(
      IdentifyGpu(Adapter("apple", "metal-3", "Apple M5 Max", "Apple M5 Max")),
      "apple m5 max");
  EXPECT_EQ(ParseAppleGpu(IdentifyGpu(
                Adapter("apple", "common-3", "Apple A15", "Apple A15"))),
            AppleGpu::kA15);
}

TEST(IdentifyGpuTest, UnidentifiedAppleGpuFallsBackToM1) {
  EXPECT_EQ(IdentifyGpu(ChromeAppleAdapter()), "apple m1");
  EXPECT_EQ(IdentifyGpu(SafariAdapter()), "apple m1");
  EXPECT_EQ(IdentifyGpu(Adapter("", "", "Apple GPU")), "apple m1");
  EXPECT_EQ(IdentifyGpu(Adapter("apple", "", "Apple A10")), "apple m1");
  EXPECT_EQ(ParseAppleGpu(IdentifyGpu(SafariAdapter())), AppleGpu::kM1);
}

TEST(IdentifyGpuTest, OtherVendorsPassThrough) {
  EXPECT_EQ(IdentifyGpu(
                Adapter("nvidia", "ada", "NVIDIA GeForce RTX 4090", "driver")),
            "nvidia ada NVIDIA GeForce RTX 4090 driver");
}

}  // namespace
}  // namespace webgpu
}  // namespace ml_drift
