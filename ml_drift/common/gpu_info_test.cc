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

#include "ml_drift/common/gpu_info.h"

#include <string>

#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"

namespace ml_drift {
namespace {

TEST(NvidiaInfoTest, TestComputeUnitsCount) {
  // Fermi
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 580").GetComputeUnitsCount(), 16);

  // Kepler
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 780").GetComputeUnitsCount(), 12);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla K80").GetComputeUnitsCount(), 13);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla K40").GetComputeUnitsCount(), 15);

  // Maxwell
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 960").GetComputeUnitsCount(), 8);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 970").GetComputeUnitsCount(), 13);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 980").GetComputeUnitsCount(), 16);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 980 Ti").GetComputeUnitsCount(), 22);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX Titan X").GetComputeUnitsCount(),
            24);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla M40").GetComputeUnitsCount(), 24);

  // Pascal
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1050").GetComputeUnitsCount(), 5);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1050 Ti").GetComputeUnitsCount(), 6);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1060").GetComputeUnitsCount(), 10);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1070").GetComputeUnitsCount(), 15);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1070 Ti").GetComputeUnitsCount(),
            19);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1080").GetComputeUnitsCount(), 20);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1080 Ti").GetComputeUnitsCount(),
            28);
  EXPECT_EQ(NvidiaInfo("NVIDIA Titan Xp").GetComputeUnitsCount(), 30);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla P4").GetComputeUnitsCount(), 20);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla P40").GetComputeUnitsCount(), 30);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla P100").GetComputeUnitsCount(), 56);

  // Volta
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla V100-SXM2-16GB").GetComputeUnitsCount(),
            80);
  EXPECT_EQ(NvidiaInfo("NVIDIA Titan V").GetComputeUnitsCount(), 80);

  // Turing
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1650").GetComputeUnitsCount(), 14);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1650 Super").GetComputeUnitsCount(),
            20);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1660").GetComputeUnitsCount(), 22);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1660 Super").GetComputeUnitsCount(),
            22);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce GTX 1660 Ti").GetComputeUnitsCount(),
            24);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2060").GetComputeUnitsCount(), 30);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2060 Super").GetComputeUnitsCount(),
            34);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2070").GetComputeUnitsCount(), 36);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2070 Super").GetComputeUnitsCount(),
            40);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2080").GetComputeUnitsCount(), 46);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2080 Super").GetComputeUnitsCount(),
            48);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 2080 Ti").GetComputeUnitsCount(),
            68);
  EXPECT_EQ(NvidiaInfo("NVIDIA Titan RTX").GetComputeUnitsCount(), 72);
  EXPECT_EQ(NvidiaInfo("NVIDIA Tesla T4").GetComputeUnitsCount(), 40);
  EXPECT_EQ(NvidiaInfo("NVIDIA Quadro RTX 4000").GetComputeUnitsCount(), 36);
  EXPECT_EQ(NvidiaInfo("NVIDIA Quadro RTX 5000").GetComputeUnitsCount(), 48);
  EXPECT_EQ(NvidiaInfo("NVIDIA Quadro RTX 6000").GetComputeUnitsCount(), 72);
  EXPECT_EQ(NvidiaInfo("NVIDIA Quadro RTX 8000").GetComputeUnitsCount(), 72);

  // Ampere
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3050").GetComputeUnitsCount(), 20);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3060").GetComputeUnitsCount(), 28);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3060 Ti").GetComputeUnitsCount(),
            38);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3070").GetComputeUnitsCount(), 46);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3070 Ti").GetComputeUnitsCount(),
            48);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3080").GetComputeUnitsCount(), 68);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3080 Ti").GetComputeUnitsCount(),
            80);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3090").GetComputeUnitsCount(), 82);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 3090 Ti").GetComputeUnitsCount(),
            84);
  EXPECT_EQ(NvidiaInfo("NVIDIA A2").GetComputeUnitsCount(), 10);
  EXPECT_EQ(NvidiaInfo("NVIDIA A16").GetComputeUnitsCount(), 10);
  EXPECT_EQ(NvidiaInfo("NVIDIA A10G").GetComputeUnitsCount(), 80);
  EXPECT_EQ(NvidiaInfo("NVIDIA A30").GetComputeUnitsCount(), 56);
  EXPECT_EQ(NvidiaInfo("NVIDIA A40").GetComputeUnitsCount(), 84);
  EXPECT_EQ(NvidiaInfo("NVIDIA A100-SXM4-40GB").GetComputeUnitsCount(), 108);
  EXPECT_EQ(NvidiaInfo("NVIDIA A800").GetComputeUnitsCount(), 108);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX A2000").GetComputeUnitsCount(), 26);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX A4000").GetComputeUnitsCount(), 48);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX A4500").GetComputeUnitsCount(), 56);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX A5000").GetComputeUnitsCount(), 64);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX A6000").GetComputeUnitsCount(), 84);

  // Lovelace / Ada Lovelace
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4060").GetComputeUnitsCount(), 24);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4060 Ti").GetComputeUnitsCount(),
            34);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4070").GetComputeUnitsCount(), 46);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4070 Super").GetComputeUnitsCount(),
            56);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4070 Ti").GetComputeUnitsCount(),
            60);
  EXPECT_EQ(
      NvidiaInfo("NVIDIA GeForce RTX 4070 Ti Super").GetComputeUnitsCount(),
      66);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4080").GetComputeUnitsCount(), 76);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4080 Super").GetComputeUnitsCount(),
            80);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 4090").GetComputeUnitsCount(), 128);
  EXPECT_EQ(NvidiaInfo("NVIDIA L4").GetComputeUnitsCount(), 58);
  EXPECT_EQ(NvidiaInfo("NVIDIA L20").GetComputeUnitsCount(), 92);
  EXPECT_EQ(NvidiaInfo("NVIDIA L40").GetComputeUnitsCount(), 142);
  EXPECT_EQ(NvidiaInfo("NVIDIA L40S").GetComputeUnitsCount(), 142);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX 2000 Ada Generation").GetComputeUnitsCount(),
            22);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX 3500 Ada Generation").GetComputeUnitsCount(),
            40);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX 4000 Ada Generation").GetComputeUnitsCount(),
            48);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX 5000 Ada Generation").GetComputeUnitsCount(),
            100);
  EXPECT_EQ(NvidiaInfo("NVIDIA RTX 6000 Ada Generation").GetComputeUnitsCount(),
            142);

  // Hopper
  EXPECT_EQ(NvidiaInfo("NVIDIA H100 80GB HBM3").GetComputeUnitsCount(), 132);
  EXPECT_EQ(NvidiaInfo("NVIDIA H200").GetComputeUnitsCount(), 132);
  EXPECT_EQ(NvidiaInfo("NVIDIA H800").GetComputeUnitsCount(), 132);
  EXPECT_EQ(NvidiaInfo("NVIDIA GH200").GetComputeUnitsCount(), 132);

  // Blackwell
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5060").GetComputeUnitsCount(), 30);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5060 Ti").GetComputeUnitsCount(),
            36);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5070").GetComputeUnitsCount(), 48);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5070 Ti").GetComputeUnitsCount(),
            70);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5080").GetComputeUnitsCount(), 84);
  EXPECT_EQ(NvidiaInfo("NVIDIA GeForce RTX 5090").GetComputeUnitsCount(), 170);
  EXPECT_EQ(NvidiaInfo("NVIDIA B100").GetComputeUnitsCount(), 132);
  EXPECT_EQ(NvidiaInfo("NVIDIA B200").GetComputeUnitsCount(), 148);
  EXPECT_EQ(NvidiaInfo("NVIDIA B800").GetComputeUnitsCount(), 148);
  EXPECT_EQ(NvidiaInfo("NVIDIA GB200").GetComputeUnitsCount(), 148);

  // Architecture fallbacks (unknown GPU model with known architecture string)
  EXPECT_EQ(NvidiaInfo("unknown fermi gpu").GetComputeUnitsCount(), 16);
  EXPECT_EQ(NvidiaInfo("unknown kepler gpu").GetComputeUnitsCount(), 15);
  EXPECT_EQ(NvidiaInfo("unknown maxwell gpu").GetComputeUnitsCount(), 24);
  EXPECT_EQ(NvidiaInfo("unknown pascal gpu").GetComputeUnitsCount(), 28);
  EXPECT_EQ(NvidiaInfo("unknown volta gpu").GetComputeUnitsCount(), 80);
  EXPECT_EQ(NvidiaInfo("unknown turing gpu").GetComputeUnitsCount(), 40);
  EXPECT_EQ(NvidiaInfo("unknown ampere gpu").GetComputeUnitsCount(), 80);
  EXPECT_EQ(NvidiaInfo("unknown lovelace gpu").GetComputeUnitsCount(), 128);
  EXPECT_EQ(NvidiaInfo("unknown hopper gpu").GetComputeUnitsCount(), 132);
  EXPECT_EQ(NvidiaInfo("unknown blackwell gpu").GetComputeUnitsCount(), 148);
  EXPECT_EQ(NvidiaInfo("unknown brand new gpu").GetComputeUnitsCount(), 16);
}

int GetIntelComputeUnitsCount(const std::string& description) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, GpuApi::kWebGpu, &gpu_info);
  EXPECT_TRUE(gpu_info.IsIntel());
  return gpu_info.GetComputeUnitsCount();
}

TEST(IntelInfoTest, TestComputeUnitsCount) {
  // Panther Lake
  EXPECT_EQ(
      GetIntelComputeUnitsCount("intel xe-3lpg Intel(R) Arc(TM) B390 GPU"), 12);
  EXPECT_EQ(
      GetIntelComputeUnitsCount("intel xe-3lpg Intel(R) Arc(TM) B370 GPU"), 10);
  // Lunar Lake
  EXPECT_EQ(
      GetIntelComputeUnitsCount("intel xe-2lpg Intel(R) Arc(TM) 140V GPU"), 8);
  EXPECT_EQ(
      GetIntelComputeUnitsCount("intel xe-2lpg Intel(R) Arc(TM) 130V GPU"), 7);
  // Unlisted products
  EXPECT_EQ(GetIntelComputeUnitsCount("intel xe-3lpg Intel(R) Graphics"), 4);
  EXPECT_EQ(GetIntelComputeUnitsCount("intel gen-12lp Intel(R) UHD Graphics"),
            4);
}

TEST(IntelInfoTest, TestGeneration) {
  EXPECT_EQ(IntelInfo("intel gen-12lp intel(r) uhd graphics").generation,
            IntelGeneration::kGen12);
  EXPECT_EQ(IntelInfo("intel xe-lpg intel(r) arc(tm) graphics").generation,
            IntelGeneration::kGen12);
  EXPECT_EQ(IntelInfo("intel xe-2lpg intel(r) arc(tm) 140v gpu").generation,
            IntelGeneration::kXe2);
  EXPECT_EQ(IntelInfo("intel xe-3lpg intel(r) arc(tm) b390 gpu").generation,
            IntelGeneration::kXe3);
}

AppleInfo GetAppleInfo(const std::string& description) {
  GpuInfo gpu_info;
  GetGpuInfoFromDeviceDescription(description, GpuApi::kMetal, &gpu_info);
  return gpu_info.apple_info;
}

TEST(AppleInfoTest, GetAppleGpuDescriptionRoundTrips) {
  EXPECT_EQ(GetAppleGpuDescription(AppleGpu::kUnknown), "");
  EXPECT_EQ(GetAppleGpuDescription(AppleGpu::kM1), "apple m1");
  EXPECT_EQ(GetAppleGpuDescription(AppleGpu::kM5Max), "apple m5 max");
  EXPECT_EQ(GetAppleGpuDescription(AppleGpu::kA17Pro), "apple a17 pro");
  for (AppleGpu gpu :
       {AppleGpu::kA7, AppleGpu::kA11, AppleGpu::kA15, AppleGpu::kA18Pro,
        AppleGpu::kA20Pro, AppleGpu::kM1, AppleGpu::kM1Ultra, AppleGpu::kM4Max,
        AppleGpu::kM5, AppleGpu::kM5Ultra, AppleGpu::kM6}) {
    EXPECT_EQ(AppleInfo(GetAppleGpuDescription(gpu)).gpu_type, gpu);
  }
}

TEST(AppleInfoTest, TestComputeUnitsCountAndFamily) {
  // M1 series
  EXPECT_EQ(GetAppleInfo("Apple M1").gpu_type, AppleGpu::kM1);
  EXPECT_EQ(GetAppleInfo("Apple M1").GetComputeUnitsCount(), 8);
  EXPECT_EQ(GetAppleInfo("Apple M1 Pro").gpu_type, AppleGpu::kM1Pro);
  EXPECT_EQ(GetAppleInfo("Apple M1 Pro").GetComputeUnitsCount(), 16);
  EXPECT_EQ(GetAppleInfo("Apple M1 Max").gpu_type, AppleGpu::kM1Max);
  EXPECT_EQ(GetAppleInfo("Apple M1 Max").GetComputeUnitsCount(), 32);
  EXPECT_EQ(GetAppleInfo("Apple M1 Ultra").gpu_type, AppleGpu::kM1Ultra);
  EXPECT_EQ(GetAppleInfo("Apple M1 Ultra").GetComputeUnitsCount(), 64);
  EXPECT_TRUE(GetAppleInfo("Apple M1 Ultra").IsM1Series());
  EXPECT_EQ(GetAppleInfo("Apple M1 Ultra").gpu_family,
            AppleInfo::Family::kApple7);

  // M2 series
  EXPECT_EQ(GetAppleInfo("Apple M2").gpu_type, AppleGpu::kM2);
  EXPECT_EQ(GetAppleInfo("Apple M2").GetComputeUnitsCount(), 10);
  EXPECT_EQ(GetAppleInfo("Apple M2 Pro").gpu_type, AppleGpu::kM2Pro);
  EXPECT_EQ(GetAppleInfo("Apple M2 Pro").GetComputeUnitsCount(), 19);
  EXPECT_EQ(GetAppleInfo("Apple M2 Max").gpu_type, AppleGpu::kM2Max);
  EXPECT_EQ(GetAppleInfo("Apple M2 Max").GetComputeUnitsCount(), 38);
  EXPECT_EQ(GetAppleInfo("Apple M2 Ultra").gpu_type, AppleGpu::kM2Ultra);
  EXPECT_EQ(GetAppleInfo("Apple M2 Ultra").GetComputeUnitsCount(), 76);
  EXPECT_TRUE(GetAppleInfo("Apple M2 Ultra").IsM2Series());
  EXPECT_EQ(GetAppleInfo("Apple M2 Ultra").gpu_family,
            AppleInfo::Family::kApple8);

  // M3 series
  EXPECT_EQ(GetAppleInfo("Apple M3").gpu_type, AppleGpu::kM3);
  EXPECT_EQ(GetAppleInfo("Apple M3").GetComputeUnitsCount(), 10);
  EXPECT_EQ(GetAppleInfo("Apple M3 Pro").gpu_type, AppleGpu::kM3Pro);
  EXPECT_EQ(GetAppleInfo("Apple M3 Pro").GetComputeUnitsCount(), 18);
  EXPECT_EQ(GetAppleInfo("Apple M3 Max").gpu_type, AppleGpu::kM3Max);
  EXPECT_EQ(GetAppleInfo("Apple M3 Max").GetComputeUnitsCount(), 40);
  EXPECT_EQ(GetAppleInfo("Apple M3 Ultra").gpu_type, AppleGpu::kM3Ultra);
  EXPECT_EQ(GetAppleInfo("Apple M3 Ultra").GetComputeUnitsCount(), 80);
  EXPECT_TRUE(GetAppleInfo("Apple M3 Ultra").IsM3Series());
  EXPECT_EQ(GetAppleInfo("Apple M3 Ultra").gpu_family,
            AppleInfo::Family::kApple9);

  // M4 series
  EXPECT_EQ(GetAppleInfo("Apple M4").gpu_type, AppleGpu::kM4);
  EXPECT_EQ(GetAppleInfo("Apple M4").GetComputeUnitsCount(), 10);
  EXPECT_EQ(GetAppleInfo("Apple M4 Pro").gpu_type, AppleGpu::kM4Pro);
  EXPECT_EQ(GetAppleInfo("Apple M4 Pro").GetComputeUnitsCount(), 20);
  EXPECT_EQ(GetAppleInfo("Apple M4 Max").gpu_type, AppleGpu::kM4Max);
  EXPECT_EQ(GetAppleInfo("Apple M4 Max").GetComputeUnitsCount(), 40);

  // M5 series
  EXPECT_EQ(GetAppleInfo("Apple M5").gpu_type, AppleGpu::kM5);
  EXPECT_EQ(GetAppleInfo("Apple M5").GetComputeUnitsCount(), 10);
  EXPECT_EQ(GetAppleInfo("Apple M5 Pro").gpu_type, AppleGpu::kM5Pro);
  EXPECT_EQ(GetAppleInfo("Apple M5 Pro").GetComputeUnitsCount(), 20);
  EXPECT_EQ(GetAppleInfo("Apple M5 Max").gpu_type, AppleGpu::kM5Max);
  EXPECT_EQ(GetAppleInfo("Apple M5 Max").GetComputeUnitsCount(), 40);
}

TEST(AppleInfoTest, DefaultsUnrecognizedAppleGpusToApple1) {
  EXPECT_EQ(GetAppleInfo("Apple A7 GPU").gpu_family,
            AppleInfo::Family::kApple1);
  EXPECT_EQ(GetAppleInfo("Apple A8 GPU").gpu_family,
            AppleInfo::Family::kApple2);
  EXPECT_EQ(GetAppleInfo("Apple A8X GPU").gpu_type, AppleGpu::kA8X);
  EXPECT_EQ(GetAppleInfo("Apple M4 Pro").gpu_family,
            AppleInfo::Family::kApple9);
  EXPECT_EQ(GetAppleInfo("Apple A20 Pro GPU").gpu_family,
            AppleInfo::Family::kApple10);

  for (const std::string& description :
       {"Apple A20 GPU", "Apple A21 Pro GPU", "Apple A70 GPU", "Apple M7 Max",
        "Apple M10", "Apple M10 Pro"}) {
    const AppleInfo info = GetAppleInfo(description);
    EXPECT_EQ(info.gpu_type, AppleGpu::kUnknown) << description;
    EXPECT_EQ(info.gpu_family, AppleInfo::Family::kApple1) << description;
    EXPECT_TRUE(info.IsLocalMemoryPreferredOverGlobal()) << description;
    EXPECT_FALSE(info.IsRoundToNearestSupported()) << description;
    EXPECT_FALSE(info.IsSIMDMatMulSupported()) << description;
  }
}

TEST(GpuInfoTest, DefaultInitialization) {
  GpuInfo gpu_info;
  EXPECT_EQ(gpu_info.vendor, GpuVendor::kUnknown);
  EXPECT_EQ(gpu_info.gpu_api, GpuApi::kUnknown);

  EXPECT_EQ(gpu_info.vulkan_info.max_storage_buffer_range, 0);
  EXPECT_EQ(gpu_info.vulkan_info.max_image_dimension_2d, 0);
  EXPECT_EQ(gpu_info.vulkan_info.max_compute_work_group_invocations, 0);

  EXPECT_EQ(gpu_info.opencl_info.buffer_max_size, 0);
  EXPECT_EQ(gpu_info.opencl_info.max_allocation_size, 0);
  EXPECT_EQ(gpu_info.opencl_info.cl_version, OpenClVersion::kUnknown);

  EXPECT_EQ(gpu_info.metal_info.buffer_max_size, 0);
  EXPECT_EQ(gpu_info.metal_info.language_version,
            MetalLanguageVersion::kUnknown);

  EXPECT_EQ(gpu_info.opengl_info.max_shader_storage_block_size, 0);
  EXPECT_EQ(gpu_info.opengl_info.max_compute_work_group_size_x, 0);

  EXPECT_EQ(gpu_info.adreno_info.adreno_gpu, AdrenoGpu::kUnknown);
  EXPECT_EQ(gpu_info.adreno_info.generation, AdrenoInfo::Generation::kUnknown);

  EXPECT_EQ(gpu_info.amd_info.architecture, AMDArchitecture::kUnknown);
  EXPECT_EQ(gpu_info.amd_info.amd_gpu, AMDGpu::kUnknown);

  EXPECT_EQ(gpu_info.apple_info.gpu_type, AppleGpu::kUnknown);
  EXPECT_EQ(gpu_info.apple_info.gpu_family, AppleInfo::Family::kApple1);

  EXPECT_EQ(gpu_info.broadcom_info.gpu_version, BroadcomGpu::kUnknown);
  EXPECT_EQ(gpu_info.mali_info.gpu_version, MaliGpu::kUnknown);
  EXPECT_EQ(gpu_info.powervr_info.gpu_version, PowerVRGpu::kUnknown);
  EXPECT_EQ(gpu_info.nvidia_info.architecture, NvidiaArchitecture::kUnknown);
  EXPECT_EQ(gpu_info.intel_info.generation, IntelGeneration::kUnknown);
  EXPECT_EQ(gpu_info.maleoon_info.gpu, MaleoonGpu::kUnknown);
}

TEST(PowerVRInfoTest, TestGpuVersionParsing) {
  EXPECT_EQ(PowerVRInfo("PowerVR Rogue GE8320").gpu_version,
            PowerVRGpu::kRogueGe8xxx);
  EXPECT_EQ(PowerVRInfo("PowerVR Rogue GM9446").gpu_version,
            PowerVRGpu::kRogueGm9xxx);
  EXPECT_EQ(PowerVRInfo("PowerVR Rogue G6430").gpu_version, PowerVRGpu::kRogue);
  EXPECT_EQ(PowerVRInfo("PowerVR B-Series BXM-8-256").gpu_version,
            PowerVRGpu::kBXM);

  PowerVRInfo ge8(PowerVRInfo("PowerVR Rogue GE8320"));
  EXPECT_TRUE(ge8.IsRogue());
  EXPECT_FALSE(ge8.IsBetterThan(PowerVRGpu::kRogueGm9xxx));
  EXPECT_TRUE(ge8.IsBetterThan(PowerVRGpu::kRogueGe8xxx));

  PowerVRInfo gm9(PowerVRInfo("PowerVR Rogue GM9446"));
  EXPECT_TRUE(gm9.IsRogue());
  EXPECT_TRUE(gm9.IsBetterThan(PowerVRGpu::kRogueGm9xxx));
  EXPECT_TRUE(gm9.IsBetterThan(PowerVRGpu::kRogueGe8xxx));

  PowerVRInfo bxm(PowerVRInfo("PowerVR B-Series BXM-8-256"));
  EXPECT_FALSE(bxm.IsRogue());
  EXPECT_TRUE(bxm.IsImgBxx());
  EXPECT_TRUE(bxm.IsBetterThan(PowerVRGpu::kRogueGm9xxx));

  PowerVRInfo unknown;
  EXPECT_FALSE(unknown.IsBetterThan(PowerVRGpu::kRogueGe8xxx));
}

TEST(GpuInfoTest, IsMobileGpu) {
  for (GpuVendor vendor :
       {GpuVendor::kQualcomm, GpuVendor::kMali, GpuVendor::kPowerVR,
        GpuVendor::kHuawei, GpuVendor::kBroadcom}) {
    GpuInfo info;
    info.vendor = vendor;
    EXPECT_TRUE(info.IsMobileGpu());
    EXPECT_FALSE(info.IsDesktopGpu());
  }

  GpuInfo apple_a15;
  apple_a15.vendor = GpuVendor::kApple;
  apple_a15.apple_info.gpu_type = AppleGpu::kA15;
  EXPECT_TRUE(apple_a15.IsMobileGpu());
  EXPECT_FALSE(apple_a15.IsDesktopGpu());

  GpuInfo apple_unknown_small;
  apple_unknown_small.vendor = GpuVendor::kApple;
  apple_unknown_small.gpu_api = GpuApi::kMetal;
  apple_unknown_small.apple_info.gpu_type = AppleGpu::kUnknown;
  EXPECT_TRUE(apple_unknown_small.IsMobileGpu());
  EXPECT_FALSE(apple_unknown_small.IsDesktopGpu());

  GpuInfo opencl_arm_ext;
  opencl_arm_ext.vendor = GpuVendor::kUnknown;
  opencl_arm_ext.gpu_api = GpuApi::kOpenCl;
  opencl_arm_ext.opencl_info.supports_register_allocation_arm = true;
  EXPECT_TRUE(opencl_arm_ext.IsMobileGpu());
  EXPECT_FALSE(opencl_arm_ext.IsDesktopGpu());
}

TEST(GpuInfoTest, IsDesktopGpu) {
  for (GpuVendor vendor :
       {GpuVendor::kAMD, GpuVendor::kNvidia, GpuVendor::kIntel}) {
    GpuInfo info;
    info.vendor = vendor;
    EXPECT_TRUE(info.IsDesktopGpu());
    EXPECT_FALSE(info.IsMobileGpu());
  }

  GpuInfo cuda_info;
  cuda_info.vendor = GpuVendor::kUnknown;
  cuda_info.gpu_api = GpuApi::kCuda;
  EXPECT_TRUE(cuda_info.IsDesktopGpu());
  EXPECT_FALSE(cuda_info.IsMobileGpu());

  GpuInfo apple_m1;
  apple_m1.vendor = GpuVendor::kApple;
  apple_m1.apple_info.gpu_type = AppleGpu::kM1;
  EXPECT_TRUE(apple_m1.IsDesktopGpu());
  EXPECT_FALSE(apple_m1.IsMobileGpu());

  GpuInfo apple_unknown_large;
  apple_unknown_large.vendor = GpuVendor::kApple;
  apple_unknown_large.gpu_api = GpuApi::kOpenCl;
  apple_unknown_large.opencl_info.compute_units_count = 16;
  EXPECT_TRUE(apple_unknown_large.IsDesktopGpu());
  EXPECT_FALSE(apple_unknown_large.IsMobileGpu());

  GpuInfo opencl_desktop_fallback;
  opencl_desktop_fallback.vendor = GpuVendor::kUnknown;
  opencl_desktop_fallback.gpu_api = GpuApi::kOpenCl;
  opencl_desktop_fallback.opencl_info.dedicated_local_memory = true;
  opencl_desktop_fallback.opencl_info.compute_units_count = 16;
  EXPECT_TRUE(opencl_desktop_fallback.IsDesktopGpu());
  EXPECT_FALSE(opencl_desktop_fallback.IsMobileGpu());
}

TEST(GpuInfoTest, UnclassifiedGpuIsNeitherMobileNorDesktop) {
  GpuInfo unknown_info;
  EXPECT_FALSE(unknown_info.IsMobileGpu());
  EXPECT_FALSE(unknown_info.IsDesktopGpu());

  GpuInfo llvmpipe_info;
  llvmpipe_info.vendor = GpuVendor::kLlvmPipe;
  EXPECT_FALSE(llvmpipe_info.IsMobileGpu());
  EXPECT_FALSE(llvmpipe_info.IsDesktopGpu());
}

TEST(GpuInfoTest, MetalMaxArgumentLimits) {
  GpuInfo a10_info;
  GetGpuInfoFromDeviceDescription("Apple A10", GpuApi::kMetal, &a10_info);
  EXPECT_EQ(a10_info.GetMaxBufferArguments(), 31);
  EXPECT_EQ(a10_info.GetMaxImageArguments(), 31);
  EXPECT_EQ(a10_info.GetMaxTextureArguments(), 31);

  GpuInfo a12_info;
  GetGpuInfoFromDeviceDescription("Apple A12", GpuApi::kMetal, &a12_info);
  EXPECT_EQ(a12_info.GetMaxBufferArguments(), 31);
  EXPECT_EQ(a12_info.GetMaxImageArguments(), 96);
  EXPECT_EQ(a12_info.GetMaxTextureArguments(), 96);

  GpuInfo a17_info;
  GetGpuInfoFromDeviceDescription("Apple A17 Pro", GpuApi::kMetal, &a17_info);
  EXPECT_EQ(a17_info.GetMaxBufferArguments(), 31);
  EXPECT_EQ(a17_info.GetMaxImageArguments(), 128);
  EXPECT_EQ(a17_info.GetMaxTextureArguments(), 128);

  GpuInfo m4_info;
  GetGpuInfoFromDeviceDescription("Apple M4", GpuApi::kMetal, &m4_info);
  EXPECT_EQ(m4_info.GetMaxBufferArguments(), 31);
  EXPECT_EQ(m4_info.GetMaxImageArguments(), 128);
  EXPECT_EQ(m4_info.GetMaxTextureArguments(), 128);
}

TEST(GpuInfoTest, SupportsAppleWaveMatrix16x16x16) {
  GpuInfo m5_info;
  GetGpuInfoFromDeviceDescription("Apple M5 Max", GpuApi::kMetal, &m5_info);
  m5_info.metal_info.language_version = MetalLanguageVersion::kMetal4_0;
  m5_info.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  m5_info.metal_info.has_bugs_with_mpp = false;
  EXPECT_TRUE(m5_info.SupportsAppleWaveMatrix16x16x16());

  // Driver-bug workarounds are checked outside SupportsAppleWaveMatrix16x16x16.
  GpuInfo m5_with_mpp_bugs = m5_info;
  m5_with_mpp_bugs.metal_info.has_bugs_with_mpp = true;
  EXPECT_TRUE(m5_with_mpp_bugs.SupportsAppleWaveMatrix16x16x16());

  // Requires Apple10+.
  GpuInfo m4_info = m5_info;
  m4_info.apple_info = AppleInfo("Apple M4 Pro");
  EXPECT_FALSE(m4_info.SupportsAppleWaveMatrix16x16x16());

  // Requires Metal 4.0+.
  GpuInfo m5_metal32 = m5_info;
  m5_metal32.metal_info.language_version = MetalLanguageVersion::kMetal3_2;
  EXPECT_FALSE(m5_metal32.SupportsAppleWaveMatrix16x16x16());

  // Requires OS support for MPP cooperative tensor inputs.
  GpuInfo no_coop = m5_info;
  no_coop.metal_info.supports_mpp_cooperative_tensor_inputs = false;
  EXPECT_FALSE(no_coop.SupportsAppleWaveMatrix16x16x16());

  // Non-Metal APIs and non-Apple vendors return false.
  for (GpuApi api :
       {GpuApi::kOpenGl, GpuApi::kOpenCl, GpuApi::kVulkan, GpuApi::kWebGpu}) {
    GpuInfo non_metal = m5_info;
    non_metal.gpu_api = api;
    EXPECT_FALSE(non_metal.SupportsAppleWaveMatrix16x16x16());
  }
  GpuInfo non_apple = m5_info;
  non_apple.vendor = GpuVendor::kQualcomm;
  EXPECT_FALSE(non_apple.SupportsAppleWaveMatrix16x16x16());
}

TEST(GpuInfoTest, AmdIsXclipse) {
  GpuInfo xclipse530;
  GetGpuInfoFromDeviceDescription("Samsung Xclipse 530", GpuApi::kOpenCl,
                                  &xclipse530);
  EXPECT_TRUE(xclipse530.IsAMD());
  EXPECT_TRUE(xclipse530.amd_info.IsXclipse());

  GpuInfo xclipse940;
  GetGpuInfoFromDeviceDescription("Samsung Xclipse 940", GpuApi::kOpenCl,
                                  &xclipse940);
  EXPECT_TRUE(xclipse940.IsAMD());
  EXPECT_TRUE(xclipse940.amd_info.IsXclipse());

  GpuInfo radeon;
  GetGpuInfoFromDeviceDescription("AMD Radeon RX 5700", GpuApi::kOpenCl,
                                  &radeon);
  EXPECT_TRUE(radeon.IsAMD());
  EXPECT_FALSE(radeon.amd_info.IsXclipse());
}

TEST(GpuInfoTest, AppleSetComputeUnitsOverridesAllGpus) {
  GpuInfo m5_max;
  GetGpuInfoFromDeviceDescription("Apple M5 Max", GpuApi::kMetal, &m5_max);
  EXPECT_EQ(m5_max.GetComputeUnitsCount(), 40);
  m5_max.apple_info.SetComputeUnits(32);
  EXPECT_EQ(m5_max.apple_info.GetComputeUnitsCount(), 32);
  EXPECT_EQ(m5_max.GetComputeUnitsCount(), 32);

  // Non-positive values fall back to the default table rather than returning 0.
  m5_max.apple_info.SetComputeUnits(0);
  EXPECT_EQ(m5_max.GetComputeUnitsCount(), 40);
  m5_max.apple_info.SetComputeUnits(-1);
  EXPECT_EQ(m5_max.GetComputeUnitsCount(), 40);

  // Unknown future Apple GPUs also honor the runtime override.
  GpuInfo unknown_apple;
  GetGpuInfoFromDeviceDescription("Apple M99 Max", GpuApi::kMetal,
                                  &unknown_apple);
  EXPECT_EQ(unknown_apple.GetComputeUnitsCount(), 4);
  unknown_apple.apple_info.SetComputeUnits(64);
  EXPECT_EQ(unknown_apple.GetComputeUnitsCount(), 64);

  // Existing A15 override continues to work.
  AppleInfo a15("apple a15");
  EXPECT_EQ(a15.GetComputeUnitsCount(), 5);
  a15.SetComputeUnits(4);
  EXPECT_EQ(a15.GetComputeUnitsCount(), 4);
}

}  // namespace
}  // namespace ml_drift
