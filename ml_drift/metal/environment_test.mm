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

#import <Metal/Metal.h>
#import <XCTest/XCTest.h>

#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/metal/metal_spatial_tensor.h"

namespace {

using ::ml_drift::AppleGpu;
using ::ml_drift::AppleInfo;
using ::ml_drift::GpuInfo;
using ::ml_drift::TensorStorageType;
using ::ml_drift::metal::Environment;
using ::ml_drift::metal::GetFastestStorageType;

}  // namespace

@interface MLDFakeMetalDevice : NSObject
@property(nonatomic, copy, readonly) NSString* name;
- (instancetype)initWithName:(NSString*)name maxAppleFamily:(NSInteger)maxAppleFamily;
- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily API_AVAILABLE(macos(10.15), ios(13.0), tvos(13.0));
- (MTLSize)maxThreadsPerThreadgroup;
- (NSUInteger)maxBufferLength;
@end

@implementation MLDFakeMetalDevice {
  NSInteger _maxAppleFamily;
}

- (instancetype)initWithName:(NSString*)name maxAppleFamily:(NSInteger)maxAppleFamily {
  if ((self = [super init])) {
    _name = [name copy];
    _maxAppleFamily = maxAppleFamily;
  }
  return self;
}

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily API_AVAILABLE(macos(10.15), ios(13.0), tvos(13.0)) {
  const NSInteger apple1 = static_cast<NSInteger>(MTLGPUFamilyApple1);
  if (gpuFamily >= apple1 && gpuFamily < apple1 + 16) {
    return _maxAppleFamily >= 1 && gpuFamily < apple1 + _maxAppleFamily;
  }
  if (@available(macOS 13.0, iOS 16.0, tvOS 16.0, *)) {
    if (gpuFamily == MTLGPUFamilyMetal3) {
      return _maxAppleFamily >= 7;
    }
  }
  return NO;
}

- (MTLSize)maxThreadsPerThreadgroup {
  return MTLSizeMake(1024, 1024, 64);
}

- (NSUInteger)maxBufferLength {
  return 256 * 1024 * 1024;
}

@end

namespace {
id<MTLDevice> MakeStubMetalDevice(NSString* name, NSInteger max_apple_family) {
  return static_cast<id<MTLDevice>>([[MLDFakeMetalDevice alloc] initWithName:name
                                                              maxAppleFamily:max_apple_family]);
}
}  // namespace

@interface EnvironmentTest : XCTestCase
@end

@implementation EnvironmentTest

- (void)testUnlistedAppleGpusResolveViaSupportsFamily {
  for (int family = 1; family <= 10; ++family) {
    Environment env(MakeStubMetalDevice(@"Apple Unlisted GPU", family));
    const GpuInfo& info = env.GetInfo();
    XCTAssertEqual(info.apple_info.gpu_type, AppleGpu::kUnknown);
    XCTAssertEqual(info.apple_info.gpu_family, static_cast<AppleInfo::Family>(family));
    XCTAssertEqual(info.metal_info.image2d_max_width, family <= 2 ? 8192 : 16384);
    XCTAssertEqual(GetFastestStorageType(info),
                   family <= 2 ? TensorStorageType::kTexture2D : TensorStorageType::kBuffer);
    XCTAssertEqual(info.wave_mat_mul_ops.empty(), family < 7);
  }
}

- (void)testUnlistedFutureAndUnsupportedAppleGpus {
  Environment future(MakeStubMetalDevice(@"Apple A21 Pro GPU", /*max_apple_family=*/11));
  XCTAssertEqual(future.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple10);
  XCTAssertTrue(future.GetInfo().apple_info.IsSIMDMatMulSupported());
  XCTAssertFalse(future.GetInfo().wave_mat_mul_ops.empty());

  Environment unsupported(MakeStubMetalDevice(@"Apple Unknown GPU", /*max_apple_family=*/0));
  XCTAssertEqual(unsupported.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple1);
  XCTAssertFalse(unsupported.GetInfo().apple_info.IsRoundToNearestSupported());
  XCTAssertFalse(unsupported.GetInfo().apple_info.IsSIMDMatMulSupported());
  XCTAssertTrue(unsupported.GetInfo().wave_mat_mul_ops.empty());
}

- (void)testSimulatorAndParavirtualDevices {
  Environment simulator(MakeStubMetalDevice(@"Apple iOS simulator GPU", /*max_apple_family=*/2));
  const GpuInfo& info = simulator.GetInfo();
  XCTAssertTrue(info.IsApple());
  XCTAssertTrue(info.metal_info.is_simulator);
  XCTAssertFalse(info.metal_info.is_paravirtual);
  XCTAssertEqual(info.apple_info.gpu_type, AppleGpu::kUnknown);
  XCTAssertEqual(info.apple_info.gpu_family, AppleInfo::Family::kApple1);
  XCTAssertEqual(GetFastestStorageType(info), TensorStorageType::kTexture2D);
  XCTAssertEqual(info.GetMaxTextureArguments(), 31);
  XCTAssertEqual(info.GetMaxImageArguments(), 31);

  Environment paravirtual(
      MakeStubMetalDevice(@"Apple Paravirtual device 1", /*max_apple_family=*/9));
  XCTAssertTrue(paravirtual.GetInfo().metal_info.is_paravirtual);
  XCTAssertFalse(paravirtual.GetInfo().metal_info.is_simulator);
  XCTAssertEqual(paravirtual.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple9);
}

- (void)testKnownLegacyAndNilDevices {
  Environment legacy(MakeStubMetalDevice(@"Apple A8 GPU", /*max_apple_family=*/9));
  XCTAssertEqual(legacy.GetInfo().apple_info.gpu_type, AppleGpu::kA8);
  XCTAssertEqual(legacy.GetInfo().apple_info.gpu_family, AppleInfo::Family::kApple2);
  XCTAssertTrue(legacy.IsLanguageVersion2orHigher());

  Environment nil_env{nil};
  XCTAssertTrue(nil_env.GetInfo().IsApiMetal());
  XCTAssertFalse(nil_env.GetInfo().IsApple());
  XCTAssertEqual(nil_env.GetInfo().GetMaxBufferSize(), 0u);
  XCTAssertFalse(nil_env.GetInfo().metal_info.IsSIMDMatMulSupported());
  XCTAssertEqual(nil_env.GetInfo().metal_info.language_version,
                 ml_drift::MetalLanguageVersion::kUnknown);
  XCTAssertTrue(nil_env.IsLanguageVersion2orHigher());
}

@end
