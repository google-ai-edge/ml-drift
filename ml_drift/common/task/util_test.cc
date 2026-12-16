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

#include "ml_drift/common/task/util.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/status.h"
#include "ml_drift/common/gpu_info.h"

namespace ml_drift {

TEST(ParseArguments, TestOneArg) {
  std::string text = "func(arg0)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 1);
  EXPECT_EQ(args[0], "arg0");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestTwoArgs) {
  std::string text = "func(arg0, arg1)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 2);
  EXPECT_EQ(args[0], "arg0");
  EXPECT_EQ(args[1], "arg1");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestThreeArgs) {
  std::string text = "func( arg0 ,     arg1,arg2)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 3);
  EXPECT_EQ(args[0], "arg0");
  EXPECT_EQ(args[1], "arg1");
  EXPECT_EQ(args[2], "arg2");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestOneComplexArg) {
  std::string text = "func(arg0<int>)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 1);
  EXPECT_EQ(args[0], "arg0<int>");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestTwoComplexArgs) {
  std::string text = "func(arg0<int(2,2)>, arg1[23, int(2,2), {code}])";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 2);
  EXPECT_EQ(args[0], "arg0<int(2,2)>");
  EXPECT_EQ(args[1], "arg1[23, int(2,2), {code}]");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestMixedArgs) {
  std::string text = "func(arg0<int(2,2)>, arg1, arg2[23, int(2,2)],  [0,0])";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 4);
  EXPECT_EQ(args[0], "arg0<int(2,2)>");
  EXPECT_EQ(args[1], "arg1");
  EXPECT_EQ(args[2], "arg2[23, int(2,2)]");
  EXPECT_EQ(args[3], "[0,0]");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestArgWithLeftShift) {
  std::string text = "func(arg0, arg1 >> 4)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 2);
  EXPECT_EQ(args[0], "arg0");
  EXPECT_EQ(args[1], "arg1 >> 4");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestArgWithRightShift) {
  std::string text = "func(arg0 << 4, arg1)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 2);
  EXPECT_EQ(args[0], "arg0 << 4");
  EXPECT_EQ(args[1], "arg1");
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestTemplateArgWithLeftShift) {
  std::string text = "func<a>>4>()";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('<'), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 1);
  EXPECT_EQ(args[0], "a>>4");
  EXPECT_EQ(close_bracket_pos, text.size() - 3);
}

TEST(ParseArguments, TestNestedTemplateArg) {
  std::string text = "func<vec4<float> >()";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('<'), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 1);
  EXPECT_EQ(args[0], "vec4<float>");
  EXPECT_EQ(close_bracket_pos, text.size() - 3);
}

TEST(ParseArguments, TestNoArgs) {
  std::string text = "func()";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 0);
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, Test2NoArgs) {
  std::string text = "func(  )";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  ABSL_ASSERT_OK(ParseArguments(text, text.find('('), &close_bracket_pos, &args));
  EXPECT_EQ(args.size(), 0);
  EXPECT_EQ(close_bracket_pos, text.size() - 1);
}

TEST(ParseArguments, TestFailNoArgument) {
  std::string text = "func(a, , b)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  EXPECT_FALSE(
      ParseArguments(text, text.find('('), &close_bracket_pos, &args).ok());
}

TEST(ParseArguments, TestFailNoClosingBracket) {
  std::string text = "func(a, b";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  EXPECT_FALSE(
      ParseArguments(text, text.find('('), &close_bracket_pos, &args).ok());
}

TEST(ParseArguments, TestFailWrongClosingBracket) {
  std::string text = "func(a, b}";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  EXPECT_FALSE(
      ParseArguments(text, text.find('('), &close_bracket_pos, &args).ok());
}

TEST(ParseArguments, TestFailWrongNestedClosingBracket) {
  std::string text = "func(a[0}, b)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  EXPECT_FALSE(
      ParseArguments(text, text.find('('), &close_bracket_pos, &args).ok());
}

TEST(ParseArguments, TestFailWrongNestedBracketsOrder) {
  std::string text = "func(a][, b)";
  size_t close_bracket_pos;
  std::vector<std::string> args;
  EXPECT_FALSE(
      ParseArguments(text, text.find('('), &close_bracket_pos, &args).ok());
}

TEST(ParseSystemFunction, TestInt32x4ToInt8x16AsVec4x4) {
  std::string result;
  ASSERT_EQ(PerformSystemFunction(GpuInfo(), "Int32x4ToInt8x16AsVec4x4", {}, {},
                                  &result),
            absl::NotFoundError(
                "Int32x4ToInt8x16AsVec4x4 must have 1 template argument and 5 "
                "arguments"));
  ABSL_ASSERT_OK(PerformSystemFunction(GpuInfo(), "Int32x4ToInt8x16AsVec4x4",
                                  {"a", "b", "c", "d", "e"}, {"float"},
                                  &result));
  EXPECT_EQ(result, R"(
  b.x = ucl::Convert<float>(ucl::Convert<char>((a.x) & 255));
  b.y = ucl::Convert<float>(ucl::Convert<char>((a.x >>  8u) & 255));
  b.z = ucl::Convert<float>(ucl::Convert<char>((a.x >> 16u) & 255));
  b.w = ucl::Convert<float>(ucl::Convert<char>((a.x >> 24u) & 255));
  c.x = ucl::Convert<float>(ucl::Convert<char>((a.y) & 255));
  c.y = ucl::Convert<float>(ucl::Convert<char>((a.y >>  8u) & 255));
  c.z = ucl::Convert<float>(ucl::Convert<char>((a.y >> 16u) & 255));
  c.w = ucl::Convert<float>(ucl::Convert<char>((a.y >> 24u) & 255));
  d.x = ucl::Convert<float>(ucl::Convert<char>((a.z) & 255));
  d.y = ucl::Convert<float>(ucl::Convert<char>((a.z >>  8u) & 255));
  d.z = ucl::Convert<float>(ucl::Convert<char>((a.z >> 16u) & 255));
  d.w = ucl::Convert<float>(ucl::Convert<char>((a.z >> 24u) & 255));
  e.x = ucl::Convert<float>(ucl::Convert<char>((a.w) & 255));
  e.y = ucl::Convert<float>(ucl::Convert<char>((a.w >>  8u) & 255));
  e.z = ucl::Convert<float>(ucl::Convert<char>((a.w >> 16u) & 255));
  e.w = ucl::Convert<float>(ucl::Convert<char>((a.w >> 24u) & 255));
)");
}

TEST(ParseSystemFunction, TestSubGroupShuffleDown) {
  std::string result;
  GpuInfo gpu_info;
  EXPECT_EQ(
      PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {}, {}, &result),
      absl::NotFoundError("SubGroupShuffleDown must have 2 arguments"));
  EXPECT_EQ(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {"float"}, &result),
            absl::NotFoundError("SubGroupShuffleDown must have 2 arguments"));
  EXPECT_EQ(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result),
            absl::UnimplementedError(
                "No support of SubGroupShuffleDown in this API."));

  gpu_info.gpu_api = GpuApi::kOpenCl;
  ABSL_ASSERT_OK(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result));
  EXPECT_EQ(result, "sub_group_shuffle_down(a, 4u)");

  gpu_info.gpu_api = GpuApi::kMetal;
  ABSL_ASSERT_OK(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result));
  EXPECT_EQ(result, "simd_shuffle_down(a, 4u)");

  gpu_info.gpu_api = GpuApi::kVulkan;
  ABSL_ASSERT_OK(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result));
  EXPECT_EQ(result, "subgroupShuffleDown(a, 4u)");

  gpu_info.gpu_api = GpuApi::kOpenGl;
  ABSL_ASSERT_OK(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result));
  EXPECT_EQ(result, "subgroupShuffleDown(a, 4u)");

  gpu_info.gpu_api = GpuApi::kWebGpu;
  ABSL_ASSERT_OK(PerformSystemFunction(gpu_info, "SubGroupShuffleDown", {"a", "4u"},
                                  {}, &result));
  EXPECT_EQ(result, "subgroupShuffleDown(a, 4u)");
}

namespace {

GpuInfo MakeGpu(GpuApi api, GpuVendor vendor, bool webgpu_fp16 = false) {
  GpuInfo info;
  info.gpu_api = api;
  info.vendor = vendor;
  info.webgpu_info.supports_fp16 = webgpu_fp16;
  return info;
}

// Expands all nested `ucl::Func<...>(...)` calls innermost-first to verify
// every emitted snippet lowers cleanly on the target API.
absl::Status ExpandAllUcl(const GpuInfo& gpu_info, std::string* code) {
  while (true) {
    const size_t pos = code->rfind("ucl::");
    if (pos == std::string::npos) return absl::OkStatus();
    const size_t name_start = pos + 5;
    size_t cur = name_start;
    while (cur < code->size() && (*code)[cur] != '<' && (*code)[cur] != '(') {
      ++cur;
    }
    const std::string name = code->substr(name_start, cur - name_start);
    std::vector<std::string> targs;
    if (cur < code->size() && (*code)[cur] == '<') {
      size_t close_t = 0;
      absl::Status st = ParseArguments(*code, cur, &close_t, &targs);
      if (!st.ok()) return st;
      cur = close_t + 1;
    }
    std::vector<std::string> args;
    size_t close_a = 0;
    absl::Status st = ParseArguments(*code, cur, &close_a, &args);
    if (!st.ok()) return st;
    std::string replacement;
    st = PerformSystemFunction(gpu_info, name, args, targs, &replacement);
    if (!st.ok()) return st;
    code->replace(pos, close_a - pos + 1, replacement);
  }
}

}  // namespace

TEST(ParseSystemFunction, TestU32x4ToS8x16AsVec4x4) {
  using ::testing::HasSubstr;
  std::string result;
  const std::vector<std::string> args = {"w", "r0", "r1", "r2", "r3"};
  EXPECT_EQ(
      PerformSystemFunction(GpuInfo(), "U32x4ToS8x16AsVec4x4", {}, {}, &result),
      absl::NotFoundError("U32x4ToS8x16AsVec4x4 must have 1 template argument "
                          "and 5 arguments"));
  EXPECT_FALSE(PerformSystemFunction(GpuInfo(), "U32x4ToS8x16AsVec4x4", args,
                                     {"invalid_type"}, &result)
                   .ok());

  // Adreno OpenCL FP16 uses 0x6400 exponent placement with -1152.0f bias.
  ABSL_ASSERT_OK(
      PerformSystemFunction(MakeGpu(GpuApi::kOpenCl, GpuVendor::kQualcomm),
                            "U32x4ToS8x16AsVec4x4", args, {"half"}, &result));
  EXPECT_THAT(result, HasSubstr("0x64006400u"));
  EXPECT_THAT(result, HasSubstr("1152.0f"));

  // Other OpenCL/Metal targets (and Adreno FP32) flip the sign bit via char4.
  for (const auto& [gpu, scalar] : std::vector<std::pair<GpuInfo, std::string>>{
           {MakeGpu(GpuApi::kMetal, GpuVendor::kApple), "half"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kMali), "half"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kPowerVR), "half"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kQualcomm), "float"},
       }) {
    ABSL_ASSERT_OK(PerformSystemFunction(gpu, "U32x4ToS8x16AsVec4x4", args, {scalar},
                                    &result));
    EXPECT_THAT(result, HasSubstr("0x80808080u"));
    EXPECT_THAT(result, HasSubstr("char4"));
  }

  // Vulkan, OpenGL ES, and WebGPU use the portable shift/mask path.
  for (GpuApi api : {GpuApi::kVulkan, GpuApi::kOpenGl, GpuApi::kWebGpu}) {
    ABSL_ASSERT_OK(PerformSystemFunction(MakeGpu(api, GpuVendor::kQualcomm),
                                    "U32x4ToS8x16AsVec4x4", args, {"half"},
                                    &result));
    EXPECT_THAT(result, HasSubstr("& 255u) - ucl::Init<half>(128.0f)"));
  }
}

TEST(ParseSystemFunction, TestU32x2ToS4x16AsVec4x4) {
  using ::testing::HasSubstr;
  std::string result;
  const std::vector<std::string> args = {"w", "r0", "r1", "r2", "r3"};
  EXPECT_EQ(
      PerformSystemFunction(GpuInfo(), "U32x2ToS4x16AsVec4x4", {}, {}, &result),
      absl::NotFoundError("U32x2ToS4x16AsVec4x4 must have 1 template argument "
                          "and 5 arguments"));
  EXPECT_FALSE(PerformSystemFunction(GpuInfo(), "U32x2ToS4x16AsVec4x4", args,
                                     {"invalid_type"}, &result)
                   .ok());

  // Apple Metal/OpenCL FP16 uses uchar4 byte-packing + fma.
  for (GpuApi api : {GpuApi::kMetal, GpuApi::kOpenCl}) {
    ABSL_ASSERT_OK(PerformSystemFunction(MakeGpu(api, GpuVendor::kApple),
                                    "U32x2ToS4x16AsVec4x4", args, {"half"},
                                    &result));
    EXPECT_THAT(result, HasSubstr("0xFF0FFF0Fu"));
    EXPECT_THAT(result, HasSubstr("1032.0f"));
    EXPECT_THAT(result, HasSubstr("-72.0f"));
  }

  // Adreno/Mali/PowerVR OpenCL FP16 uses 0x6400 (-1032) and 0x5400 (-72).
  for (GpuVendor vendor :
       {GpuVendor::kQualcomm, GpuVendor::kMali, GpuVendor::kPowerVR}) {
    ABSL_ASSERT_OK(PerformSystemFunction(MakeGpu(GpuApi::kOpenCl, vendor),
                                    "U32x2ToS4x16AsVec4x4", args, {"half"},
                                    &result));
    EXPECT_THAT(result, HasSubstr("0x64006400u"));
    EXPECT_THAT(result, HasSubstr("0x54005400u"));
    EXPECT_THAT(result, HasSubstr("72.0f"));
  }

  // FP32 and non-Metal/OpenCL APIs fall back to portable shift/mask.
  for (const auto& [gpu, scalar] : std::vector<std::pair<GpuInfo, std::string>>{
           {MakeGpu(GpuApi::kMetal, GpuVendor::kApple), "float"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kQualcomm), "float"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kNvidia), "half"},
           {MakeGpu(GpuApi::kVulkan, GpuVendor::kMali), "half"},
           {MakeGpu(GpuApi::kOpenGl, GpuVendor::kQualcomm), "half"},
           {MakeGpu(GpuApi::kWebGpu, GpuVendor::kApple), "half"},
       }) {
    ABSL_ASSERT_OK(PerformSystemFunction(gpu, "U32x2ToS4x16AsVec4x4", args, {scalar},
                                    &result));
    EXPECT_THAT(result, HasSubstr("& 15u) - ucl::Init<" + scalar + ">(8.0f)"));
  }
}

TEST(ParseSystemFunction, TestU32x1ToS2x16AsVec4x4) {
  using ::testing::HasSubstr;
  std::string result;
  const std::vector<std::string> args = {"w", "r0", "r1", "r2", "r3"};
  EXPECT_EQ(
      PerformSystemFunction(GpuInfo(), "U32x1ToS2x16AsVec4x4", {}, {}, &result),
      absl::NotFoundError("U32x1ToS2x16AsVec4x4 must have 1 template argument "
                          "and 5 arguments"));
  EXPECT_FALSE(PerformSystemFunction(GpuInfo(), "U32x1ToS2x16AsVec4x4", args,
                                     {"invalid_type"}, &result)
                   .ok());

  // Apple Metal/OpenCL and Mali OpenCL FP16 use 0x5C006400u + half4 fma.
  for (const GpuInfo& gpu : {
           MakeGpu(GpuApi::kMetal, GpuVendor::kApple),
           MakeGpu(GpuApi::kOpenCl, GpuVendor::kApple),
           MakeGpu(GpuApi::kOpenCl, GpuVendor::kMali),
       }) {
    ABSL_ASSERT_OK(PerformSystemFunction(gpu, "U32x1ToS2x16AsVec4x4", args, {"half"},
                                    &result));
    EXPECT_THAT(result, HasSubstr("0x5C006400u"));
    EXPECT_THAT(result, HasSubstr("-1026.0f, -258.0f, -66.0f, -18.0f"));
  }

  // Adreno/PowerVR OpenCL FP16 uses 4 exponent bands (0x6400..0x4C00).
  for (GpuVendor vendor : {GpuVendor::kQualcomm, GpuVendor::kPowerVR}) {
    ABSL_ASSERT_OK(PerformSystemFunction(MakeGpu(GpuApi::kOpenCl, vendor),
                                    "U32x1ToS2x16AsVec4x4", args, {"half"},
                                    &result));
    EXPECT_THAT(result, HasSubstr("0x64006400u"));
    EXPECT_THAT(result, HasSubstr("0x5C005C00u"));
    EXPECT_THAT(result, HasSubstr("0x54005400u"));
    EXPECT_THAT(result, HasSubstr("0x4C004C00u"));
  }

  // FP32 and non-Metal/OpenCL APIs fall back to portable shift/mask.
  for (const auto& [gpu, scalar] : std::vector<std::pair<GpuInfo, std::string>>{
           {MakeGpu(GpuApi::kMetal, GpuVendor::kApple), "float"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kMali), "float"},
           {MakeGpu(GpuApi::kOpenCl, GpuVendor::kNvidia), "half"},
           {MakeGpu(GpuApi::kVulkan, GpuVendor::kQualcomm), "half"},
           {MakeGpu(GpuApi::kOpenGl, GpuVendor::kMali), "half"},
           {MakeGpu(GpuApi::kWebGpu, GpuVendor::kApple), "half"},
       }) {
    ABSL_ASSERT_OK(PerformSystemFunction(gpu, "U32x1ToS2x16AsVec4x4", args, {scalar},
                                    &result));
    EXPECT_THAT(result, HasSubstr("& 3u) - ucl::Init<" + scalar + ">(2.0f)"));
  }
}

TEST(ParseSystemFunction, TestSignedUnpackNestedUclLowersOnAllApis) {
  const std::vector<GpuInfo> gpus = {
      MakeGpu(GpuApi::kOpenCl, GpuVendor::kQualcomm),
      MakeGpu(GpuApi::kOpenCl, GpuVendor::kMali),
      MakeGpu(GpuApi::kOpenCl, GpuVendor::kPowerVR),
      MakeGpu(GpuApi::kOpenCl, GpuVendor::kApple),
      MakeGpu(GpuApi::kOpenCl, GpuVendor::kNvidia),
      MakeGpu(GpuApi::kMetal, GpuVendor::kApple),
      MakeGpu(GpuApi::kVulkan, GpuVendor::kQualcomm),
      MakeGpu(GpuApi::kOpenGl, GpuVendor::kQualcomm),
      MakeGpu(GpuApi::kWebGpu, GpuVendor::kApple, /*webgpu_fp16=*/false),
      MakeGpu(GpuApi::kWebGpu, GpuVendor::kApple, /*webgpu_fp16=*/true),
  };
  const std::vector<std::string> args = {"w", "r0", "r1", "r2", "r3"};
  for (const char* fn : {"U32x4ToS8x16AsVec4x4", "U32x2ToS4x16AsVec4x4",
                         "U32x1ToS2x16AsVec4x4"}) {
    for (const char* scalar : {"half", "float"}) {
      for (const GpuInfo& gpu : gpus) {
        std::string code;
        ABSL_ASSERT_OK(PerformSystemFunction(gpu, fn, args, {scalar}, &code));
        ABSL_ASSERT_OK(ExpandAllUcl(gpu, &code)) << fn << "<" << scalar << ">";
        EXPECT_EQ(code.find("ucl::"), std::string::npos) << code;
      }
    }
  }
}

}  // namespace ml_drift
