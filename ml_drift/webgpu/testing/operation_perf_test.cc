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

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "ml_drift/common/precision.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/webgpu/testing/perf_util.h"

namespace ml_drift {
namespace webgpu {

TEST(WebGpuOperationTest, Performance) {
  ABSL_ASSERT_OK(ConvolutionPerfTest(CalculationsPrecision::kF16,
                                BHWC(1, 32, 32, 1024), 1024, HW(1, 1)));
  // ABSL_ASSERT_OK(ConvolutionInt8PerfTest(BHWC(1, 1, 1024, 1024), 1024));

  // ABSL_ASSERT_OK(FullyConnectedPerfTest(CalculationsPrecision::F16,
  //                                  DataType::INT2,
  //                                  BHWC(1, 1, 1, 2560), 262144,
  //                                  OHWI(262144, 1, 1, 1)));
}

namespace {

// A convolution with the same spatial size in and out (stride 1, "same"
// padding).
struct ConvShape {
  int height;
  int width;
  int src_channels;
  int dst_channels;
  int kernel;
};

// Median times of one shape, in ms: ConvGeneric and the automatic selection.
struct SummaryRow {
  std::string label;
  double generic_ms;
  double auto_ms;
  bool used_wave_matrix;
};

// Profiles one FP16 convolution with ConvGeneric and with the automatic
// selection. `group` only labels the output.
void ProfileGenericAndAuto(const std::string& group, const ConvShape& shape,
                           std::vector<SummaryRow>* rows) {
  std::ostringstream label;
  label << "[" << group << "] " << shape.kernel << "x" << shape.kernel << " "
        << shape.height << "x" << shape.width << "x" << shape.src_channels
        << " -> " << shape.dst_channels;
  SCOPED_TRACE(label.str());
  std::cout << "\n=== " << label.str() << " ===\n";
  const auto run = [&](const char* name, bool force_conv_generic) {
    std::cout << "--- " << name << " ---\n";
    ConvolutionPerfResult result;
    ABSL_EXPECT_OK(ConvolutionPerfTest(
        CalculationsPrecision::kF16,
        BHWC(1, shape.height, shape.width, shape.src_channels),
        shape.dst_channels, HW(shape.kernel, shape.kernel), force_conv_generic,
        &result));
    return result;
  };
  const ConvolutionPerfResult generic = run("ConvGeneric", true);
  const ConvolutionPerfResult automatic = run("Auto", false);
  rows->push_back({label.str(), generic.time_ms, automatic.time_ms,
                   automatic.used_wave_matrix});
}

// Prints all rows, the totals and how many shapes are more than 10% faster or
// slower with the automatic selection than with ConvGeneric.
void PrintSummary(const std::string& title,
                  const std::vector<SummaryRow>& rows) {
  const auto print_line = [](const std::string& label, double generic,
                             double automatic, const std::string& kernel) {
    std::cout << std::left << std::setw(48) << label << std::right << std::fixed
              << std::setprecision(3) << std::setw(10) << generic
              << std::setw(10) << automatic << std::setprecision(2)
              << std::setw(14) << automatic / generic << "  " << kernel << "\n";
  };
  std::cout << "\n##### Summary: " << title
            << " (median ms, lower is better) #####\n"
            << std::left << std::setw(48) << "shape" << std::right
            << std::setw(10) << "generic" << std::setw(10) << "auto"
            << std::setw(14) << "auto/generic" << "  kernel used\n";
  SummaryRow total = {"total", 0.0, 0.0, false};
  int faster = 0, slower = 0;
  for (const SummaryRow& row : rows) {
    total.generic_ms += row.generic_ms;
    total.auto_ms += row.auto_ms;
    faster += row.auto_ms < 0.9 * row.generic_ms;
    slower += row.auto_ms > 1.1 * row.generic_ms;
    print_line(row.label, row.generic_ms, row.auto_ms,
               row.used_wave_matrix ? "ConvWaveMatrix" : "ConvGeneric");
  }
  print_line(total.label, total.generic_ms, total.auto_ms, "");
  std::cout << "(ratios below 1.00 mean auto is faster)\n"
            << rows.size() << " shapes; auto vs generic: " << faster
            << " faster, " << slower << " slower (by more than 10%)\n";
}

}  // namespace

// Quick check of typical convolutions: 135 shapes, about 3 minutes per backend
// on an Intel Arc B390 (12 Xe-cores).
// The shapes are grouped into 27 classes by spatial size, input channels and
// output channels, each small (S), medium (M) or large (L):
//  - spatial: S up to 28x28 positions, M up to 112x112, L above;
//  - channels: S up to 64, M up to 512, L above.
// Each class has 5 shapes (1x1 and 3x3), taken from real models where possible
// and otherwise common shapes; the comment of each class names the models in
// the order of its shapes. Each shape runs ConvGeneric and the automatic
// selection; a summary table is printed at the end.
TEST(WebGpuOperationTest, PerformanceTypicalShapes) {
  // clang-format off
  constexpr ConvShape kShapes[] = {
      // Small spatial.
      // S S S: conv benchmark, then common
      {18, 32, 32, 64, 1}, {7, 7, 64, 64, 3}, {14, 14, 32, 32, 1},
      {28, 28, 16, 64, 3}, {28, 28, 64, 32, 1},
      // S S M: mobilenet_v2 (2), conv benchmark, squeezenet (2)
      {14, 14, 64, 384, 1}, {28, 28, 32, 192, 1}, {9, 16, 64, 128, 1},
      {27, 27, 32, 128, 3}, {13, 13, 64, 256, 3},
      // S S L: common
      {7, 7, 64, 1024, 1}, {14, 14, 32, 768, 1}, {28, 28, 64, 1024, 1},
      {14, 14, 64, 2048, 1}, {7, 7, 32, 768, 3},
      // S M S: mobilenet_v2 (4), conv benchmark
      {14, 14, 384, 64, 1}, {28, 28, 192, 32, 1}, {28, 28, 144, 32, 1},
      {14, 14, 192, 64, 1}, {18, 32, 192, 64, 1},
      // S M M: jina_reranker, resnet50, mobilenet_v2, mobileclip_text,
      //   mobileclip_vision
      {1, 200, 384, 384, 1}, {14, 14, 256, 256, 3}, {14, 14, 384, 96, 1},
      {1, 154, 512, 512, 1}, {16, 16, 256, 256, 1},
      // S M L: mobileclip_vision, efficientnet-lite4, resnet50, jina_reranker,
      //   mobilenet_v2
      {16, 16, 256, 768, 1}, {7, 7, 272, 1632, 1}, {14, 14, 256, 1024, 1},
      {1, 200, 384, 3072, 1}, {14, 14, 96, 576, 1},
      // S L S: common
      {7, 7, 1024, 64, 1}, {14, 14, 768, 32, 1}, {28, 28, 1024, 64, 1},
      {7, 7, 2048, 32, 1}, {14, 14, 1024, 64, 3},
      // S L M: mobileclip_vision, jina_reranker, efficientnet-lite4, resnet50,
      //   mobilenet_v2
      {16, 16, 768, 256, 1}, {1, 200, 1536, 384, 1}, {14, 14, 960, 160, 1},
      {14, 14, 1024, 256, 1}, {14, 14, 576, 96, 1},
      // S L L: sdxl_safety, safety_checker, sd_turbo_text, florence2_dec,
      //   florence2_enc, jina_emb, sd15_text
      {1, 257, 1024, 1024, 1}, {1, 77, 1024, 1024, 1}, {1, 512, 768, 768, 1},
      {1, 52, 768, 768, 1}, {1, 154, 768, 768, 1},
      // Medium spatial.
      // M S S: resnet50, mobileclip_vision, conv benchmark (3)
      {56, 56, 64, 64, 1}, {64, 64, 64, 64, 1}, {36, 64, 16, 32, 3},
      {72, 128, 16, 32, 3}, {36, 64, 32, 64, 1},
      // M S M: efficientnet-lite4, resnet50, mobileclip_vision, mobilenet_v2,
      //   then common
      {56, 56, 32, 192, 1}, {56, 56, 64, 256, 1}, {64, 64, 64, 192, 1},
      {112, 112, 16, 96, 1}, {56, 56, 32, 128, 3},
      // M S L: common
      {56, 56, 64, 1024, 1}, {32, 32, 32, 768, 1}, {64, 64, 64, 2048, 1},
      {112, 112, 16, 1024, 1}, {56, 56, 64, 768, 3},
      // M M S: efficientnet-lite4 (2), resnet50, mobileclip_vision, conv
      //   benchmark
      {56, 56, 192, 32, 1}, {56, 56, 144, 32, 1}, {56, 56, 256, 64, 1},
      {64, 64, 192, 64, 1}, {36, 64, 96, 32, 3},
      // M M M: whisper_dec, whisper_enc, mobileclip_vision (3), resnet50
      {1, 1500, 512, 512, 1}, {32, 32, 128, 384, 1}, {32, 32, 384, 128, 1},
      {32, 32, 128, 128, 1}, {56, 56, 256, 128, 1},
      // M M L: whisper_enc, then common
      {1, 1500, 512, 2048, 1}, {32, 32, 256, 1024, 1}, {56, 56, 512, 2048, 1},
      {64, 64, 128, 768, 1}, {32, 32, 512, 1024, 3},
      // M L S: common
      {32, 32, 1024, 64, 1}, {56, 56, 768, 32, 1}, {64, 64, 2048, 64, 1},
      {32, 32, 1024, 32, 3}, {112, 112, 1024, 64, 1},
      // M L M: whisper_enc, sam_vit_b, then common
      {1, 1500, 2048, 512, 1}, {64, 64, 768, 256, 1}, {32, 32, 1024, 256, 1},
      {56, 56, 1024, 128, 1}, {64, 64, 768, 512, 1},
      // M L L: sam_vit_b (5)
      {64, 64, 768, 3072, 1}, {64, 64, 3072, 768, 1}, {1, 4900, 768, 2304, 1},
      {1, 4900, 768, 768, 1}, {64, 64, 768, 2304, 1},
      // Large spatial.
      // L S S: segmentation, then common
      {256, 256, 16, 64, 1}, {224, 224, 32, 64, 3}, {128, 128, 64, 64, 1},
      {512, 512, 16, 32, 1}, {144, 256, 32, 32, 3},
      // L S M: segmentation, then common
      {128, 128, 16, 96, 1}, {224, 224, 64, 128, 1}, {256, 256, 32, 256, 3},
      {512, 512, 64, 128, 1}, {144, 256, 16, 128, 1},
      // L S L: common
      {128, 128, 64, 1024, 1}, {224, 224, 32, 768, 1}, {256, 256, 64, 2048, 1},
      {256, 256, 16, 1024, 1}, {128, 128, 64, 768, 3},
      // L M S: common
      {128, 128, 256, 64, 1}, {224, 224, 512, 32, 1}, {256, 256, 128, 64, 3},
      {512, 512, 256, 32, 1}, {144, 256, 192, 64, 1},
      // L M M: florence2_vision (3), sdxl_vae (2)
      {1, 36864, 128, 512, 1}, {1, 36864, 512, 128, 1}, {1, 36864, 128, 128, 1},
      {256, 256, 512, 256, 1}, {512, 512, 256, 128, 1},
      // L M L: common
      {128, 128, 256, 1024, 1}, {224, 224, 512, 768, 1},
      {256, 256, 128, 2048, 1}, {128, 128, 512, 1024, 3},
      {256, 256, 256, 1024, 1},
      // L L S: common
      {128, 128, 1024, 64, 1}, {224, 224, 768, 32, 1}, {256, 256, 2048, 64, 1},
      {128, 128, 1024, 32, 3}, {256, 256, 768, 64, 1},
      // L L M: common
      {128, 128, 1024, 256, 1}, {224, 224, 768, 512, 1},
      {256, 256, 1024, 128, 1}, {128, 128, 768, 256, 3},
      {256, 256, 2048, 256, 1},
      // L L L: common
      {128, 128, 1024, 1024, 1}, {224, 224, 768, 768, 1},
      {256, 256, 1024, 1024, 1}, {128, 128, 768, 768, 3},
      {224, 224, 1024, 1024, 1}
  };
  // clang-format on

  // Size class of a shape: spatial size, input channels and output channels,
  // each small (S), medium (M) or large (L), as in PerformanceTypicalShapes.
  const auto size_class = [](const ConvShape& shape) {
    const auto tier = [](int value, int small, int medium) {
      return value <= small ? 'S' : (value <= medium ? 'M' : 'L');
    };
    return std::string{tier(shape.height * shape.width, 28 * 28, 112 * 112),
                       ' ', tier(shape.src_channels, 64, 512), ' ',
                       tier(shape.dst_channels, 64, 512)};
  };

  std::vector<SummaryRow> rows;
  for (const ConvShape& shape : kShapes) {
    ProfileGenericAndAuto(size_class(shape), shape, &rows);
  }
  PrintSummary("typical shapes", rows);
}

}  // namespace webgpu
}  // namespace ml_drift
