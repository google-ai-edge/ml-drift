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

#ifndef ML_DRIFT_COMMON_FLATBUFFER_VERIFIER_H_
#define ML_DRIFT_COMMON_FLATBUFFER_VERIFIER_H_

#include <algorithm>
#include <cstddef>

#include "flatbuffers/base.h"
#include "flatbuffers/verifier.h"

namespace ml_drift {

// Default options with max_tables raised to buffer_size / 4.
inline flatbuffers::Verifier::Options GetFlatbufferVerifierOptions(
    size_t buffer_size) {
  flatbuffers::Verifier::Options options;
  options.max_tables = static_cast<flatbuffers::uoffset_t>(
      std::max<size_t>(options.max_tables, buffer_size / 4));
  return options;
}

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_FLATBUFFER_VERIFIER_H_
