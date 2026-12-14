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

#ifndef ML_DRIFT_COMMON_KERNELS_SPECIAL_RESIZE_COMMUTED_MBCONV_FUSER_H_
#define ML_DRIFT_COMMON_KERNELS_SPECIAL_RESIZE_COMMUTED_MBCONV_FUSER_H_

#include <set>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model_builder.h"
#include "ml_drift/common/ir_model.h"
#include "ml_drift/common/model.h"

namespace ml_drift {

// Pattern 3: Algebraic Resize2x <-> Conv1x1 Commuted Decoder MBConv fuser.
//
// Exploits exact linearity Conv1x1(BilinearResize2x(X)) ==
// BilinearResize2x(Conv1x1(X)) with 1/16 power-of-2 Conv1 weight/bias folding
// to turn every 0.75*a + 0.25*b bilinear step into a single 3*a + b FMA/MAD.
//
// Selects one of three regimes per GPU and channel geometry:
//   - Regime 3A (single-kernel local-memory small_tile): narrow decoder blocks
//     (e.g. D4a on Mali Valhall Gen 1-4 / V5 / G2, Adreno 7xx / 8xx, Apple
//     Metal Apple5+).
//   - Regime 3B (2-stage: half-res native Conv1 + fused zero-lmem
//     Resize2x+DW3x3+Conv2): medium/wide decoder blocks (Mali Valhall Gen 1-4 /
//     V5 FMA, Mali G1/G2 Wave Matrix, Adreno 7xx / 8xx ucl_wave_memory, Apple
//     Metal NAX / simdgroup_matrix / scalar, PowerVR D-Series TPU-cached,
//     PowerVR C-Series async_work_group_copy + img_matmul).
//   - Regime 3C (3-stage: half-res native Conv1 + unified res2x_dw3x3, leaving
//     Conv2 + trailing Add unconsumed for native high-TFLOPS Conv1x1): wide
//     output-channel blocks (D1 on Mali Valhall Gen 1-4 / V5, Adreno 7xx / 8xx,
//     Apple Metal Apple5+, PowerVR D-Series/C-Series; D2 on PowerVR
//     D-Series/C-Series).
absl::Status TryResizeCommutedMBConvFuser(
    const GpuInfo& gpu_info, const GraphFloat32& graph, NodeId first_node_id,
    const std::set<NodeId>& consumed_nodes,
    std::set<NodeId>* new_consumed_nodes, GpuModelBuilder* model_builder);

absl::Status TryResizeCommutedMBConvFuser(
    const GpuInfo& gpu_info, const ir::IrModel& ir_model,
    ir::IrOpId first_op_id, const absl::flat_hash_set<ir::IrOpId>& consumed_ops,
    absl::flat_hash_set<ir::IrOpId>* new_consumed_ops,
    GpuModelBuilder* model_builder);

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_KERNELS_SPECIAL_RESIZE_COMMUTED_MBCONV_FUSER_H_
