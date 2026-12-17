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

#ifndef ML_DRIFT_COMMON_MEMORY_MANAGEMENT_EQUALITY_ASSIGNMENT_H_
#define ML_DRIFT_COMMON_MEMORY_MANAGEMENT_EQUALITY_ASSIGNMENT_H_

#include <stddef.h>

#include <algorithm>
#include <cstddef>
#include <queue>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "ml_drift/common/memory_management/internal.h"
#include "ml_drift/common/memory_management/types.h"

namespace ml_drift {

// Fast version of Equality Assignments for hashable types.
template <typename TensorSizeT>
absl::Status EqualityAssignmentWithHash(
    const std::vector<TensorUsageRecord<TensorSizeT>>& usage_records,
    ObjectsAssignment<TensorSizeT>* assignment,
    const UsageGraph* reallocation_graph = nullptr) {
  size_t num_records = usage_records.size();
  if (reallocation_graph != nullptr &&
      reallocation_graph->size() != num_records) {
    return absl::InvalidArgumentError(
        "reallocation_graph size must match usage_records size.");
  }
  assignment->object_sizes.clear();
  assignment->object_ids.assign(num_records, kNotAssigned);
  std::vector<size_t> last_assigned_tensor;

  // Pool is a map with size as a key and vector with ids of free shared objects
  // of this size as a value.
  absl::flat_hash_map<TensorSizeT, std::vector<size_t>> pool;
  std::priority_queue<QueueRecord> objects_in_use;
  for (size_t i = 0; i < num_records; ++i) {
    // Pop from the queue and add to the pool all objects that are no longer
    // in use at the time of execution of the first_task of i-th intermediate
    // tensor.
    while (!objects_in_use.empty() &&
           objects_in_use.top().last_task < usage_records[i].first_task) {
      auto object_id = objects_in_use.top().object_id;
      pool[assignment->object_sizes[object_id]].push_back(object_id);
      objects_in_use.pop();
    }

    const TensorSizeT tensor_size = usage_records[i].tensor_size;
    auto pool_it = pool.find(tensor_size);
    size_t chosen_idx = kNotAssigned;
    if (pool_it != pool.end() && !pool_it->second.empty()) {
      if (reallocation_graph != nullptr) {
        for (size_t k = pool_it->second.size(); k > 0; --k) {
          const std::vector<size_t>& realloc_options = (*reallocation_graph)
              [last_assigned_tensor[pool_it->second[k - 1]]];
          if (std::binary_search(realloc_options.begin(), realloc_options.end(),
                                 i)) {
            chosen_idx = k - 1;
            break;
          }
        }
      } else {
        chosen_idx = pool_it->second.size() - 1;
      }
    }
    if (chosen_idx == kNotAssigned) {
      // No free shared object with size equal to tensor_size. Create a new one,
      // assign i-th tensor to it and add to the queue of objects in use.
      assignment->object_ids[i] = assignment->object_sizes.size();
      assignment->object_sizes.push_back(tensor_size);
      last_assigned_tensor.push_back(i);
      objects_in_use.push(
          {usage_records[i].last_task, assignment->object_ids[i]});
    } else {
      // Shared object with id pool_it->second[chosen_idx] has size equal to
      // tensor_size. Reuse this object: erase it from pool and add to the queue
      // of objects in use.
      const size_t object_id = pool_it->second[chosen_idx];
      pool_it->second.erase(pool_it->second.begin() + chosen_idx);
      assignment->object_ids[i] = object_id;
      last_assigned_tensor[object_id] = i;
      objects_in_use.push({usage_records[i].last_task, object_id});
    }
  }
  return absl::OkStatus();
}

// Slower version of Equality Assignments for unhashable types.
template <typename TensorSizeT>
absl::Status EqualityAssignment(
    const std::vector<TensorUsageRecord<TensorSizeT>>& usage_records,
    ObjectsAssignment<TensorSizeT>* assignment,
    const UsageGraph* reallocation_graph = nullptr) {
  size_t num_records = usage_records.size();
  if (reallocation_graph != nullptr &&
      reallocation_graph->size() != num_records) {
    return absl::InvalidArgumentError(
        "reallocation_graph size must match usage_records size.");
  }
  assignment->object_sizes.clear();
  assignment->object_ids.assign(num_records, kNotAssigned);

  // Index of operation, after execution of which the shared object can be
  // deallocated.
  std::vector<size_t> dealloc_task;
  std::vector<size_t> last_assigned_tensor;
  for (size_t i = 0; i < num_records; ++i) {
    const TensorSizeT tensor_size = usage_records[i].tensor_size;
    size_t best_obj = kNotAssigned;
    for (size_t obj = 0; obj < assignment->object_sizes.size(); ++obj) {
      // Find a shared object, that has equal size with current tensor and has
      // been deallocated before the execution of its first_task.
      if (dealloc_task[obj] < usage_records[i].first_task &&
          assignment->object_sizes[obj] == tensor_size) {
        if (reallocation_graph != nullptr) {
          const std::vector<size_t>& realloc_options =
              (*reallocation_graph)[last_assigned_tensor[obj]];
          if (!std::binary_search(realloc_options.begin(),
                                  realloc_options.end(), i)) {
            continue;
          }
        }
        best_obj = obj;
        break;
      }
    }
    if (best_obj == kNotAssigned) {
      // No free shared object with size equal to tensor_size. Create a new one,
      // assign i-th tensor to it and save its last task as deallocation task.
      assignment->object_ids[i] = assignment->object_sizes.size();
      assignment->object_sizes.push_back(tensor_size);
      dealloc_task.push_back(usage_records[i].last_task);
      last_assigned_tensor.push_back(i);
    } else {
      // Shared object with id best_obj has size equal to tensor_size. Reuse
      // this object and update its deallocation task.
      assignment->object_ids[i] = best_obj;
      dealloc_task[best_obj] = usage_records[i].last_task;
      last_assigned_tensor[best_obj] = i;
    }
  }
  return absl::OkStatus();
}

}  // namespace ml_drift

#endif  // ML_DRIFT_COMMON_MEMORY_MANAGEMENT_EQUALITY_ASSIGNMENT_H_
