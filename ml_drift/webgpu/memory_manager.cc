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

#include "ml_drift/webgpu/memory_manager.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/node_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/memory_management.h"
#include "ml_drift/common/memory_management/types.h"
#include "ml_drift/common/model.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/task/tensor_desc.h"
#include "ml_drift/common/types.h"
#include "ml_drift/webgpu/buffer.h"
#include "ml_drift/webgpu/environment.h"
#include "ml_drift/webgpu/spatial_tensor.h"
#include "ml_drift/webgpu/webgpu_headers.h"

namespace ml_drift {
namespace webgpu {
namespace {

void AddUsage(ValueId id, int task_index,
              std::map<ValueId, int2>* usage_records) {
  auto it = usage_records->find(id);
  if (it == usage_records->end()) {
    (*usage_records)[id].x = task_index;
    (*usage_records)[id].y = task_index;
  } else {
    (*usage_records)[id].y = task_index;
  }
}

bool IsBufferBased(const TensorStorageType& type) {
  return type == TensorStorageType::kBuffer ||
         type == TensorStorageType::kImageBuffer;
}

// Returns a vector of T* sorted in increasing memory size.
template <typename T>
std::vector<const T*> GetSortedVector(
    const std::vector<std::unique_ptr<T>>& items) {
  std::vector<const T*> sorted_items;
  sorted_items.reserve(items.size());
  for (const auto& item : items) {
    sorted_items.push_back(item.get());
  }
  absl::c_sort(sorted_items, [](const T* i1, const T* i2) {
    return i1->GetMemorySizeInBytes() < i2->GetMemorySizeInBytes();
  });
  return sorted_items;
}

// Takes the smallest available texture which can hold `td`.
const SpatialTensor* TakeAvailableTexture(
    std::vector<const SpatialTensor*>& available_tensors,
    const TensorDescriptor& td) {
  auto it = absl::c_find_if(available_tensors, [td](const SpatialTensor* t) {
    if (td != t->GetDescriptor()) {
      return false;
    }

    // For a texture to match it must be large enough in every dimension. This
    // will only work if no clamping is used (which is the case for WebGPU).
    BHWDC s1 = td.GetBHWDCShape();
    BHWDC s2 = t->GetDescriptor().GetBHWDCShape();
    return s1.b <= s2.b && s1.h <= s2.h && s1.w <= s2.w && s1.d <= s2.d &&
           s1.c <= s2.c;
  });
  if (it == available_tensors.end()) {
    return nullptr;
  }

  const SpatialTensor* tensor = *it;
  available_tensors.erase(it);
  return tensor;
}

// Takes the smallest available buffer which can hold `size`.
const Buffer* TakeAvailableBuffer(std::vector<const Buffer*>& available_buffers,
                                  uint64_t size) {
  auto it = absl::c_find_if(available_buffers, [size](const Buffer* b) {
    return b->GetMemorySizeInBytes() >= size;
  });
  if (it == available_buffers.end()) {
    return nullptr;
  }

  const Buffer* buffer = *it;
  available_buffers.erase(it);
  return buffer;
}

uint64_t GetUniqueKey(const TensorDescriptor& tensor_desc) {
  return absl::HashOf(ToStringWithShape(tensor_desc));
}

void AppendUnique(std::vector<size_t>& nodes, size_t node_index) {
  if (nodes.empty() || nodes.back() != node_index) {
    nodes.push_back(node_index);
  }
}

std::vector<std::pair<ValueId, int2>> OrderUsages(
    const std::map<ValueId, int2>& usages,
    MemoryManager::ExecutionMode execution_mode) {
  std::vector<std::pair<ValueId, int2>> ordered(usages.begin(), usages.end());
  if (execution_mode == MemoryManager::ExecutionMode::kParallel) {
    // Parallel-safe assignment relies on non-decreasing first_task order for
    // both pool retirement and partial-order transitivity across reuse chains.
    absl::c_sort(ordered, [](const auto& a, const auto& b) {
      if (a.second.x != b.second.x) {
        return a.second.x < b.second.x;
      }
      return a.first < b.first;
    });
  }
  return ordered;
}

// Builds a symmetric, sorted UsageGraph over `ordered_usages` (ordered by
// non-decreasing first_task) where edge (a, b) indicates that the two tensors
// can safely share backing memory under arbitrary parallel execution of nodes
// respecting true RAW dependencies across the full GpuModel DAG.
UsageGraph BuildReallocationGraph(
    const GpuModel& gpu_model,
    const std::vector<std::pair<ValueId, int2>>& ordered_usages) {
  const size_t num_nodes = gpu_model.nodes.size();
  const size_t num_tensors = ordered_usages.size();
  UsageGraph graph(num_tensors);
  if (num_nodes == 0 || num_tensors <= 1) {
    return graph;
  }

  const size_t num_words = (num_nodes + 63) / 64;
  absl::flat_hash_map<ValueId, std::vector<size_t>> producers;
  absl::flat_hash_map<ValueId, std::vector<size_t>> users;
  // Bit u in strict_ancestors[v] is set iff there is a guaranteed directed RAW
  // path u ->+ v (with u < v).
  std::vector<uint64_t> strict_ancestors(num_nodes * num_words, 0);

  for (size_t v = 0; v < num_nodes; ++v) {
    const auto& node = gpu_model.nodes[v];
    uint64_t* v_anc = &strict_ancestors[v * num_words];
    for (ValueId id : node.inputs) {
      AppendUnique(users[id], v);
      auto it = producers.find(id);
      if (it == producers.end()) {
        continue;
      }
      for (size_t u : it->second) {
        // Propagate only if u is guaranteed to execute whenever v does.
        const auto& u_tags = gpu_model.nodes[u].optional_tag;
        if (!absl::c_all_of(u_tags, [&](int tag) {
              return node.optional_tag.contains(tag);
            })) {
          continue;
        }
        v_anc[u >> 6] |= uint64_t{1} << (u & 63);
        const uint64_t* u_anc = &strict_ancestors[u * num_words];
        for (size_t w = 0; w < num_words; ++w) {
          v_anc[w] |= u_anc[w];
        }
      }
    }
    for (ValueId id : node.outputs) {
      AppendUnique(producers[id], v);
      AppendUnique(users[id], v);
    }
  }

  absl::flat_hash_map<ValueId, bool> is_output;
  for (const auto& [id, ref] : gpu_model.output_ids_and_refs) {
    is_output[id] = true;
  }

  std::vector<const std::vector<size_t>*> tensor_producers(num_tensors,
                                                           nullptr);
  std::vector<const std::vector<size_t>*> tensor_users(num_tensors, nullptr);
  std::vector<bool> tensor_is_output(num_tensors, false);
  for (size_t i = 0; i < num_tensors; ++i) {
    const ValueId id = ordered_usages[i].first;
    tensor_is_output[i] = is_output.contains(id);
    if (auto it = producers.find(id); it != producers.end()) {
      tensor_producers[i] = &it->second;
    }
    if (auto it = users.find(id); it != users.end()) {
      tensor_users[i] = &it->second;
    }
  }

  for (size_t a = 0; a < num_tensors; ++a) {
    if (tensor_is_output[a] || tensor_users[a] == nullptr ||
        tensor_users[a]->empty()) {
      continue;
    }
    const auto& a_users = *tensor_users[a];
    const int a_last = ordered_usages[a].second.y;
    for (size_t b = a + 1; b < num_tensors; ++b) {
      if (a_last >= ordered_usages[b].second.x ||
          tensor_producers[b] == nullptr || tensor_producers[b]->empty()) {
        continue;
      }
      bool all_after = true;
      for (size_t p : *tensor_producers[b]) {
        const uint64_t* p_anc = &strict_ancestors[p * num_words];
        for (size_t u : a_users) {
          if (((p_anc[u >> 6] >> (u & 63)) & 1) == 0) {
            all_after = false;
            break;
          }
        }
        if (!all_after) {
          break;
        }
      }
      if (all_after) {
        graph[a].push_back(b);
        graph[b].push_back(a);
      }
    }
  }
  return graph;
}

}  // namespace

MemoryManager::TensorMemoryType MemoryManager::GetTensorMemoryType(Key key) {
  if (external_immutable_tensors_.find(key) !=
      external_immutable_tensors_.end()) {
    return TensorMemoryType::kExternal;
  } else if (external_mutable_tensors_.find(key) !=
             external_mutable_tensors_.end()) {
    return TensorMemoryType::kExternal;
  } else if (const_tensors_.find(key) != const_tensors_.end()) {
    return TensorMemoryType::kConst;
  } else if (IsBufferBased(tensor_descriptors_[key].GetStorageType())) {
    return TensorMemoryType::kBuffer;
  } else {
    return TensorMemoryType::kTexture;
  }
}

absl::StatusOr<MemoryManager::ModelId> MemoryManager::AllocateMemory(
    const Environment& environment, const GpuModel& gpu_model,
    const ExternalTensorsInfo& external_tensors,
    std::vector<std::unique_ptr<SpatialTensor>>& external_mutable_tensors,
    ExecutionMode execution_mode) {
  for (const auto& [k, v] : gpu_model.tensors) {
    tensor_descriptors_[Key(next_model_id_, k)] = v;
  }
  for (const auto& external : external_tensors.immutable_tensors) {
    SpatialTensor* spatial_tensor =
        static_cast<SpatialTensor*>(external.second);
    external_immutable_tensors_[Key(next_model_id_, external.first)] =
        spatial_tensor;
  }
  absl::flat_hash_map<uint64_t, SpatialTensor*> mutable_tensors;
  const int oom_before = environment.GetDeviceUnhandledErrorsOutOfMemoryCount();
  for (const auto& external : external_tensors.mutable_tensors) {
    Key key = Key(next_model_id_, external.first);
    auto tensor_desc = GetTensorDescriptor(key);
    uint64_t tensor_desc_unique_key = GetUniqueKey(tensor_desc);
    if (mutable_tensors.contains(tensor_desc_unique_key)) {
      external_mutable_tensors_[key] = mutable_tensors[tensor_desc_unique_key];
      continue;
    }
    external_mutable_tensors.push_back(std::make_unique<SpatialTensor>());
    auto* tensor = external_mutable_tensors.back().get();
    ABSL_RETURN_IF_ERROR(
        CreateTensor(environment.device(), tensor_desc, tensor));
    if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
      return absl::ResourceExhaustedError(
          "WebGPU ran out of memory while allocating mutable model tensors.");
    }
    mutable_tensors[tensor_desc_unique_key] = tensor;
    // It will be reset to nullptr by the caller later.
    external_mutable_tensors_[key] = tensor;
  }
  ABSL_RETURN_IF_ERROR(AllocateMemoryForConstTensors(environment, gpu_model));
  if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
    return absl::ResourceExhaustedError(
        "WebGPU ran out of memory while allocating constant model tensors.");
  }
  std::map<ValueId, int2> buffer_usages;
  std::map<ValueId, int2> texture_usages;
  ABSL_RETURN_IF_ERROR(
      CollectUsageInformation(gpu_model, &buffer_usages, &texture_usages));

  ABSL_RETURN_IF_ERROR(AllocateMemoryForBuffers(environment, gpu_model,
                                                buffer_usages, execution_mode));
  if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
    return absl::ResourceExhaustedError(
        "WebGPU ran out of memory while allocating intermediate buffers.");
  }
  ABSL_RETURN_IF_ERROR(AllocateMemoryForTextures(
      environment, gpu_model, texture_usages, execution_mode));
  if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
    return absl::ResourceExhaustedError(
        "WebGPU ran out of memory while allocating intermediate textures.");
  }
  return next_model_id_++;
}

const TensorDescriptor& MemoryManager::GetTensorDescriptor(Key key) {
  return tensor_descriptors_.at(key);
}

SpatialTensor* MemoryManager::GetSpatialTensor(Key key) {
  if (const_tensors_.find(key) != const_tensors_.end()) {
    return const_tensors_[key].get();
  } else if (external_mutable_tensors_.find(key) !=
             external_mutable_tensors_.end()) {
    return external_mutable_tensors_[key];
  } else if (external_immutable_tensors_.find(key) !=
             external_immutable_tensors_.end()) {
    return external_immutable_tensors_[key];
  } else if (value_id_to_buffer_.find(key) != value_id_to_buffer_.end()) {
    return value_id_to_buffer_[key].get();
  } else if (value_id_to_texture_.find(key) != value_id_to_texture_.end()) {
    return value_id_to_texture_[key].get();
  } else {
    return nullptr;
  }
}

absl::Status MemoryManager::SetExternalTensor(Key key, SpatialTensor* tensor) {
  auto it = external_mutable_tensors_.find(key);
  if (it == external_mutable_tensors_.end()) {
    return absl::InvalidArgumentError("No external tensor with this id.");
  }
  it->second = tensor;
  return absl::OkStatus();
}

uint64_t MemoryManager::GetSizeOfMemoryAllocatedForIntermediateTensors() const {
  uint64_t total_memory = 0;
  for (const auto& t : shared_texture_tensors_) {
    total_memory += t->GetMemorySizeInBytes();
  }
  for (const auto& b : shared_buffers_) {
    total_memory += b->GetMemorySizeInBytes();
  }
  return total_memory;
}

uint64_t MemoryManager::GetSizeOfMemoryAllocatedForConstTensors() const {
  uint64_t total_memory = 0;
  for (const auto& t : const_tensors_) {
    total_memory += t.second->GetMemorySizeInBytes();
  }
  return total_memory;
}

absl::Status MemoryManager::CollectUsageInformation(
    const GpuModel& gpu_model, std::map<ValueId, int2>* buffer_usages,
    std::map<ValueId, int2>* texture_usages) {
  for (auto input : gpu_model.input_ids_and_refs) {
    ValueId id = input.first;
    const auto& memory_type = GetTensorMemoryType(Key(next_model_id_, id));
    if (memory_type == TensorMemoryType::kBuffer) {
      AddUsage(id, 0, buffer_usages);
    } else if (memory_type == TensorMemoryType::kTexture) {
      AddUsage(id, 0, texture_usages);
    }
  }

  for (int node_index = 0; node_index < gpu_model.nodes.size(); ++node_index) {
    const auto& node = gpu_model.nodes[node_index];
    auto ids = node.inputs;
    ids.insert(ids.end(), node.outputs.begin(), node.outputs.end());
    for (ValueId id : ids) {
      const auto& memory_type = GetTensorMemoryType(Key(next_model_id_, id));
      if (memory_type == TensorMemoryType::kBuffer) {
        AddUsage(id, node_index, buffer_usages);
      } else if (memory_type == TensorMemoryType::kTexture) {
        AddUsage(id, node_index, texture_usages);
      }
    }
  }

  for (auto output : gpu_model.output_ids_and_refs) {
    ValueId id = output.first;
    const auto& memory_type = GetTensorMemoryType(Key(next_model_id_, id));
    if (memory_type == TensorMemoryType::kBuffer) {
      AddUsage(id, gpu_model.nodes.size(), buffer_usages);
    } else if (memory_type == TensorMemoryType::kTexture) {
      AddUsage(id, gpu_model.nodes.size(), texture_usages);
    }
  }
  return absl::OkStatus();
}

absl::Status MemoryManager::AllocateMemoryForConstTensors(
    const Environment& environment, const GpuModel& gpu_model) {
  const int oom_before = environment.GetDeviceUnhandledErrorsOutOfMemoryCount();
  for (const auto& description : gpu_model.const_tensors) {
    auto tensor = std::make_unique<SpatialTensor>();
    ABSL_RETURN_IF_ERROR(
        tensor->CreateFromDescriptor(environment.device(), description.second));
    if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
      return absl::ResourceExhaustedError(
          "WebGPU ran out of memory while allocating constant model tensors.");
    }
    const_tensors_[Key(next_model_id_, description.first)] = std::move(tensor);
  }
  return absl::OkStatus();
}

absl::Status MemoryManager::AllocateMemoryForBuffers(
    const Environment& environment, const GpuModel& gpu_model,
    const std::map<ValueId, int2>& buffer_usages,
    ExecutionMode execution_mode) {
  std::map<ValueId, int> value_id_to_shared_buffer_tensors;

  // Each tensor is bound as a single storage buffer binding, so it must fit
  // within both maxBufferSize and maxStorageBufferBindingSize.
  const uint64_t max_buffer_size = environment.GetInfo().GetMaxBufferSize();
  const auto ordered_usages = OrderUsages(buffer_usages, execution_mode);
  std::vector<TensorUsageRecord<size_t>> usage_records;
  usage_records.reserve(ordered_usages.size());
  for (const auto& [tensor_id, task_range] : ordered_usages) {
    const auto& td = GetTensorDescriptor(Key(next_model_id_, tensor_id));
    const uint64_t buffer_size = td.GetMemorySizeInBytes();
    if (max_buffer_size > 0 && buffer_size > max_buffer_size) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Intermediate tensor ", tensor_id, " requires ", buffer_size,
          " bytes, which exceeds the device's max buffer size of ",
          max_buffer_size, " bytes."));
    }
    if (buffer_size > std::numeric_limits<size_t>::max()) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Intermediate tensor ", tensor_id, " requires ", buffer_size,
          " bytes, which exceeds the platform address space."));
    }
    value_id_to_shared_buffer_tensors[tensor_id] = usage_records.size();
    usage_records.push_back({static_cast<size_t>(buffer_size),
                             static_cast<TaskId>(task_range.x),
                             static_cast<TaskId>(task_range.y)});
  }

  ObjectsAssignment<size_t> assignment;
  if (execution_mode == ExecutionMode::kParallel) {
    const UsageGraph reallocation_graph =
        BuildReallocationGraph(gpu_model, ordered_usages);
    ABSL_RETURN_IF_ERROR(
        AssignObjectsToTensors(usage_records, MemoryStrategy::kGreedyInOrder,
                               &assignment, &reallocation_graph));
  } else {
    ABSL_RETURN_IF_ERROR(AssignObjectsToTensors(
        usage_records, MemoryStrategy::kGreedyBest, &assignment));
  }

  const int oom_before = environment.GetDeviceUnhandledErrorsOutOfMemoryCount();
  std::vector<wgpu::Buffer> buffers(assignment.object_sizes.size());
  std::vector<const Buffer*> available_buffers =
      GetSortedVector(shared_buffers_);
  for (int i = 0; i < assignment.object_sizes.size(); ++i) {
    size_t size = assignment.object_sizes[i];
    const Buffer* buffer = TakeAvailableBuffer(available_buffers, size);
    if (!buffer) {
      Buffer created = CreateBufferStorage(environment.device(), size);
      if (!created.GetMemoryHandle() ||
          environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
        return absl::ResourceExhaustedError(absl::StrCat(
            "WebGPU ran out of memory while allocating intermediate buffer of ",
            size, " bytes."));
      }
      shared_buffers_.push_back(std::make_unique<Buffer>(std::move(created)));
      buffer = shared_buffers_.back().get();
    }
    buffers[i] = buffer->GetMemoryHandle();
  }

  for (auto& usage : buffer_usages) {
    const auto& td = GetTensorDescriptor(Key(next_model_id_, usage.first));
    const int buffer_index =
        assignment.object_ids[value_id_to_shared_buffer_tensors[usage.first]];
    auto& buffer = value_id_to_buffer_[Key(next_model_id_, usage.first)];
    buffer = std::make_unique<SpatialTensor>();
    ABSL_RETURN_IF_ERROR(
        CreateSharedTensor(buffers[buffer_index], td, buffer.get()));
  }
  return absl::OkStatus();
}

absl::Status MemoryManager::AllocateMemoryForTextures(
    const Environment& environment, const GpuModel& gpu_model,
    const std::map<ValueId, int2>& texture_usages,
    ExecutionMode execution_mode) {
  std::map<ValueId, uint32_t> remap_from_value_ids;
  struct TensorDescComparator {
    TensorDescriptor tensor_desc;

    bool operator==(const TensorDescComparator& t) const {
      // The BHWDC == operator is slow when doing a large number of comparisons,
      // so use a hand rolled version here.
      const BHWDC& s = tensor_desc.GetBHWDCShape();
      const BHWDC& s2 = t.tensor_desc.GetBHWDCShape();
      return tensor_desc == t.tensor_desc && s.b == s2.b && s.h == s2.h &&
             s.w == s2.w && s.d == s2.d && s.c == s2.c;
    }
  };
  const auto ordered_usages = OrderUsages(texture_usages, execution_mode);
  std::vector<TensorUsageRecord<TensorDescComparator>> usage_records;
  usage_records.reserve(ordered_usages.size());
  for (const auto& usage : ordered_usages) {
    const auto& td = GetTensorDescriptor(Key(next_model_id_, usage.first));
    remap_from_value_ids[usage.first] = usage_records.size();
    usage_records.push_back({{td},
                             static_cast<TaskId>(usage.second.x),
                             static_cast<TaskId>(usage.second.y)});
  }

  ObjectsAssignment<TensorDescComparator> assignment;
  if (execution_mode == ExecutionMode::kParallel) {
    const UsageGraph reallocation_graph =
        BuildReallocationGraph(gpu_model, ordered_usages);
    ABSL_RETURN_IF_ERROR(
        AssignObjectsToTensors(usage_records, MemoryStrategy::kEquality,
                               &assignment, &reallocation_graph));
  } else {
    ABSL_RETURN_IF_ERROR(AssignObjectsToTensors(
        usage_records, MemoryStrategy::kEquality, &assignment));
  }

  const int oom_before = environment.GetDeviceUnhandledErrorsOutOfMemoryCount();
  std::vector<std::pair<wgpu::Texture, wgpu::TextureView>> textures(
      assignment.object_sizes.size());
  std::vector<const SpatialTensor*> available_tensors =
      GetSortedVector(shared_texture_tensors_);
  for (int i = 0; i < assignment.object_sizes.size(); ++i) {
    const auto& td = assignment.object_sizes[i].tensor_desc;
    const SpatialTensor* tensor = TakeAvailableTexture(available_tensors, td);
    if (!tensor) {
      auto new_tensor = std::make_unique<SpatialTensor>();
      ABSL_RETURN_IF_ERROR(
          CreateTensor(environment.device(), td, new_tensor.get()));
      if (environment.GetDeviceUnhandledErrorsOutOfMemoryCount() > oom_before) {
        return absl::ResourceExhaustedError(
            "WebGPU ran out of memory while allocating intermediate textures.");
      }
      shared_texture_tensors_.push_back(std::move(new_tensor));
      tensor = shared_texture_tensors_.back().get();
    }
    textures[i] = {tensor->GetTextureHandle(), tensor->GetTextureViewHandle()};
  }

  for (auto& usage : texture_usages) {
    const auto& td = GetTensorDescriptor(Key(next_model_id_, usage.first));
    const auto id = assignment.object_ids[remap_from_value_ids[usage.first]];
    const auto& texture = textures[id];
    auto& tensor = value_id_to_texture_[Key(next_model_id_, usage.first)];
    tensor = std::make_unique<SpatialTensor>();
    ABSL_RETURN_IF_ERROR(
        CreateSharedTensor(texture.first, texture.second, td, tensor.get()));
  }
  return absl::OkStatus();
}

}  // namespace webgpu
}  // namespace ml_drift
