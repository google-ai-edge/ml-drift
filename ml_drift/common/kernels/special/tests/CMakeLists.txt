# Copyright 2026 The ML Drift Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_executable(concat_conv_test_opencl ../../tests/opencl_kernel_test.cc concat_conv_test.cc)
target_link_libraries(concat_conv_test_opencl
  PUBLIC
    absl::flat_hash_map
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_gpu_model
    mld_common_gpu_model_builder
    mld_common_kernels_special_concat_conv
    mld_common_kernels_special_thin_local_memory_fuser
    mld_common_model
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(conv2x2_max_pool2x2_test_opencl ../../tests/opencl_kernel_test.cc conv2x2_max_pool2x2_test.cc)
target_link_libraries(conv2x2_max_pool2x2_test_opencl
  PUBLIC
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_conv2x2_max_pool2x2
    mld_common_operations
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(conv_softmax_conv_test_opencl ../../tests/opencl_kernel_test.cc conv_softmax_conv_test.cc)
target_link_libraries(conv_softmax_conv_test_opencl
  PUBLIC
    absl::strings
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_conv_softmax_conv
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
    mld_common_util
)

add_executable(dw7x7_conv2to6_concat_conv8to8_test_opencl ../../tests/opencl_kernel_test.cc dw7x7_conv2to6_concat_conv8to8_test.cc)
target_link_libraries(dw7x7_conv2to6_concat_conv8to8_test_opencl
  PUBLIC
    absl::status
    absl::status_macros
    absl::statusor
    absl::strings
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_dw7x7_conv2to6_concat_conv8to8
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(dw3x3_conv16to16_conv16to32_add_conv32to16_test_opencl ../../tests/opencl_kernel_test.cc dw3x3_conv16to16_conv16to32_add_conv32to16_test.cc)
target_link_libraries(dw3x3_conv16to16_conv16to32_add_conv32to16_test_opencl
  PUBLIC
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_dw3x3_conv16to16_conv16to32_add_conv32to16
    mld_common_operations
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(dw3x3_conv8to8_dw3x3_conv8to8_add_conv8to8_test_opencl ../../tests/opencl_kernel_test.cc dw3x3_conv8to8_dw3x3_conv8to8_add_conv8to8_test.cc)
target_link_libraries(dw3x3_conv8to8_dw3x3_conv8to8_add_conv8to8_test_opencl
  PUBLIC
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_dw3x3_conv8to8_dw3x3_conv8to8_add_conv8to8
    mld_common_operations
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(dw3x3_conv32to16_dw3x3_conv16to16_add_conv16to32_test_opencl ../../tests/opencl_kernel_test.cc dw3x3_conv32to16_dw3x3_conv16to16_add_conv16to32_test.cc)
target_link_libraries(dw3x3_conv32to16_dw3x3_conv16to16_add_conv16to32_test_opencl
  PUBLIC
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_kernels_special_dw3x3_conv32to16_dw3x3_conv16to16_add_conv16to32
    mld_common_operations
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_library(mld_common_kernels_special_tests_experts_remap_test_util experts_remap_test_util.cc experts_remap_test_util.h)
target_include_directories(mld_common_kernels_special_tests_experts_remap_test_util PUBLIC $<BUILD_INTERFACE:${ML_DRIFT_PARENT_DIR}>)
target_link_libraries(mld_common_kernels_special_tests_experts_remap_test_util
  PUBLIC
    absl::random_random
    absl::status
    absl::status_macros
    gmock
    gtest
    mld_common_data_type
    mld_common_kernels_special_experts_remap
    mld_common_shape
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
    mld_common_util
)

add_executable(experts_remap_test_opencl ../../tests/opencl_kernel_test.cc experts_remap_test.cc)
target_link_libraries(experts_remap_test_opencl
  PUBLIC
    absl::status_matchers
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_kernels_special_tests_experts_remap_test_util
    mld_common_task_testing_util
)

add_executable(mbconv_local_memory_fuser_test_opencl ../../tests/opencl_kernel_test.cc mbconv_local_memory_fuser_test.cc)
target_link_libraries(mbconv_local_memory_fuser_test_opencl
  PUBLIC
    absl::flat_hash_map
    absl::flat_hash_set
    absl::span
    absl::status
    absl::strings
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_gpu_model
    mld_common_gpu_model_builder
    mld_common_gpu_model_util
    mld_common_ir_model
    mld_common_ir_model_util
    mld_common_kernels_special_mbconv_local_memory_fuser
    mld_common_model
    mld_common_model_hints
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(resize_commuted_mbconv_fuser_test_opencl ../../tests/opencl_kernel_test.cc resize_commuted_mbconv_fuser_test.cc)
target_link_libraries(resize_commuted_mbconv_fuser_test_opencl
  PUBLIC
    absl::flat_hash_map
    absl::flat_hash_set
    absl::status
    absl::strings
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_gpu_model
    mld_common_gpu_model_builder
    mld_common_gpu_model_util
    mld_common_ir_model
    mld_common_ir_model_util
    mld_common_kernels_special_resize_commuted_mbconv_fuser
    mld_common_model
    mld_common_model_hints
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(thin_local_memory_fuser_test_opencl ../../tests/opencl_kernel_test.cc thin_local_memory_fuser_test.cc)
target_link_libraries(thin_local_memory_fuser_test_opencl
  PUBLIC
    absl::flat_hash_map
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_gpu_model
    mld_common_gpu_model_builder
    mld_common_kernels_special_thin_local_memory_fuser
    mld_common_model
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)

add_executable(thin_pointwise_fuser_test_opencl ../../tests/opencl_kernel_test.cc thin_pointwise_fuser_test.cc)
target_link_libraries(thin_pointwise_fuser_test_opencl
  PUBLIC
    absl::flat_hash_map
    absl::status
    absl::status_macros
    absl::statusor
    gmock
    gtest
    mld_cl_testing_cl_test
    mld_common_data_type
    mld_common_gpu_model
    mld_common_gpu_model_builder
    mld_common_kernels_special_thin_pointwise_fuser
    mld_common_model
    mld_common_operations
    mld_common_precision
    mld_common_shape
    mld_common_task_gpu_operation
    mld_common_task_tensor_desc
    mld_common_task_testing_ref_ops
    mld_common_task_testing_util
    mld_common_tensor
)
