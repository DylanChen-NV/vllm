# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
cmake_minimum_required(VERSION 3.26)
project(ds4_comm_v3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit 13.0 REQUIRED)
find_path(NCCL_INCLUDE_DIR nccl_device.h PATHS "${NCCL_ROOT}/include"
          NO_DEFAULT_PATH REQUIRED)
find_library(NCCL_LIBRARY nccl PATHS "${NCCL_ROOT}/lib" "${NCCL_ROOT}/lib64"
             NO_DEFAULT_PATH REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

add_library(dcp_direct_ll SHARED dcp_direct_ll.cu)
add_library(dcp_shared_ar SHARED dcp_shared_ar.cu)
add_library(dcp_nccl_config SHARED dcp_nccl_config.cc)

foreach(target dcp_direct_ll dcp_shared_ar dcp_nccl_config)
  target_include_directories(${target} PRIVATE "${NCCL_INCLUDE_DIR}"
                             ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(${target} PRIVATE "${NCCL_LIBRARY}")
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
  set_target_properties(${target} PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
endforeach()
