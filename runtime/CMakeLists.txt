# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
cmake_minimum_required(VERSION 3.20)
project(dx_open_runtime VERSION 3.0.0 LANGUAGES CXX)

add_library(dx_open_rt_lib STATIC dx_open_rt.cpp)
add_library(dx::open_rt ALIAS dx_open_rt_lib)
set_target_properties(dx_open_rt_lib PROPERTIES OUTPUT_NAME dx_open_rt)
target_compile_features(dx_open_rt_lib PUBLIC cxx_std_20)
target_include_directories(dx_open_rt_lib PUBLIC .)

add_executable(dx_open_rt dx_open_rt_cli.cpp)
target_link_libraries(dx_open_rt PRIVATE dx_open_rt_lib)

add_library(dx_lfm3 STATIC lfm3.cpp)
target_link_libraries(dx_lfm3 PUBLIC dx_open_rt_lib)
add_executable(dx_open_llm dx_open_llm.cpp)
target_link_libraries(dx_open_llm PRIVATE dx_lfm3)

option(DX_OPEN_NATIVE "Use local CPU instructions and SIMD reductions" OFF)
if(DX_OPEN_NATIVE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(target dx_lfm3 dx_open_llm)
        target_compile_options(${target} PRIVATE -march=native -fopenmp-simd)
        target_compile_definitions(${target} PRIVATE DX_OPEN_SIMD)
    endforeach()
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(dx_lfm3 PRIVATE -ffp-contract=off)
endif()
