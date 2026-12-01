cmake_minimum_required(VERSION 3.24)
project(fherma_solution LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The ranked runner is an RTX PRO 6000 Blackwell (sm_120). No cuPQC objects are
# linked, so device LTO is not needed and the architectures are given as
# -gencode: native SASS for sm_120a plus compute_120 PTX for any other
# Blackwell part.
set(FHERMA_CUDA_GENCODE
    "-gencode=arch=compute_120a,code=sm_120a;-gencode=arch=compute_120,code=compute_120"
    CACHE STRING "nvcc -gencode flags")

add_executable(solution main.cpp solve.cu)
target_include_directories(solution PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(solution PROPERTIES CUDA_ARCHITECTURES OFF)

# Optional build mode (0 normal, 1 stage checks, 2 kernel timings), one number
# in mode.txt beside this file.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/mode.txt)
  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/mode.txt FHERMA_MODE_VAL LIMIT_COUNT 1)
  target_compile_definitions(solution PRIVATE FHERMA_MODE=${FHERMA_MODE_VAL})
endif()
target_compile_options(solution PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FHERMA_CUDA_GENCODE};-O3;--use_fast_math;-lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>)
