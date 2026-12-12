cmake_minimum_required(VERSION 3.18)

set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING "CUDA architectures")

project(Final_Project LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_executable(final_project
  src/main.cpp
  src/Image.cpp
  src/GaussianFilter.cu
)

target_include_directories(final_project PRIVATE src)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(final_project PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  )
endif()

target_compile_options(final_project PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)