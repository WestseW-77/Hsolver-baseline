cmake_minimum_required(VERSION 3.12)

project(hipsolver LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

option(OSLA_BUILD_TESTS "Build OSLA correctness tests" OFF)

add_subdirectory(src)

if(OSLA_BUILD_TESTS)
  if(NOT EXISTS "${PROJECT_SOURCE_DIR}/external/googletest/CMakeLists.txt")
    message(FATAL_ERROR
      "OSLA_BUILD_TESTS=ON requires GoogleTest in external/googletest")
  endif()
  enable_testing()
  add_subdirectory(${PROJECT_SOURCE_DIR}/external/googletest)
  add_subdirectory(test)
endif()

add_subdirectory(Bench)
