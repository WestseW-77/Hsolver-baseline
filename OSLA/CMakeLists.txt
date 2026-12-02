cmake_minimum_required(VERSION 3.12)

project(hipsolver LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(${PROJECT_SOURCE_DIR}/external/googletest)

add_subdirectory(src)
add_subdirectory(test)
add_subdirectory(Bench)
