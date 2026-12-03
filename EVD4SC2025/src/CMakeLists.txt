
set(UTILS_SOURCES_DIR ${CMAKE_SOURCE_DIR}/util)
file(GLOB_RECURSE UTILS_SOURCES "${UTILS_SOURCES_DIR}/*.cpp" "${UTILS_SOURCES_DIR}/*.cu")
add_library(my_utils_shared_lib SHARED  ${UTILS_SOURCES})

target_include_directories(my_utils_shared_lib PRIVATE ${CMAKE_SOURCE_DIR}/util/inc)

target_link_libraries(my_utils_shared_lib cublas curand)

set(API_SOURCES_DIR ${CMAKE_SOURCE_DIR}/api)
file(GLOB_RECURSE API_SOURCES "${API_SOURCES_DIR}/*.cpp" "${API_SOURCES_DIR}/*.cu")
message("${API_SOURCES}")
add_library(my_api_shared_lib SHARED ${API_SOURCES})

if("${CMAKE_CUDA_ARCHITECTURES}" MATCHES "(^|;)89($|;)")
    set(_evd_fp32_bc_chunk_default 80)
else()
    set(_evd_fp32_bc_chunk_default 90)
endif()
set(EVD_FP32_BC_CHUNK "${_evd_fp32_bc_chunk_default}" CACHE STRING
    "FP32 EVD bulge-chasing back-transform chunk size")
target_compile_definitions(my_api_shared_lib PRIVATE
    EVD_FP32_BC_CHUNK=${EVD_FP32_BC_CHUNK})
message(STATUS "FP32 EVD back-transform chunk: ${EVD_FP32_BC_CHUNK}")

target_include_directories(my_api_shared_lib PRIVATE ${CMAKE_SOURCE_DIR}/util/inc)
target_include_directories(my_api_shared_lib PRIVATE ${CMAKE_SOURCE_DIR}/api/inc)
target_include_directories(my_api_shared_lib PRIVATE ${CMAKE_SOURCE_DIR}/inc)
target_link_libraries(my_api_shared_lib PUBLIC my_utils_shared_lib)


add_subdirectory(EVD)
