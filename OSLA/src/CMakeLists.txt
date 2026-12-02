add_library(osla_utils STATIC utils.cu)

target_include_directories(osla_utils PUBLIC ${PROJECT_SOURCE_DIR}/include)

target_link_libraries(osla_utils PUBLIC CUDA::curand)

set_target_properties(osla_utils PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_library(osla STATIC getrf.cu geqrf.cu potrf.cu)

target_include_directories(osla PUBLIC ${PROJECT_SOURCE_DIR}/include)

target_link_libraries(osla PUBLIC osla_utils CUDA::cusolver CUDA::cublas)

set_target_properties(osla PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
