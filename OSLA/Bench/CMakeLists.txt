add_executable(geqrf_db_bench geqrf_db_bench.cu)
add_executable(getrf_bench getrf_bench.cu)
add_executable(potrf_bench potrf_bench.cu)

target_link_libraries(
  geqrf_db_bench
  PRIVATE osla osla_utils CUDA::cudart CUDA::cublas CUDA::cusolver
)

set_target_properties(geqrf_db_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_link_libraries(
  getrf_bench
  PRIVATE osla osla_utils CUDA::cudart CUDA::cusolver
)

set_target_properties(getrf_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_link_libraries(
  potrf_bench
  PRIVATE osla osla_utils CUDA::cudart CUDA::cublas CUDA::cusolver
)

set_target_properties(potrf_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
