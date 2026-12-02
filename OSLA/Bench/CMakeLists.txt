add_executable(geqrf_db_bench geqrf_db_bench.cu)

target_link_libraries(
  geqrf_db_bench
  PRIVATE osla osla_utils CUDA::cudart CUDA::cublas CUDA::cusolver
)

set_target_properties(geqrf_db_bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
