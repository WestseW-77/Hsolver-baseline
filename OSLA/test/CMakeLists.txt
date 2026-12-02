add_executable(potrf_test test_potrf.cu)

target_link_libraries(potrf_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

add_test(NAME potrf_test COMMAND potrf_test)

add_executable(getrf_test test_getrf.cu)

target_link_libraries(getrf_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

add_test(NAME getrf_test COMMAND getrf_test)

add_executable(tsqr_test test_tsqr.cu)

target_link_libraries(tsqr_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

add_test(NAME tsqr_test COMMAND tsqr_test)

# add_executable(geqrf_large_test test_geqrf_large.cu)

# target_link_libraries(geqrf_large_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

# add_test(NAME geqrf_large_test COMMAND geqrf_large_test)

# add_executable(geqrf_perf test_geqrf_perf.cu)

# target_link_libraries(geqrf_perf PRIVATE osla osla_utils CUDA::cudart)

add_executable(geqrf_db_test test_geqrf_db.cu)

target_link_libraries(geqrf_db_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

add_test(NAME geqrf_db_test COMMAND geqrf_db_test)

add_executable(wy_test test_wy.cu)

target_link_libraries(wy_test PRIVATE osla osla_utils CUDA::cudart gtest gtest_main)

add_test(NAME wy_test COMMAND wy_test)

set_target_properties(
  potrf_test
  getrf_test
  tsqr_test
  # geqrf_large_test
  # geqrf_perf
  geqrf_db_test
  wy_test
  PROPERTIES CUDA_SEPARABLE_COMPILATION ON
)
