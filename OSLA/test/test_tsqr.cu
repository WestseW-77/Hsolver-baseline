#include <algorithm>
#include <cassert>
#include <gtest/gtest.h>
#include <iostream>
#include <vector>

#include "internal/osla_common.h"
#include "osla.h"
#include "tsqr.h"

constexpr int kTsqrBlockSize = 256;
constexpr int kTsqrN = 32;
constexpr dim3 kTsqrBlockDim(32, 32);

__global__ void tsqr_n32_float(int m, float *A, int lda, float *R, int ldr);

static void tsqr_n32_recursive(cublasHandle_t cublas_handle, int m, float *A,
                               int lda, float *R, int ldr, float *work,
                               size_t work_elems) {
  if (m <= kTsqrBlockSize) {
    tsqr_n32_float<<<1, kTsqrBlockDim>>>(m, A, lda, R, ldr);
    return;
  }

  int block_num = (m + kTsqrBlockSize - 1) / kTsqrBlockSize;
  int stack_rows = block_num * kTsqrN;
  size_t stack_elems = static_cast<size_t>(stack_rows) * kTsqrN;
  assert(stack_elems <= work_elems);

  int ldwork = stack_rows;
  tsqr_n32_float<<<block_num, kTsqrBlockDim>>>(m, A, lda, work, ldwork);
  tsqr_n32_recursive(cublas_handle, stack_rows, work, ldwork, R, ldr,
                     work + stack_elems, work_elems - stack_elems);

  const float one = 1.0f;
  const float zero = 0.0f;
  int full_blocks = m / kTsqrBlockSize;
  if (full_blocks > 0) {
    long long stride_a = kTsqrBlockSize;
    long long stride_b = kTsqrN;
    long long stride_c = kTsqrBlockSize;
    cublasSgemmStridedBatched(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, kTsqrBlockSize, kTsqrN,
        kTsqrN, &one, A, lda, stride_a, work, ldwork, stride_b, &zero, A, lda,
        stride_c, full_blocks);
  }

  int remaining_rows = m % kTsqrBlockSize;
  if (remaining_rows > 0) {
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, remaining_rows,
                kTsqrN, kTsqrN, &one, A + (m - remaining_rows), lda,
                work + full_blocks * kTsqrN, ldwork, &zero,
                A + (m - remaining_rows), lda);
  }
}

TEST(TsqrTests, TestTsqrN32FloatReconstruction) {
  std::vector<int> matrix_rows = {128, 256, 32768};
  for (int m : matrix_rows) {
    int n = kTsqrN;
    int lda = m;
    int ldr = n;

    float *A = nullptr;
    float *A_orig = nullptr;
    float *B = nullptr;
    float *R = nullptr;
    float *work = nullptr;
    cudaMalloc(&A, m * n * sizeof(float));
    cudaMalloc(&A_orig, m * n * sizeof(float));
    cudaMalloc(&B, m * n * sizeof(float));
    cudaMalloc(&R, ldr * n * sizeof(float));
    size_t work_elems = static_cast<size_t>(m) * n * 2;
    cudaMalloc(&work, work_elems * sizeof(float));

    generate_random_matrix_gpu(A, m, n, lda);
    cudaMemcpy(A_orig, A, m * n * sizeof(float), cudaMemcpyDeviceToDevice);

    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);

    tsqr_n32_recursive(cublas_handle, m, A, lda, R, ldr, work, work_elems);
    cudaDeviceSynchronize();

    float alpha = 1.0f;
    float beta = 0.0f;
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &alpha, A,
                lda, R, ldr, &beta, B, lda);

    float norm_of_a = 0.0f;
    cublasSnrm2(cublas_handle, lda * n, A_orig, 1, &norm_of_a);
    float neg = -1.0f;
    cublasSaxpy(cublas_handle, lda * n, &neg, A_orig, 1, B, 1);
    float norm_of_residual = 0.0f;
    cublasSnrm2(cublas_handle, lda * n, B, 1, &norm_of_residual);
    std::cout << "norm_of_residual / norm_of_a: " << norm_of_residual / norm_of_a
              << std::endl;
    EXPECT_LT(norm_of_residual / norm_of_a, 1e-5f);

    cublasDestroy(cublas_handle);
    cudaFree(A);
    cudaFree(A_orig);
    cudaFree(B);
    cudaFree(R);
    cudaFree(work);
  }
}

TEST(TsqrTests, CompareTsqrPerformance) {
  const int m = 16384;
  const int n = kTsqrN;
  const int lda = m;
  const int ldr = n;
  const int iterations = 10;

  float *A_orig = nullptr;
  float *A_n32 = nullptr;
  float *A_tall = nullptr;
  float *R_n32 = nullptr;
  float *R_tall = nullptr;
  float *work_n32 = nullptr;
  float *work_tall = nullptr;
  size_t work_elems = static_cast<size_t>(m) * n * 2;

  cudaMalloc(&A_orig, m * n * sizeof(float));
  cudaMalloc(&A_n32, m * n * sizeof(float));
  cudaMalloc(&A_tall, m * n * sizeof(float));
  cudaMalloc(&R_n32, ldr * n * sizeof(float));
  cudaMalloc(&R_tall, ldr * n * sizeof(float));
  cudaMalloc(&work_n32, work_elems * sizeof(float));
  cudaMalloc(&work_tall, work_elems * sizeof(float));

  generate_random_matrix_gpu(A_orig, m, n, lda);
  cudaMemcpy(A_n32, A_orig, m * n * sizeof(float), cudaMemcpyDeviceToDevice);
  cudaMemcpy(A_tall, A_orig, m * n * sizeof(float), cudaMemcpyDeviceToDevice);

  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  tsqr_n32_recursive(cublas_handle, m, A_n32, lda, R_n32, ldr, work_n32,
                     work_elems);
  cudaDeviceSynchronize();
  tsqr<float>(cublas_handle, m, n, A_tall, lda, R_tall, ldr, work_tall,
              ((m + TSQR_BLOCK_SIZE - 1) / TSQR_BLOCK_SIZE) * n);
  cudaDeviceSynchronize();

  float total_ms = 0.0f;
  for (int i = 0; i < iterations; ++i) {
    cudaEventRecord(start);
    tsqr_n32_recursive(cublas_handle, m, A_n32, lda, R_n32, ldr, work_n32,
                       work_elems);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    total_ms += elapsed_ms;
  }
  float avg_ms_n32 = total_ms / iterations;

  total_ms = 0.0f;
  const int ldwork_tall =
      ((m + TSQR_BLOCK_SIZE - 1) / TSQR_BLOCK_SIZE) * n;
  for (int i = 0; i < iterations; ++i) {
    cudaEventRecord(start);
    tsqr<float>(cublas_handle, m, n, A_tall, lda, R_tall, ldr, work_tall,
                ldwork_tall);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    total_ms += elapsed_ms;
  }
  float avg_ms_tall = total_ms / iterations;

  const double ops =
      2.0 * static_cast<double>(n) * static_cast<double>(n) *
      (static_cast<double>(m) - static_cast<double>(n) / 3.0);
  double tflops_n32 = ops / (avg_ms_n32 * 1.0e-3) / 1.0e12;
  double tflops_tall = ops / (avg_ms_tall * 1.0e-3) / 1.0e12;

  std::cout << "tsqr_n32 avg_ms = " << avg_ms_n32
            << ", tflops = " << tflops_n32 << std::endl;
  std::cout << "tsqr.h avg_ms = " << avg_ms_tall
            << ", tflops = " << tflops_tall << std::endl;

  cudaEventDestroy(stop);
  cudaEventDestroy(start);
  cublasDestroy(cublas_handle);
  cudaFree(A_orig);
  cudaFree(A_n32);
  cudaFree(A_tall);
  cudaFree(R_n32);
  cudaFree(R_tall);
  cudaFree(work_n32);
  cudaFree(work_tall);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
