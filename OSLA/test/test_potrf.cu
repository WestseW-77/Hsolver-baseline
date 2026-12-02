#include <gtest/gtest.h>
#include <stdint.h>
#include <vector>

#include "internal/osla_common.h"
#include "internal/osla_internal.h"

#include "osla.h"

TEST(PotrfTests, TestOslaPotrfFloat) {
  float *A = nullptr;
  std::vector<std::pair<int, int>> matrix_sizes = {
      {16, 16}, {2044, 2044}, {16384, 16384}};
  for (const auto &[m, n] : matrix_sizes) {
    // generate a square matrix
    int lda = m;
    cudaMalloc(&A, m * n * sizeof(float));
    generate_random_matrix_gpu(A, m, n, lda);
    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);
    float alpha = 1.0f;
    float beta = 0.0f;
    float *A_b = nullptr;
    cudaMalloc(&A_b, m * n * sizeof(float));
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &alpha, A,
                lda, A, lda, &beta, A_b, lda);
    add_matrix_diag_offset_gpu(A_b, m, n, lda, 10.0f);
    cudaMemcpy(A, A_b, m * n * sizeof(float), cudaMemcpyDeviceToDevice);

    oslaHandle_t osla_handle = {nullptr};
    auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
    cusolverDnCreate(&cusolver_handle);
    int64_t Lwork = 0;
    oslaFillMode_t uplo = {CUBLAS_FILL_MODE_LOWER};
    oslaSpotrf_bufferSize(osla_handle, uplo, m, A, lda, &Lwork);
    float *Workspace = nullptr;
    cudaMalloc(&Workspace, static_cast<size_t>(Lwork) * sizeof(float));
    int *devInfo = nullptr;
    cudaMalloc(&devInfo, sizeof(int));
    oslaSpotrf(osla_handle, uplo, m, A, lda, Workspace, Lwork, devInfo, m / 2,
               m / 4);
    int hostInfo = 0;
    cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost);
    EXPECT_EQ(hostInfo, 0);
    cudaFree(Workspace);
    cudaFree(devInfo);

    float norm_of_b = 0.0f;
    tril_matrix_gpu(A, m, n, lda);
    cublasSnrm2(cublas_handle, m * m, A_b, 1, &norm_of_b);

    alpha = -1.0f;
    beta = 1.0f;
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &alpha, A,
                lda, A, lda, &beta, A_b, lda);
    float norm_of_b_b = 0.0f;
    cublasSnrm2(cublas_handle, m * m, A_b, 1, &norm_of_b_b);
    EXPECT_LT(norm_of_b_b / norm_of_b, 1e-6f);

    cublasDestroy(cublas_handle);
    cusolverDnDestroy(cusolver_handle);
    cudaFree(A);
    cudaFree(A_b);
  }
}

TEST(PotrfTests, TestOslaPotrfDouble) {
  double *A = nullptr;
  std::vector<std::pair<int, int>> matrix_sizes = {
      {16, 16}, {2044, 2044}, {16384, 16384}};
  for (const auto &[m, n] : matrix_sizes) {
    // generate a square matrix
    int lda = m;
    cudaMalloc(&A, m * n * sizeof(double));
    generate_random_matrix_gpu(A, m, n, lda);
    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);
    double alpha = 1.0;
    double beta = 0.0;
    double *A_b = nullptr;
    cudaMalloc(&A_b, m * n * sizeof(double));
    cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &alpha, A,
                lda, A, lda, &beta, A_b, lda);
    add_matrix_diag_offset_gpu(A_b, m, n, lda, 10.0);
    cudaMemcpy(A, A_b, m * n * sizeof(double), cudaMemcpyDeviceToDevice);

    oslaHandle_t osla_handle = {nullptr};
    auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
    cusolverDnCreate(&cusolver_handle);
    int64_t Lwork = 0;
    oslaFillMode_t uplo = {CUBLAS_FILL_MODE_LOWER};
    oslaDpotrf_bufferSize(osla_handle, uplo, m, A, lda, &Lwork);
    double *Workspace = nullptr;
    cudaMalloc(&Workspace, static_cast<size_t>(Lwork) * sizeof(double));
    int *devInfo = nullptr;
    cudaMalloc(&devInfo, sizeof(int));
    oslaDpotrf(osla_handle, uplo, m, A, lda, Workspace, Lwork, devInfo, m / 2,
               m / 4);
    int hostInfo = 0;
    cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost);
    EXPECT_EQ(hostInfo, 0);
    cudaFree(Workspace);
    cudaFree(devInfo);

    double norm_of_b = 0.0;
    tril_matrix_gpu(A, m, n, lda);
    cublasDnrm2(cublas_handle, m * m, A_b, 1, &norm_of_b);

    alpha = -1.0;
    beta = 1.0;
    cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &alpha, A,
                lda, A, lda, &beta, A_b, lda);
    double norm_of_b_b = 0.0;
    cublasDnrm2(cublas_handle, m * m, A_b, 1, &norm_of_b_b);
    EXPECT_LT(norm_of_b_b / norm_of_b, 1e-6f);

    cublasDestroy(cublas_handle);
    cusolverDnDestroy(cusolver_handle);
    cudaFree(A);
    cudaFree(A_b);
  }
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
