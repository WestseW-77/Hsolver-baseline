#include <gtest/gtest.h>
#include <stdint.h>
#include <vector>

#include "internal/osla_common.h"
#include "internal/osla_internal.h"

#include "osla.h"

template <typename T>
__global__ void extract_upper_kernel_template(const T *A, T *U, int m, int n,
                                              int lda) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = lda * n;
  for (int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
    int row = i % lda;
    int col = i / lda;
    if (row >= m || col >= n)
      continue;
    if (row > col)
      U[i] = static_cast<T>(0);
    else
      U[i] = A[i];
  }
}

void extract_upper_gpu(const float *A, float *U, int m, int n, int lda) {
  extract_upper_kernel_template<float><<<128, 128>>>(A, U, m, n, lda);
  cudaDeviceSynchronize();
}

void extract_upper_gpu(const double *A, double *U, int m, int n, int lda) {
  extract_upper_kernel_template<double><<<128, 128>>>(A, U, m, n, lda);
  cudaDeviceSynchronize();
}

TEST(GetrfTests, TestOslaGetrfFloatNoPivot) {
  float *A = nullptr;
  float *B = nullptr;
  std::vector<std::pair<int, int>> matrix_sizes = {
      {512, 512}, {2048, 2048}, {16384, 16384}};
  for (const auto &[m, n] : matrix_sizes) {
    int lda = m;
    cudaMalloc(&A, m * n * sizeof(float));
    cudaMalloc(&B, m * n * sizeof(float));
    generate_random_matrix_gpu(A, m, n, lda);

    oslaHandle_t osla_handle = {nullptr};
    auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
    cusolverDnCreate(&cusolver_handle);
    int64_t Lwork = 0;
    oslaSgetrf_bufferSize(osla_handle, m, n, A, lda, &Lwork);
    float *Workspace = nullptr;
    cudaMalloc(&Workspace, static_cast<size_t>(Lwork) * sizeof(float));
    int *devInfo = nullptr;
    cudaMalloc(&devInfo, sizeof(int));
    oslaStatus_t status = oslaSgetrf(osla_handle, m, n, A, lda, Workspace,
                                     nullptr, devInfo, m / 2, m / 4);
    EXPECT_EQ(status, OSLA_STATUS_SUCCESS);
    int hostInfo = 0;
    cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost);
    EXPECT_EQ(hostInfo, 0);
    cudaFree(Workspace);
    cudaFree(devInfo);

    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);

    extract_upper_gpu(A, B, m, n, lda);
    float alpha = 1.0f;
    cublasStrmm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N, CUBLAS_DIAG_UNIT, m, n, &alpha, A, lda, B, lda, B,
                lda);

    // Regenerate original matrix using the fixed RNG seed.
    generate_random_matrix_gpu(A, m, n, lda);

    float norm_of_a = 0.0f;
    cublasSnrm2(cublas_handle, lda * n, A, 1, &norm_of_a);
    alpha = -1.0f;
    cublasSaxpy(cublas_handle, lda * n, &alpha, A, 1, B, 1);
    float norm_of_residual = 0.0f;
    cublasSnrm2(cublas_handle, lda * n, B, 1, &norm_of_residual);
    EXPECT_LT(norm_of_residual / norm_of_a, 1e-1f);

    cublasDestroy(cublas_handle);
    cusolverDnDestroy(cusolver_handle);
    cudaFree(A);
    cudaFree(B);
  }
}

TEST(GetrfTests, TestOslaGetrfDoubleNoPivot) {
  double *A = nullptr;
  double *B = nullptr;
  std::vector<std::pair<int, int>> matrix_sizes = {
      {512, 512}, {2048, 2048}, {16384, 16384}};
  for (const auto &[m, n] : matrix_sizes) {
    int lda = m;
    cudaMalloc(&A, m * n * sizeof(double));
    cudaMalloc(&B, m * n * sizeof(double));
    generate_random_matrix_gpu(A, m, n, lda);

    oslaHandle_t osla_handle = {nullptr};
    auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
    cusolverDnCreate(&cusolver_handle);
    int64_t Lwork = 0;
    oslaDgetrf_bufferSize(osla_handle, m, n, A, lda, &Lwork);
    double *Workspace = nullptr;
    cudaMalloc(&Workspace, static_cast<size_t>(Lwork) * sizeof(double));
    int *devInfo = nullptr;
    cudaMalloc(&devInfo, sizeof(int));
    oslaStatus_t status = oslaDgetrf(osla_handle, m, n, A, lda, Workspace,
                                     nullptr, devInfo, m / 2, m / 4);
    EXPECT_EQ(status, OSLA_STATUS_SUCCESS);
    int hostInfo = 0;
    cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost);
    EXPECT_EQ(hostInfo, 0);
    cudaFree(Workspace);
    cudaFree(devInfo);

    cublasHandle_t cublas_handle = nullptr;
    cublasCreate(&cublas_handle);

    extract_upper_gpu(A, B, m, n, lda);
    double alpha = 1.0;
    cublasDtrmm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N, CUBLAS_DIAG_UNIT, m, n, &alpha, A, lda, B, lda, B,
                lda);

    // Regenerate original matrix using the fixed RNG seed.
    generate_random_matrix_gpu(A, m, n, lda);

    double norm_of_a = 0.0;
    cublasDnrm2(cublas_handle, lda * n, A, 1, &norm_of_a);
    alpha = -1.0;
    cublasDaxpy(cublas_handle, lda * n, &alpha, A, 1, B, 1);
    double norm_of_residual = 0.0;
    cublasDnrm2(cublas_handle, lda * n, B, 1, &norm_of_residual);
    EXPECT_LT(norm_of_residual / norm_of_a, 1e-7f);

    cublasDestroy(cublas_handle);
    cusolverDnDestroy(cusolver_handle);
    cudaFree(A);
    cudaFree(B);
  }
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
