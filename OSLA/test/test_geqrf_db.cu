#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <stdint.h>
#include <vector>

#include "internal/osla_common.h"
#include "internal/osla_internal.h"
#include "osla.h"

namespace {

constexpr int kM = 32768;
constexpr int kN = 32768;
constexpr int kNb = 1024;
constexpr int kB = 32;
constexpr int kQTestM = 4096;
constexpr int kQTestN = 4096;
constexpr int kBackendCmpM = 2048;
constexpr int kBackendCmpN = 2048;

#define REQUIRE_CUDA_OR_SKIP(call)                                       \
  do {                                                                   \
    cudaError_t status = (call);                                         \
    if (status != cudaSuccess) {                                         \
      GTEST_SKIP() << #call << ": " << cudaGetErrorString(status);       \
      return;                                                            \
    }                                                                    \
  } while (0)

template <typename T>
__global__ void build_r_padded_kernel(const T *A, T *B, int m, int n,
                                      int lda) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = lda * n;
  for (int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
    int row = i % lda;
    int col = i / lda;
    if (row >= m || col >= n)
      continue;
    if (row < n && row <= col)
      B[i] = A[i];
    else
      B[i] = static_cast<T>(0);
  }
}

void build_r_padded(const float *A, float *B, int m, int n, int lda) {
  build_r_padded_kernel<float><<<128, 128>>>(A, B, m, n, lda);
  cudaDeviceSynchronize();
}

template <typename T>
__global__ void set_identity_kernel(int m, int n, T *A, int lda) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < m && col < n) {
    A[row + col * lda] = (row == col) ? static_cast<T>(1) : static_cast<T>(0);
  }
}

void generate_explicit_q_from_wy(int m, int n, const float *W, const float *Y,
                                 float *Q, cublasHandle_t cublas_handle) {
  const dim3 block(16, 16);
  const dim3 grid((m + block.x - 1) / block.x, (m + block.y - 1) / block.y);
  set_identity_kernel<float><<<grid, block>>>(m, m, Q, m);

  const float minus_one = -1.0f;
  const float one = 1.0f;
  cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &minus_one, W,
              m, Y, m, &one, Q, m);
}

// RAII cleanup keeps GPU resources tidy on early GTEST_SKIP paths.
struct GeqrfDbCleanup {
  float *A = nullptr;
  float *A_orig = nullptr;
  float *B = nullptr;
  float *A_hat = nullptr;
  float *temp = nullptr;
  float *tau = nullptr;
  float *workspace = nullptr;
  float *cusolver_workspace = nullptr;
  int *devInfo = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cublasHandle_t cublas_handle = nullptr;
  cusolverDnHandle_t cusolver_handle = nullptr;

  ~GeqrfDbCleanup() {
    if (cusolver_workspace && cusolver_workspace != workspace) {
      cudaFree(cusolver_workspace);
    }
    if (stop) {
      cudaEventDestroy(stop);
    }
    if (start) {
      cudaEventDestroy(start);
    }
    if (cublas_handle) {
      cublasDestroy(cublas_handle);
    }
    if (cusolver_handle) {
      cusolverDnDestroy(cusolver_handle);
    }
    if (workspace) {
      cudaFree(workspace);
    }
    if (devInfo) {
      cudaFree(devInfo);
    }
    if (tau) {
      cudaFree(tau);
    }
    if (temp) {
      cudaFree(temp);
    }
    if (A_hat) {
      cudaFree(A_hat);
    }
    if (B) {
      cudaFree(B);
    }
    if (A_orig) {
      cudaFree(A_orig);
    }
    if (A) {
      cudaFree(A);
    }
  }
};

struct GeqrfDbQCleanup {
  float *A = nullptr;
  float *A_orig = nullptr;
  float *R_padded = nullptr;
  float *Q = nullptr;
  float *A_hat = nullptr;
  float *gram = nullptr;
  float *tau = nullptr;
  float *workspace = nullptr;
  int *devInfo = nullptr;
  cublasHandle_t cublas_handle = nullptr;
  cusolverDnHandle_t cusolver_handle = nullptr;

  ~GeqrfDbQCleanup() {
    if (cusolver_handle) {
      cusolverDnDestroy(cusolver_handle);
    }
    if (cublas_handle) {
      cublasDestroy(cublas_handle);
    }
    if (devInfo) {
      cudaFree(devInfo);
    }
    if (workspace) {
      cudaFree(workspace);
    }
    if (tau) {
      cudaFree(tau);
    }
    if (gram) {
      cudaFree(gram);
    }
    if (A_hat) {
      cudaFree(A_hat);
    }
    if (Q) {
      cudaFree(Q);
    }
    if (R_padded) {
      cudaFree(R_padded);
    }
    if (A_orig) {
      cudaFree(A_orig);
    }
    if (A) {
      cudaFree(A);
    }
  }
};

struct ScopedEnvVar {
  std::string key;
  bool had_old = false;
  std::string old_value;

  ScopedEnvVar(const char *name, const char *value) : key(name ? name : "") {
    const char *old = std::getenv(key.c_str());
    if (old) {
      had_old = true;
      old_value = old;
    }
    setenv(key.c_str(), value, 1);
  }

  ~ScopedEnvVar() {
    if (had_old) {
      setenv(key.c_str(), old_value.c_str(), 1);
    } else {
      unsetenv(key.c_str());
    }
  }
};

struct BackendQuality {
  double rel_residual = 1e30;
  double rel_orth = 1e30;
};

bool RunBackendQuality(const char *backend, int m, int n, BackendQuality *out,
                       std::string *error) {
  if (!backend || !out || !error) {
    return false;
  }

  auto fail = [&](const std::string &msg) {
    *error = msg;
    return false;
  };
  auto check_cuda = [&](cudaError_t status, const char *ctx) {
    if (status != cudaSuccess) {
      return fail(std::string(ctx) + ": " + cudaGetErrorString(status));
    }
    return true;
  };
  auto check_cublas = [&](cublasStatus_t status, const char *ctx) {
    if (status != CUBLAS_STATUS_SUCCESS) {
      return fail(std::string(ctx) + ": cublas status=" +
                  std::to_string(static_cast<int>(status)));
    }
    return true;
  };
  auto check_cusolver = [&](cusolverStatus_t status, const char *ctx) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
      return fail(std::string(ctx) + ": cusolver status=" +
                  std::to_string(static_cast<int>(status)));
    }
    return true;
  };

  ScopedEnvVar scoped_backend("OSLA_GEQRF_DB_PANEL_BACKEND", backend);
  ScopedEnvVar scoped_timing("OSLA_GEQRF_TIMING", "1");

  GeqrfDbQCleanup cleanup;
  float *&A = cleanup.A;
  float *&A_orig = cleanup.A_orig;
  float *&R_padded = cleanup.R_padded;
  float *&Q = cleanup.Q;
  float *&A_hat = cleanup.A_hat;
  float *&gram = cleanup.gram;
  float *&tau = cleanup.tau;
  float *&workspace = cleanup.workspace;
  int *&devInfo = cleanup.devInfo;
  cublasHandle_t &cublas_handle = cleanup.cublas_handle;

  const int lda = m;
  if (!check_cuda(cudaMalloc(&A, sizeof(float) * static_cast<size_t>(m) * n),
                  "cudaMalloc(A)") ||
      !check_cuda(cudaMalloc(&A_orig, sizeof(float) * static_cast<size_t>(m) * n),
                  "cudaMalloc(A_orig)") ||
      !check_cuda(cudaMalloc(&R_padded, sizeof(float) * static_cast<size_t>(m) * n),
                  "cudaMalloc(R_padded)") ||
      !check_cuda(cudaMalloc(&Q, sizeof(float) * static_cast<size_t>(m) * m),
                  "cudaMalloc(Q)") ||
      !check_cuda(cudaMalloc(&A_hat, sizeof(float) * static_cast<size_t>(m) * n),
                  "cudaMalloc(A_hat)") ||
      !check_cuda(cudaMalloc(&gram, sizeof(float) * static_cast<size_t>(m) * m),
                  "cudaMalloc(gram)") ||
      !check_cuda(cudaMalloc(&tau, sizeof(float) * n), "cudaMalloc(tau)") ||
      !check_cuda(cudaMalloc(&devInfo, sizeof(int)), "cudaMalloc(devInfo)")) {
    return false;
  }

  generate_random_matrix_gpu(A, m, n, lda);
  if (!check_cuda(cudaMemcpy(A_orig, A, sizeof(float) * static_cast<size_t>(m) * n,
                             cudaMemcpyDeviceToDevice),
                  "cudaMemcpy(A->A_orig)")) {
    return false;
  }

  oslaHandle_t osla_handle = {nullptr};
  auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
  if (!check_cusolver(cusolverDnCreate(&cusolver_handle), "cusolverDnCreate")) {
    return false;
  }
  cleanup.cusolver_handle = cusolver_handle;
  if (!check_cublas(cublasCreate(&cublas_handle), "cublasCreate")) {
    return false;
  }

  int64_t lwork = 0;
  if (oslaSgeqrfDb_bufferSize(osla_handle, m, n, A, lda, kNb, kB, &lwork) !=
      OSLA_STATUS_SUCCESS) {
    return fail("oslaSgeqrfDb_bufferSize failed");
  }
  if (!check_cuda(cudaMalloc(&workspace, sizeof(float) * static_cast<size_t>(lwork)),
                  "cudaMalloc(workspace)")) {
    return false;
  }

  if (oslaSgeqrfDb(osla_handle, m, n, A, lda, tau, workspace, lwork, devInfo, kNb,
                   kB) != OSLA_STATUS_SUCCESS) {
    return fail("oslaSgeqrfDb failed");
  }
  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after geqrf_db")) {
    return false;
  }

  int hostInfo = -1;
  if (!check_cuda(cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost),
                  "cudaMemcpy(devInfo)") ||
      hostInfo != 0) {
    return fail("geqrf_db devInfo != 0");
  }

  float *R = workspace;
  float *Y = R + kB * kB;
  float *W = Y + static_cast<size_t>(m) * n;
  build_r_padded(A, R_padded, m, n, lda);
  generate_explicit_q_from_wy(m, n, W, Y, Q, cublas_handle);
  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after explicit Q")) {
    return false;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float minus_one = -1.0f;

  // Backward error: ||A - Q*R|| / ||A||
  if (!check_cublas(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m,
                                &alpha, Q, lda, R_padded, lda, &beta, A_hat, lda),
                    "cublasSgemm(QR)") ||
      !check_cublas(cublasSaxpy(cublas_handle, lda * n, &minus_one, A_orig, 1, A_hat,
                                1),
                    "cublasSaxpy(A_hat-A)") ) {
    return false;
  }
  float norm_a = 0.0f;
  float norm_r = 0.0f;
  if (!check_cublas(cublasSnrm2(cublas_handle, lda * n, A_orig, 1, &norm_a),
                    "cublasSnrm2(A)") ||
      !check_cublas(cublasSnrm2(cublas_handle, lda * n, A_hat, 1, &norm_r),
                    "cublasSnrm2(residual)")) {
    return false;
  }
  out->rel_residual =
      (norm_a > 0.0f) ? static_cast<double>(norm_r / norm_a) : 0.0;

  // Orthogonality: ||Q^T Q - I||_F / sqrt(m)
  if (!check_cublas(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, m, m, m,
                                &alpha, Q, lda, Q, lda, &beta, gram, m),
                    "cublasSgemm(QtQ)")) {
    return false;
  }
  std::vector<float> h_gram(static_cast<size_t>(m) * m, 0.0f);
  if (!check_cuda(cudaMemcpy(h_gram.data(), gram,
                             sizeof(float) * static_cast<size_t>(m) * m,
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy(gram)")) {
    return false;
  }
  double diff_sq = 0.0;
  for (int col = 0; col < m; ++col) {
    for (int row = 0; row < m; ++row) {
      const double expected = (row == col) ? 1.0 : 0.0;
      const double d = static_cast<double>(h_gram[col * m + row]) - expected;
      diff_sq += d * d;
    }
  }
  out->rel_orth = std::sqrt(diff_sq) / std::sqrt(static_cast<double>(m));
  return true;
}

} // namespace

TEST(GeqrfDbTests, FactorizationResidualFloat) {
  const int m = kM;
  const int n = kN;
  const int lda = m;

  GeqrfDbCleanup cleanup;
  float *&A = cleanup.A;
  float *&A_orig = cleanup.A_orig;
  float *&B = cleanup.B;
  float *&A_hat = cleanup.A_hat;
  float *&temp = cleanup.temp;
  float *&tau = cleanup.tau;
  float *&workspace = cleanup.workspace;
  float *&cusolver_workspace = cleanup.cusolver_workspace;
  int *&devInfo = cleanup.devInfo;
  cudaEvent_t &start = cleanup.start;
  cudaEvent_t &stop = cleanup.stop;
  cublasHandle_t &cublas_handle = cleanup.cublas_handle;

  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A_orig, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&B, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A_hat, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&temp, sizeof(float) * n * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&tau, sizeof(float) * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&devInfo, sizeof(int)));

  generate_random_matrix_gpu(A, m, n, lda);
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(A_orig, A, sizeof(float) * m * n, cudaMemcpyDeviceToDevice));

  oslaHandle_t osla_handle = {nullptr};
  auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
  ASSERT_EQ(cusolverDnCreate(&cusolver_handle), CUSOLVER_STATUS_SUCCESS);
  cleanup.cusolver_handle = cusolver_handle;

  int64_t lwork = 0;
  ASSERT_EQ(oslaSgeqrfDb_bufferSize(osla_handle, m, n, A, lda, kNb, kB, &lwork),
            OSLA_STATUS_SUCCESS);
  REQUIRE_CUDA_OR_SKIP(
      cudaMalloc(&workspace, static_cast<size_t>(lwork) * sizeof(float)));

  if (!std::getenv("OSLA_GEQRF_TIMING")) {
    setenv("OSLA_GEQRF_TIMING", "1", 0);
  }

  REQUIRE_CUDA_OR_SKIP(cudaEventCreate(&start));
  REQUIRE_CUDA_OR_SKIP(cudaEventCreate(&stop));
  REQUIRE_CUDA_OR_SKIP(cudaEventRecord(start));
  oslaStatus_t status = oslaSgeqrfDb(osla_handle, m, n, A, lda, tau, workspace,
                                     lwork, devInfo, kNb, kB);
  REQUIRE_CUDA_OR_SKIP(cudaEventRecord(stop));
  REQUIRE_CUDA_OR_SKIP(cudaEventSynchronize(stop));
  float event_ms = 0.0f;
  REQUIRE_CUDA_OR_SKIP(cudaEventElapsedTime(&event_ms, start, stop));
  float total_ms = event_ms;
  oslaGeqrfTiming_t timing_snapshot = {};
  if (oslaGetLastGeqrfDbTiming(&timing_snapshot) &&
      timing_snapshot.total_ms > 0.0) {
    total_ms = static_cast<float>(timing_snapshot.total_ms);
  }
  EXPECT_EQ(status, OSLA_STATUS_SUCCESS);
  int hostInfo = 0;
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostInfo, 0);

  float *R = workspace;
  float *Y = R + kB * kB;
  float *W = Y + m * n;

  build_r_padded(A, B, m, n, lda);
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(A_hat, B, sizeof(float) * m * n, cudaMemcpyDeviceToDevice));

  ASSERT_EQ(cublasCreate(&cublas_handle), CUBLAS_STATUS_SUCCESS);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m, &alpha, Y, lda,
              B, lda, &beta, temp, n);
  const float minus_one = -1.0f;
  const float one = 1.0f;
  cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &minus_one, W,
              lda, temp, n, &one, A_hat, lda);

  float norm_of_a = 0.0f;
  cublasSnrm2(cublas_handle, lda * n, A_orig, 1, &norm_of_a);
  cublasSaxpy(cublas_handle, lda * n, &minus_one, A_orig, 1, A_hat, 1);
  float norm_of_residual = 0.0f;
  cublasSnrm2(cublas_handle, lda * n, A_hat, 1, &norm_of_residual);
  if (norm_of_a > 0.0f) {
    EXPECT_LT(norm_of_residual / norm_of_a, 1e-5f);
  }

  if (total_ms > 0.0f) {
    const double ops =
        2 * static_cast<double>(n) * static_cast<double>(n) *
        (static_cast<double>(m) - static_cast<double>(n) / 2.0);
    const double tflops = ops / (total_ms * 1.0e-3) / 1.0e12;
    std::cout << "geqrf_db tflops = " << tflops << std::endl;
  }

  // Compare cusolver performance on the same input.
  int cusolver_lwork = 0;
  ASSERT_EQ(cusolverDnSgeqrf_bufferSize(cusolver_handle, m, n, A, lda,
                                        &cusolver_lwork),
            CUSOLVER_STATUS_SUCCESS);
  cusolver_workspace = workspace;
  if (cusolver_lwork > lwork) {
    REQUIRE_CUDA_OR_SKIP(
        cudaMalloc(&cusolver_workspace, sizeof(float) * cusolver_lwork));
  }
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(B, A_orig, sizeof(float) * m * n, cudaMemcpyDeviceToDevice));
  REQUIRE_CUDA_OR_SKIP(cudaEventRecord(start));
  cusolverStatus_t cusolver_status = cusolverDnSgeqrf(
      cusolver_handle, m, n, B, lda, tau, cusolver_workspace, cusolver_lwork,
      devInfo);
  REQUIRE_CUDA_OR_SKIP(cudaEventRecord(stop));
  REQUIRE_CUDA_OR_SKIP(cudaEventSynchronize(stop));
  float cusolver_elapsed_ms = 0.0f;
  REQUIRE_CUDA_OR_SKIP(
      cudaEventElapsedTime(&cusolver_elapsed_ms, start, stop));
  EXPECT_EQ(cusolver_status, CUSOLVER_STATUS_SUCCESS);
  if (cusolver_elapsed_ms > 0.0f) {
    const double ops =
        2.0 * static_cast<double>(n) * static_cast<double>(n) *
        (static_cast<double>(m) - static_cast<double>(n) / 2.0);
    const double tflops = ops / (cusolver_elapsed_ms * 1.0e-3) / 1.0e12;
    std::cout << "cusolver tflops = " << tflops << std::endl;
  }
}

TEST(GeqrfDbTests, GenerateQFromWyFloat) {
  const int m = kQTestM;
  const int n = kQTestN;
  const int lda = m;

  ASSERT_EQ(n % kNb, 0);
  ASSERT_EQ(kNb % kB, 0);

  GeqrfDbQCleanup cleanup;
  float *&A = cleanup.A;
  float *&A_orig = cleanup.A_orig;
  float *&R_padded = cleanup.R_padded;
  float *&Q = cleanup.Q;
  float *&A_hat = cleanup.A_hat;
  float *&gram = cleanup.gram;
  float *&tau = cleanup.tau;
  float *&workspace = cleanup.workspace;
  int *&devInfo = cleanup.devInfo;
  cublasHandle_t &cublas_handle = cleanup.cublas_handle;

  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A_orig, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&R_padded, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&Q, sizeof(float) * m * m));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&A_hat, sizeof(float) * m * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&gram, sizeof(float) * n * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&tau, sizeof(float) * n));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&devInfo, sizeof(int)));

  generate_random_matrix_gpu(A, m, n, lda);
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(A_orig, A, sizeof(float) * m * n, cudaMemcpyDeviceToDevice));

  oslaHandle_t osla_handle = {nullptr};
  auto &cusolver_handle = oslaUnwrapHandle(osla_handle);
  ASSERT_EQ(cusolverDnCreate(&cusolver_handle), CUSOLVER_STATUS_SUCCESS);
  cleanup.cusolver_handle = cusolver_handle;
  ASSERT_EQ(cublasCreate(&cublas_handle), CUBLAS_STATUS_SUCCESS);

  int64_t lwork = 0;
  ASSERT_EQ(oslaSgeqrfDb_bufferSize(osla_handle, m, n, A, lda, kNb, kB, &lwork),
            OSLA_STATUS_SUCCESS);
  REQUIRE_CUDA_OR_SKIP(
      cudaMalloc(&workspace, static_cast<size_t>(lwork) * sizeof(float)));

  oslaStatus_t status = oslaSgeqrfDb(osla_handle, m, n, A, lda, tau, workspace,
                                     lwork, devInfo, kNb, kB);
  EXPECT_EQ(status, OSLA_STATUS_SUCCESS);
  int hostInfo = 0;
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(&hostInfo, devInfo, sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT_EQ(hostInfo, 0);

  float *R = workspace;
  float *Y = R + kB * kB;
  float *W = Y + m * n;
  build_r_padded(A, R_padded, m, n, lda);

  generate_explicit_q_from_wy(m, n, W, Y, Q, cublas_handle);
  REQUIRE_CUDA_OR_SKIP(cudaDeviceSynchronize());

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float minus_one = -1.0f;

  // A_hat = Q * R
  ASSERT_EQ(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n,
                        &alpha, Q, lda, R_padded, lda, &beta, A_hat, lda),
            CUBLAS_STATUS_SUCCESS);
  float norm_of_a = 0.0f;
  ASSERT_EQ(cublasSnrm2(cublas_handle, lda * n, A_orig, 1, &norm_of_a),
            CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSaxpy(cublas_handle, lda * n, &minus_one, A_orig, 1, A_hat, 1),
            CUBLAS_STATUS_SUCCESS);
  float norm_of_residual = 0.0f;
  ASSERT_EQ(cublasSnrm2(cublas_handle, lda * n, A_hat, 1, &norm_of_residual),
            CUBLAS_STATUS_SUCCESS);
  if (norm_of_a > 0.0f) {
    EXPECT_LT(norm_of_residual / norm_of_a, 2e-4f);
  }

  // Orthogonality: Q^T * Q ~= I
  ASSERT_EQ(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m,
                        &alpha, Q, lda, Q, lda, &beta, gram, n),
            CUBLAS_STATUS_SUCCESS);
  std::vector<float> h_gram(static_cast<size_t>(n) * n, 0.0f);
  REQUIRE_CUDA_OR_SKIP(cudaMemcpy(h_gram.data(), gram, sizeof(float) * n * n,
                                  cudaMemcpyDeviceToHost));

  double diff_sq = 0.0;
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      const float expected = (row == col) ? 1.0f : 0.0f;
      const double d = static_cast<double>(h_gram[col * n + row]) - expected;
      diff_sq += d * d;
    }
  }
  const double rel_orth_err = std::sqrt(diff_sq) / std::sqrt(static_cast<double>(n));
  EXPECT_LT(rel_orth_err, 2e-2);
}

TEST(GeqrfDbTests, PanelBackendConsistencyFloat) {
  int device_count = 0;
  cudaError_t st = cudaGetDeviceCount(&device_count);
  if (st != cudaSuccess || device_count <= 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  BackendQuality tsqr_quality;
  BackendQuality cusolver_quality;
  std::string err;
  ASSERT_TRUE(RunBackendQuality("tsqr", kBackendCmpM, kBackendCmpN, &tsqr_quality, &err))
      << err;
  ASSERT_TRUE(
      RunBackendQuality("cusolver", kBackendCmpM, kBackendCmpN, &cusolver_quality, &err))
      << err;

  // Each backend should produce a numerically valid factorization.
  EXPECT_LT(tsqr_quality.rel_residual, 5e-4);
  EXPECT_LT(cusolver_quality.rel_residual, 5e-4);
  EXPECT_LT(tsqr_quality.rel_orth, 5e-2);
  EXPECT_LT(cusolver_quality.rel_orth, 5e-2);

  // Backend outputs need not be bitwise equal, but error magnitudes should be similar.
  const double res_min =
      std::min(tsqr_quality.rel_residual, cusolver_quality.rel_residual);
  const double res_max =
      std::max(tsqr_quality.rel_residual, cusolver_quality.rel_residual);
  const double orth_min = std::min(tsqr_quality.rel_orth, cusolver_quality.rel_orth);
  const double orth_max = std::max(tsqr_quality.rel_orth, cusolver_quality.rel_orth);
  if (res_min > 0.0) {
    EXPECT_LT(res_max / res_min, 8.0);
  }
  if (orth_min > 0.0) {
    EXPECT_LT(orth_max / orth_min, 8.0);
  }
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
