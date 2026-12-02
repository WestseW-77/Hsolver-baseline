#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <vector>

#include "osla.h"
#include "wy.h"

namespace {

#define REQUIRE_CUDA_OR_SKIP(call)                                       \
  do {                                                                   \
    cudaError_t status = (call);                                         \
    if (status != cudaSuccess) {                                         \
      GTEST_SKIP() << #call << ": " << cudaGetErrorString(status);       \
      return;                                                            \
    }                                                                    \
  } while (0)

struct WyCleanup {
  float *d_Q = nullptr;
  float *d_W = nullptr;
  float *d_Y = nullptr;
  float *d_U = nullptr;

  ~WyCleanup() {
    if (d_U) {
      cudaFree(d_U);
    }
    if (d_Y) {
      cudaFree(d_Y);
    }
    if (d_W) {
      cudaFree(d_W);
    }
    if (d_Q) {
      cudaFree(d_Q);
    }
  }
};

double FroNorm(const float *a, int lda, int row_offset, int rows, int cols) {
  double sum = 0.0;
  for (int col = 0; col < cols; ++col) {
    const float *col_ptr = a + col * lda + row_offset;
    for (int row = 0; row < rows; ++row) {
      double val = static_cast<double>(col_ptr[row]);
      sum += val * val;
    }
  }
  return std::sqrt(sum);
}

double FroNormDiff(const float *a, int lda, int row_offset_a, const float *b,
                   int ldb, int row_offset_b, int rows, int cols) {
  double sum = 0.0;
  for (int col = 0; col < cols; ++col) {
    const float *col_a = a + col * lda + row_offset_a;
    const float *col_b = b + col * ldb + row_offset_b;
    for (int row = 0; row < rows; ++row) {
      double diff = static_cast<double>(col_a[row]) -
                    static_cast<double>(col_b[row]);
      sum += diff * diff;
    }
  }
  return std::sqrt(sum);
}

void BuildWyProduct(const float *W, int ldw, const float *Y, int ldy, int m,
                    int n, std::vector<float> &out) {
  out.assign(static_cast<size_t>(m) * n, 0.0f);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      double sum = 0.0;
      for (int k = 0; k < n; ++k) {
        sum += static_cast<double>(W[k * ldw + row]) *
               static_cast<double>(Y[k * ldy + col]);
      }
      out[col * m + row] = static_cast<float>(sum);
    }
  }
}

int GetEnvInt(const char *name, int fallback) {
  const char *value = std::getenv(name);
  if (!value) {
    return fallback;
  }
  const int parsed = std::atoi(value);
  return parsed > 0 ? parsed : fallback;
}

} // namespace

TEST(WyTests, ReconstructWyKernel) {
  constexpr int m = 32768;
  constexpr int n = 32;
  constexpr int lda = m;
  constexpr int ldw = m;
  constexpr int ldy = m;
  constexpr double kTol = 5e-3;

  std::vector<float> h_Q(lda * n, 0.0f);
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      h_Q[col * lda + row] = dist(rng);
    }
    h_Q[col * lda + col] = 0.2f;
  }

  std::vector<float> h_A_ref(lda * n, 0.0f);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      float val_i = (row == col) ? 1.0f : 0.0f;
      h_A_ref[col * lda + row] = val_i - h_Q[col * lda + row];
    }
  }

  WyCleanup cleanup;
  const size_t q_bytes = static_cast<size_t>(lda) * n * sizeof(float);
  const size_t u_bytes = static_cast<size_t>(n) * n * sizeof(float);
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&cleanup.d_Q, q_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&cleanup.d_W, q_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&cleanup.d_Y, q_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&cleanup.d_U, u_bytes));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(cleanup.d_Q, h_Q.data(), q_bytes, cudaMemcpyHostToDevice));

  ReconstructWYKernel(cleanup.d_Q, lda, cleanup.d_W, ldw, cleanup.d_Y, ldy,
                      cleanup.d_U, m, n);
  REQUIRE_CUDA_OR_SKIP(cudaDeviceSynchronize());
  REQUIRE_CUDA_OR_SKIP(cudaGetLastError());

  std::vector<float> h_A(lda * n, 0.0f);
  std::vector<float> h_W(lda * n, 0.0f);
  std::vector<float> h_Y(lda * n, 0.0f);
  std::vector<float> h_U(n * n, 0.0f);
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_A.data(), cleanup.d_Q, q_bytes, cudaMemcpyDeviceToHost));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_W.data(), cleanup.d_W, q_bytes, cudaMemcpyDeviceToHost));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_Y.data(), cleanup.d_Y, q_bytes, cudaMemcpyDeviceToHost));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_U.data(), cleanup.d_U, u_bytes, cudaMemcpyDeviceToHost));

  const double norm_a = FroNorm(h_A_ref.data(), lda, 0, m, n);
  const double diff_a =
      FroNormDiff(h_A_ref.data(), lda, 0, h_A.data(), lda, 0, m, n);
  EXPECT_LT(diff_a / std::max(norm_a, 1e-12), kTol);

  std::vector<float> A1_est(n * n, 0.0f);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < n; ++row) {
      double sum = 0.0;
      for (int k = 0; k < n; ++k) {
        sum += static_cast<double>(h_Y[k * ldy + row]) *
               static_cast<double>(h_U[col * n + k]);
      }
      A1_est[col * n + row] = static_cast<float>(sum);
    }
  }

  const double norm_a1 = FroNorm(h_A_ref.data(), lda, 0, n, n);
  const double diff_a1 =
      FroNormDiff(h_A_ref.data(), lda, 0, A1_est.data(), n, 0, n, n);
  EXPECT_LT(diff_a1 / std::max(norm_a1, 1e-12), kTol);

  const int rows2 = m - n;
  std::vector<float> A2_est(rows2 * n, 0.0f);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < rows2; ++row) {
      int actual_row = row + n;
      double sum = 0.0;
      for (int k = 0; k < n; ++k) {
        sum += static_cast<double>(h_Y[k * ldy + actual_row]) *
               static_cast<double>(h_U[col * n + k]);
      }
      A2_est[col * rows2 + row] = static_cast<float>(sum);
    }
  }

  const double norm_a2 = FroNorm(h_A_ref.data(), lda, n, rows2, n);
  const double diff_a2 =
      FroNormDiff(h_A_ref.data(), lda, n, A2_est.data(), rows2, 0, rows2, n);
  EXPECT_LT(diff_a2 / std::max(norm_a2, 1e-12), kTol);

  std::vector<float> A_est;
  BuildWyProduct(h_W.data(), ldw, h_Y.data(), ldy, m, n, A_est);

  const double diff_wy =
      FroNormDiff(h_A_ref.data(), lda, 0, A_est.data(), lda, 0, m, n);
  EXPECT_LT(diff_wy / std::max(norm_a, 1e-12), kTol);

  for (int col = 0; col < n; ++col) {
    EXPECT_NEAR(h_Y[col * ldy + col], 1.0f, 1e-3f);
    for (int row = 0; row < col; ++row) {
      EXPECT_NEAR(h_Y[col * ldy + row], 0.0f, 1e-3f);
    }
    for (int row = col + 1; row < n; ++row) {
      EXPECT_NEAR(h_U[col * n + row], 0.0f, 1e-3f);
    }
  }

  WyCleanup fused;
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&fused.d_Q, q_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&fused.d_W, q_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&fused.d_Y, q_bytes));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(fused.d_Q, h_Q.data(), q_bytes, cudaMemcpyHostToDevice));

  oslaLaunchGenerateWyFloat(m, n, fused.d_Q, lda, fused.d_Y, ldy, fused.d_W,
                            ldw, nullptr);
  REQUIRE_CUDA_OR_SKIP(cudaDeviceSynchronize());
  REQUIRE_CUDA_OR_SKIP(cudaGetLastError());

  std::vector<float> h_W_gen(lda * n, 0.0f);
  std::vector<float> h_Y_gen(lda * n, 0.0f);
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_W_gen.data(), fused.d_W, q_bytes, cudaMemcpyDeviceToHost));
  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(h_Y_gen.data(), fused.d_Y, q_bytes, cudaMemcpyDeviceToHost));

  std::vector<float> A_gen;
  BuildWyProduct(h_W_gen.data(), ldw, h_Y_gen.data(), ldy, m, n, A_gen);
  const double diff_gen =
      FroNormDiff(h_A_ref.data(), lda, 0, A_gen.data(), lda, 0, m, n);
  EXPECT_LT(diff_gen / std::max(norm_a, 1e-12), kTol);

  if (!std::getenv("OSLA_WY_BENCH")) {
    return;
  }

  const int perf_m = 4096;
  const int perf_n = 32;
  const int perf_lda = perf_m;
  const int perf_iters = GetEnvInt("OSLA_WY_BENCH_ITERS", 50);
  const size_t perf_bytes =
      static_cast<size_t>(perf_lda) * perf_n * sizeof(float);

  std::vector<float> h_perf_q(perf_lda * perf_n, 0.0f);
  for (int col = 0; col < perf_n; ++col) {
    for (int row = 0; row < perf_m; ++row) {
      h_perf_q[col * perf_lda + row] = dist(rng);
    }
    h_perf_q[col * perf_lda + col] = 0.2f;
  }

  WyCleanup perf_reconstruct;
  WyCleanup perf_fused;
  float *d_seed = nullptr;
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&d_seed, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_reconstruct.d_Q, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_reconstruct.d_W, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_reconstruct.d_Y, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(
      cudaMalloc(&perf_reconstruct.d_U,
                 static_cast<size_t>(perf_n) * perf_n * sizeof(float)));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_fused.d_Q, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_fused.d_W, perf_bytes));
  REQUIRE_CUDA_OR_SKIP(cudaMalloc(&perf_fused.d_Y, perf_bytes));

  REQUIRE_CUDA_OR_SKIP(
      cudaMemcpy(d_seed, h_perf_q.data(), perf_bytes,
                 cudaMemcpyHostToDevice));

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  REQUIRE_CUDA_OR_SKIP(cudaEventCreate(&start));
  REQUIRE_CUDA_OR_SKIP(cudaEventCreate(&stop));

  for (int i = 0; i < 5; ++i) {
    REQUIRE_CUDA_OR_SKIP(cudaMemcpyAsync(perf_reconstruct.d_Q, d_seed,
                                         perf_bytes,
                                         cudaMemcpyDeviceToDevice));
    ReconstructWYKernel(perf_reconstruct.d_Q, perf_lda, perf_reconstruct.d_W,
                        perf_lda, perf_reconstruct.d_Y, perf_lda,
                        perf_reconstruct.d_U, perf_m, perf_n);
  }
  REQUIRE_CUDA_OR_SKIP(cudaDeviceSynchronize());

  float recon_ms = 0.0f;
  for (int i = 0; i < perf_iters; ++i) {
    REQUIRE_CUDA_OR_SKIP(cudaMemcpyAsync(perf_reconstruct.d_Q, d_seed,
                                         perf_bytes,
                                         cudaMemcpyDeviceToDevice));
    REQUIRE_CUDA_OR_SKIP(cudaEventRecord(start));
    ReconstructWYKernel(perf_reconstruct.d_Q, perf_lda, perf_reconstruct.d_W,
                        perf_lda, perf_reconstruct.d_Y, perf_lda,
                        perf_reconstruct.d_U, perf_m, perf_n);
    REQUIRE_CUDA_OR_SKIP(cudaEventRecord(stop));
    REQUIRE_CUDA_OR_SKIP(cudaEventSynchronize(stop));
    float ms = 0.0f;
    REQUIRE_CUDA_OR_SKIP(cudaEventElapsedTime(&ms, start, stop));
    recon_ms += ms;
  }

  float fused_ms = 0.0f;
  for (int i = 0; i < 5; ++i) {
    REQUIRE_CUDA_OR_SKIP(cudaMemcpyAsync(perf_fused.d_Q, d_seed, perf_bytes,
                                         cudaMemcpyDeviceToDevice));
    oslaLaunchGenerateWyFloat(perf_m, perf_n, perf_fused.d_Q, perf_lda,
                              perf_fused.d_Y, perf_lda, perf_fused.d_W,
                              perf_lda, nullptr);
  }
  REQUIRE_CUDA_OR_SKIP(cudaDeviceSynchronize());

  for (int i = 0; i < perf_iters; ++i) {
    REQUIRE_CUDA_OR_SKIP(cudaMemcpyAsync(perf_fused.d_Q, d_seed, perf_bytes,
                                         cudaMemcpyDeviceToDevice));
    REQUIRE_CUDA_OR_SKIP(cudaEventRecord(start));
    oslaLaunchGenerateWyFloat(perf_m, perf_n, perf_fused.d_Q, perf_lda,
                              perf_fused.d_Y, perf_lda, perf_fused.d_W,
                              perf_lda, nullptr);
    REQUIRE_CUDA_OR_SKIP(cudaEventRecord(stop));
    REQUIRE_CUDA_OR_SKIP(cudaEventSynchronize(stop));
    float ms = 0.0f;
    REQUIRE_CUDA_OR_SKIP(cudaEventElapsedTime(&ms, start, stop));
    fused_ms += ms;
  }

  std::cout << "wy_reconstruct_ms=" << (recon_ms / perf_iters)
            << " wy_generate_ms=" << (fused_ms / perf_iters) << std::endl;

  cudaEventDestroy(stop);
  cudaEventDestroy(start);
  cudaFree(d_seed);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
