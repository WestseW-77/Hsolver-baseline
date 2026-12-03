#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>

#include "internal/osla_internal.h"
#include "osla.h"

namespace {

constexpr int kDefaultM = 16384;
constexpr int kDefaultN = 16384;
constexpr int kDefaultNb = 1024;
constexpr int kDefaultB = 32;
constexpr int kDefaultIters = 10;
constexpr int kDefaultWarmup = 2;

enum class PanelBackend {
  kTsqr,
  kCusolver,
};

struct Options {
  int m = kDefaultM;
  int n = kDefaultN;
  int nb = kDefaultNb;
  int b = kDefaultB;
  int iters = kDefaultIters;
  int warmup = kDefaultWarmup;
  bool with_q = false;
  bool stage_timing = true;
  bool run_cusolver_reference = true;
  PanelBackend panel_backend = PanelBackend::kTsqr;
};

[[noreturn]] void Fail(const std::string &msg) {
  std::cerr << "Error: " << msg << std::endl;
  std::exit(1);
}

void CheckCuda(cudaError_t status, const char *ctx) {
  if (status != cudaSuccess) {
    Fail(std::string(ctx) + ": " + cudaGetErrorString(status));
  }
}

void CheckCublas(cublasStatus_t status, const char *ctx) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    Fail(std::string(ctx) + ": cublas status=" + std::to_string((int)status));
  }
}

void CheckCusolver(cusolverStatus_t status, const char *ctx) {
  if (status != CUSOLVER_STATUS_SUCCESS) {
    Fail(std::string(ctx) + ": cusolver status=" + std::to_string((int)status));
  }
}

double QrFlops(int m, int n) {
  const double md = static_cast<double>(m);
  const double nd = static_cast<double>(n);
  return 2.0 * md * nd * nd - (2.0 / 3.0) * nd * nd * nd;
}

double FlopsToTflops(double flops, float ms) {
  if (ms <= 0.0f) {
    return 0.0;
  }
  return flops / (static_cast<double>(ms) * 1e-3) / 1e12;
}

float TimeMs(const std::function<void()> &setup, const std::function<void()> &fn,
             int iters) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

  float total_ms = 0.0f;
  for (int i = 0; i < iters; ++i) {
    setup();
    CheckCuda(cudaEventRecord(start), "cudaEventRecord(start)");
    fn();
    CheckCuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    float ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
    total_ms += ms;
  }

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  return total_ms / static_cast<float>(iters);
}

template <typename T>
__global__ void SetIdentityKernel(int m, int n, T *A, int lda) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < m && col < n) {
    const size_t offset = static_cast<size_t>(row) +
                          static_cast<size_t>(col) * static_cast<size_t>(lda);
    A[offset] = (row == col) ? static_cast<T>(1) : static_cast<T>(0);
  }
}

void GenerateExplicitQFromWY(int m, int n, int nb, const float *W, const float *Y,
                             float *Q, float *work, size_t work_elems,
                             cublasHandle_t cublas_handle) {
  const dim3 block(16, 16);
  const dim3 grid((m + block.x - 1) / block.x, (n + block.y - 1) / block.y);
  SetIdentityKernel<float><<<grid, block>>>(m, n, Q, m);
  CheckCuda(cudaGetLastError(), "SetIdentityKernel");

  const float alpha = 1.0f;
  const float beta0 = 0.0f;
  const float minus_alpha = -1.0f;
  const int num_blocks = (n + nb - 1) / nb;
  for (int k = num_blocks - 1; k >= 0; --k) {
    const int start = k * nb;
    const int kb = std::min(nb, n - start);
    const int m_sub = m - start;
    const int cols_sub = n - start;
    const size_t need = static_cast<size_t>(kb) * static_cast<size_t>(cols_sub);
    if (need > work_elems) {
      Fail("GenerateExplicitQFromWY: work buffer too small");
    }

    const size_t diagonal_offset =
        static_cast<size_t>(start) +
        static_cast<size_t>(start) * static_cast<size_t>(m);
    const float *W_k = W + diagonal_offset;
    const float *Y_k = Y + diagonal_offset;
    float *Q_k = Q + diagonal_offset;

    CheckCublas(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, kb, cols_sub,
                            m_sub, &alpha, Y_k, m, Q_k, m, &beta0, work, kb),
                "Q work = Y^T * Q");
    CheckCublas(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m_sub, cols_sub,
                            kb, &minus_alpha, W_k, m, work, kb, &alpha, Q_k, m),
                "Q = Q - W * work");
  }
}

bool ParseBool(const char *s, bool *out) {
  if (!s || !out) {
    return false;
  }
  if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 ||
      std::strcmp(s, "on") == 0 || std::strcmp(s, "yes") == 0) {
    *out = true;
    return true;
  }
  if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
      std::strcmp(s, "off") == 0 || std::strcmp(s, "no") == 0) {
    *out = false;
    return true;
  }
  return false;
}

PanelBackend ParsePanelBackend(const char *s) {
  if (std::strcmp(s, "tsqr") == 0) {
    return PanelBackend::kTsqr;
  }
  if (std::strcmp(s, "cusolver") == 0) {
    return PanelBackend::kCusolver;
  }
  Fail(std::string("invalid --panel-backend: ") + s + " (expected tsqr|cusolver)");
}

void PrintUsage(const char *prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --m <int>               rows (default " << kDefaultM << ")\n"
            << "  --n <int>               cols (default " << kDefaultN << ")\n"
            << "  --nb <int>              block size (default " << kDefaultNb << ")\n"
            << "  --b <int>               panel width (default " << kDefaultB << ")\n"
            << "  --iters <int>           timed iterations (default " << kDefaultIters
            << ")\n"
            << "  --warmup <int>          warmup iterations (default "
            << kDefaultWarmup << ")\n"
            << "  --with-q                benchmark explicit Q generation\n"
            << "  --no-q                  benchmark factorization only\n"
            << "  --panel-backend <tsqr|cusolver>  panel factorization backend in geqrf_db\n"
            << "  --only-osla             skip the separate cuSOLVER reference benchmark\n"
            << "  --stage-timing          keep stage timing on (default)\n"
            << "  --no-stage-timing       accepted but ignored for tsqr stage benchmark\n"
            << "  (runs both OSLA and cuSOLVER unless --only-osla is used)\n";
}

Options ParseArgs(int argc, char **argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
      opts.m = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
      opts.n = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--nb") == 0 && i + 1 < argc) {
      opts.nb = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--b") == 0 && i + 1 < argc) {
      opts.b = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      opts.iters = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      opts.warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--with-q") == 0) {
      opts.with_q = true;
    } else if (std::strcmp(argv[i], "--no-q") == 0) {
      opts.with_q = false;
    } else if (std::strcmp(argv[i], "--panel-backend") == 0 && i + 1 < argc) {
      opts.panel_backend = ParsePanelBackend(argv[++i]);
    } else if (std::strcmp(argv[i], "--only-osla") == 0) {
      opts.run_cusolver_reference = false;
    } else if (std::strcmp(argv[i], "--stage-timing") == 0) {
      opts.stage_timing = true;
    } else if (std::strcmp(argv[i], "--no-stage-timing") == 0) {
      opts.stage_timing = false;
    } else if (std::strcmp(argv[i], "--help") == 0 ||
               std::strcmp(argv[i], "-h") == 0) {
      PrintUsage(argv[0]);
      std::exit(0);
    } else if (std::strcmp(argv[i], "--with-q-bool") == 0 && i + 1 < argc) {
      bool parsed = opts.with_q;
      if (!ParseBool(argv[i + 1], &parsed)) {
        Fail(std::string("invalid bool for --with-q-bool: ") + argv[i + 1]);
      }
      opts.with_q = parsed;
      ++i;
    } else {
      Fail(std::string("unknown arg: ") + argv[i]);
    }
  }
  return opts;
}

void BenchTsqrPath(const Options &opts, cublasHandle_t cublas_handle,
                   cusolverDnHandle_t cusolver_handle) {
  const int m = opts.m;
  const int n = opts.n;
  const int lda = m;
  const double qr_flops = QrFlops(m, n);
  const char *panel_tag =
      (opts.panel_backend == PanelBackend::kTsqr) ? "tsqr" : "cusolver";

  float *d_A = nullptr;
  float *d_tau = nullptr;
  float *d_workspace = nullptr;
  float *d_q_work = nullptr;
  int *d_info = nullptr;
  int64_t lwork = 0;

  CheckCuda(cudaMalloc(&d_A, sizeof(float) * static_cast<size_t>(m) * n),
            "cudaMalloc(d_A)");
  CheckCuda(cudaMalloc(&d_tau, sizeof(float) * n), "cudaMalloc(d_tau)");
  CheckCuda(cudaMalloc(&d_info, sizeof(int)), "cudaMalloc(d_info)");

  oslaHandle_t osla_handle = {cusolver_handle};
  oslaStatus_t lwork_status =
      oslaSgeqrfDb_bufferSize(osla_handle, m, n, d_A, lda, opts.nb, opts.b, &lwork);
  if (lwork_status != OSLA_STATUS_SUCCESS) {
    Fail("oslaSgeqrfDb_bufferSize failed");
  }
  CheckCuda(cudaMalloc(&d_workspace, static_cast<size_t>(lwork) * sizeof(float)),
            "cudaMalloc(d_workspace)");

  size_t q_work_elems = 0;
  if (opts.with_q) {
    q_work_elems = static_cast<size_t>(opts.nb) * static_cast<size_t>(n);
    CheckCuda(cudaMalloc(&d_q_work, sizeof(float) * q_work_elems),
              "cudaMalloc(d_q_work)");
  }

  auto setup = [&]() {
    // Recreate the same seeded input directly in d_A. This keeps input
    // generation outside the measured QR stages without retaining a second
    // full-size matrix on the GPU.
    generate_random_matrix_gpu(d_A, m, n, lda);
  };
  auto geqrf_fn = [&]() {
    oslaStatus_t status = oslaSgeqrfDb(osla_handle, m, n, d_A, lda, d_tau, d_workspace,
                                       lwork, d_info, opts.nb, opts.b);
    if (status != OSLA_STATUS_SUCCESS) {
      Fail("oslaSgeqrfDb failed");
    }
  };

  for (int i = 0; i < opts.warmup; ++i) {
    setup();
    geqrf_fn();
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup geqrf_db)");
  }

  double tsqr_ms_sum = 0.0;
  double wy_ms_sum = 0.0;
  double update_ms_sum = 0.0;
  double total_ms_sum = 0.0;
  for (int i = 0; i < opts.iters; ++i) {
    setup();
    geqrf_fn();
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(geqrf_db)");
    oslaGeqrfTiming_t timing = {};
    if (!oslaGetLastGeqrfDbTiming(&timing)) {
      Fail("missing geqrf_db stage timing (OSLA_GEQRF_TIMING not enabled)");
    }
    tsqr_ms_sum += timing.tsqr_ms;
    wy_ms_sum += timing.wy_ms;
    update_ms_sum += timing.update_ms;
    total_ms_sum += timing.total_ms;
  }

  const double avg_tsqr_ms = tsqr_ms_sum / opts.iters;
  const double avg_wy_ms = wy_ms_sum / opts.iters;
  const double avg_update_ms = update_ms_sum / opts.iters;
  const double avg_total_ms = total_ms_sum / opts.iters;
  const double stage_tflops = FlopsToTflops(qr_flops, static_cast<float>(avg_total_ms));
  std::cout << "[geqrf_db panel=" << panel_tag << "] stage: total=" << avg_total_ms
            << " ms, " << stage_tflops << " TFLOPS | tsqr=" << avg_tsqr_ms
            << " wy=" << avg_wy_ms << " update=" << avg_update_ms << std::endl;

  if (opts.with_q) {
    // Q-only timing on a fixed WY snapshot (exclude refactorization).
    setup();
    geqrf_fn();
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(precompute wy)");

    auto q_only_fn = [&]() {
      float *R = d_workspace;
      float *Y = R + opts.b * opts.b;
      float *W = Y + static_cast<size_t>(m) * n;
      // The factorized A is no longer needed after W/Y have been produced, so
      // reuse its storage for explicit Q instead of allocating another m*n
      // buffer.
      GenerateExplicitQFromWY(m, n, opts.nb, W, Y, d_A, d_q_work, q_work_elems,
                              cublas_handle);
      CheckCuda(cudaGetLastError(), "GenerateExplicitQFromWY");
    };

    for (int i = 0; i < opts.warmup; ++i) {
      q_only_fn();
      CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(q warmup)");
    }
    const float q_only_ms = TimeMs([]() {}, q_only_fn, opts.iters);
    const double q_only_tflops = FlopsToTflops(qr_flops, q_only_ms);
    std::cout << "[geqrf_db panel=" << panel_tag << "] explicit_q_only: " << q_only_ms
              << " ms, " << q_only_tflops << " TFLOPS" << std::endl;

    const double combined_ms = avg_total_ms + static_cast<double>(q_only_ms);
    const double combined_tflops =
        FlopsToTflops(2.0 * qr_flops, static_cast<float>(combined_ms));
    std::cout << "[geqrf_db panel=" << panel_tag
              << "] stage+explicit_q_only: " << combined_ms << " ms, "
              << combined_tflops << " TFLOPS (normalized)" << std::endl;
  }

  if (d_q_work) {
    CheckCuda(cudaFree(d_q_work), "cudaFree(d_q_work)");
  }
  CheckCuda(cudaFree(d_workspace), "cudaFree(d_workspace)");
  CheckCuda(cudaFree(d_info), "cudaFree(d_info)");
  CheckCuda(cudaFree(d_tau), "cudaFree(d_tau)");
  CheckCuda(cudaFree(d_A), "cudaFree(d_A)");
}

void BenchCusolverPath(const Options &opts, cusolverDnHandle_t cusolver_handle) {
  const int m = opts.m;
  const int n = opts.n;
  const int lda = m;
  const double qr_flops = QrFlops(m, n);

  float *d_A0 = nullptr;
  float *d_A = nullptr;
  float *d_reflectors = nullptr;
  float *d_tau = nullptr;
  float *d_work = nullptr;
  int *d_info = nullptr;

  CheckCuda(cudaMalloc(&d_A0, sizeof(float) * static_cast<size_t>(m) * n),
            "cudaMalloc(d_A0)");
  CheckCuda(cudaMalloc(&d_A, sizeof(float) * static_cast<size_t>(m) * n),
            "cudaMalloc(d_A)");
  CheckCuda(cudaMalloc(&d_reflectors, sizeof(float) * static_cast<size_t>(m) * n),
            "cudaMalloc(d_reflectors)");
  CheckCuda(cudaMalloc(&d_tau, sizeof(float) * n), "cudaMalloc(d_tau)");
  CheckCuda(cudaMalloc(&d_info, sizeof(int)), "cudaMalloc(d_info)");

  generate_random_matrix_gpu(d_A0, m, n, lda);

  int lwork_geqrf = 0;
  int lwork_orgqr = 0;
  CheckCusolver(cusolverDnSgeqrf_bufferSize(cusolver_handle, m, n, d_A, lda,
                                            &lwork_geqrf),
                "cusolverDnSgeqrf_bufferSize");
  if (opts.with_q) {
    CheckCusolver(cusolverDnSorgqr_bufferSize(cusolver_handle, m, n, n, d_A, lda, d_tau,
                                              &lwork_orgqr),
                  "cusolverDnSorgqr_bufferSize");
  }
  const int lwork = std::max(lwork_geqrf, lwork_orgqr);
  CheckCuda(cudaMalloc(&d_work, sizeof(float) * static_cast<size_t>(lwork)),
            "cudaMalloc(d_work)");

  auto setup = [&]() {
    CheckCuda(cudaMemcpy(d_A, d_A0, sizeof(float) * static_cast<size_t>(m) * n,
                         cudaMemcpyDeviceToDevice),
              "cudaMemcpy(A0->A)");
  };
  auto geqrf_fn = [&]() {
    CheckCusolver(cusolverDnSgeqrf(cusolver_handle, m, n, d_A, lda, d_tau, d_work, lwork,
                                   d_info),
                  "cusolverDnSgeqrf");
  };

  for (int i = 0; i < opts.warmup; ++i) {
    setup();
    geqrf_fn();
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup geqrf)");
  }

  const float geqrf_ms = TimeMs(setup, geqrf_fn, opts.iters);
  const double geqrf_tflops = FlopsToTflops(qr_flops, geqrf_ms);
  std::cout << "[cusolver] geqrf: " << geqrf_ms << " ms, " << geqrf_tflops
            << " TFLOPS" << std::endl;

  if (opts.with_q) {
    setup();
    geqrf_fn();
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(precompute reflectors)");
    CheckCuda(cudaMemcpy(d_reflectors, d_A, sizeof(float) * static_cast<size_t>(m) * n,
                         cudaMemcpyDeviceToDevice),
              "cudaMemcpy(A->reflectors)");

    auto orgqr_setup = [&]() {
      CheckCuda(cudaMemcpy(d_A, d_reflectors, sizeof(float) * static_cast<size_t>(m) * n,
                           cudaMemcpyDeviceToDevice),
                "cudaMemcpy(reflectors->A)");
    };
    auto orgqr_fn = [&]() {
      CheckCusolver(cusolverDnSorgqr(cusolver_handle, m, n, n, d_A, lda, d_tau, d_work, lwork,
                                     d_info),
                    "cusolverDnSorgqr");
    };

    for (int i = 0; i < opts.warmup; ++i) {
      orgqr_setup();
      orgqr_fn();
      CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup orgqr)");
    }

    const float orgqr_only_ms = TimeMs(orgqr_setup, orgqr_fn, opts.iters);
    const double orgqr_only_tflops = FlopsToTflops(qr_flops, orgqr_only_ms);
    std::cout << "[cusolver] orgqr_only: " << orgqr_only_ms << " ms, " << orgqr_only_tflops
              << " TFLOPS" << std::endl;

    const double combined_ms = geqrf_ms + orgqr_only_ms;
    const double combined_tflops =
        FlopsToTflops(2.0 * qr_flops, static_cast<float>(combined_ms));
    std::cout << "[cusolver] geqrf+orgqr_only: " << combined_ms << " ms, "
              << combined_tflops << " TFLOPS (normalized)" << std::endl;
  }

  CheckCuda(cudaFree(d_work), "cudaFree(d_work)");
  CheckCuda(cudaFree(d_info), "cudaFree(d_info)");
  CheckCuda(cudaFree(d_tau), "cudaFree(d_tau)");
  CheckCuda(cudaFree(d_reflectors), "cudaFree(d_reflectors)");
  CheckCuda(cudaFree(d_A), "cudaFree(d_A)");
  CheckCuda(cudaFree(d_A0), "cudaFree(d_A0)");
}

void ValidateOptions(const Options &opts) {
  if (opts.m <= 0 || opts.n <= 0 || opts.nb <= 0 || opts.b <= 0 || opts.iters <= 0 ||
      opts.warmup < 0) {
    Fail("require m,n,nb,b,iters > 0 and warmup >= 0");
  }
  if (opts.m < opts.n) {
    Fail("require m >= n");
  }
  if (opts.n % opts.nb != 0) {
    Fail("tsqr geqrf_db path requires n % nb == 0");
  }
}

}  // namespace

int main(int argc, char **argv) {
  const Options opts = ParseArgs(argc, argv);
  ValidateOptions(opts);

  // Keep stage timing enabled for geqrf_db stage-only benchmark.
  setenv("OSLA_GEQRF_TIMING", "1", 1);
  if (!opts.stage_timing) {
    std::cout << "[note] --no-stage-timing ignored: tsqr stage benchmark requires "
                 "OSLA_GEQRF_TIMING=1"
              << std::endl;
  }

  int device_count = 0;
  cudaError_t st = cudaGetDeviceCount(&device_count);
  if (st != cudaSuccess || device_count <= 0) {
    std::cout << "No CUDA device available, skip benchmark." << std::endl;
    return 0;
  }

  // Reduce host wake-up jitter around frequent sync points.
  CheckCuda(cudaSetDeviceFlags(cudaDeviceScheduleSpin), "cudaSetDeviceFlags");
  CheckCuda(cudaSetDevice(0), "cudaSetDevice(0)");
  CheckCuda(cudaFree(nullptr), "cudaFree(nullptr)");

  cublasHandle_t cublas_handle = nullptr;
  cusolverDnHandle_t cusolver_handle = nullptr;
  CheckCublas(cublasCreate(&cublas_handle), "cublasCreate");
  CheckCusolver(cusolverDnCreate(&cusolver_handle), "cusolverDnCreate");

  std::cout << "geqrf_db_bench: m=" << opts.m << " n=" << opts.n << " nb=" << opts.nb
            << " b=" << opts.b << " iters=" << opts.iters << " warmup=" << opts.warmup
            << " with_q=" << (opts.with_q ? "true" : "false")
            << " stage_timing=true"
            << " cusolver_reference="
            << (opts.run_cusolver_reference ? "true" : "false")
            << " panel_backend="
            << (opts.panel_backend == PanelBackend::kTsqr ? "tsqr" : "cusolver")
            << std::endl;

  setenv("OSLA_GEQRF_DB_PANEL_BACKEND",
         opts.panel_backend == PanelBackend::kTsqr ? "tsqr" : "cusolver", 1);
  BenchTsqrPath(opts, cublas_handle, cusolver_handle);
  if (opts.run_cusolver_reference) {
    BenchCusolverPath(opts, cusolver_handle);
  }

  CheckCusolver(cusolverDnDestroy(cusolver_handle), "cusolverDnDestroy");
  CheckCublas(cublasDestroy(cublas_handle), "cublasDestroy");
  return 0;
}
