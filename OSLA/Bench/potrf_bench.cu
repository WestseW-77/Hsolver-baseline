#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>

#include "internal/osla_common.h"
#include "internal/osla_internal.h"
#include "osla.h"

namespace {

constexpr int kDefaultN = 16384;
constexpr int kDefaultIters = 10;
constexpr int kDefaultWarmup = 2;

struct Options {
  int n = kDefaultN;
  int iters = kDefaultIters;
  int warmup = kDefaultWarmup;
};

[[noreturn]] void Fail(const char *message) {
  std::cerr << "Error: " << message << std::endl;
  std::exit(EXIT_FAILURE);
}

void CheckCuda(cudaError_t status, const char *what) {
  if (status != cudaSuccess) {
    std::cerr << "Error: " << what << ": " << cudaGetErrorString(status)
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void CheckCublas(cublasStatus_t status, const char *what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "Error: " << what << ": cuBLAS status "
              << static_cast<int>(status) << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void CheckCusolver(cusolverStatus_t status, const char *what) {
  if (status != CUSOLVER_STATUS_SUCCESS) {
    std::cerr << "Error: " << what << ": cuSOLVER status "
              << static_cast<int>(status) << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void PrintUsage(const char *program) {
  std::cout << "Usage: " << program << " [options]\n"
            << "  --n <int>       matrix size (default " << kDefaultN << ")\n"
            << "  --iters <int>   timed iterations (default " << kDefaultIters
            << ")\n"
            << "  --warmup <int>  warmup iterations (default " << kDefaultWarmup
            << ")\n";
}

int ParseInt(const char *value, const char *option) {
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed <= 0 || parsed > INT32_MAX) {
    std::cerr << "Error: invalid value for " << option << ": " << value
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(parsed);
}

Options ParseArgs(int argc, char **argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0) {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    }
    if (i + 1 >= argc)
      Fail("missing option value");

    const char *option = argv[i];
    const int value = ParseInt(argv[++i], option);
    if (std::strcmp(option, "--n") == 0)
      opts.n = value;
    else if (std::strcmp(option, "--iters") == 0)
      opts.iters = value;
    else if (std::strcmp(option, "--warmup") == 0)
      opts.warmup = value;
    else {
      std::cerr << "Error: unknown option: " << option << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  if (opts.n % 4 != 0)
    Fail("n must be divisible by 4 for the author-provided blocking scheme");
  return opts;
}

double PotrfFlops(int n) {
  const double nd = static_cast<double>(n);
  return (1.0 / 3.0) * nd * nd * nd;
}

double FlopsToTflops(double flops, double ms) {
  return ms > 0.0 ? flops / (ms * 1.0e9) : 0.0;
}

} // namespace

int main(int argc, char **argv) {
  const Options opts = ParseArgs(argc, argv);
  const int n = opts.n;
  const int lda = n;
  const int nb = n / 2;
  const int b = n / 4;
  const size_t matrix_elements =
      static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t matrix_bytes = matrix_elements * sizeof(float);

  std::cout << "potrf_bench: n=" << n << " nb=" << nb << " b=" << b
            << " iters=" << opts.iters << " warmup=" << opts.warmup
            << " precision=fp32 uplo=lower" << std::endl;

  float *d_A = nullptr;
  float *d_spd = nullptr;
  float *d_workspace = nullptr;
  int *d_info = nullptr;
  CheckCuda(cudaMalloc(&d_A, matrix_bytes), "cudaMalloc(d_A)");
  CheckCuda(cudaMalloc(&d_spd, matrix_bytes), "cudaMalloc(d_spd)");
  CheckCuda(cudaMalloc(&d_info, sizeof(int)), "cudaMalloc(d_info)");

  // Match the matrix construction used by the original OSLA correctness test.
  generate_random_matrix_gpu(d_A, n, n, lda);
  cublasHandle_t generation_handle = nullptr;
  CheckCublas(cublasCreate(&generation_handle), "cublasCreate(generation)");
  const float one = 1.0f;
  const float zero = 0.0f;
  CheckCublas(cublasSgemm(generation_handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n,
                          &one, d_A, lda, d_A, lda, &zero, d_spd, lda),
              "cublasSgemm(SPD generation)");
  add_matrix_diag_offset_gpu(d_spd, n, n, lda, 10.0f);
  CheckCuda(cudaDeviceSynchronize(), "SPD matrix generation");
  CheckCublas(cublasDestroy(generation_handle), "cublasDestroy(generation)");

  oslaHandle_t osla_handle{nullptr};
  CheckCusolver(cusolverDnCreate(&oslaUnwrapHandle(osla_handle)),
                "cusolverDnCreate");
  oslaFillMode_t uplo{CUBLAS_FILL_MODE_LOWER};

  int cusolver_lwork = 0;
  CheckCusolver(cusolverDnSpotrf_bufferSize(
                    oslaUnwrapHandle(osla_handle), CUBLAS_FILL_MODE_LOWER, b,
                    d_A, lda, &cusolver_lwork),
                "cusolverDnSpotrf_bufferSize(panel)");
  if (cusolver_lwork <= 0)
    Fail("cuSOLVER panel query returned an invalid workspace size");
  const int64_t lwork = static_cast<int64_t>(cusolver_lwork);
  CheckCuda(cudaMalloc(&d_workspace,
                       static_cast<size_t>(lwork) * sizeof(float)),
            "cudaMalloc(d_workspace)");

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

  double total_ms = 0.0;
  int host_info = 0;
  const int total_iterations = opts.warmup + opts.iters;
  for (int iteration = 0; iteration < total_iterations; ++iteration) {
    CheckCuda(cudaMemcpy(d_A, d_spd, matrix_bytes, cudaMemcpyDeviceToDevice),
              "cudaMemcpy(SPD input)");
    CheckCuda(cudaMemset(d_info, 0, sizeof(int)), "cudaMemset(d_info)");
    CheckCuda(cudaDeviceSynchronize(), "input initialization");

    CheckCuda(cudaEventRecord(start), "cudaEventRecord(start)");
    const oslaStatus_t status = oslaSpotrf(
        osla_handle, uplo, n, d_A, lda, d_workspace, lwork, d_info, nb, b);
    CheckCuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    if (status != OSLA_STATUS_SUCCESS)
      Fail("oslaSpotrf failed");
    CheckCuda(cudaGetLastError(), "oslaSpotrf kernel execution");

    float elapsed_ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
              "cudaEventElapsedTime");
    CheckCuda(cudaMemcpy(&host_info, d_info, sizeof(int),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy(d_info)");
    if (host_info != 0) {
      std::cerr << "Error: matrix is not positive definite; leading minor "
                << host_info << std::endl;
      return EXIT_FAILURE;
    }
    if (iteration >= opts.warmup)
      total_ms += static_cast<double>(elapsed_ms);
  }

  const double average_ms = total_ms / static_cast<double>(opts.iters);
  const double tflops = FlopsToTflops(PotrfFlops(n), average_ms);
  std::cout << std::fixed << std::setprecision(3)
            << "[osla] potrf: " << average_ms << " ms, " << tflops
            << " TFLOPS" << std::endl;
  std::cout << "info: 0 (matrix is positive definite)" << std::endl;

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  CheckCuda(cudaFree(d_workspace), "cudaFree(d_workspace)");
  CheckCuda(cudaFree(d_info), "cudaFree(d_info)");
  CheckCuda(cudaFree(d_spd), "cudaFree(d_spd)");
  CheckCuda(cudaFree(d_A), "cudaFree(d_A)");
  CheckCusolver(cusolverDnDestroy(oslaUnwrapHandle(osla_handle)),
                "cusolverDnDestroy");
  return EXIT_SUCCESS;
}
