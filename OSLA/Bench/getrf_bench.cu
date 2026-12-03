#include <cuda_runtime.h>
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

constexpr int kDefaultM = 16384;
constexpr int kDefaultN = 16384;
constexpr int kDefaultIters = 10;
constexpr int kDefaultWarmup = 2;

struct Options {
  int m = kDefaultM;
  int n = kDefaultN;
  int nb = 0;
  int b = 0;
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

void CheckCusolver(cusolverStatus_t status, const char *what) {
  if (status != CUSOLVER_STATUS_SUCCESS) {
    std::cerr << "Error: " << what << ": cuSOLVER status "
              << static_cast<int>(status) << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void PrintUsage(const char *program) {
  std::cout << "Usage: " << program << " [options]\n"
            << "  --m <int>       rows (default " << kDefaultM << ")\n"
            << "  --n <int>       columns (default " << kDefaultN << ")\n"
            << "  --nb <int>      outer block size (default n/2)\n"
            << "  --b <int>       inner block size (default nb/2)\n"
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
    if (std::strcmp(option, "--m") == 0)
      opts.m = value;
    else if (std::strcmp(option, "--n") == 0)
      opts.n = value;
    else if (std::strcmp(option, "--nb") == 0)
      opts.nb = value;
    else if (std::strcmp(option, "--b") == 0)
      opts.b = value;
    else if (std::strcmp(option, "--iters") == 0)
      opts.iters = value;
    else if (std::strcmp(option, "--warmup") == 0)
      opts.warmup = value;
    else {
      std::cerr << "Error: unknown option: " << option << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  if (opts.nb == 0)
    opts.nb = opts.n / 2;
  if (opts.b == 0)
    opts.b = opts.nb / 2;
  if (opts.m != opts.n)
    Fail("the current OSLA GETRF implementation supports square matrices only");
  if (opts.nb <= 0 || opts.b <= 0)
    Fail("nb and b must be positive");
  if (opts.nb > opts.n)
    Fail("nb must not exceed n");
  if (opts.nb % opts.b != 0)
    Fail("nb must be divisible by b");
  if (opts.n % opts.nb != 0)
    Fail("n must be divisible by nb");
  return opts;
}

double GetrfFlops(int n) {
  const double nd = static_cast<double>(n);
  return (2.0 / 3.0) * nd * nd * nd;
}

double FlopsToTflops(double flops, double ms) {
  return ms > 0.0 ? flops / (ms * 1.0e9) : 0.0;
}

} // namespace

int main(int argc, char **argv) {
  const Options opts = ParseArgs(argc, argv);
  const int lda = opts.m;
  const size_t matrix_elements =
      static_cast<size_t>(opts.m) * static_cast<size_t>(opts.n);

  std::cout << "getrf_bench: m=" << opts.m << " n=" << opts.n
            << " nb=" << opts.nb << " b=" << opts.b
            << " iters=" << opts.iters << " warmup=" << opts.warmup
            << " pivoting=false" << std::endl;

  float *d_A = nullptr;
  float *d_workspace = nullptr;
  int *d_info = nullptr;
  CheckCuda(cudaMalloc(&d_A, matrix_elements * sizeof(float)),
            "cudaMalloc(d_A)");
  CheckCuda(cudaMalloc(&d_info, sizeof(int)), "cudaMalloc(d_info)");

  oslaHandle_t osla_handle{nullptr};
  CheckCusolver(cusolverDnCreate(&oslaUnwrapHandle(osla_handle)),
                "cusolverDnCreate");

  // The blocked path calls cuSOLVER only for panels. Query the largest actual
  // panel instead of a full n-by-n factorization, whose legacy int-sized
  // workspace count can overflow for the largest benchmark dimensions.
  const int cusolver_panel_n = opts.m <= opts.nb ? opts.n : opts.b;
  int cusolver_lwork = 0;
  CheckCusolver(cusolverDnSgetrf_bufferSize(
                    oslaUnwrapHandle(osla_handle), opts.m, cusolver_panel_n,
                    d_A, lda, &cusolver_lwork),
                "cusolverDnSgetrf_bufferSize(panel)");
  const int64_t lwork = static_cast<int64_t>(cusolver_lwork);
  if (lwork <= 0)
    Fail("cuSOLVER panel query returned an invalid workspace size");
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
    generate_random_matrix_gpu(d_A, opts.m, opts.n, lda);
    CheckCuda(cudaMemset(d_info, 0, sizeof(int)), "cudaMemset(d_info)");
    CheckCuda(cudaDeviceSynchronize(), "input initialization");

    CheckCuda(cudaEventRecord(start), "cudaEventRecord(start)");
    const oslaStatus_t status = oslaSgetrf(
        osla_handle, opts.m, opts.n, d_A, lda, d_workspace, nullptr, d_info,
        opts.nb, opts.b);
    CheckCuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    if (status != OSLA_STATUS_SUCCESS)
      Fail("oslaSgetrf failed");
    CheckCuda(cudaGetLastError(), "oslaSgetrf kernel execution");

    float elapsed_ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
              "cudaEventElapsedTime");
    CheckCuda(cudaMemcpy(&host_info, d_info, sizeof(int),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy(d_info)");
    if (host_info != 0) {
      std::cerr << "Error: zero pivot reported at panel-local index "
                << host_info << std::endl;
      return EXIT_FAILURE;
    }
    if (iteration >= opts.warmup)
      total_ms += static_cast<double>(elapsed_ms);
  }

  const double average_ms = total_ms / static_cast<double>(opts.iters);
  const double tflops = FlopsToTflops(GetrfFlops(opts.n), average_ms);
  std::cout << std::fixed << std::setprecision(3)
            << "[osla] getrf: " << average_ms << " ms, " << tflops
            << " TFLOPS" << std::endl;
  std::cout << "info: 0 (no zero pivot)" << std::endl;

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  CheckCuda(cudaFree(d_workspace), "cudaFree(d_workspace)");
  CheckCuda(cudaFree(d_info), "cudaFree(d_info)");
  CheckCuda(cudaFree(d_A), "cudaFree(d_A)");
  CheckCusolver(cusolverDnDestroy(oslaUnwrapHandle(osla_handle)),
                "cusolverDnDestroy");
  return EXIT_SUCCESS;
}
