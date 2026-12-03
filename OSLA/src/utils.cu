#include "osla.h"
#include <curand.h>

constexpr unsigned long long SEED = 1234567890;

void generate_random_matrix_gpu(float *A, int m, int n, int lda) {
  curandGenerator_t generator;
  curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_XORWOW);
  curandSetPseudoRandomGeneratorSeed(generator, SEED);
  const size_t element_count =
      static_cast<size_t>(lda) * static_cast<size_t>(n);
  curandGenerateNormal(generator, A, element_count, 0.0f, 1.0f);
  curandDestroyGenerator(generator);
}

void generate_random_matrix_gpu(double *A, int m, int n, int lda) {
  curandGenerator_t generator;
  curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_XORWOW);
  curandSetPseudoRandomGeneratorSeed(generator, SEED);
  const size_t element_count =
      static_cast<size_t>(lda) * static_cast<size_t>(n);
  curandGenerateNormalDouble(generator, A, element_count, 0.0, 1.0);
  curandDestroyGenerator(generator);
}

template <typename T>
__global__ void add_matrix_diag_offset_kernel_template(T *A, int m, int n,
                                                       int lda, T offset) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t total_elements =
      static_cast<size_t>(lda) * static_cast<size_t>(n);
  for (size_t i = idx; i < total_elements; i += stride) {
    const int row = static_cast<int>(i % static_cast<size_t>(lda));
    const int col = static_cast<int>(i / static_cast<size_t>(lda));
    if (row == col)
      A[i] += offset;
  }
}

void add_matrix_diag_offset_gpu(float *A, int m, int n, int lda, float offset) {
  add_matrix_diag_offset_kernel_template<float>
      <<<128, 128>>>(A, m, n, lda, offset);
  cudaDeviceSynchronize();
}

void add_matrix_diag_offset_gpu(double *A, int m, int n, int lda, double offset) {
  add_matrix_diag_offset_kernel_template<double>
      <<<128, 128>>>(A, m, n, lda, offset);
  cudaDeviceSynchronize();
}

template <typename T>
__global__ void tril_matrix_kernel_template(T *A, int m, int n, int lda,
                                            int diag, int lower) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t total_elements =
      static_cast<size_t>(lda) * static_cast<size_t>(n);

  for (size_t i = idx; i < total_elements; i += stride) {
    const int row = static_cast<int>(i % static_cast<size_t>(lda));
    const int col = static_cast<int>(i / static_cast<size_t>(lda));

    if (row >= m || col >= n)
      continue;

    if (lower == 1) {
      if (diag == 1 && row < col)
        A[i] = 0.0;
      else if (diag == 0 && row <= col)
        A[i] = 0.0;
    } else {
      if (diag == 1 && row > col)
        A[i] = 0.0;
      else if (diag == 0 && row >= col)
        A[i] = 0.0;
    }
  }
}

void tril_matrix_gpu(float *A, int m, int n, int lda) {
  tril_matrix_kernel_template<float><<<128, 128>>>(A, m, n, lda, 1, 1);
  cudaDeviceSynchronize();
}

void tril_matrix_gpu(double *A, int m, int n, int lda) {
  tril_matrix_kernel_template<double><<<128, 128>>>(A, m, n, lda, 1, 1);
  cudaDeviceSynchronize();
}
