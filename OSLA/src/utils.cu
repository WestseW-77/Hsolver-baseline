#include "osla.h"
#include <curand.h>

constexpr unsigned long long SEED = 1234567890;

void generate_random_matrix_gpu(float *A, int m, int n, int lda) {
  curandGenerator_t generator;
  curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_XORWOW);
  curandSetPseudoRandomGeneratorSeed(generator, SEED);
  curandGenerateNormal(generator, A, lda * n, 0.0f, 1.0f);
  curandDestroyGenerator(generator);
}

void generate_random_matrix_gpu(double *A, int m, int n, int lda) {
  curandGenerator_t generator;
  curandCreateGenerator(&generator, CURAND_RNG_PSEUDO_XORWOW);
  curandSetPseudoRandomGeneratorSeed(generator, SEED);
  curandGenerateNormalDouble(generator, A, lda * n, 0.0, 1.0);
  curandDestroyGenerator(generator);
}

template <typename T>
__global__ void add_matrix_diag_offset_kernel_template(T *A, int m, int n,
                                                       int lda, T offset) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = lda * n;
  for (int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
    int row = i % lda;
    int col = i / lda;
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
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = lda * n;

  for (int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
    int row = i % lda;
    int col = i / lda;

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