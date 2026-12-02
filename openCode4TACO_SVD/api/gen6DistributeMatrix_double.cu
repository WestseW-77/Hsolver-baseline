// #include < iostream>
#include <fstream>
#include <iomanip> // 包含操纵器的头文件
#include <iostream>
#include <vector>

#include "myBase.h"
#include <curand.h>
#include <cusolverDn.h>

__global__ void fillArrayCluster(double *arr, int size, double start, double condition, bool large)
{
  double largeSV = start * condition;

  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < size)
  {
    arr[idx] = large ? largeSV : start;
    if (idx < 4)
      arr[idx] = large ? start : largeSV;
  }
}

// 对角线元素为等比分布--也就是奇异值(或者特征值)为等比分布
__global__ void geometricSpace(double *arr, int size, double start, double condition)
{
  double end = start * condition;
  int idx    = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < size)
  {
    double factor = powf(end / start, 1.0f / (size - 1));
    arr[idx]      = start * powf(factor, idx);
  }
}

// 对角线元素为等差分布--也就是奇异值(或者特征值)为等差分布
__global__ void arithmeticSpace(double *arr, int size, double start, double condition)
{
  double end = start * condition;
  int idx    = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < size)
  {
    double step = (end - start) / (double)(size - 1);
    arr[idx]    = start + step * idx;
  }
}

__global__ void setRandomValues(double *arr, int size, int type, double *rand_vals)
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < size)
  {
    arr[idx] = fabs(rand_vals[idx]);
  }
}

__global__ void setEye(int m, int n, double *a, int lda)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;

  if (i < m && j < n)
  {
    if (i == j)
      a[i + j * lda] = 1.0f;
    else
      a[i + j * lda] = 0.0f;
  }
}

static void checkCudaError(cudaError_t err, const char *msg)
{
  if (err != cudaSuccess)
  {
    std::cerr << "CUDA Error: " << msg << " (" << cudaGetErrorString(err) << ")" << std::endl;
    exit(EXIT_FAILURE);
  }
}

void checkOrthogonal(int m, int n, double *A, int lda, int lde)
{
  double *eye_matrix;
  double *ATA;
  double d_norm_res;
  double snegone = -1.0f;
  double sone    = 1.0f;
  double szero   = 0.0f;
  int incx       = 1;

  cublasHandle_t handle;
  cublasCreate(&handle);

  // std::ofstream myfile;
  checkCudaError(cudaMalloc(&ATA, m * n * sizeof(double)), "cudaMalloc");
  // 生成单位矩阵
  checkCudaError(cudaMalloc(&eye_matrix, m * n * sizeof(double)), "cudaMalloc");
  dim3 threadsPerBlock(16, 16);
  dim3 blocksPerGrid((m + threadsPerBlock.x - 1) / threadsPerBlock.x,
                     (n + threadsPerBlock.y - 1) / threadsPerBlock.y);
  setEye<<<blocksPerGrid, threadsPerBlock>>>(m, n, eye_matrix, m);
  cudaDeviceSynchronize();
  // 测试dnrm2函数
  cublasDnrm2(handle, m * n, eye_matrix, incx, &d_norm_res);
  std::cout << "Eye Matrix Norm Result: " << d_norm_res << std::endl;

  // 测试单位矩阵的创建
  std::vector<double> h_eye_matrix(m * n);
  cudaMemcpy(h_eye_matrix.data(), eye_matrix, m * n * sizeof(double), cudaMemcpyDeviceToHost);

  // 测试正交性
  // 求出A的转置
  cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, &sone, A, m, &szero, A, m, ATA, n);

  // 计算I-A*A^T
  cublasDgemm(handle,
              CUBLAS_OP_N,
              CUBLAS_OP_N,
              n,
              n,
              m,
              &snegone,
              A,
              m,
              ATA,
              n,
              &sone,
              eye_matrix,
              m);

  cublasDnrm2(handle, m * n, eye_matrix, 1, &d_norm_res);
  std::cout << std::scientific;
  std::cout << std::setprecision(6);
  std::cout << "Norm Result: " << d_norm_res / m << std::endl;
}

void generateOrthogonalMatrix(double *d_random_matrix, int m, int n, unsigned long long seed)
{
  /*生成正交矩阵*/
  double done    = 1.0f;
  double dzero   = 0.0f;
  double dnegone = -1.0f;

  cusolverDnHandle_t cusolverH = NULL;
  cusolverDnCreate(&cusolverH);

  curandGenerator_t gen;
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  // 创建两个随机矩阵
  curandSetPseudoRandomGeneratorSeed(gen, seed);
  curandGenerateNormalDouble(gen, d_random_matrix, m * n, 0.0f, 1.0f);
  curandDestroyGenerator(gen);

  int *d_info;
  cudaMalloc(&d_info, sizeof(int));
  int lwork      = 0;
  double *d_work = NULL;
  // 计算工作空间
  cusolverDnDgeqrf_bufferSize(cusolverH, m, n, d_random_matrix, m, &lwork);
  cudaMalloc(&d_work, lwork * sizeof(double));

  double *tau;
  cudaMalloc(&tau, m * sizeof(double));

  // 执行qr分解
  cusolverDnDgeqrf(cusolverH, m, n, d_random_matrix, m, tau, d_work, lwork, d_info);
  cudaMemcpy(&lwork, d_info, sizeof(int), cudaMemcpyDeviceToHost);
  if (lwork != 0)
  {
    std::cerr << "QR decomposition1 failed" << std::endl;
    return;
  }

  // 生成正交矩阵
  cusolverDnDorgqr(cusolverH, m, n, n, d_random_matrix, m, tau, d_work, lwork, d_info);
  cudaMemcpy(&lwork, d_info, sizeof(int), cudaMemcpyDeviceToHost);
  if (lwork != 0)
  {
    std::cerr << "Generating orthogonal matrix failed" << std::endl;
    return;
  }

  /*测试正交矩阵正交性*/
  checkOrthogonal(m, n, d_random_matrix, m, n);

  // Freeing allocated memory
  cudaFree(d_info);
  cudaFree(d_work);
  cudaFree(tau);
  // cudaFree(eye_matrix);
}

// 根据条件数和特征值分布类型生成矩阵
// case 1:只有两个奇异值或特征值(start 和 start*条件数), 只有最小的4个数为1.0,其余数为条件数
// case 2: 只有两个奇异值或特征值(start和 start*条件数), 只有最小的4个数为条件数,其余数为1.0
// case 3: 等比分布
// case 4: 等差分布
// case 5: 正态分布
// case 6: 均匀分布
void generateFloatMatrixDouble(double *d_res_matrix,
                               int m,
                               int n,
                               double start,
                               double condition_number,
                               int distribution_type)
{

  // 这里默认m = n，不然需要调整代码
  int size                = m;
  const char *output_file = "eigenvalues.txt";
  double alpha            = 1.0f;
  double beta             = 0.0f;
  double nbeta            = -1.0f;
  double *d_diag;
  std::ofstream myfile;
  cudaMalloc(&d_diag, size * sizeof(double));

  curandGenerator_t gen;
  double *d_rand_vals;
  cudaMalloc(&d_rand_vals, size * sizeof(double));

  dim3 gridDim((size + 256 - 1) / 256);
  dim3 blockDim(256);

  switch (distribution_type)
  {
    case 1: // 只有两个奇异值或特征值(1.0和条件数), 只有最小的4个数为1.0,其余数为条件数
      fillArrayCluster<<<gridDim, blockDim>>>(d_diag, size, start, condition_number, true);
      break;
    case 2: // 只有两个奇异值或特征值(1.0和条件数), 只有最小的4个数为条件数,其余数为1.0
      fillArrayCluster<<<gridDim, blockDim>>>(d_diag, size, start, condition_number, false);
      break;
    case 3: // 等比分布
      geometricSpace<<<gridDim, blockDim>>>(d_diag, size, start, condition_number);
      break;
    case 4: // 等差分布
      arithmeticSpace<<<gridDim, blockDim>>>(d_diag, size, start, condition_number);
      break;
    case 5: // 正泰分布
      curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
      curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
      curandGenerateNormalDouble(gen, d_rand_vals, size * sizeof(double), 0.0f, 1.0f);
      setRandomValues<<<gridDim, blockDim>>>(d_diag, size, distribution_type, d_rand_vals);
      curandDestroyGenerator(gen);
      break;
    case 6: // 均匀分布
      curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
      curandSetPseudoRandomGeneratorSeed(gen, 1234ULL);
      curandGenerateUniformDouble(gen, d_rand_vals, size * sizeof(double));
      setRandomValues<<<gridDim, blockDim>>>(d_diag, size, distribution_type, d_rand_vals);
      curandDestroyGenerator(gen);
      break;
    default:
      std::cerr << "Invalid distribution type" << std::endl;
      return;
  }

  cudaFree(d_rand_vals);

  double *d_random_matrix, *d_random_matrix1;
  cudaMalloc(&d_random_matrix, size * size * sizeof(double));
  // cudaMalloc(&d_random_matrix1, size * size * sizeof(double));
  generateOrthogonalMatrix(d_random_matrix, size, size, 1234ULL);
  // generateOrthogonalMatrix(d_random_matrix1, size, size, 5678ULL);

  // 生成Q1 * diag * Q2‘矩阵
  // double* d_res_matrix;
  double *work;
  cudaMalloc(&work, size * size * sizeof(double));

  cublasHandle_t handle;
  cublasCreate(&handle);

  cublasDdgmm(handle, CUBLAS_SIDE_RIGHT, size, size, d_random_matrix, size, d_diag, 1, work, size);
  ;

  cublasDgemm(handle,
              CUBLAS_OP_N,
              CUBLAS_OP_T,
              size,
              size,
              size,
              &alpha,
              work,
              size,
              d_random_matrix,
              size,
              &beta,
              d_res_matrix,
              size);

  cudaFree(d_diag);
  cudaFree(work);
  cudaFree(d_random_matrix);
}

// 调用cublasDnrm2函数计算一个单精度矩阵的二范数，即矩阵中所有元素平方和开根号的值
double snorm(int m, int n, double *dA)
{
  cublasHandle_t handle;
  cublasCreate(&handle);
  double sn;
  int incx = 1;
  cublasDnrm2(handle, m * n, dA, incx, &sn);
  cublasDestroy(handle);
  return sn;
}

void checkOtho(int m, int n, double *Q, int ldq)
{
  double *I;
  cudaMalloc(&I, sizeof(double) * n * n);

  // printMatrixDeviceBlock("Q.csv",m,n,Q,m);

  dim3 grid96((n + 1) / 32, (n + 1) / 32);
  dim3 block96(32, 32);
  setEye<<<grid96, block96>>>(n, n, I, n);
  double snegone = -1.0;
  double sone    = 1.0;
  cublasHandle_t handle;
  cublasCreate(&handle);
  cublasGemmEx(handle,
               CUBLAS_OP_T,
               CUBLAS_OP_N,
               n,
               n,
               m,
               &snegone,
               Q,
               CUDA_R_32F,
               ldq,
               Q,
               CUDA_R_32F,
               ldq,
               &sone,
               I,
               CUDA_R_32F,
               n,
               CUDA_R_32F,
               CUBLAS_GEMM_DEFAULT);

  double normRes = snorm(n, n, I);
  printf("||I-Q'*Q||/N = %.6e\n", normRes / n);
  cudaFree(I);
  cublasDestroy(handle);
}

void sgemm(int m,
           int n,
           int k,
           double *dA,
           int lda,
           double *dB,
           int ldb,
           double *dC,
           int ldc,
           double alpha,
           double beta)
{
  cublasHandle_t handle;
  cublasCreate(&handle);
  double sone  = alpha;
  double szero = beta;
  cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &sone, dA, lda, dB, ldb, &szero, dC, ldc);
  cublasDestroy(handle);
}

void checkResult2(int m, int n, double *A, int lda, double *Q, int ldq, double *R, int ldr)
{
  double normA = snorm(m, n, A);
  double alpha = 1.0;
  double beta  = -1.0;
  startTimer();
  sgemm(m, n, n, Q, ldq, R, ldr, A, lda, alpha, beta);
  double ms = stopTimer();
  printf("SGEMM m*n*k %d*%d*%d takes %.0f (ms), exec rate %.0f GFLOPS\n",
         m,
         n,
         n,
         ms,
         2.0 * m * n * n / (ms * 1e6));
  double normRes = snorm(m, n, A);
  printf("Backward error: ||A-QR||/(||A||) = %.6e\n", normRes / normA);
}