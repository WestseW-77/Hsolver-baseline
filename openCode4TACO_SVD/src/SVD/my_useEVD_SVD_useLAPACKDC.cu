
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/sort.h>

#include <iostream>
#include <string>
#include <vector>

#include "bugle_chasingV4.h"
#include "fileOpTool.h"
#include "kernelOther.h"
#include "myBase.h"
#include "tc_ozimmu_syr2k.h"
#include "zy_zy_sy2sb.h"

// #include <vector>    // std::vector
#include <algorithm> // std::sort

#include <mkl.h>

using namespace std;

float g_sy2sb_time                = 0.0;
float g_bugle_chasing_kernel_time = 0.0;
float g_DC_time                   = 0.0;

float g_compSyA_time = 0.0;
float g_compU_time   = 0.0;

extern float g_panelQR_time_ZY;
extern float g_tc_ozimmu_syr2k_ZY;
extern float g_gemm_time_ZY;

__global__ void kernel_matrixAColDivVector(long m, long n, double *A, long ldA, double *B)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;

  if ((i < m) && (j < n))
  {
    double deta = B[j];
    A[i + j * ldA] /= deta;
  }
}

static __global__ void sqrtMatrix(int m, int n, double *dA, int ldA)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;
  if (i < m && j < n)
  {
    dA[i + j * ldA] = abs(sqrt(abs(dA[i + j * ldA])));
    // dA[i + j * ldA] = sqrt(dA[i + j * ldA]);
  }
}

int main(int argc, char *argv[])
{
  // 要求nb必须小于n，且n必须是nb的倍数
  long n, k;
  long b = 32;

  long nb = 4 * b;

  if (5 != argc)
  {
    cout << "Usage(b = nb in ZY): AppName <k> <n> <b> <nb>" << endl;
    return 0;
  }

  k  = atol(argv[1]);
  n  = atol(argv[2]);
  b  = atol(argv[3]);
  nb = atol(argv[4]);

  cout << "My generel useEVD SVD:" << endl;
  cout << "k=" << k << ", n=" << n << ", b=" << b << ", nb=" << nb << endl;

  cudaSetDevice(0);

  cusolverDnHandle_t cusolver_handle;
  cublasHandle_t cublas_handle;

  cusolverDnCreate(&cusolver_handle);
  cublasCreate(&cublas_handle);

  double *dB;
  long ldB = k;
  cudaMalloc(&dB, sizeof(double) * k * n);

  // 1. 进行准备工作
  // 1.1 使用cuda的方式生成随机矩阵
  generateUniformMatrix(dB, k, n);

  printf("dB:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dB, ldB, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dB + (n - 3) + (n - 3) * ldB, ldB, 3, 3);

  // 1.2 使用syr2k的方式A=B'*B
  // B'的维度为nxk，B的维度为kxn
  // 所以A的维度为nxn
  double done  = 1.0;
  double dzero = 0.0;
  double *dA;
  cudaMalloc(&dA, sizeof(double) * n * n);
  long ldA = n;

  startTimer();

  tc_ozimmu_syrk(cublas_handle, n, k, done, dB, ldB, dzero, dA, ldA, nb);

  g_compSyA_time += stopTimer();

  dim3 gridDim((n + 31) / 32, (n + 31) / 32);
  dim3 blockDim(32, 32);

  launchKernel_CpyMatrixL2U(gridDim, blockDim, n, dA, n);

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  printf("syr2k dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (n - 3) + (n - 3) * ldA, ldA, 3, 3);

  // 2.对对称矩阵A进行SBR
  double *dwork, *dR, *dW, *dY, *dZ;

  cudaMalloc(&dwork, sizeof(double) * n * nb);
  cudaMalloc(&dR, sizeof(double) * n * nb);
  cudaMalloc(&dW, sizeof(double) * n * nb);
  cudaMalloc(&dY, sizeof(double) * n * nb);
  cudaMalloc(&dZ, sizeof(double) * n * nb);

  int *info;
  cudaMalloc(&info, sizeof(int));

  CHECK(cudaGetLastError());

  double *dOriA_1;
  cudaMalloc(&dOriA_1, sizeof(double) * n * n);
  long ldOriA_1 = n;

  launchKernel_copyMatrix(gridDim, blockDim, n, n, dA, n, dOriA_1, n);

  long ldW, ldY, ldZ, ldR;
  ldW = ldY = ldZ = ldR = n;

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  startTimer();
  my_ZY_ZY_SBR(cusolver_handle,
               cublas_handle,
               n,
               n,
               b,
               nb,
               dOriA_1,
               ldOriA_1,
               dA,
               ldA,
               dW,
               ldW,
               dY,
               ldY,
               dZ,
               ldZ,
               dR,
               ldR,
               dwork,
               info);

  launchKernel_CpyMatrixL2U(gridDim, blockDim, n, dA, ldA);
  g_sy2sb_time = stopTimer();

  printf("SBR dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (n - 3) + (n - 3) * ldA, ldA, 3, 3);

  cudaFree(dOriA_1);
  cudaFree(dwork);

  cudaFree(dR);
  cudaFree(dW);
  cudaFree(dY);
  cudaFree(dZ);

  // 3.对dA进行bulge chasing
  dim3 blockDimBugleChasing(32, 32);

  startTimer();

  my_bugle_chasing_kernelV4<32, 32, 32><<<n - 2, blockDimBugleChasing>>>(n, b, dA, ldA);

  g_bugle_chasing_kernel_time = stopTimer();

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  printf("SY2TR dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // 4.打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (n - 3) + (n - 3) * ldA, ldA, 3, 3);

  double *dD, *dE;
  cudaMalloc(&dD, sizeof(double) * n);
  cudaMalloc(&dE, sizeof(double) * (n - 1));

  //   dim3 blockDim(32);
  //   dim3 gridDim((n + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim, blockDim, n, n, dA, ldA, dD);

  dim3 gridDim1(((n - 1) + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim1, blockDim, n - 1, n - 1, dA + 1, ldA, dE);

  double *hS, *hE, *Z;
  hS = (double *)malloc(sizeof(double) * n);
  hE = (double *)malloc(sizeof(double) * (n - 1));
  Z  = (double *)malloc(sizeof(double) * n * n);

  cudaMemcpy(hS, dD, sizeof(double) * n, cudaMemcpyDeviceToHost);
  cudaMemcpy(hE, dE, sizeof(double) * (n - 1), cudaMemcpyDeviceToHost);

  cudaFree(dA);
  //   cudaFree(dD);
  cudaFree(dE);

  double *dummy;
  int *idummy;

  int hInfo;

  std::cout << "LAPACK DC:" << endl;

  startTimer();
  hInfo           = LAPACKE_dstedc(LAPACK_COL_MAJOR, 'N', n, hS, hE, Z, n);
  float g_DC_time = stopTimer();

  cudaMemcpy(dD, hS, sizeof(double) * n, cudaMemcpyHostToDevice);

  startTimer();
  // 6. 对特征值进行开平方
  dim3 gridDim2((n + 31) / 32, 1);
  sqrtMatrix<<<gridDim2, blockDim>>>(n, 1, dD, n);

  float g_sqrtMatrixTime = stopTimer();

  thrust::device_ptr<double> d_dE(dD);
  thrust::sort(d_dE, d_dE + n);

  // #if MY_DEBUG
  printf("my SVD dD:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dD, 1, 1, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dD + (n - 3), 1, 1, 3);
  // #endif

  // 5.求出U. U(,i) = ((A*V)(,i))/(deta_i)
  // 5.1 求A*V

  printf("Compute A %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         k,
         g_compSyA_time,
         2.0 * n * n * (k - 1.0 / 3.0 * k) / (g_compSyA_time * 1e9));

  printf("gemm %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_gemm_time_ZY,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_gemm_time_ZY * 1e9));

  printf("tc_syrk %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_tc_ozimmu_syr2k_ZY,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_tc_ozimmu_syr2k_ZY * 1e9));

  printf("qr %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_panelQR_time_ZY,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_panelQR_time_ZY * 1e9));

  printf("sy2sb %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_sy2sb_time,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_sy2sb_time * 1e9));

  printf("Bugle chasing %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_bugle_chasing_kernel_time,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_bugle_chasing_kernel_time * 1e9));

  printf("Divide and Conquer %ldx%ld takes %lf ms, tflops is %lf\n",
         n,
         n,
         g_DC_time,
         2.0 * n * n * (n - 1.0 / 3.0 * n) / (g_DC_time * 1e9));

  float ms = g_compSyA_time + g_sy2sb_time + g_bugle_chasing_kernel_time + g_DC_time;
  printf("geSVD %ldx%ld takes %lf ms, tflops is %lf\n",
         k,
         n,
         ms,
         (4.0 * n * n * n / 3.0) / (ms * 1e9));
}
