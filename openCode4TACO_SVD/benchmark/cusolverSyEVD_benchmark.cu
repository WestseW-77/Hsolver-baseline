
#include <algorithm> // std::sort
#include <iomanip>   // 包含操纵器的头文件
#include <iostream>
#include <string>
#include <vector>

#include "checkMetric.h"
#include "fileOpTool.h"
#include "gen6DistributeMatrix.h"
#include "kernelOther.h"
#include "myBase.h"
#include <cusolverDn.h>

using namespace std;

float g_cusolverSy2tr_Time = 0.0;

int main(int argc, char *argv[])
{
  // 要求nb必须小于n，且n必须是nb的倍数
  long m, n;

  if (argc >= 2)
  {
    // 获得文件名
    // fileName = argv[1];
  }

  m = n = atol(argv[1]);

  int testCase = atoi(argv[2]);

  cusolverEigMode_t Mode = CUSOLVER_EIG_MODE_NOVECTOR;
  if (1 == testCase)
  {
    Mode = CUSOLVER_EIG_MODE_VECTOR;
  }

  // 创建cusolver
  cusolverDnHandle_t cusolver_handle;
  cusolverDnCreate(&cusolver_handle);

  double *dA, *dD, *dWork;
  cudaMalloc(&dA, sizeof(double) * m * n);
  cudaMalloc(&dD, sizeof(double) * n);
  // cudaMalloc(&dE, sizeof(double) * (n - 1));
  // cudaMalloc(&tau, sizeof(double) * (n - 1));

  // 使用cuda的方式生成随机矩阵
  // generateUniformMatrix(dA, m, n);
#define CHECH_EVD_RESULT_ENABLE 0
#if CHECH_EVD_RESULT_ENABLE
  cublasHandle_t cublas_handle;
  cublasCreate(&cublas_handle);

  double *dT, *dQ, *dWork2, *dW;
  cudaMalloc(&dT, sizeof(double) * m * n);
  cudaMalloc(&dQ, sizeof(double) * m * n);
  cudaMalloc(&dWork2, sizeof(double) * m * n);

  cudaMalloc(&dW, sizeof(double) * m * n);

  generateFloatMatrixDouble(dT, m, n, 1.0, 1e6, 2);

  // 将dA转换为对称矩阵
  dim3 gridDim((m + 31) / 32, (n + 31) / 32);
  dim3 blockDim(32, 32);

  launchKernel_copyMatrix(gridDim, blockDim, m, n, dT, m, dA, m);
#else
  generateUniformMatrix(dA, m, n);

  // 将dA转换为对称矩阵
  dim3 gridDim((m + 31) / 32, (n + 31) / 32);
  dim3 blockDim(32, 32);
  launchKernel_CpyMatrixL2U(gridDim, blockDim, n, dA, n);

#endif

  CHECK(cudaGetLastError());

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  // 求出dWork所需空间大小
  size_t lwork, lhWork;

  cusolverDnXsyevd_bufferSize(cusolver_handle,
                              NULL,
                              // CUSOLVER_EIG_MODE_NOVECTOR,
                              Mode,
                              // CUSOLVER_EIG_MODE_VECTOR,
                              CUBLAS_FILL_MODE_LOWER,
                              n,
                              CUDA_R_64F,
                              dA,
                              n,
                              CUDA_R_64F,
                              dD,
                              CUDA_R_64F,
                              &lwork,
                              &lhWork);

  double *hWork;
  if (0 != lhWork)
  {
    hWork = (double *)malloc(lhWork);
  }

  cout << "mem lwork = " << lwork << ", lhWork" << lhWork << endl;

  // 分配dwork空间
  cudaMalloc(&dWork, lwork);

  // my_hou_kernel<128, 32><<<gridDim, blockDim>>>(96, 32, dA + 32, m, dR, n);
  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  int *devInfo;
  cudaMalloc(&devInfo, sizeof(int));

  startTimer();

  cusolverDnXsyevd(cusolver_handle,
                   NULL,
                   //  CUSOLVER_EIG_MODE_NOVECTOR,
                   Mode,
                   //  CUSOLVER_EIG_MODE_VECTOR,
                   CUBLAS_FILL_MODE_LOWER,
                   n,
                   CUDA_R_64F,
                   dA,
                   n,
                   CUDA_R_64F,
                   dD,
                   CUDA_R_64F,
                   dWork,
                   lwork,
                   hWork,
                   lhWork,
                   devInfo);

  g_cusolverSy2tr_Time = stopTimer();

#if 1
  double *hD;
  hD = (double *)malloc(n * sizeof(double));

  cudaMemcpy(hD, dD, n * sizeof(double), cudaMemcpyDeviceToHost);

  cudaDeviceSynchronize();

  // std::vector<double> hDV;

  std::vector<double> hDV(hD, hD + n); // 把数据从hD拷贝到vector
  std::sort(hDV.begin(), hDV.end());   // 对vector中的数据进行排序
  int count = 0;

  std::cout << std::fixed << std::setprecision(12);
  cout << "cusolver EVD Value:" << endl;
  for (const auto &val : hDV)
  {
    if ((count < 5) || (count >= (n - 5)))
    {
      std::cout << val << ' ';
    }

    count++;
  }
  std::cout << '\n';
#endif

  // 设置输出格式
  std::cout << std::scientific << std::setprecision(20);

#if CHECH_EVD_RESULT_ENABLE
  launchKernel_copyMatrix(gridDim, blockDim, m, n, dA, m, dQ, m);
  // 计算正交性误差
  checkOrthogonality(cublas_handle, m, n, dA, m, dQ, m, dWork2);

  //   launchKernel_copyMatrix(gridDim, blockDim, m, n, dA, m, dQ, m);

  //   cudaMemcpy(mD, hS, sizeof(double) * n, cudaMemcpyHostToDevice);

  launchKernel_ClearMatrix(gridDim, blockDim, m, n, dA, m);
  // dim3 blockDim4(32);
  // dim3 gridDim4((m + 31) / 32);
  launch_kernel_cpyVector2ATr(gridDim, blockDim, n, n, dA, m, dD);

  // 计算后向误差
  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  launchKernel_copyMatrix(gridDim, blockDim, m, n, dT, m, dW, m);

  double done    = 1.0;
  double dnegone = -1.0;
  double dzero   = 0.0;

  // ||OA-Q*dA*Q'||
  // 1.计算work=dA*Q'
  cublasDgemm(cublas_handle,
              CUBLAS_OP_N,
              CUBLAS_OP_T,
              m,
              n,
              m,
              &done,
              dA,
              m,
              dQ,
              m,
              &dzero,
              dWork2,
              m);

  // 2.OA=OA-Q*work
  cublasDgemm(cublas_handle,
              CUBLAS_OP_N,
              CUBLAS_OP_N,
              m,
              n,
              m,
              &dnegone,
              dQ,
              m,
              dWork2,
              m,
              &done,
              dW,
              m);

  // 计算(//A//)/(//oriA))//
  double snA, snOriA;
  int incx = 1;

  cublasDnrm2(cublas_handle, m * n, dW, incx, &snA);
  cublasDnrm2(cublas_handle, m * n, dT, incx, &snOriA);

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  cout << "Backforward err: " << snA / snOriA / m << std::endl;
#endif

  printf("Benchmark cusolverSy2tr %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_cusolverSy2tr_Time,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_cusolverSy2tr_Time * 1e9));

  if (0 != lhWork)
  {
    free(hWork);
  }

  cudaFree(dWork);

  cudaFree(dD);
  cudaFree(dA);
}
