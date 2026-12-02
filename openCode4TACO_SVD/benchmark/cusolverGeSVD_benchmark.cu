
#include <algorithm> // std::sort
#include <iomanip>
#include <iostream>
// #include <string>
#include <vector>

#include "fileOpTool.h"
// #include "kernelOther.h"
#include "myBase.h"
#include <cusolverDn.h>

using namespace std;

float g_cusolverSy2tr_Time = 0.0;

#define MY_DEBUG 1

int main(int argc, char *argv[])
{
  // 要求nb必须小于n，且n必须是nb的倍数
  long m, n;

  if (argc >= 3)
  {
    // 获得文件名
    // fileName = argv[1];
  }

  m = atol(argv[1]);
  n = atol(argv[2]);

  int testCase = atoi(argv[3]);

  signed char jobu  = 'N'; // All M columns of U
  signed char jobvt = 'N'; // All N rows of VT
  if (1 == testCase)
  {
    jobu  = 'A'; // All M columns of U
    jobvt = 'A'; // All N rows of VT
  }
  // cudaSetDevice(5);

  // 创建cusolver
  cusolverDnHandle_t cusolver_handle;
  cusolverDnCreate(&cusolver_handle);

  double *dA, *dS, *dU, *dVT, *dWork;
  cudaMalloc(&dA, sizeof(double) * m * n);
  cudaMalloc(&dS, sizeof(double) * n);

  cudaMalloc(&dU, sizeof(double) * m * m);

  cudaMalloc(&dVT, sizeof(double) * n * n);

  // 使用cuda的方式生成随机矩阵
  generateUniformMatrix(dA, m, n);

#if MY_DEBUG
  // 打印开头的3x3个元素
  printDeviceMatrixV2(dA, m, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * m, m, 3, 3);
#endif

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  int *devInfo;
  cudaMalloc(&devInfo, sizeof(int));

  // 求出dWork所需空间大小
  size_t lwork, lhWork;
  // long lwork, lhWork;

  cusolverDnParams_t params = NULL;
  cusolverDnCreateParams(&params);

  startTimer();

  auto status = cusolverDnXgesvd_bufferSize(cusolver_handle,
                                            // NULL,
                                            params,
                                            jobu,
                                            jobvt,

                                            m,
                                            n,
                                            CUDA_R_64F,
                                            dA,
                                            m,
                                            CUDA_R_64F,
                                            dS,
                                            CUDA_R_64F,
                                            dU,
                                            m,
                                            CUDA_R_64F,
                                            dVT,
                                            n,
                                            CUDA_R_64F,
                                            &lwork,
                                            &lhWork);

#if MY_DEBUG
  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  cout << "status = " << status << endl;
  cout << "mem lwork= " << (long)lwork << ", lhWork=" << (long)lhWork << endl;
#endif

  lwork = 24;
  lwork *= 1024 * 1024 * 1024;

  cout << "new mem lwork= " << lwork << ", lhWork=" << lhWork << endl;

  double *hWork;
  if (0 != lhWork)
  {
    hWork = (double *)malloc(lhWork);
  }

  // 分配dwork空间
  cudaMalloc(&dWork, lwork);

  status = cusolverDnXgesvd(cusolver_handle,
                            params,

                            jobu,
                            jobvt,

                            m,
                            n,
                            CUDA_R_64F,
                            dA,
                            m,
                            CUDA_R_64F,
                            dS,
                            CUDA_R_64F,
                            dU,
                            m,
                            CUDA_R_64F,
                            dVT,
                            n,
                            CUDA_R_64F,
                            dWork,
                            lwork,
                            hWork,
                            lhWork,
                            devInfo);

  g_cusolverSy2tr_Time = stopTimer();

  int info;
  cudaMemcpy(&info, devInfo, sizeof(int), cudaMemcpyDeviceToHost);

  cout << "status = " << status << ", info = " << info << endl;

#if MY_DEBUG
  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

#endif

#if MY_DEBUG
  double *hD;
  hD = (double *)malloc(n * sizeof(double));

  cudaMemcpy(hD, dS, n * sizeof(double), cudaMemcpyDeviceToHost);

  cudaDeviceSynchronize();

  // std::vector<double> hDV;

  std::cout << std::fixed << std::setprecision(14);
  std::vector<double> hDV(hD, hD + n); // 把数据从hD拷贝到vector
  std::sort(hDV.begin(), hDV.end());   // 对vector中的数据进行排序

  int count = 0;
  cout << "My SVD Value:" << endl;
  for (const auto &val : hDV)
  {
    if (count < 5 || count >= (n - 5))
    {
      std::cout << val << ' ';
    }
    count++;
  }
  std::cout << '\n';
#endif

  printf("Benchmark cusolverGeSVD %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_cusolverSy2tr_Time,
         8.0 * n * n * n / 3.0 / (g_cusolverSy2tr_Time * 1e9));

  if (0 != lhWork)
  {
    free(hWork);
  }

  cudaFree(dWork);
  cudaFree(dVT);
  cudaFree(dU);
  cudaFree(dS);
  cudaFree(dA);
}
