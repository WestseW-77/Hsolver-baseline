#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/sort.h>

#include <iomanip> // 包含操纵器的头文件
#include <iostream>

#include "fileOpTool.h"
#include "gen6DistributeMatrix.h"
#include "kernelOther.h"
#include "myBase.h"
#include <cusolverDn.h>

static __global__ void s2h(int m, int n, float *as, int ldas, __half *ah, int ldah)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;
  if (i < m && j < n)
  {
    ah[i + j * ldah] = __float2half(as[i + j * ldas]);
  }
}

static __global__ void s2d(int m, int n, float *as, int ldas, double *ad, int ldad)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;
  if (i < m && j < n)
  {
    ad[i + j * ldad] = double(as[i + j * ldas]);
  }
}

static __global__ void d2s(int m, int n, double *ad, int ldad, float *as, int ldas)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;
  if (i < m && j < n)
  {
    as[i + j * ldas] = float(ad[i + j * ldad]);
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

static __global__ void sqrtMatrixFloat(int m, int n, float *dA, int ldA)
{
  long int i = threadIdx.x + blockDim.x * blockIdx.x;
  long int j = threadIdx.y + blockDim.y * blockIdx.y;
  if (i < m && j < n)
  {
    dA[i + j * ldA] = abs(sqrt(abs(dA[i + j * ldA])));
    // dA[i + j * ldA] = sqrt(dA[i + j * ldA]);
  }
}

#define CALC_CUSOLVER 1
// #define MY_DEBUG 1

void useFP32EVD4_FP32SVD(const float *dA, long ldA, const double *ref_dS, long m, long n)
{
  float sone  = 1.0;
  float szero = 0.0;

  cusolverDnHandle_t cusolver_handle;
  cublasHandle_t cublas_handle;
  cusolverDnCreate(&cusolver_handle);
  cublasCreate(&cublas_handle);

  float *AAT;
  cudaMalloc(&AAT, sizeof(float) * m * m);

  startTimer();

  cublasSsyrk(cublas_handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, m, n, &sone, dA, m, &szero, AAT, m);

  float syr2kTime = stopTimer();

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  // 5. 对A^T*A进行特征值分解
  float *dSE;
  cudaMalloc((void **)&dSE, m * sizeof(float));

  int lsWork   = 0;
  float *sWork = nullptr;

  int svdinfo;
  int *info;
  cudaMalloc(&info, sizeof(int));

  cusolverStatus_t status;

#if CUSOLVER_LEGACY
  startTimer();
  status = cusolverDnSsyevd_bufferSize(cusolver_handle,
                                       CUSOLVER_EIG_MODE_NOVECTOR,
                                       CUBLAS_FILL_MODE_LOWER,
                                       m,
                                       AAT,
                                       m,
                                       dSE,
                                       &lsWork);

  std::cout << "cusolverDnSsyevd_bufferSize status=" << status << std::endl;

  cudaMalloc((void **)&sWork, lsWork * sizeof(float));

  status           = cusolverDnSsyevd(cusolver_handle,
                            CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER,
                            m,
                            AAT,
                            m,
                            dSE,
                            sWork,
                            lsWork,
                            info);
  float useEVDtime = stopTimer();
#else
  size_t workspaceInBytesOnDevice, workspaceInBytesOnHost;
  startTimer();
  status = cusolverDnXsyevd_bufferSize(cusolver_handle,
                                       NULL,
                                       CUSOLVER_EIG_MODE_NOVECTOR,
                                       CUBLAS_FILL_MODE_LOWER,

                                       m,
                                       CUDA_R_32F,
                                       AAT,
                                       m,

                                       CUDA_R_32F,
                                       dSE,

                                       CUDA_R_32F,

                                       &workspaceInBytesOnDevice,
                                       &workspaceInBytesOnHost);

  float *hWork;
  if (0 != workspaceInBytesOnHost)
  {
    hWork = (float *)malloc(workspaceInBytesOnHost);
  }

  std::cout << "mem lwork = " << workspaceInBytesOnDevice << ", lhWork" << workspaceInBytesOnHost
            << std::endl;

  // 分配dwork空间
  cudaMalloc(&sWork, workspaceInBytesOnDevice);

  status = cusolverDnXsyevd(cusolver_handle,
                            NULL,
                            CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER,

                            m,
                            CUDA_R_32F,
                            AAT,
                            m,

                            CUDA_R_32F,
                            dSE,

                            CUDA_R_32F,
                            sWork,
                            workspaceInBytesOnDevice,
                            hWork,
                            workspaceInBytesOnHost,
                            info);

  float useEVDtime = stopTimer();

  if (0 != workspaceInBytesOnHost)
  {
    free(hWork);
  }
#endif

  std::cout << "flaot EVD status=" << status << std::endl;

  cudaMemcpy(&svdinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  if (status != 0)
  {
    std::cerr << "float SVD failed with info = " << svdinfo << std::endl;
    return;
  }

  cudaFree(sWork);
  cudaFree(AAT);
  cudaFree(info);

  dim3 blockDim(32, 32);
  dim3 gridDim2((m + 31) / 32, 1);

  startTimer();
  // 6. 对特征值进行开平方
  sqrtMatrixFloat<<<gridDim2, blockDim>>>(m, 1, dSE, m);

  float sqrtMatrixTime = stopTimer();

  double *f2dS;
  cudaMalloc((void **)&f2dS, m * sizeof(double));

  s2d<<<gridDim2, blockDim>>>(m, 1, dSE, m, f2dS, m);

#if CALC_CUSOLVER

  double *dRef;
  cudaMalloc((void **)&dRef, m * sizeof(double));
  cudaMemcpy(dRef, ref_dS, m * sizeof(double), cudaMemcpyDeviceToDevice);

#if CALC_CUSOLVER
  thrust::device_ptr<double> d_dE(dRef);
  thrust::sort(d_dE, d_dE + m);
#endif

  // 7. 判断其正确性
  // 7.1 与cuSolver Dgesvd对比
  launchKernel_AminusB(gridDim2, blockDim, m, 1, dRef, m, f2dS, m);

  double res2;
  cublasDnrm2(cublas_handle, m, dRef, 1, &res2);

  std::cout << std::fixed << std::setprecision(20);
  std::cout << "myUseFP32EVD4FP32SVD comp cuSolver Dgesvd err: " << res2 / m << std::endl;
  std::cout << std::fixed << std::setprecision(12);

  printf("myUseFP32EVD4FP32SVD comp cuSolver Dgesvd err (science show): %.6e\n", res2 / m);

#endif
}

float g_cusolverSgeSVDTime = 0.0;

float g_cusolverDgeSVDTime = 0.0;

float g_ourUseEVD4SVDTime = 0.0;
float g_syr2kTime         = 0.0;
float g_useEVDtime        = 0.0;
float g_sqrtMatrixTime    = 0.0;

int main(int argc, char *argv[])
{
  long m, n, nb;

  int distributeType;

  float start, conditionNumber;

  if (argc < 6)
  {
    printf("Needs m, n, disType, start, condNum as inputs\n");
    return -1;
  }
  m               = atoi(argv[1]);
  n               = atoi(argv[2]);
  distributeType  = atoi(argv[3]);
  start           = atof(argv[4]);
  conditionNumber = atof(argv[5]);

  cusolverDnHandle_t cusolver_handle;
  cublasHandle_t cublas_handle;
  cusolverDnCreate(&cusolver_handle);
  cublasCreate(&cublas_handle);

  float *floatA;
  cudaMalloc(&floatA, sizeof(float) * m * n);

  // generateUniformMatrix(A, m, n);
  generateFloatMatrix(floatA, m, n, start, conditionNumber, distributeType);

  float *floatA4_FP32SVD;
  cudaMalloc(&floatA4_FP32SVD, sizeof(float) * m * n);
  cudaMemcpy(floatA4_FP32SVD, floatA, sizeof(float) * m * n, cudaMemcpyDeviceToDevice);

  double *doubleA;
  cudaMalloc(&doubleA, sizeof(double) * m * n);

  // 将矩阵A转换为双精度
  dim3 blockDim(32, 32);
  dim3 gridDim((m + 31) / 32, (n + 31) / 32);

  int svdinfo;
  int *info;
  cudaMalloc(&info, sizeof(int));

  long ldS = min(m, n);

  cusolverStatus_t status;

#if CALC_CUSOLVER
  s2d<<<gridDim, blockDim>>>(m, n, floatA, m, doubleA, m);

  double *doubleOriA;
  cudaMalloc(&doubleOriA, sizeof(double) * m * n);

  cudaMemcpy(doubleOriA, doubleA, sizeof(double) * m * n, cudaMemcpyDeviceToDevice);

  signed char jobu  = 'N'; // All M columns of U
  signed char jobvt = 'N'; // All N rows of VT

  // 1.对floatA进行SVD分解
  float *floatS;
  float *floatU;
  float *floatVT;

  cudaMalloc((void **)&floatS, ldS * sizeof(float));
  cudaMalloc((void **)&floatU, m * m * sizeof(float));
  cudaMalloc((void **)&floatVT, n * n * sizeof(float));

  startTimer();

  int lFloatWork = 0;
  cusolverDnSgesvd_bufferSize(cusolver_handle, m, n, &lFloatWork);

  float *floatWork = nullptr;
  cudaMalloc((void **)&floatWork, lFloatWork * sizeof(float));

  status = cusolverDnSgesvd(cusolver_handle,
                            jobu,
                            jobvt,
                            m,
                            n,
                            floatA,
                            m,
                            floatS,
                            floatU,
                            m,
                            floatVT,
                            n,
                            floatWork,
                            lFloatWork,
                            nullptr,
                            info);

  g_cusolverSgeSVDTime = stopTimer();

  std::cout << "float status=" << status << std::endl;

  cudaMemcpy(&svdinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  if (svdinfo != 0)
  {
    std::cerr << "float SVD failed with info = " << svdinfo << std::endl;
    return -1;
  }

  cudaFree(floatWork);
  cudaFree(floatU);
  cudaFree(floatVT);

  cudaFree(floatA);

  double *doubleS;
  double *doubleU;
  double *doubleVT;

  cudaMalloc((void **)&doubleS, ldS * sizeof(double));
  cudaMalloc((void **)&doubleU, m * m * sizeof(double));
  cudaMalloc((void **)&doubleVT, n * n * sizeof(double));

  startTimer();
  int lDoubleWork = 0;
  cusolverDnDgesvd_bufferSize(cusolver_handle, m, n, &lDoubleWork);

  double *doubleWork = nullptr;
  cudaMalloc((void **)&doubleWork, lDoubleWork * sizeof(double));

  status = cusolverDnDgesvd(cusolver_handle,
                            jobu,
                            jobvt,
                            m,
                            n,
                            doubleA,
                            m,
                            doubleS,
                            doubleU,
                            m,
                            doubleVT,
                            n,
                            doubleWork,
                            lDoubleWork,
                            nullptr,
                            info);

  g_cusolverDgeSVDTime = stopTimer();

  std::cout << "double status=" << status << std::endl;

  cudaMemcpy(&svdinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  if (svdinfo != 0)
  {
    std::cerr << "double SVD failed with info = " << svdinfo << std::endl;
    return -1;
  }

  cudaFree(doubleWork);
  cudaFree(doubleU);
  cudaFree(doubleVT);

  double *doubleOriS;
  cudaMalloc(&doubleOriS, sizeof(double) * ldS);

  cudaMemcpy(doubleOriS, doubleS, sizeof(double) * ldS, cudaMemcpyDeviceToDevice);

  double *doubleOriS4FP32SVD;
  cudaMalloc(&doubleOriS4FP32SVD, sizeof(double) * ldS);

  cudaMemcpy(doubleOriS4FP32SVD, doubleS, sizeof(double) * ldS, cudaMemcpyDeviceToDevice);

  // 3. 测试其正确性
  double *f2dS;
  cudaMalloc((void **)&f2dS, ldS * sizeof(double));

  dim3 gridDim2((ldS + 31) / 32, 1);
  s2d<<<gridDim2, blockDim>>>(ldS, 1, floatS, ldS, f2dS, ldS);

  launchKernel_AminusB(gridDim2, blockDim, ldS, 1, doubleS, ldS, f2dS, ldS);

  double res;
  cublasDnrm2(cublas_handle, ldS, doubleS, 1, &res);

  std::cout << std::fixed << std::setprecision(20);
  std::cout << "floatSVD err: " << res / ldS << std::endl;
  std::cout << std::fixed << std::setprecision(12);

  printf("floatSVD err (science show): %.6e\n", res / ldS);

  cudaFree(doubleS);
  cudaFree(floatS);
  // cudaFree(f2dS);
#else
  double *doubleOriA;
  cudaMalloc(&doubleOriA, sizeof(double) * m * n);

  s2d<<<gridDim, blockDim>>>(m, n, floatA, m, doubleOriA, m);

  cudaFree(floatA);

  // long int lDoubleWork = 0; //不能修改为long,修改为long就会有问题
  int lDoubleWork    = 0;
  double *doubleWork = nullptr;

  dim3 gridDim2((ldS + 31) / 32, 1);

#endif

  // 4. 计算A^T*A
  // 4.1 求出A^T

  double done  = 1.0;
  double dzero = 0.0;

  // 测试正交性
  // 求出A的转置
  startTimer();

  // // 计算A=A^T*A

  cublasDsyrk(cublas_handle,
              CUBLAS_FILL_MODE_LOWER,
              CUBLAS_OP_N,
              m,
              n,
              &done,
              doubleOriA,
              m,
              &dzero,
              doubleA,
              m);

  g_syr2kTime = stopTimer();

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  // cudaFree(doubleAT);
  cudaFree(doubleOriA);

  // 5. 对A^T*A进行特征值分解
  double *doubleE;
  cudaMalloc((void **)&doubleE, ldS * sizeof(double));

#if CUSOLVER_LEGACY
  startTimer();
  status = cusolverDnDsyevd_bufferSize(cusolver_handle,
                                       CUSOLVER_EIG_MODE_NOVECTOR,
                                       CUBLAS_FILL_MODE_LOWER,
                                       m,
                                       doubleA,
                                       m,
                                       doubleE,
                                       &lDoubleWork);

  std::cout << "double status=" << status << std::endl;

  cudaMalloc((void **)&doubleWork, lDoubleWork * sizeof(double));

  status       = cusolverDnDsyevd(cusolver_handle,
                            CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER,
                            m,
                            doubleA,
                            m,
                            doubleE,
                            doubleWork,
                            lDoubleWork,
                            info);
  g_useEVDtime = stopTimer();
#else
  size_t workspaceInBytesOnDevice, workspaceInBytesOnHost;
  startTimer();
  status = cusolverDnXsyevd_bufferSize(cusolver_handle,
                                       NULL,
                                       CUSOLVER_EIG_MODE_NOVECTOR,
                                       CUBLAS_FILL_MODE_LOWER,

                                       m,
                                       CUDA_R_64F,
                                       doubleA,
                                       m,

                                       CUDA_R_64F,
                                       doubleE,

                                       CUDA_R_64F,

                                       &workspaceInBytesOnDevice,
                                       &workspaceInBytesOnHost);

  double *hWork;
  if (0 != workspaceInBytesOnHost)
  {
    hWork = (double *)malloc(workspaceInBytesOnHost);
  }

  std::cout << "mem lwork = " << workspaceInBytesOnDevice << ", lhWork" << workspaceInBytesOnHost
            << std::endl;

  // 分配dwork空间
  cudaMalloc(&doubleWork, workspaceInBytesOnDevice);

  status = cusolverDnXsyevd(cusolver_handle,
                            NULL,
                            CUSOLVER_EIG_MODE_NOVECTOR,
                            CUBLAS_FILL_MODE_LOWER,

                            m,
                            CUDA_R_64F,
                            doubleA,
                            m,

                            CUDA_R_64F,
                            doubleE,

                            CUDA_R_64F,
                            doubleWork,
                            workspaceInBytesOnDevice,
                            hWork,
                            workspaceInBytesOnHost,
                            info);

  g_useEVDtime = stopTimer();

  if (0 != workspaceInBytesOnHost)
  {
    free(hWork);
  }
#endif

  std::cout << "double status=" << status << std::endl;

  cudaMemcpy(&svdinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  if (status != 0)
  {
    std::cerr << "double SVD failed with info = " << svdinfo << std::endl;
    return -1;
  }

  cudaFree(doubleWork);
  cudaFree(doubleA);
  cudaFree(info);

#if CALC_CUSOLVER
  thrust::device_ptr<double> d_dE(doubleOriS);
  thrust::sort(d_dE, d_dE + m);
#endif

  startTimer();
  // 6. 对特征值进行开平方
  sqrtMatrix<<<gridDim2, blockDim>>>(m, 1, doubleE, m);

  g_sqrtMatrixTime = stopTimer();

#if CALC_CUSOLVER
  // 7. 判断其正确性
  // 7.1 与cuSolver Dgesvd对比
  launchKernel_AminusB(gridDim2, blockDim, ldS, 1, doubleOriS, ldS, doubleE, ldS);

  double res2;
  cublasDnrm2(cublas_handle, ldS, doubleOriS, 1, &res2);

  std::cout << std::fixed << std::setprecision(20);
  std::cout << "myUseEVD4SVD comp cuSolver Dgesvd err: " << res2 / ldS << std::endl;
  std::cout << std::fixed << std::setprecision(12);

  printf("myUseEVD4SVD comp cuSolver Dgesvd err (science show): %.6e\n", res2 / ldS);

// 7.1 comp cuSolver Sgesvd对比
#if CALC_CUSOLVER
  thrust::device_ptr<double> d_dE2(f2dS);
  thrust::sort(d_dE2, d_dE2 + m);
#endif

  launchKernel_AminusB(gridDim2, blockDim, ldS, 1, doubleE, ldS, f2dS, ldS);

  double res3;
  cublasDnrm2(cublas_handle, ldS, doubleE, 1, &res3);

  std::cout << std::fixed << std::setprecision(20);
  std::cout << "myUseEVD4SVD comp cuSolver Sgesvd err: " << res3 / ldS << std::endl;
  std::cout << std::fixed << std::setprecision(12);

  printf("myUseEVD4SVD comp cuSolver Sgesvd err (science show): %.6e\n", res3 / ldS);

  printf("cuSolverSgesvd %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_cusolverSgeSVDTime,
         (4.0 * n * n * n / 3.0) / (g_cusolverSgeSVDTime * 1e9));

  printf("cuSolverDgesvd %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_cusolverDgeSVDTime,
         (4.0 * n * n * n / 3.0) / (g_cusolverDgeSVDTime * 1e9));
#endif

  useFP32EVD4_FP32SVD(floatA4_FP32SVD, m, doubleOriS4FP32SVD, m, n);

  CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  printf("ourUseEVD4SVD %ldx%ld syr2k takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_syr2kTime,
         (2.0 * n * n * n) / (g_syr2kTime * 1e9));
  printf("ourUseEVD4SVD %ldx%ld EVD takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_useEVDtime,
         (4.0 * n * n * n / 3.0) / (g_useEVDtime * 1e9));
  printf("ourUseEVD4SVD %ldx%ld sqrtMatrix takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_sqrtMatrixTime,
         n / (g_sqrtMatrixTime * 1e9));

  g_ourUseEVD4SVDTime = g_syr2kTime + g_useEVDtime + g_sqrtMatrixTime;
  printf("ourUseEVD4SVD %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_ourUseEVD4SVDTime,
         (4.0 * n * n * n / 3.0) / (g_ourUseEVD4SVDTime * 1e9));

  cudaFree(doubleE);

#if CALC_CUSOLVER
  cudaFree(doubleOriS);
  cudaFree(f2dS);
#endif
}