/*
 * @Author: WangHansheng@UESTC
 * @email_1: hansheng881001@gmail.com
 * @email_2: wanghansheng@std.uestc.edu.cn
 * @Date: 2024-09-27 09:58:30
 * @LastEditors: hansheng1001 hansheng1001@163.com
 * @LastEditTime: 2024-10-01 17:03:37
 * @FilePath: /QRFunc_Templet/src/SVD/my_SVD_2Side_SBR_V3.cu
 * @Description:
 *
 * Copyright (c) 2024 by WangHansheng@UESTC, All Rights Reserved.
 */

#include <algorithm> // std::sort
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "checkMetric.h"
#include "cusolver_util.h"
#include "fileOpTool.h"
#include "kernelOther.h"
#include "PanelQR.h"
#include "SVD_bugle_chasing_V2.h"
#include <mkl.h>
#include <omp.h>

using namespace std;

float g_WY_SBRTime = 0.0;

#define MY_DEBUG 0

// 算法说明
// 因为我们使用QR分解得到的wy是Q的wy,而更新尾矩阵需要使用$Q^T$. 所以正确的方法如下:

// 利用(I-w\*y')'A(I-w_2\*y_2') = (I-y\*w')A(I-w_2\*y_2')
// 令w_2 = u, y_2 = v
// 则(I-y\*w')A(I-u\*v') = A - yw'A - Auv' + yw'Auv'
// 令z = A'w, x = Au - yw'Au
// 令Z_new=[Z|z],Y_new=[Y|y], X_new=[X|x], V_new=[V|v]
// 则A_new = A - YZ' - XV'

// 步骤1：使用A_new = A - YZ' - XV'对left_block进行更新
// 步骤2：对left_block进行分解,得到w和y
// 步骤3：利用z=A_new'\*w=(A - YZ' - XV')'\*w求出z
// 步骤4：利用A- Y_new*Z_new' - XV'=A-[Y|y][Z|z]'-XV'=A-YZ'-yz'-XV'=A-YZ'-XV'-y(A_new'w)'
// =(I-yw')A_new对up_block进行更新 步骤5：对up_block进行更新，得到u和v
// 步骤6：利用x=A_new\*u-yw'A_new\*u=(I-yw')A_new\*u=(A- Y_new\*Z_new' - XV')u求出x

// 步骤7：重复步骤1到步骤6，积攒Z、Y、X、V

// 步骤8：当积攒到足够的Z、Y、X、V后，直接对所有的尾矩阵进行更新
template <typename T>
void my_SVD_2Side_SBR_V3(cusolverDnHandle_t cusolver_handle,
                         cublasHandle_t cublas_handle,
                         int n,
                         long b,
                         long nb,
                         T *dA,
                         T *dOA,
                         long ldA,
                         T *dW,
                         long ldW,
                         T *dY,
                         long ldY,
                         T *dZ,
                         long ldZ,

                         T *dRW,
                         long ldRW,
                         T *dRY,
                         long ldRY,
                         T *dX,
                         long ldX,

                         T *dR,
                         long ldR,
                         T *work,
                         T *workPanel,
                         int *info)
{

  if ((0 != (n % nb)) || (0 != (nb % b)))
  {
    cout << "n must be diviable by nb, nb must be diviable by b!" << endl;
    return;
  }

  cudaDataType_t cuda_data_type;
  cublasComputeType_t cublas_compute_type;

  if (std::is_same<T, double>::value)
  {
    cuda_data_type      = CUDA_R_64F;
    cublas_compute_type = CUBLAS_COMPUTE_64F;
  }
  else if (std::is_same<T, float>::value)
  {
    cuda_data_type      = CUDA_R_32F;
    cublas_compute_type = CUBLAS_COMPUTE_32F;
  }
  else if (std::is_same<T, half>::value)
  {
    cuda_data_type      = CUDA_R_16F;
    cublas_compute_type = CUBLAS_COMPUTE_16F;
  }

  T tone    = 1.0;
  T tzero   = 0.0;
  T tnegone = -1.0;

  for (int i = 0; i < nb && i < n; i += b)
  {
    // 步骤1：使用A_new = A - YZ' - XV'对left_block进行更新
    if (0 != i)
    {
      // left_block的维度: (n-i) x b; 起始位置: dA + i + i * ldA
      // Y的维度为: n x i; 起始位置: dY
      // Z的维度为: n x i; 起始位置: dZ

      // 1.1 先计算A_new = A - YZ'
      // 注意:我们计算的维度只有left_block的维度(n-i) x b, 起始位置也是dA + i + i * ldA
      // Y的维度为: n x i; 起始位置: dY
      // Z的维度为: n x i; 起始位置: dZ
      // YZ'最后的结果行由Y决定，列由Z'决定;所以Y可以缩小维度为n-i x i, 起始位置为dY + i;
      // Z'也可以压缩, 起始位置为dZ + i

      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_T,
                   n - i,
                   b,
                   i,

                   &tnegone,
                   dY + i,
                   cuda_data_type,
                   ldY,

                   dZ + i,
                   cuda_data_type,
                   ldZ,

                   &tone,
                   dA + i + i * ldA,
                   cuda_data_type,
                   ldA,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);

      // 1.2 计算A_new = A - YZ' - XV'
      // 令A-YZ' = work, 所以A_new = work - XV'
      // X的维度为: n x i; 起始位置: dX
      // V的维度为: n x i; 起始位置: dV
      // XV'最后的结果行由X决定，列由V'决定;所以Y可以缩小维度为n-i x i, 起始位置为dY + i;
      // V'也可以压缩为ixb, 起始位置为dV + i
      // 注意我们的V是存放到了dRY中的
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_T,
                   n - i,
                   b,
                   i,

                   &tnegone,
                   dX + i,
                   cuda_data_type,
                   ldX,

                   dRY + i,
                   cuda_data_type,
                   ldRY,

                   &tone,
                   dA + i + i * ldA,
                   cuda_data_type,
                   ldA,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);
    }

    // 步骤2：对left_block进行分解,得到w和y
    // 2.1 对left_block进行QR分解, dA中存放的是Y, dW中存放的W，dR中存放的是R
    panelQR<T>(cusolver_handle,
               cublas_handle,
               n - i,
               b,
               dA + i + i * ldA,
               ldA,
               dW + i + i * ldW,
               ldW,
               dR,
               ldR,
               work,
               info);

    // 2.2 将dA中的Y拷贝到dY中
    dim3 gridDim((n - i + 31) / 32, (b + 31) / 32);
    dim3 blockDim(32, 32);
    launchKernel_copyMatrix(gridDim,
                            blockDim,
                            n - i,
                            b,
                            dA + i + i * ldA,
                            ldA,
                            dY + i + i * ldY,
                            ldY);

    // 2.3 复制R到dA的右上部分
    //  同时把dA的左下部分置为0
    launchKernel_getU(gridDim, blockDim, n - i, b, dR, ldR, dA + i + i * ldA, ldA);

    // 步骤3：利用z=A_new'\*w=(OA - YZ' - XV')'\*w求出z
    // z = OA'*w - ZY'w - VX'w
    // 3.1 计算z = OA'*w -> z
    // w的维度: n-i x b,
    // OA'的维度为: nxn, 由于w的[1:i,]部分为0,所以只需要计算OA'的[,i+1:n]部分
    // OA的维度为: (n-i)xn, 起始位置为dOA +i
    cublasGemmEx(cublas_handle,
                 CUBLAS_OP_T,
                 CUBLAS_OP_N,
                 n,
                 b,
                 n - i,

                 &tone,
                 dOA + i,
                 cuda_data_type,
                 ldA,

                 dW + i + i * ldW,
                 cuda_data_type,
                 ldW,

                 &tzero,
                 dZ + i * ldZ,
                 cuda_data_type,
                 ldZ,

                 cublas_compute_type,
                 CUBLAS_GEMM_DEFAULT);

    // 3.2 计算z = OA'*w - ZY'w - VX'w
    // OA*w = z, z = z- ZY'w - VX'w
    if (0 != i)
    {
      // 3.2.1 计算Y'w -> work
      // w的维度为：n-i x b, 其实位置为dW + i + i * ldW
      // Y的维度: n x i; 起始位置: dZ
      // 由于w的[1:i,]部分为0,所以只需要计算Y'的[,i+1:n]部分
      // 所以Y'的维度为：i x (n-i); 起始位置为dY + i
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_T,
                   CUBLAS_OP_N,
                   i,
                   b,
                   n - i,

                   &tone,
                   dY + i,
                   cuda_data_type,
                   ldY,

                   dW + i + i * ldW,
                   cuda_data_type,
                   ldW,

                   &tzero,
                   work,
                   cuda_data_type,
                   i,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);

      // 3.2.2 计算z = z - Z*work
      // Z的维度: n x i; 起始位置: dZ
      // work的维度：i x b
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_N,
                   n,
                   b,
                   i,

                   &tnegone,
                   dZ,
                   cuda_data_type,
                   ldZ,

                   work,
                   cuda_data_type,
                   i,

                   &tone,
                   dZ + i * ldZ,
                   cuda_data_type,
                   ldZ,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);

      // 3.2.3 计算X'w -> work
      // w的维度为：n-i x b, 其实位置为dW + i + i * ldW
      // X的维度: n x i; 起始位置: dX
      // 由于w的[1:i,]部分为0,所以只需要计算X'的[,i+1:n]部分
      // 所以X'的维度为：i x (n-i); 起始位置为dX + i
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_T,
                   CUBLAS_OP_N,
                   i,
                   b,
                   n - i,

                   &tone,
                   dX + i,
                   cuda_data_type,
                   ldX,

                   dW + i + i * ldW,
                   cuda_data_type,
                   ldW,

                   &tzero,
                   work,
                   cuda_data_type,
                   i,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);

      // 3.2.4 计算z = z - V*work
      // V的维度: n x i; 起始位置: dRY
      // work的维度：i x b
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_N,
                   n,
                   b,
                   i,

                   &tnegone,
                   dRY,
                   cuda_data_type,
                   ldRY,

                   work,
                   cuda_data_type,
                   i,

                   &tone,
                   dZ + i * ldZ,
                   cuda_data_type,
                   ldZ,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);
    }

    if (i == (n - b))
    {
      break;
    }

    // 步骤4：利用A- Y_new*Z_new' - XV'=A-[Y|y][Z|z]'-XV'=A-YZ'-yz'-XV'=A-YZ'-XV'-y(A_new'w)'
    // =(I-yw')A_new对up_block进行更新

    // 4.1 计算A =A- Y_new*Z_new'
    // 由于只需要对up_block进行更新, Y_new*Z_new'行数由Y_new决定,列数由Z_new'决定
    // up_block的维度: b x (n-i-b); 起始位置: dA + i + (i + b) * ldA
    // Y_new的维度: b x (i+b); 起始位置: dY+i
    // Z_new'的维度: (i+b) x (n - i - b); 起始位置: dZ + i + b
    cublasGemmEx(cublas_handle,
                 CUBLAS_OP_N,
                 CUBLAS_OP_T,
                 b,
                 n - i - b,
                 i + b,

                 &tnegone,
                 dY + i,
                 cuda_data_type,
                 ldY,

                 dZ + i + b,
                 cuda_data_type,
                 ldZ,

                 &tone,
                 dA + i + (i + b) * ldA,
                 cuda_data_type,
                 ldA,

                 cublas_compute_type,
                 CUBLAS_GEMM_DEFAULT);

    // 令A = A - Y_new*Z_new'
    // 4.2 计算A = A - XV'
    // 由于只需要对up_block进行更新
    // up_block的维度: b x (n-i-b); 起始位置: dA + i + (i + b) * ldA
    // X的维度: b x i; 起始位置: dX+i
    // V'的维度: i x (n-i-b); 起始位置: dV + i + b
    if (0 != i)
    {
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_T,
                   b,
                   n - i - b,
                   i,

                   &tnegone,
                   dX + i,
                   cuda_data_type,
                   ldX,

                   dRY + i + b,
                   cuda_data_type,
                   ldRY,

                   &tone,
                   dA + i + (i + b) * ldA,
                   cuda_data_type,
                   ldA,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);
    }

    // 步骤5：对up_block进行更新，得到u和v, u存放在dRW中, v存放在dRY中
    dim3 gridDim1((b + 31) / 32, ((n - i - b) + 31) / 32);
    // dim3 blockDim1(32, 32);
    launchKernel_copyMatrixAToTranpB(gridDim1,
                                     blockDim,
                                     b,
                                     n - i - b,
                                     dA + i + (i + b) * ldA,
                                     ldA,
                                     workPanel,
                                     n - i - b);

    panelQR<T>(cusolver_handle,
               cublas_handle,
               n - i - b,
               b,
               workPanel,
               n - i - b,
               dRW + (i + b) + i * ldW,
               ldRW,
               dR,
               ldR,
               work,
               info);

    // 5.3 将workPanel中的Y拷贝到dRY中
    dim3 gridDim2(((n - i - b) + 31) / 32, (b + 31) / 32);
    launchKernel_copyMatrix(gridDim2,
                            blockDim,
                            n - i - b,
                            b,
                            workPanel,
                            n - i - b,
                            dRY + (i + b) + i * ldRY,
                            ldRY);

    // 复制R到workPanel的右上部分
    // 同时把workPanel的左下部分置为0
    launchKernel_getU(gridDim2, blockDim, n - i - b, b, dR, ldR, workPanel, n - i - b);

    // 将workPanel复制会up_panel
    launchKernel_copyMatrixAToTranpB(gridDim2,
                                     blockDim,
                                     n - i - b,
                                     b,
                                     workPanel,
                                     n - i - b,
                                     dA + i + (i + b) * ldA,
                                     ldA);

    // 步骤6：利用x=A_new\*u-yw'A_new\*u=(I-yw')A_new\*u=(A- Y_new\*Z_new' - XV')u求出x
    // x = OA*u - Y_new\*Z_new'u - XV'u
    // 6.1 计算x = OA*u -> x
    // u的维度: (n-i-b) x b,
    // OA的维度为: nxn, 由于x的[1:i+b,]部分为0,所以只需要计算OA的[,i+b+1:n]部分
    cublasGemmEx(cublas_handle,
                 CUBLAS_OP_N,
                 CUBLAS_OP_N,
                 n,
                 b,
                 n - i - b,

                 &tone,
                 dOA + (i + b) * ldA,
                 cuda_data_type,
                 ldA,

                 dRW + (i + b) + i * ldW,
                 cuda_data_type,
                 ldRW,

                 &tzero,
                 dX + i * ldX,
                 cuda_data_type,
                 ldX,

                 cublas_compute_type,
                 CUBLAS_GEMM_DEFAULT);

    // 6.2 计算x = OA*u - Y_new\*Z_new'u - XV'u
    // OA*u = x, x = x - Y_new\*Z_new'u - XV'u

    // 6.2.1 计算Z_new'u -> work
    // u的维度为：(n-i-b) x b, 其实位置为dRW + i + b + i * ldW
    // Z_new的维度: n x (i+b); 起始位置: dZ
    // 由于u的[1:i+b,]部分为0,所以只需要计算Z_new'的[,i+b+1:n]部分
    // 所以Z_new'的维度为：(i+b) x (n-i-b); 起始位置为dZ + i + b
    cublasGemmEx(cublas_handle,
                 CUBLAS_OP_T,
                 CUBLAS_OP_N,
                 i + b,
                 b,
                 n - i - b,

                 &tone,
                 dZ + i + b,
                 cuda_data_type,
                 ldZ,

                 dRW + (i + b) + i * ldW,
                 cuda_data_type,
                 ldRW,

                 &tzero,
                 work,
                 cuda_data_type,
                 i + b,

                 cublas_compute_type,
                 CUBLAS_GEMM_DEFAULT);

    // 6.2.2 计算x = x - Y_new\*work
    // Y_new的维度: n x (i+b); 起始位置: dY
    // work的维度：i+b x b
    cublasGemmEx(cublas_handle,
                 CUBLAS_OP_N,
                 CUBLAS_OP_N,
                 n,
                 b,
                 i + b,

                 &tnegone,
                 dY,
                 cuda_data_type,
                 ldY,

                 work,
                 cuda_data_type,
                 i + b,

                 &tone,
                 dX + i * ldX,
                 cuda_data_type,
                 ldX,

                 cublas_compute_type,
                 CUBLAS_GEMM_DEFAULT);

    if (0 != i)
    {
      // 6.2.3 计算V'u -> work
      // u的维度为：(n-i-b) x b, 其实位置为dRW + i + b + i * ldW
      // V的维度: n x i; 起始位置: dRY
      // 由于u的[1:i,]部分为0,所以只需要计算V'的[,i+1:n]部分
      // 所以V'的维度为：i x (n-i-b); 起始位置为dRY + i + b
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_T,
                   CUBLAS_OP_N,
                   i,
                   b,
                   n - i - b,

                   &tone,
                   dRY + i + b,
                   cuda_data_type,
                   ldRY,

                   dRW + (i + b) + i * ldW,
                   cuda_data_type,
                   ldRW,

                   &tzero,
                   work,
                   cuda_data_type,
                   i,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);

      // 6.2.4 计算x = x - X*work
      // X的维度: n x i; 起始位置: dX
      // work的维度：i x b
      cublasGemmEx(cublas_handle,
                   CUBLAS_OP_N,
                   CUBLAS_OP_N,
                   n,
                   b,
                   i,

                   &tnegone,
                   dX,
                   cuda_data_type,
                   ldX,

                   work,
                   cuda_data_type,
                   i,

                   &tone,
                   dX + i * ldX,
                   cuda_data_type,
                   ldX,

                   cublas_compute_type,
                   CUBLAS_GEMM_DEFAULT);
    }

    // 步骤7：重复步骤1到步骤6，积攒Z、Y、X、V
  }

  if (n == nb)
  {
    return;
  }

  // 步骤8：当积攒到足够的Z、Y、X、V后，直接对所有的尾矩阵进行更新
  // 使用A_new = A - YZ' - XV'对tail_block进行更新

  // 8.1 先计算A_new = A - YZ'
  // tail_block的维度: n - nb x (n-nb); 起始位置: dA + nb + nb * ldA
  // Y的维度为: n x nb; 起始位置: dY
  // Z的维度为: n x nb; 起始位置: dZ
  // 不需要全部计算,所以Y可以缩小维度为n-nb x nb, 起始位置为dY + nb;
  // Z'也可以压缩, 起始位置为dZ + nb

  cublasGemmEx(cublas_handle,
               CUBLAS_OP_N,
               CUBLAS_OP_T,
               n - nb,
               n - nb,
               nb,

               &tnegone,
               dY + nb,
               cuda_data_type,
               ldY,

               dZ + nb,
               cuda_data_type,
               ldZ,

               &tone,
               dA + nb + nb * ldA,
               cuda_data_type,
               ldA,

               cublas_compute_type,
               CUBLAS_GEMM_DEFAULT);

  // 8.2 计算A_new = A - YZ' - XV'
  // 令A-YZ' = work, 所以A_new = work - XV'
  // X的维度为: n x nb; 起始位置: dX
  // V的维度为: n x nb; 起始位置: dRY
  // XV'最后的结果行由X决定，列由V'决定;所以Y可以缩小维度为n-nb x nb, 起始位置为dY + nb;
  // V'也可以压缩为nbxb, 起始位置为dRY + nb

  cublasGemmEx(cublas_handle,
               CUBLAS_OP_N,
               CUBLAS_OP_T,
               n - nb,
               n - nb,
               nb,

               &tnegone,
               dX + nb,
               cuda_data_type,
               ldX,

               dRY + nb,
               cuda_data_type,
               ldRY,

               &tone,
               dA + nb + nb * ldA,
               cuda_data_type,
               ldA,

               cublas_compute_type,
               CUBLAS_GEMM_DEFAULT);

  // 步骤9: 循环调用自己，直到所有的尾矩阵都更新完毕
  // 拷贝dA到dOA
  dim3 copyGridDim((n - nb + 31) / 32, (n - nb + 31) / 32);
  dim3 copyBlockDim(32, 32);
  launchKernel_copyMatrix(copyGridDim,
                          copyBlockDim,
                          n - nb,
                          n - nb,
                          dA + nb + nb * ldA,
                          ldA,
                          dOA + nb + nb * ldA,
                          ldA);

  dA += nb + nb * ldA;
  dOA += nb + nb * ldA;

  // dW += nb + nb * ldW;
  // dY += nb + nb * ldY;
  dZ += nb + nb * ldZ;

  // dRW += nb + nb * ldRW;
  // dRY += nb + nb * ldRY;
  dX += nb + nb * ldX;

  n = n - nb;

  my_SVD_2Side_SBR_V3(cusolver_handle,
                      cublas_handle,
                      n,
                      b,
                      nb,
                      dA,
                      dOA,
                      ldA,
                      dW,
                      ldW,
                      dY,
                      ldY,
                      dZ,
                      ldZ,

                      dRW,
                      ldRW,
                      dRY,
                      ldRY,
                      dX,
                      ldX,

                      dR,
                      ldR,
                      work,
                      workPanel,
                      info);
}

template <typename T>
int my_SVD(long m, long n, long b, long nb)
{

  using data_type = T;

  cout << "My SVD 2 Side SBR:" << endl;
  cout << "m: " << m << ", n: " << n << ", b: " << b << ", nb: " << nb << endl;

  // cudaSetDevice(4);

  cusolverDnHandle_t cusolver_handle;
  cublasHandle_t cublas_handle;

  cusolverDnCreate(&cusolver_handle);
  cublasCreate(&cublas_handle);

  data_type *dA;
  long ldA = m;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dA), sizeof(data_type) * m * n));

  // 使用cuda的方式生成随机矩阵
  generateUniformMatrix(dA, m, n);

  data_type *dOA;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dOA), sizeof(data_type) * m * n));
  CUDA_CHECK(cudaMemcpy(dOA, dA, sizeof(data_type) * m * n, cudaMemcpyDeviceToDevice));

#if MY_DEBUG
  printf("OA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, m, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * m, m, 3, 3);
#endif

#if 1
  data_type *dWork, *dR, *dW, *dY;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dWork), sizeof(data_type) * m * b));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dR), sizeof(data_type) * m * b));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dW), sizeof(data_type) * m * nb));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dY), sizeof(data_type) * m * nb));

  data_type *dZ;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dZ), sizeof(data_type) * m * n));

  data_type *dRW, *dRY, *dWorkPanel;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dRW), sizeof(data_type) * n * nb));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dRY), sizeof(data_type) * n * nb));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dWorkPanel), sizeof(data_type) * n * b));

  data_type *dX;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dX), sizeof(data_type) * m * n));

  int *info;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&info), sizeof(int)));

  long ldW, ldY, ldR;
  ldW = ldY = ldR = m;

  long ldZ = m;

  long ldRW, ldRY;
  ldRW = ldRY = n;

  long ldX = n;

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  startTimer();

  // 将full转换为band
  my_SVD_2Side_SBR_V3(cusolver_handle,
                      cublas_handle,
                      n,
                      b,
                      nb,
                      dA,
                      dOA,
                      ldA,
                      dW,
                      ldW,
                      dY,
                      ldY,
                      dZ,
                      ldZ,

                      dRW,
                      ldRW,
                      dRY,
                      ldRY,
                      dX,
                      ldX,

                      dR,
                      ldR,
                      dWork,
                      dWorkPanel,
                      info);

  g_WY_SBRTime = stopTimer();

  // #if MY_DEBUG
  printf("SY_SVD_SBR dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * ldA, ldA, 3, 3);

  // #endif

  cudaFree(dWork);
  cudaFree(dR);
  cudaFree(dW);
  cudaFree(dY);

  cudaFree(dRW);
  cudaFree(dRY);
  cudaFree(dWorkPanel);

  cudaFree(dX);
  cudaFree(dZ);
  cudaFree(dOA);

  cudaFree(info);
#endif

#if 1

  int dev                = 0;
  int supportsCoopLaunch = 0;
  cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch, dev);

  printf("Device %d supports cooperative launch: %s\n", dev, supportsCoopLaunch ? "true" : "false");

  // 这个就是最多创建的块数
  int numBlocksPerSm = 0;
  // Number of threads my_kernel will be launched with
  int numThreads = 32 * 32;
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocksPerSm,
    SVD_kernel_bugle_chasing_one_time_CoG_V3<data_type, 32>,
    numThreads,
    0);

  // launch
  int blockNum = numBlocksPerSm * deviceProp.multiProcessorCount;

  printf("maxThreadsPerBlock: %d\n", deviceProp.maxThreadsPerBlock);
  printf("multiProcessorCount: %d\n", deviceProp.multiProcessorCount);
  printf("numBlocksPerSm: %d\n", numBlocksPerSm);

  // printf("numBlocksPerSm: %d\n", numBlocksPerSm);
  printf("blockNum: %d\n", blockNum);

  startTimer();
  void *kernelArgs[] = {
    (void *)&n,
    (void *)&b,
    (void *)&dA,
    (void *)&ldA,
    (void *)&blockNum,
  };
  dim3 dimBlock(32, 32, 1);
  dim3 dimGrid(blockNum, 1, 1);
  cudaLaunchCooperativeKernel((void *)SVD_kernel_bugle_chasing_one_time_CoG_V3<data_type, 32>,
                              dimGrid,
                              dimBlock,
                              kernelArgs);

  float g_SVD_BC_Time = stopTimer();

  printf("BC dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * ldA, ldA, 3, 3);

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  // kernel_SVD_BC_CopyVolatileMatrixBack2Matrix<<<gridDim0, blockDim0>>>(m, n, dA, ldA, lvdA);

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

#if MY_DEBUG
  printf("SY_SVD_BC dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, m, n);
#endif

#endif

  data_type *dD, *dE;
  cudaMalloc(&dD, sizeof(data_type) * n);
  cudaMalloc(&dE, sizeof(data_type) * (n - 1));

  dim3 blockDim(32);
  dim3 gridDim((n + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim, blockDim, n, n, dA, ldA, dD);

  dim3 gridDim1(((n - 1) + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim1, blockDim, n - 1, n - 1, dA + ldA, ldA, dE);

  double *hS, *hE, *hU, *hVT;
  hS  = (double *)malloc(sizeof(double) * n);
  hE  = (double *)malloc(sizeof(double) * (n - 1));
  hU  = (double *)malloc(sizeof(double) * m * m);
  hVT = (double *)malloc(sizeof(double) * n * n);

  cudaMemcpy(hS, dD, sizeof(double) * n, cudaMemcpyDeviceToHost);
  cudaMemcpy(hE, dE, sizeof(double) * (n - 1), cudaMemcpyDeviceToHost);

  cudaFree(dA);
  cudaFree(dD);
  cudaFree(dE);

#if 1
  // 调用LAPACK库中的分治法求解SVD
  double *dummy;
  int *idummy;

  int hInfo;

  std::cout << "LAPACK DC:" << endl;

  startTimer();
  hInfo = LAPACKE_dbdsdc(LAPACK_COL_MAJOR, 'U', 'N', n, hS, hE, hU, m, hVT, n, dummy, idummy);
  float g_lapackDCTime = stopTimer();

#endif

  std::cout << std::fixed << std::setprecision(14);

  std::vector<double> hDV(hS, hS + n); // 把数据从hD拷贝到vector

  int count = 0;

  std::cout << "Diag Value:" << endl;
  for (const auto &val : hDV)
  {
    if ((count < 5) || (count >= (n - 5)))
    {
      std::cout << val << ' ';
    }

    count++;
  }
  std::cout << '\n';

  std::vector<double> hEV(hE, hE + n - 1); // 把数据从hD拷贝到vector
  // std::sort(hEV.begin(), hEV.end());       // 对vector中的数据进行排序

  count = 0;
  std::cout << "Super diag:" << std::endl;
  for (const auto &val : hEV)
  {
    if ((count < 5) || (count >= (n - 5)))
    {
      std::cout << val << ' ';
    }

    count++;
  }

  std::cout << std::endl;

  printf("My SBR(acculumate) aglorithim size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_WY_SBRTime,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_WY_SBRTime * 1e9));

  printf("My BC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_SVD_BC_Time,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_SVD_BC_Time * 1e9));

  printf("Lapack DC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_lapackDCTime,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_lapackDCTime * 1e9));

  float ms = g_SVD_BC_Time + g_WY_SBRTime;

  printf("My SBR+BC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         ms,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (ms * 1e9));

  float totalMs = ms + g_lapackDCTime;

  printf("SVD size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         totalMs,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (totalMs * 1e9));

  free(hS);
  free(hE);
  free(hU);
  free(hVT);
}

template int my_SVD<double>(long m, long n, long b, long nb);

template <>
int my_SVD<float>(long m, long n, long b, long nb)
{

  using data_type = float;

  cout << "My SVD 2 Side SBR:" << endl;
  cout << "m: " << m << ", n: " << n << ", b: " << b << ", nb: " << nb << endl;

  cusolverDnHandle_t cusolver_handle;
  cublasHandle_t cublas_handle;

  cusolverDnCreate(&cusolver_handle);
  cublasCreate(&cublas_handle);

  data_type *dA;
  long ldA = m;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dA), sizeof(data_type) * m * n));

  // 使用cuda的方式生成随机矩阵
  generateUniformMatrix(dA, m, n);

  data_type *dOA;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dOA), sizeof(data_type) * m * n));
  CUDA_CHECK(cudaMemcpy(dOA, dA, sizeof(data_type) * m * n, cudaMemcpyDeviceToDevice));

#if MY_DEBUG
  printf("OA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, m, 3, 3);

  // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * m, m, 3, 3);
#endif

#if 1
  data_type *dWork, *dR, *dW, *dY;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dWork), sizeof(data_type) * m * b));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dR), sizeof(data_type) * m * b));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dW), sizeof(data_type) * m * n));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dY), sizeof(data_type) * m * n));

  data_type *dZ;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dZ), sizeof(data_type) * m * n));
  // cudaMalloc(&dZ, sizeof(double) * m * n);

  data_type *dRW, *dRY, *dWorkPanel;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dRW), sizeof(data_type) * n * n));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dRY), sizeof(data_type) * n * n));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dWorkPanel), sizeof(data_type) * n * b));

  data_type *dX;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&dX), sizeof(data_type) * m * n));
  // cudaMalloc(&dX, sizeof(double) * m * n);

  int *info;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&info), sizeof(int)));
  // cudaMalloc(&info, sizeof(int));

  long ldW, ldY, ldR;
  ldW = ldY = ldR = m;

  long ldZ = m;

  long ldRW, ldRY;
  ldRW = ldRY = n;

  long ldX = n;

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  startTimer();

  // 将full转换为band
  my_SVD_2Side_SBR_V3(cusolver_handle,
                      cublas_handle,
                      n,
                      b,
                      nb,
                      dA,
                      dOA,
                      ldA,
                      dW,
                      ldW,
                      dY,
                      ldY,
                      dZ,
                      ldZ,

                      dRW,
                      ldRW,
                      dRY,
                      ldRY,
                      dX,
                      ldX,

                      dR,
                      ldR,
                      dWork,
                      dWorkPanel,
                      info);

  g_WY_SBRTime = stopTimer();

  printf("debug SBR %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_WY_SBRTime,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_WY_SBRTime * 1e9));

  // #if MY_DEBUG
  printf("SY_SVD_SBR dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * ldA, ldA, 3, 3);

  // printDeviceMatrixV2(dA, ldA, m, n);

  // #endif

  cudaFree(dWork);
  cudaFree(dR);
  cudaFree(dW);
  cudaFree(dY);

  cudaFree(dRW);
  cudaFree(dRY);
  cudaFree(dWorkPanel);

  cudaFree(dX);
  cudaFree(dZ);
  cudaFree(dOA);

  cudaFree(info);
#endif

#if 1

  int dev                = 0;
  int supportsCoopLaunch = 0;
  cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch, dev);

  printf("Device %d supports cooperative launch: %s\n", dev, supportsCoopLaunch ? "true" : "false");

  // 这个就是最多创建的块数

  int numBlocksPerSm = 0;
  // Number of threads my_kernel will be launched with
  int numThreads = 32 * 32;
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocksPerSm,
    SVD_kernel_bugle_chasing_one_time_CoG_V3<data_type, 32>,
    numThreads,
    0);

  // launch
  int blockNum = numBlocksPerSm * deviceProp.multiProcessorCount;

  printf("maxThreadsPerBlock: %d\n", deviceProp.maxThreadsPerBlock);
  printf("multiProcessorCount: %d\n", deviceProp.multiProcessorCount);
  printf("numBlocksPerSm: %d\n", numBlocksPerSm);

  // printf("numBlocksPerSm: %d\n", numBlocksPerSm);
  printf("blockNum: %d\n", blockNum);

  startTimer();
  void *kernelArgs[] = {
    (void *)&n,
    (void *)&b,
    (void *)&dA,
    (void *)&ldA,
    (void *)&blockNum,
  };
  dim3 dimBlock(32, 32, 1);
  dim3 dimGrid(blockNum, 1, 1);
  cudaLaunchCooperativeKernel((void *)SVD_kernel_bugle_chasing_one_time_CoG_V3<data_type, 32>,
                              dimGrid,
                              dimBlock,
                              kernelArgs);

  float g_SVD_BC_Time = stopTimer();

  // printf("SY_BC_CPY dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, 3, 3);

  // // 打印结尾的3x3个元素
  printDeviceMatrixV2(dA + (m - 3) + (n - 3) * ldA, ldA, 3, 3);

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

  CUDA_CHECK(cudaGetLastError());
  cudaDeviceSynchronize();

#if MY_DEBUG
  printf("SY_SVD_BC dA:\n");
  // 打印开头的3x3个元A
  printDeviceMatrixV2(dA, ldA, m, n);
#endif

#endif

  data_type *dD, *dE;
  cudaMalloc(&dD, sizeof(data_type) * n);
  cudaMalloc(&dE, sizeof(data_type) * (n - 1));

  dim3 blockDim(32);
  dim3 gridDim((n + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim, blockDim, n, n, dA, ldA, dD);

  dim3 gridDim1(((n - 1) + 31) / 32);
  launch_kernel_cpyATr2Vector(gridDim1, blockDim, n - 1, n - 1, dA + ldA, ldA, dE);

  data_type *hS, *hE, *hU, *hVT;
  hS  = (data_type *)malloc(sizeof(data_type) * n);
  hE  = (data_type *)malloc(sizeof(data_type) * (n - 1));
  hU  = (data_type *)malloc(sizeof(data_type) * m * m);
  hVT = (data_type *)malloc(sizeof(data_type) * n * n);

  cudaMemcpy(hS, dD, sizeof(data_type) * n, cudaMemcpyDeviceToHost);
  cudaMemcpy(hE, dE, sizeof(data_type) * (n - 1), cudaMemcpyDeviceToHost);

  cudaFree(dA);
  cudaFree(dD);
  cudaFree(dE);

#if 1
  // 调用LAPACK库中的分治法求解SVD
  data_type *dummy;
  int *idummy;

  int hInfo;

  std::cout << "LAPACK DC:" << endl;

  startTimer();
  hInfo = LAPACKE_sbdsdc(LAPACK_COL_MAJOR, 'U', 'N', n, hS, hE, hU, m, hVT, n, dummy, idummy);
  float g_lapackDCTime = stopTimer();

#endif

  std::cout << std::fixed << std::setprecision(14);

  std::vector<data_type> hDV(hS, hS + n); // 把数据从hD拷贝到vector

  int count = 0;

  std::cout << "Diag Value:" << endl;
  for (const auto &val : hDV)
  {
    if ((count < 5) || (count >= (n - 5)))
    {
      std::cout << val << ' ';
    }

    count++;
  }
  std::cout << '\n';

  std::vector<data_type> hEV(hE, hE + n - 1); // 把数据从hD拷贝到vector
  // std::sort(hEV.begin(), hEV.end());       // 对vector中的数据进行排序

  count = 0;
  std::cout << "Super diag:" << std::endl;
  for (const auto &val : hEV)
  {
    if ((count < 5) || (count >= (n - 5)))
    {
      std::cout << val << ' ';
    }

    count++;
  }

  std::cout << std::endl;

  printf("My SBR(acculumate) aglorithim size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_WY_SBRTime,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_WY_SBRTime * 1e9));

  printf("My BC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_SVD_BC_Time,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_SVD_BC_Time * 1e9));

  printf("Lapack DC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         g_lapackDCTime,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (g_lapackDCTime * 1e9));

  float ms = g_SVD_BC_Time + g_WY_SBRTime;

  printf("My SBR+BC size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         ms,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (ms * 1e9));

  float totalMs = ms + g_lapackDCTime;

  printf("SVD size %ldx%ld takes %lf ms, tflops is %lf\n",
         m,
         n,
         totalMs,
         2.0 * n * n * (m - 1.0 / 3.0 * n) / (totalMs * 1e9));

  free(hS);
  free(hE);
  free(hU);
  free(hVT);

  return 0;
}

int main(int argc, char *argv[])
{
  // 要求nb必须小于n，且n必须是nb的倍数
  long m, n;

  long b  = 32;
  long nb = 4 * b;

  int dataType = 1;

  if (6 != argc)
  {
    cout << "Usage(b = nb in ZY): AppName <m> <n> <b> <nb> <dateType(1-float; 2-double)>" << endl;
    return 0;
  }

  m  = atol(argv[1]);
  n  = atol(argv[2]);
  b  = atol(argv[3]);
  nb = atol(argv[4]);

  dataType = atoi(argv[5]);

  if (1 == dataType)
  {
    my_SVD<float>(m, n, b, nb);
  }
  else if (2 == dataType)
  {
    my_SVD<double>(m, n, b, nb);
  }
  else
  {
    cout << "Unsupport data type" << endl;
  }

  return 0;
}