
#pragma once

// #include "fileOpTool.h"

static __inline__ __device__ double warpAllReduceSum(double val)
{
  for (int mask = warpSize / 2; mask > 0; mask /= 2)
  {
    val += __shfl_xor_sync(0xffffffff, val, mask);
  }
  return val;
}

// __device__ volatile int com[8192] = {0};
// __device__ volatile int com[32768] = {0};
__device__ volatile int com[65536] = {0};
// 输入参数：
// n表示对条带化称矩阵S的维度为nxn
// b表示其条带化的bandwidth为b

// 创建启动的线程数为<N,N>
// 一般情况下N=32,创建的是方阵个函数
// N = blockDim.x = blockDim.y
// BandWidth = b;这里只是为了函数加载时不报错

// 目前支持的最大的BandWidth=32
template <int Nx, int Ny, int BandWidth>
__device__ void chasing_kernel_one_timeV2(long n, int b, double *S, long ldS, int opCol)
{
  // 错误检查
  if ((Nx != blockDim.x) || (Ny != blockDim.y) || (BandWidth != b))
  {
    return;
  }

  int bInx = blockIdx.x;

  int i = threadIdx.x;
  int j = threadIdx.y;

  int maxOpCount = (b + Nx - 1) / Nx; // 每个线程1列需要处理的最大数据数

  __shared__ double u[BandWidth];

  __shared__ double SS[BandWidth * (3 * BandWidth)]; // 共享内存,用于存放[B1,A,B2]进行变换
  int ldSS = b;

  double acc[8];

  int pColB2 = min(b, (int)(n - opCol));

  int pRowB2 = 1;
  int d      = opCol; // 这是每次循环第一个A的起点

  // 每个循环的第一个B2,B2 = &S[d-1][d];
  double *B2 = S + (d - 1) + d * ldS;

  while (1)
  {

    // 判断是否达到可以进行bugle chasing的条件
    // 目前看只要是3b就可以满足数据同步性
    // 但是理论分析应该是2b就没有问题呢
    if ((0 != bInx) && (d + 3 * b > com[bInx - 1]))
    {

      continue;
    }

    // 1.进行初始准备
    // 1.1 将B2'复制到B1中
    // 找到B1的起始位置，其实B1就是B2的转置位置
    // B1的尺寸
    int rowB1 = pColB2;
    int colB1 = pRowB2;

    // 下面是在原始S矩阵中的位置
    // 找到B1的其实位置 B1 = S[d][d-colB1];
    double *B1 = S + d + (d - colB1) * ldS;

// 这个是拷贝到共享内存中
// 1.2 将B2'复制到B1中,也就是将B2复制到B2'中
// B1 = B2'
// 这里只是把B1放到共享内存SS中, SS是用于存放[B1,A,B2]
// 由于对称性B1=B2'
#pragma unroll
    for (int opColB1 = j; opColB1 < colB1; opColB1 += Ny)
    {
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        // SS[opRowB1][opColB1] = B1[opRowB1][opColB1] = B2[opColB1][opRowB1]
        SS[opRowB1 + opColB1 * ldSS] = B2[opColB1 + opRowB1 * ldS];
      }
    }

    // 完成B1=B2';
    __syncthreads();

    // 2.求u, 就是对B1(1,:)也就是SS(1,:)进行变换
    // 只使用第1列(j=0)的所有线程
    if (0 == j)
    {
      // 2.1将B1中第一列的数据拷贝到u中
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        //  u[opRowB1] = B1[opRowB1][0]
        u[opRowB1] = SS[opRowB1];
      }

      __syncwarp();

      // 2.2 求出norm_x
      double nu = 0.0;

#pragma unroll
      for (int k = 0; k < maxOpCount; k++)
      {
        acc[k] = 0.0;
        // if条件中，前部部分是为了防止最后一个block中线程行越界；后半部分在计算HouseHolder向量是只计算对角线一下的元素
        if (i + k * Nx < rowB1)
        {
          acc[k] = u[i + k * Nx] * u[i + k * Nx];
        }
        nu += acc[k];
      }

      // 需要将1个lane中所有线程求出的norm_squre加到一起,同时进行同步
      double norm_x_squre = warpAllReduceSum(nu);
      double norm_x       = sqrt(norm_x_squre);

      // 2.3、求u=x/norm(x);
      double scale = 1.0 / norm_x;
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        //  u[opRowB1] = B1[opRowB1][0]
        u[opRowB1] *= scale;
      }

      __syncwarp();

      // 2.4、求u(0)= u(0)+sign(u(0)); 每列找一个线程来计算即可
      if (0 == i)
      {
        double u1 = u[0];

        u[0] += (u1 >= 0) ? 1 : -1;
      }

      __syncwarp();

      // 2.5、u=u/sqrt(abs(u(0))),计算HouseHolder向量
      scale = 1 / (sqrt(abs(u[0])));
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        //  u[opRowB1] = B1[opRowB1][0]
        u[opRowB1] *= scale;
      }
    }

    __syncthreads();

    // 对B1进行变换
    // 对A进行变换
    // 对B2进行变换
    // 3. 将这三个的变换放到一起

    // A是一个方阵,其维度为nAxnA = pColB2xpColB2
    // B1不一定是方阵, 其维度为rowB1xnA
    // B2不一定是方阵, 其维度为nAxcolB2

    // 3.1. 求A的维度,A是方阵
    int nA = pColB2;

    // colB2肯定>=0
    int colB2 = min(b, (int)(n - (d + nA)));

    int colA_B2 = nA + colB2;
// 3.2将S中的[A,B2]拷贝共享内存SS中
#pragma unroll
    for (int opColA_B2 = j; opColA_B2 < colA_B2; opColA_B2 += Ny)
    {
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        // SS[opRowB1][opColA_B2] = B1[opRowB1][opColA_B2]
        SS[opRowB1 + (colB1 + opColA_B2) * ldSS] = B1[opRowB1 + (colB1 + opColA_B2) * ldS];
      }
    }

    __syncthreads();

    // 3.3 对[B1,A,B2]进行变换
    // 因为(I-uu')x=x-uu'x，先计算u'x，再计算x-uu'x
    int colAll = colB1 + nA + colB2;
    // 每个线程按列需要处理多个列

#pragma unroll
    for (int opColAll = j; opColAll < colAll; opColAll += Ny)
    {
      double nu = 0.0;
      // 先计算u'x
#pragma unroll
      for (int k = 0; k < maxOpCount; k++)
      {
        acc[k] = 0.0;
        // if条件中，前部部分是为了防止最后一个block中线程行越界
        if (i + k * Nx < rowB1)
        {
          acc[k] = u[i + k * Nx] * SS[i + k * Nx + opColAll * ldSS];
        }
        nu += acc[k];
      }
      double utx = warpAllReduceSum(nu);

      // 计算x-uu'x
#pragma unroll
      for (int opRowAll = i; opRowAll < rowB1; opRowAll += Nx)
      {
        SS[opRowAll + opColAll * ldSS] -= utx * u[opRowAll];
      }

      __syncwarp();
    }

    __syncthreads();

    // 4.将B1拷贝到B1'位置, 也就是pB2 = B1',也就将B1'拷贝到previous B2处
#pragma unroll
    for (int opColB2 = j; opColB2 < pColB2; opColB2 += Ny)
    {
#pragma unroll
      for (int opRowB2 = i; opRowB2 < pRowB2; opRowB2 += Nx)
      {
        // pB2[opRowB2][opColB2] = B1[opColB2][opRowB2] = SS[opColB2][opRowB2]
        B2[opRowB2 + opColB2 * ldS] = SS[opColB2 + opRowB2 * ldSS];
      }
    }

    __syncthreads();

    // 5.对work=((I-uu')A)'再进行householder变换
    // (I-uu')*work
    // 5.1.找到矩阵A再SS的起始点
    double *A = SS + colB1 * ldSS;

#pragma unroll
    for (int opRowA = j; opRowA < nA; opRowA += Ny)
    {
      double nu = 0.0;
      // 先计算u'x
#pragma unroll
      for (int k = 0; k < maxOpCount; k++)
      {
        acc[k] = 0.0;
        // if条件中，前部部分是为了防止最后一个block中线程行越界
        if (i + k * Nx < nA)
        {
          acc[k] = u[i + k * Nx] * A[opRowA + (i + k * Nx) * ldSS];
        }
        nu += acc[k];
      }
      double utx = warpAllReduceSum(nu);

      // 计算x-uu'x
#pragma unroll

      for (int opColA = i; opColA < nA; opColA += Nx)
      {
        A[opRowA + opColA * ldSS] -= utx * u[opColA];
      }

      __syncwarp();
    }

    __syncthreads();

    // 6.将SS的共享内存拷贝到S中
    // 既将SS拷贝到B1位置
#pragma unroll
    for (int opColB1 = j; opColB1 < colAll; opColB1 += Ny)
    {
#pragma unroll
      for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
      {
        // B1[opRowB2][opColB2] = SS[opRowB2][opColB2]
        B1[opRowB1 + opColB1 * ldS] = SS[opRowB1 + opColB1 * ldSS];
      }
    }

    __syncthreads();

    pColB2 = colB2;
    // 一次循环的结束条件
    if (pColB2 <= 1)
    {
      // 需要把最后一次的B2拷贝到B2的装置位置
      // 也就是SS的中B2拷贝到B1
      if (1 == pColB2)
      {
        double *lastB1 = &S[(d + nA) + d * ldS];
        if (0 == j)
        {
#pragma unroll
          for (int opRowB2 = i; opRowB2 < rowB1; opRowB2 += Nx)
          {
            // B2->lastB1'
            lastB1[opRowB2 * ldS] = SS[opRowB2 + (colB1 + nA) * ldSS];
          }
        }
      }

      __syncthreads();

      break;
    }
    pRowB2 = nA;

    // 4. 找到B2的起始点
    B2 = &S[d + (d + nA) * ldS];

    d = d + nA; // 更新下一次A的长度

    // chasing后更新通信值

    if ((0 == i) && (0 == j))
    {
      com[bInx] = d;
    }
  }

  __syncthreads();

  // chasing后更新通信值
  if ((0 == i) && (0 == j))
  {
    com[bInx] = n + 4 * b;
  }
}

template <int Nx, int Ny, int BandWidth>
__global__ void my_bugle_chasing_kernelV4(long n, int b, double *S, long ldS)
{
  // 错误检查
  if ((Nx != blockDim.x) || (Ny != blockDim.y) || (BandWidth != b))
  {
    return;
  }

  int i = threadIdx.x;
  int j = threadIdx.y;

  int bInx = blockIdx.x;

  if ((0 == i) && (0 == j))
  {
    printf("\b");
  }

  chasing_kernel_one_timeV2<Nx, Ny, BandWidth>(n, b, S, ldS, bInx + 1);
}
