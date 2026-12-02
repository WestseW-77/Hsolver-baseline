
#pragma once

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

template <typename T>
static __inline__ __device__ T warpAllReduceSum(T val)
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

__device__ volatile int g_overFlag = 0;

template <typename T, int BandWidth>
__global__ void SVD_kernel_bugle_chasing_one_time_CoG_V3(int n, int b, T *dA, long ldA, int blockNum)
{

  auto grid = cg::this_grid();

  // 错误检查
  int Nx = blockDim.x;
  int Ny = blockDim.y;

  // int bInx = blockIdx.x;

  int bInx = grid.block_rank();

  int i = threadIdx.x;
  int j = threadIdx.y;

  __shared__ T u[BandWidth];

  __shared__ T S1[BandWidth * BandWidth]; // 共享内存,用于存放B1进行变换
  __shared__ T S2[BandWidth * BandWidth]; // 共享内存,用于存放B2进行变换

  int ldS = b;

  grid.sync();

  for (; 0 == g_overFlag; bInx += blockNum)
  {
    // 伪代码
    // 1. 判断起始位置
    long opRow = bInx; // 每次处理的起始位置

    int rowB1 = 1;
    int colB1 = min(b, int(n - (opRow + 1))); // 其起始col为opRow+1

    T *B1 = dA + opRow + (opRow + 1) * ldA;

    int colB2;
    int rowB2;
    T *B2;

    bool firstFlag = true;
    bool cycFlag   = true;

    // 循环进行单趟BC
    while (cycFlag && 0 == g_overFlag)
    {

      // 判断处理条件是否满足,如果满足就进行分解,如果不满足就同步
      if ((bInx < n - 2) && (false == ((0 != bInx) && (opRow + 2 * b > com[bInx - 1]))))
      {
        // 如果是第一次进入,则需要将B1拷贝到S1中
        if (true == firstFlag)
        {
#pragma unroll
          for (int opColB1 = j; opColB1 < colB1; opColB1 += Ny)
          {
#pragma unroll
            for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
            {
              // 由于是阶梯状,所以B1每列会多减去列数
              S1[opRowB1 + opColB1 * ldS] = B1[opRowB1 + opColB1 * ldA];
            }
          }
        }

        __syncthreads();

        firstFlag = false;

        // 1. 1部分warp将将新的B2拷贝进S2;
        // j=0的warp将S1的第1行拷贝进u中,求Householder向量
        if (0 != j)
        {
          rowB2 = colB2 = colB1; // B2是方阵
          // rowB2         = min(b, int(n - (opRow + rowB1)));
          B2 = dA + (opRow + rowB1) + (opRow + rowB1) * ldA;

          // 将新的B2拷贝进S2
#pragma unroll
          for (int opColB2 = j - 1; opColB2 < colB2; opColB2 += (Ny - 1))
          {
#pragma unroll
            for (int opRowB2 = i; opRowB2 < rowB2; opRowB2 += Nx)
            {
              // 由于是阶梯状,所以B1每列会多减去列数
              S2[opRowB2 + opColB2 * ldS] = B2[opRowB2 + opColB2 * ldA];
            }
          }
        }
        else
        {
          // 第2组warp:
          // 对S1进行处理--取B1第1行到U中;求Householder向量;对B1进行Householder变换
          // 2.1将B1中第一列的数据拷贝到u中
#pragma unroll
          for (int opColB1 = i; opColB1 < colB1; opColB1 += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opColB1] = S1[opColB1 * ldS];
          }

          __syncwarp();

          // 2.2 求出norm_x
          T nu = 0.0;

#pragma unroll
          for (int opRowU = i; opRowU < colB1; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            nu += u[opRowU] * u[opRowU];
          }

          // 需要将1个lane中所有线程求出的norm_squre加到一起,同时进行同步
          T norm_x_squre = warpAllReduceSum(nu);
          T norm_x       = sqrt(norm_x_squre);

          // 2.3、求u=x/norm(x);
          T scale = 1.0 / norm_x;
#pragma unroll
          for (int opRowU = i; opRowU < colB1; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opRowU] *= scale;
          }

          __syncwarp();

          // 2.4、求u(0)= u(0)+sign(u(0)); 每列找一个线程来计算即可
          if (0 == i)
          {
            T u1 = u[0];

            u[0] += (u1 >= 0) ? 1 : -1;
          }

          __syncwarp();

          // 2.5、u=u/sqrt(abs(u(0))),计算HouseHolder向量
          scale = 1 / (sqrt(abs(u[0])));
#pragma unroll
          for (int opRowU = i; opRowU < colB1; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opRowU] *= scale;
          }

          // 同步所有warp的局部变量
          rowB2 = colB2 = colB1;
          // rowB2         = min(b, int(n - (opRow + rowB1)));
          B2 = dA + (opRow + rowB1) + (opRow + rowB1) * ldA;
        }

        __syncthreads();

        // 2. 对S1和S2的转置求Householder变换
        // 对于S1的转置进行Householder变换
#pragma unroll
        for (int opRowB1 = j; opRowB1 < rowB1; opRowB1 += Ny)
        {
          T nu = 0.0;
          // 先计算u'x
#pragma unroll
          for (int opColB1 = i; opColB1 < colB1; opColB1 += Nx)
          {
            nu += u[opColB1] * S1[opRowB1 + opColB1 * ldS];
          }

          T utx = warpAllReduceSum(nu);

          // 计算x-uu'x
#pragma unroll
          for (int opColB1 = i; opColB1 < colB1; opColB1 += Nx)
          {
            S1[opRowB1 + opColB1 * ldS] -= utx * u[opColB1];
          }

          __syncwarp();
        }

        __syncthreads();

        // 对于S2的转置进行Householder变换
#pragma unroll
        for (int opRowB2 = j; opRowB2 < rowB2; opRowB2 += Ny)
        {
          T nu = 0.0;
          // 先计算u'x
#pragma unroll
          for (int opColB2 = i; opColB2 < colB2; opColB2 += Nx)
          {
            nu += u[opColB2] * S2[opRowB2 + opColB2 * ldS];
          }

          T utx = warpAllReduceSum(nu);

          // 计算x-uu'x
#pragma unroll
          for (int opColB2 = i; opColB2 < colB2; opColB2 += Nx)
          {
            S2[opRowB2 + opColB2 * ldS] -= utx * u[opColB2];
          }

          __syncwarp();
        }

        __syncthreads();

        // 3.
        // 1部分warp先将S1拷贝回B1,将新的B1拷贝回S1中;j=0的warp将S2的第1列拷贝进u中,求Householder向量
        if (0 != j)
        {
          // 1部分warp先将S1拷贝回B1,将新的B1拷贝回S1中;
          // 将S1拷贝回B1
#pragma unroll
          for (int opColB1 = j - 1; opColB1 < colB1; opColB1 += (Ny - 1))
          {
#pragma unroll
            for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
            {
              // 由于是阶梯状,所以B1每列会多减去列数
              B1[opRowB1 + opColB1 * ldA] = S1[opRowB1 + opColB1 * ldS];
            }
          }

          opRow += rowB1;
          rowB1 = rowB2;
          colB1 = min(b, int(n - (opRow + colB2)));

          B1 = dA + opRow + (opRow + colB2) * ldA;

          // 将新的B1拷贝进S1
#pragma unroll
          for (int opColB1 = j - 1; opColB1 < colB1; opColB1 += (Ny - 1))
          {
#pragma unroll
            for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
            {
              // 由于是阶梯状,所以B1每列会多减去列数
              S1[opRowB1 + opColB1 * ldS] = B1[opRowB1 + opColB1 * ldA];
            }
          }
        }
        else
        {
          // j=0的warp将S2的第1列拷贝进u中,求Householder向量
          // 2.1将S2中第1列的数据拷贝到u中
#pragma unroll
          for (int opRowB2 = i; opRowB2 < rowB2; opRowB2 += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opRowB2] = S2[opRowB2];
          }

          __syncwarp();

          // 2.2 求出norm_x
          T nu = 0.0;

#pragma unroll
          for (int opRowU = i; opRowU < rowB2; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            nu += u[opRowU] * u[opRowU];
          }

          // 需要将1个lane中所有线程求出的norm_squre加到一起,同时进行同步
          T norm_x_squre = warpAllReduceSum(nu);
          T norm_x       = sqrt(norm_x_squre);

          // 2.3、求u=x/norm(x);
          T scale = 1.0 / norm_x;
#pragma unroll
          for (int opRowU = i; opRowU < rowB2; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opRowU] *= scale;
          }

          __syncwarp();

          // 2.4、求u(0)= u(0)+sign(u(0)); 每列找一个线程来计算即可
          if (0 == i)
          {
            T u1 = u[0];

            u[0] += (u1 >= 0) ? 1 : -1;
          }

          __syncwarp();

          // 2.5、u=u/sqrt(abs(u(0))),计算HouseHolder向量
          scale = 1 / (sqrt(abs(u[0])));
#pragma unroll
          for (int opRowU = i; opRowU < rowB2; opRowU += Nx)
          {
            //  u[opRowB1] = B1[opRowB1][0]
            u[opRowU] *= scale;
          }

          // 同步所有warp的局部变量
          opRow += rowB1;
          rowB1 = rowB2;
          colB1 = min(b, int(n - (opRow + colB2)));

          B1 = dA + opRow + (opRow + colB2) * ldA;
        }

        __syncthreads();

        // 4. 对S1和S2求Householder变换
// 对于S1进行Householder变换
#pragma unroll
        for (int opColB1 = j; opColB1 < colB1; opColB1 += Ny)
        {
          T nu = 0.0;
          // 先计算u'x
#pragma unroll
          for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
          {
            nu += u[opRowB1] * S1[opRowB1 + opColB1 * ldS];
          }

          T utx = warpAllReduceSum(nu);

          // 计算x-uu'x
#pragma unroll
          for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
          {
            S1[opRowB1 + opColB1 * ldS] -= utx * u[opRowB1];
          }

          __syncwarp();
        }

        __syncthreads();

        // 对于S2进行Householder变换
#pragma unroll
        for (int opColB2 = j; opColB2 < colB2; opColB2 += Ny)
        {
          T nu = 0.0;
          // 先计算u'x
#pragma unroll
          for (int opRowB2 = i; opRowB2 < rowB2; opRowB2 += Nx)
          {
            nu += u[opRowB2] * S2[opRowB2 + opColB2 * ldS];
          }

          T utx = warpAllReduceSum(nu);

          // 计算x-uu'x
#pragma unroll
          for (int opRowB2 = i; opRowB2 < rowB2; opRowB2 += Nx)
          {
            S2[opRowB2 + opColB2 * ldS] -= utx * u[opRowB2];
          }

          __syncwarp();
        }

        __syncthreads();

        // 将S2拷贝回B2
#pragma unroll
        for (int opColB2 = j; opColB2 < colB2; opColB2 += Ny)
        {
#pragma unroll
          for (int opRowB2 = i; opRowB2 < rowB2; opRowB2 += Nx)
          {
            // 由于是阶梯状,所以B1每列会多减去列数
            B2[opRowB2 + opColB2 * ldA] = S2[opRowB2 + opColB2 * ldS];
          }
        }

        __syncthreads();

        // 结束条件: 新B1的列数<=1
        if (colB1 <= 1)
        {
          // 将S1拷贝回B1
#pragma unroll
          for (int opColB1 = j; opColB1 < colB1; opColB1 += Ny)
          {
#pragma unroll
            for (int opRowB1 = i; opRowB1 < rowB1; opRowB1 += Nx)
            {
              // 由于是阶梯状,所以B1每列会多减去列数
              B1[opRowB1 + opColB1 * ldA] = S1[opRowB1 + opColB1 * ldS];
            }
          }

          __syncthreads();

          if ((n - 3) == bInx && 0 == threadIdx.x && 0 == threadIdx.y)
          {

            g_overFlag = 1;
          }
          __syncthreads();

          // break;

          cycFlag = false;
        }

        // 需要写入同步条件
        if ((0 == i) && (0 == j))
        {
          com[bInx] = opRow;

          if (false == cycFlag)
          {
            com[bInx] = n + 2 * b;
          }
        }

        __syncthreads();
      }

      grid.sync();
    }
  }
}
