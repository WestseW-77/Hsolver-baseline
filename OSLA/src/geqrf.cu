#include "internal/osla_common.h"
#include "internal/osla_internal.h"
#include "osla.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>

constexpr int tsqr_n32_block_size = 256;
constexpr int tsqr_n32_n = 32;
constexpr int tsqr_n32_data_num_per_thread = 8;
constexpr int warp_size = 32;
constexpr int warp_num = 32;
constexpr float epsilon = 1e-7;
constexpr dim3 block(warp_size, warp_num);

static inline size_t matrix_offset(int row, int col, int ld) {
  return static_cast<size_t>(row) +
         static_cast<size_t>(col) * static_cast<size_t>(ld);
}

struct GeqrfTiming {
  bool enabled = false;
  cudaEvent_t stage_start = nullptr;
  cudaEvent_t stage_stop = nullptr;
  cudaEvent_t total_start = nullptr;
  cudaEvent_t total_stop = nullptr;
  double tsqr_ms = 0.0;
  double wy_ms = 0.0;
  double update_ms = 0.0;
  double total_ms = 0.0;
  int tsqr_calls = 0;
  int wy_calls = 0;
  int update_calls = 0;

  GeqrfTiming() {
    enabled = std::getenv("OSLA_GEQRF_TIMING") != nullptr;
    if (enabled) {
      cudaEventCreate(&stage_start);
      cudaEventCreate(&stage_stop);
      cudaEventCreate(&total_start);
      cudaEventCreate(&total_stop);
    }
  }

  ~GeqrfTiming() {
    if (stage_start) {
      cudaEventDestroy(stage_start);
    }
    if (stage_stop) {
      cudaEventDestroy(stage_stop);
    }
    if (total_start) {
      cudaEventDestroy(total_start);
    }
    if (total_stop) {
      cudaEventDestroy(total_stop);
    }
  }

  void TotalStart() {
    if (enabled) {
      cudaEventRecord(total_start);
    }
  }

  void TotalStop() {
    if (!enabled) {
      return;
    }
    cudaEventRecord(total_stop);
    cudaEventSynchronize(total_stop);
    total_ms = tsqr_ms + wy_ms + update_ms;
  }

  void StageStart() {
    if (enabled) {
      cudaEventRecord(stage_start);
    }
  }

  void StageStop(double &accum, int &calls) {
    if (!enabled) {
      return;
    }
    cudaEventRecord(stage_stop);
    cudaEventSynchronize(stage_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, stage_start, stage_stop);
    accum += static_cast<double>(ms);
    ++calls;
  }

  void Print(const char *tag) const {
    if (!enabled) {
      return;
    }
    std::printf(
        "geqrf_timing[%s] tsqr_ms=%.3f wy_ms=%.3f update_ms=%.3f total_ms=%.3f "
        "tsqr_calls=%d wy_calls=%d update_calls=%d\n",
        tag, tsqr_ms, wy_ms, update_ms, total_ms, tsqr_calls, wy_calls,
        update_calls);
  }
};

static oslaGeqrfTiming_t g_last_geqrf_timing = {};
static oslaGeqrfTiming_t g_last_geqrf_db_timing = {};
static bool g_last_geqrf_valid = false;
static bool g_last_geqrf_db_valid = false;

static void StoreTiming(const GeqrfTiming &timing, bool is_db) {
  if (!timing.enabled) {
    if (is_db) {
      g_last_geqrf_db_valid = false;
    } else {
      g_last_geqrf_valid = false;
    }
    return;
  }
  oslaGeqrfTiming_t snapshot = {};
  snapshot.tsqr_ms = timing.tsqr_ms;
  snapshot.wy_ms = timing.wy_ms;
  snapshot.update_ms = timing.update_ms;
  snapshot.total_ms = timing.total_ms;
  snapshot.tsqr_calls = timing.tsqr_calls;
  snapshot.wy_calls = timing.wy_calls;
  snapshot.update_calls = timing.update_calls;
  if (is_db) {
    g_last_geqrf_db_timing = snapshot;
    g_last_geqrf_db_valid = true;
  } else {
    g_last_geqrf_timing = snapshot;
    g_last_geqrf_valid = true;
  }
}

bool oslaGetLastGeqrfTiming(oslaGeqrfTiming_t *out) {
  if (!out || !g_last_geqrf_valid) {
    return false;
  }
  *out = g_last_geqrf_timing;
  return true;
}

bool oslaGetLastGeqrfDbTiming(oslaGeqrfTiming_t *out) {
  if (!out || !g_last_geqrf_db_valid) {
    return false;
  }
  *out = g_last_geqrf_db_timing;
  return true;
}

template <typename T>
static __inline__ __device__ T warp_all_reduce_sum(T val) {
  for (int mask = warpSize / 2; mask > 0; mask /= 2) {
    val += __shfl_xor_sync(0xffffffff, val, mask);
  }
  return val;
}

__global__ __launch_bounds__(warp_size * warp_num, 1) void tsqr_n32_float(
    int m, float *A, int lda, float *R, int ldr) {

  const int lane_id = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int bx = blockIdx.x;

  // 计算负责的 block 起始指针
  A += bx * tsqr_n32_block_size;
  R += bx * tsqr_n32_n;

  // 一个 block 搬 block_size 行元素
  int block_size = min(tsqr_n32_block_size, m - bx * tsqr_n32_block_size);

  // 一个 warp 搬运第 bx 个行块 的一列，把这个 block 负责的 blocksize * 32
  // 个元素搬到 shared_A 中
  __shared__ float shared_A[tsqr_n32_block_size * tsqr_n32_n];
#pragma unroll
  for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
    auto row_idx = lane_id + i * warp_size;
    if (row_idx < block_size) {
      shared_A[row_idx + warp_id * tsqr_n32_block_size] =
          A[row_idx + warp_id * lda];
    }
  }
  __syncthreads();

  // 做 householder 变换实现 qr 分解，这里有个小技巧令 H = I - 2ww^T, norm2(w) =
  // 1 变成 H = I - uu^T, norm2(u) = √2 少计算一次标量乘法
  float q[tsqr_n32_data_num_per_thread];
  for (auto col = 0; col < tsqr_n32_n; ++col) {
    float nu = 0.f;
    if (warp_id == col) {

#pragma unroll
      for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
        auto row_idx = lane_id + i * warp_size;
        if (row_idx >= col && row_idx < block_size) {
          q[i] = shared_A[row_idx + col * tsqr_n32_block_size];
          nu += q[i] * q[i];
        }
      }
      float norm_square = warp_all_reduce_sum(nu);
      if (norm_square > epsilon * epsilon) {
        float norm = __fsqrt_rn(norm_square);
        float scale = 1.f / norm;
#pragma unroll
        for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
          auto row_idx = lane_id + i * warp_size;
          if (row_idx >= col && row_idx < block_size) {
            q[i] *= scale;
          }
        }
        float u1 = 0.f;
        auto thread_off = col / warp_size;
        if (lane_id == col % warp_size) {
          q[thread_off] += (q[thread_off] >= 0) ? 1.f : -1.f;
          u1 = q[thread_off];
          R[col + ldr * col] = (u1 >= 0) ? -norm : norm;
        }
        u1 = __shfl_sync(0xffffffff, u1, col % warp_size);
        scale = __frsqrt_rn(fabs(u1));
#pragma unroll
        for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
          auto row_idx = lane_id + i * warp_size;
          if (row_idx >= col && row_idx < block_size) {
            shared_A[row_idx + col * tsqr_n32_block_size] = q[i] * scale;
          }
        }
      } else {
        if (lane_id == col % warp_size) {
          R[col + ldr * col] = 0.f;
        }
#pragma unroll
        for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
          auto row_idx = lane_id + i * warp_size;
          if (row_idx >= col && row_idx < block_size) {
            shared_A[row_idx + col * tsqr_n32_block_size] = 0.f;
          }
        }
      }
    }
    __syncthreads();

    if (col < warp_id) {
      float nu = 0.f;
#pragma unroll
      for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
        auto row_idx = lane_id + i * warp_size;
        if (row_idx >= col && row_idx < block_size) {
          q[i] = shared_A[row_idx + col * tsqr_n32_block_size];
          nu += q[i] * shared_A[row_idx + warp_id * tsqr_n32_block_size];
        }
      }
      float utx = warp_all_reduce_sum(nu);
#pragma unroll
      for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
        auto row_idx = lane_id + i * warp_size;
        if (row_idx >= col && row_idx < block_size) {
          shared_A[row_idx + warp_id * tsqr_n32_block_size] -= utx * q[i];
        }
      }
    }
  }

  __syncthreads();

  if (lane_id < warp_id) {
    R[lane_id + ldr * warp_id] =
        shared_A[lane_id + warp_id * tsqr_n32_block_size];
    shared_A[lane_id + warp_id * tsqr_n32_block_size] = 0.f;
  }
  if (lane_id > warp_id) {
    R[lane_id + ldr * warp_id] = 0.f;
  }

#pragma unroll
  for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
    auto row_idx = lane_id + i * warp_size;
    q[i] = (row_idx == warp_id) ? 1.f : 0.f;
  }
  __syncwarp();
  for (auto col = tsqr_n32_n - 1; col >= 0; --col) {
    if (warp_id >= col) {
      float nu = 0.f;
#pragma unroll
      for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
        auto row_idx = lane_id + i * warp_size;
        if (row_idx < block_size) {
          nu += q[i] * shared_A[row_idx + col * tsqr_n32_block_size];
        }
      }
      float utq = warp_all_reduce_sum(nu);
#pragma unroll
      for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
        auto row_idx = lane_id + i * warp_size;
        if (row_idx < block_size) {
          q[i] -= utq * shared_A[row_idx + col * tsqr_n32_block_size];
        }
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (auto i = 0; i < tsqr_n32_data_num_per_thread; ++i) {
    auto row_idx = lane_id + i * warp_size;
    if (row_idx < block_size) {
      A[row_idx + warp_id * lda] = q[i];
    }
  }
}

static void tsqr_n32_float_recursive(cublasHandle_t cublas_handle, int m,
                                     float *A, int lda, float *R, int ldr,
                                     float *work, size_t work_elems) {
  if (m <= tsqr_n32_block_size) {
    tsqr_n32_float<<<1, block>>>(m, A, lda, R, ldr);
    return;
  }

  const int block_num = (m + tsqr_n32_block_size - 1) / tsqr_n32_block_size;
  const int stack_rows = block_num * tsqr_n32_n;
  const size_t stack_elems = static_cast<size_t>(stack_rows) * tsqr_n32_n;
  assert(stack_elems <= work_elems);

  const int ldwork = stack_rows;
  tsqr_n32_float<<<block_num, block>>>(m, A, lda, work, ldwork);
  tsqr_n32_float_recursive(cublas_handle, stack_rows, work, ldwork, R, ldr,
                           work + stack_elems, work_elems - stack_elems);

  const float one = 1.f;
  const float zero = 0.f;
  const int full_blocks = m / tsqr_n32_block_size;
  if (full_blocks > 0) {
    cublasSgemmStridedBatched(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, tsqr_n32_block_size,
        tsqr_n32_n, tsqr_n32_n, &one, A, lda, tsqr_n32_block_size, work, ldwork,
        tsqr_n32_n, &zero, A, lda, tsqr_n32_block_size, full_blocks);
  }

  const int remaining_rows = m % tsqr_n32_block_size;
  if (remaining_rows > 0) {
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, remaining_rows,
                tsqr_n32_n, tsqr_n32_n, &one, A + (m - remaining_rows), lda,
                work + full_blocks * tsqr_n32_n, ldwork, &zero,
                A + (m - remaining_rows), lda);
  }
}

// grid.x 负责行块(128行), 列固定32
__global__ void generate_wy_float(int m, int n, float *A, int lda, float *Y,
                                  int ldy, float *W, int ldw,
                                  float *workspace) {

  const int lane_id = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int row_block = blockIdx.x;
  constexpr int columns_per_warp = 4;
  constexpr int row_tile = tsqr_n32_n * 4;
  const int block_col_base = 0;
  const int warp_col_base = warp_id * columns_per_warp;
  const int row_tile_base = row_block * row_tile;

  // process I - Q && LU
  __shared__ float lu[tsqr_n32_n * tsqr_n32_n];

#pragma unroll
  for (int col_offset = 0; col_offset < columns_per_warp; ++col_offset) {
    int col = warp_col_base + col_offset;
    int global_col = block_col_base + col;
    if (col < tsqr_n32_n && global_col < n) {
      float a_val = A[lane_id + global_col * lda];
      lu[lane_id + col * tsqr_n32_n] = (lane_id == col) ? 1.f - a_val : -a_val;
    }
  }

  for (auto i = 0; i < tsqr_n32_n - 1; i++) {
    const int global_i = block_col_base + i;
    const bool pivot_valid = global_i < n;
    __syncthreads();
    if (lane_id > i && pivot_valid) {
      int local_offset = i - warp_col_base;
      if (local_offset >= 0 && local_offset < columns_per_warp) {
        lu[lane_id + i * tsqr_n32_n] /= lu[i + i * tsqr_n32_n];
      }
    }
    __syncthreads();
    if (lane_id > i && pivot_valid) {
#pragma unroll
      for (int col_offset = 0; col_offset < columns_per_warp; ++col_offset) {
        int col = warp_col_base + col_offset;
        int global_col = block_col_base + col;
        if (col > i && col < tsqr_n32_n && global_col < n) {
          lu[lane_id + col * tsqr_n32_n] -=
              lu[lane_id + i * tsqr_n32_n] * lu[i + col * tsqr_n32_n];
        }
      }
    }
  }

  __syncthreads();

  const int rows_below = m - n;
  if (row_block == 0 && lane_id < n) {
#pragma unroll
    for (int col_offset = 0; col_offset < columns_per_warp; ++col_offset) {
      int col = warp_col_base + col_offset;
      int global_col = block_col_base + col;
      if (col < tsqr_n32_n && global_col < n) {
        float val = lu[lane_id + col * tsqr_n32_n];
        if (lane_id > col) {
          Y[lane_id + global_col * ldy] = val;
        } else if (lane_id == col) {
          Y[lane_id + global_col * ldy] = 1.f;
        } else {
          Y[lane_id + global_col * ldy] = 0.f;
        }
      }
    }
  }

  const int row_in_block = warp_id * warp_size + lane_id;
  const bool row_active = row_in_block < row_tile;
  const int global_row = row_tile_base + row_in_block;
  if (row_active && global_row < rows_below) {
    const int actual_row = global_row + n;
    float local[tsqr_n32_n];
#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        local[c] = -A[actual_row + c * lda];
      } else {
        local[c] = 0.f;
      }
    }

    for (int c = 0; c < n; ++c) {
      float diag = lu[c * tsqr_n32_n + c];
      local[c] /= diag;
#pragma unroll
      for (int k = c + 1; k < tsqr_n32_n; ++k) {
        if (k < n) {
          local[k] -= local[c] * lu[k * tsqr_n32_n + c];
        }
      }
    }

#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        Y[actual_row + c * ldy] = local[c];
      }
    }
  }

  if (row_block == 0 && warp_id == 0 && lane_id < n) {
    const int row = lane_id;
    float local[tsqr_n32_n];
#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        float a_val = A[row + c * lda];
        float val = -a_val;
        if (c == row) {
          val += 1.f;
        }
        local[c] = val;
      } else {
        local[c] = 0.f;
      }
    }

    for (int c = 0; c < n; ++c) {
#pragma unroll
      for (int k = c + 1; k < tsqr_n32_n; ++k) {
        if (k < n) {
          local[k] -= local[c] * lu[k + c * tsqr_n32_n];
        }
      }
    }

#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        W[row + c * ldw] = local[c];
      }
    }
  }

  if (row_active && global_row < rows_below) {
    const int row = global_row + n;
    float local[tsqr_n32_n];
#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        float a_val = A[row + c * lda];
        local[c] = -a_val;
      } else {
        local[c] = 0.f;
      }
    }

    for (int c = 0; c < n; ++c) {
#pragma unroll
      for (int k = c + 1; k < tsqr_n32_n; ++k) {
        if (k < n) {
          local[k] -= local[c] * lu[k + c * tsqr_n32_n];
        }
      }
    }

#pragma unroll
    for (int c = 0; c < tsqr_n32_n; ++c) {
      if (c < n) {
        W[row + c * ldw] = local[c];
      }
    }
  }
}

__global__ void write_R_to_upper_block(int m, int n, float *R, int ldr,
                                       float *A, int lda) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int bx = blockIdx.x;
  const int by = blockIdx.y;

  auto row_idx = tx + bx * tsqr_n32_block_size;
  auto col_idx = ty + by * tsqr_n32_block_size;
  if (row_idx < n && col_idx < n) {
    if (row_idx <= col_idx)
      A[row_idx + col_idx * lda] = R[row_idx + col_idx * ldr];
    else
      A[row_idx + col_idx * lda] = 0;
  }
}

void oslaLaunchGenerateWyFloat(int m, int n, float *A, int lda, float *Y,
                               int ldy, float *W, int ldw, float *workspace) {
  constexpr int columns_per_warp = 4;
  constexpr int warps_per_block = tsqr_n32_n / columns_per_warp;
  constexpr int row_tile = tsqr_n32_n * 4;
  if (m <= 0 || n <= 0 || m < n || n > tsqr_n32_n) {
    return;
  }
  dim3 block_dim(warp_size, warps_per_block);
  int rows_below = m - n;
  int row_blocks = (rows_below + row_tile - 1) / row_tile;
  if (row_blocks < 1) {
    row_blocks = 1;
  }
  dim3 grid_dim(row_blocks);
  generate_wy_float<<<grid_dim, block_dim>>>(m, n, A, lda, Y, ldy, W, ldw,
                                             workspace);
  cudaDeviceSynchronize();
}

static bool is_power_of_two(int value) {
  return value > 0 && (value & (value - 1)) == 0;
}

enum class GeqrfDbPanelBackend {
  kTsqr = 0,
  kCusolver = 1,
};

static GeqrfDbPanelBackend GetGeqrfDbPanelBackend() {
  const char *env = std::getenv("OSLA_GEQRF_DB_PANEL_BACKEND");
  if (!env || std::strcmp(env, "tsqr") == 0) {
    return GeqrfDbPanelBackend::kTsqr;
  }
  if (std::strcmp(env, "cusolver") == 0) {
    return GeqrfDbPanelBackend::kCusolver;
  }
  // Unknown values fall back to tsqr to preserve existing behavior.
  return GeqrfDbPanelBackend::kTsqr;
}

__global__ void copy_upper_block_to_r(int m, int n, const float *A, int lda,
                                      float *R, int ldr) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int bx = blockIdx.x;
  const int by = blockIdx.y;

  const int row_idx = tx + bx * tsqr_n32_block_size;
  const int col_idx = ty + by * tsqr_n32_block_size;
  if (row_idx < m && col_idx < n) {
    if (row_idx <= col_idx) {
      R[row_idx + col_idx * ldr] = A[row_idx + col_idx * lda];
    } else {
      R[row_idx + col_idx * ldr] = 0.0f;
    }
  }
}

static void tsqr_segment_db(float *d_A, float *d_W, float *d_Y, float *d_R,
                            float *work1, float *work2, int ldwork, int lda,
                            int cols, int rows, int b,
                            cublasHandle_t cublas_handle, float *tsqr_work,
                            size_t tsqr_work_elems, GeqrfTiming *timing,
                            GeqrfDbPanelBackend panel_backend,
                            cusolverDnHandle_t cusolver_handle,
                            float *panel_tau, float *panel_work,
                            int panel_lwork, int *panel_info) {
  if (cols == b) {
    if (panel_backend == GeqrfDbPanelBackend::kTsqr) {
      if (timing) {
        timing->StageStart();
      }
      tsqr_n32_float_recursive(cublas_handle, rows, d_A, lda, d_R, b, tsqr_work,
                               tsqr_work_elems);
      if (timing) {
        timing->StageStop(timing->tsqr_ms, timing->tsqr_calls);
        timing->StageStart();
      }
      oslaLaunchGenerateWyFloat(rows, cols, d_A, lda, d_Y, lda, d_W, lda,
                                tsqr_work);
      if (timing) {
        timing->StageStop(timing->wy_ms, timing->wy_calls);
      }
      if (timing) {
        timing->StageStart();
      }
      write_R_to_upper_block<<<1, block>>>(b, b, d_R, b, d_A, lda);
      cudaDeviceSynchronize();
      if (timing) {
        timing->StageStop(timing->update_ms, timing->update_calls);
      }
      return;
    }

    // Panel backend = cuSOLVER: GEQRF(panel) -> save R -> ORGQR(panel)
    // -> generate WY -> write R back to panel.
    if (timing) {
      timing->StageStart();
    }
    cusolverDnSgeqrf(cusolver_handle, rows, cols, d_A, lda, panel_tau, panel_work,
                     panel_lwork, panel_info);
    cudaDeviceSynchronize();
    if (timing) {
      timing->StageStop(timing->tsqr_ms, timing->tsqr_calls);
      timing->StageStart();
    }
    copy_upper_block_to_r<<<1, block>>>(cols, cols, d_A, lda, d_R, b);
    cusolverDnSorgqr(cusolver_handle, rows, cols, cols, d_A, lda, panel_tau,
                     panel_work, panel_lwork, panel_info);
    oslaLaunchGenerateWyFloat(rows, cols, d_A, lda, d_Y, lda, d_W, lda,
                              tsqr_work);
    if (timing) {
      timing->StageStop(timing->wy_ms, timing->wy_calls);
    }
    if (timing) {
      timing->StageStart();
    }
    write_R_to_upper_block<<<1, block>>>(b, b, d_R, b, d_A, lda);
    cudaDeviceSynchronize();
    if (timing) {
      timing->StageStop(timing->update_ms, timing->update_calls);
    }
    return;
  }

  const int half_i = cols / 2;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float minus_alpha = -1.0f;

  tsqr_segment_db(d_A, d_W, d_Y, d_R, work1, work2, ldwork, lda, half_i, rows,
                  b, cublas_handle, tsqr_work, tsqr_work_elems, timing,
                  panel_backend, cusolver_handle, panel_tau, panel_work,
                  panel_lwork, panel_info);

  if (timing) {
    timing->StageStart();
  }
  cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, half_i, half_i, rows,
              &alpha, d_W, lda, d_A + matrix_offset(0, half_i, lda), lda,
              &beta, work1, ldwork);
  cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, half_i, half_i,
              &minus_alpha, d_Y, lda, work1, ldwork, &alpha,
              d_A + matrix_offset(0, half_i, lda), lda);
  cudaDeviceSynchronize();
  if (timing) {
    timing->StageStop(timing->update_ms, timing->update_calls);
  }

  tsqr_segment_db(d_A + matrix_offset(half_i, half_i, lda),
                  d_W + matrix_offset(half_i, half_i, lda),
                  d_Y + matrix_offset(half_i, half_i, lda), d_R, work1, work2,
                  ldwork, lda, half_i, rows - half_i, b, cublas_handle,
                  tsqr_work, tsqr_work_elems, timing, panel_backend,
                  cusolver_handle, panel_tau, panel_work, panel_lwork,
                  panel_info);

  if (timing) {
    timing->StageStart();
  }
  cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, half_i, half_i, rows,
              &alpha, d_Y, lda, d_W + matrix_offset(0, half_i, lda), lda,
              &beta, work1, ldwork);
  cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, half_i, half_i,
              &minus_alpha, d_W, lda, work1, ldwork, &alpha,
              d_W + matrix_offset(0, half_i, lda), lda);
  cudaDeviceSynchronize();
  if (timing) {
    timing->StageStop(timing->update_ms, timing->update_calls);
  }
}

static void iterative_qr_db(float *d_A, int m, int n, int nb, int b, float *d_W,
                            float *d_Y, int lda, float *d_R, float *work1,
                            float *work2, int ldwork1, int ldwork2_max,
                            cublasHandle_t cublas_handle, float *tsqr_work,
                            size_t tsqr_work_elems, GeqrfTiming *timing,
                            GeqrfDbPanelBackend panel_backend,
                            cusolverDnHandle_t cusolver_handle,
                            float *panel_tau, float *panel_work,
                            int panel_lwork, int *panel_info) {
  int currm = 0;
  int currn = 0;
  bool flag1 = true;

  for (int j = 0; j * nb < n; ++j) {
    const int nt = nb;
    int i = b;
    int prei = b;
    bool flag = true;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const float minus_alpha = -1.0f;

    while (i <= nt / 2) {
      const int rows = m - currm;
      const int cols = i;

      const size_t current_offset = matrix_offset(currm, currn, lda);
      tsqr_segment_db(d_A + current_offset, d_W + current_offset,
                      d_Y + current_offset, d_R, work1, work2, ldwork1, lda,
                      cols, rows, b, cublas_handle, tsqr_work, tsqr_work_elems,
                      timing, panel_backend, cusolver_handle, panel_tau,
                      panel_work, panel_lwork, panel_info);

      float *d_W_current = d_W + current_offset;
      float *d_Y_current = d_Y + current_offset;
      float *d_A_current = d_A + current_offset;

      if (!flag) {
        prei = i;
        i *= 2;
      }

      if (i != nt) {
        if (timing) {
          timing->StageStart();
        }
        cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, prei, i,
                    m - currm, &alpha, d_W_current, lda,
                    d_A_current + matrix_offset(0, prei, lda), lda, &beta,
                    work1, ldwork1);
        cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m - currm, i, prei,
                    &minus_alpha, d_Y_current, lda, work1, ldwork1, &alpha,
                    d_A_current + matrix_offset(0, prei, lda), lda);

        const int tail_cols = nb - 2 * i;
        cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, prei, tail_cols,
                    m - currm, &alpha, d_W_current, lda,
                    d_A_current + matrix_offset(0, prei + i, lda), lda, &beta,
                    work2, ldwork1);
        cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m - currm,
                    tail_cols, prei, &minus_alpha, d_Y_current, lda, work2,
                    ldwork1, &alpha,
                    d_A_current + matrix_offset(0, prei + i, lda), lda);
        cudaDeviceSynchronize();
        if (timing) {
          timing->StageStop(timing->update_ms, timing->update_calls);
        }
      }

      if (!flag) {
        if (timing) {
          timing->StageStart();
        }
        cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    currn - j * nb, prei, m - currm, &alpha,
                    d_Y + matrix_offset(currm, j * nb, lda), lda, d_W_current,
                    lda, &beta, work1, ldwork1);
        cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m - j * nb, prei,
                    currm - j * nb, &minus_alpha,
                    d_W + matrix_offset(j * nb, j * nb, lda), lda, work1,
                    ldwork1, &alpha,
                    d_W + matrix_offset(j * nb, currn, lda), lda);
        cudaDeviceSynchronize();
        if (timing) {
          timing->StageStop(timing->update_ms, timing->update_calls);
        }
      } else {
        flag = false;
      }

      currm += prei;
      currn += prei;
    }

    if (currn != n) {
      float *d_W_current =
          d_W + matrix_offset(currm - nb, currn - nb, lda);
      float *d_Y_current =
          d_Y + matrix_offset(currm - nb, currn - nb, lda);
      float *d_A_current = d_A + matrix_offset(currm - nb, currn, lda);
      const int trailing_cols = n - (j + 1) * nb;
      if (timing) {
        timing->StageStart();
      }
      cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, nb, trailing_cols,
                  m - j * nb, &alpha, d_W_current, lda, d_A_current, lda, &beta,
                  work2, ldwork1);
      cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m - j * nb,
                  trailing_cols, nb, &minus_alpha, d_Y_current, lda, work2,
                  ldwork1, &alpha, d_A_current, lda);
      cudaDeviceSynchronize();
      if (timing) {
        timing->StageStop(timing->update_ms, timing->update_calls);
      }
    }

    if (!flag1) {
      const int full_cols = j * nb;
      if (full_cols > 0) {
        if (full_cols > ldwork2_max) {
          return;
        }
        const int ldwork2 = full_cols;
        cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, full_cols, nb,
                    m - full_cols, &alpha, d_Y + full_cols, lda,
                    d_W + matrix_offset(full_cols, full_cols, lda), lda, &beta,
                    work2, ldwork2);
        cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, nb, full_cols,
                    &minus_alpha, d_W, lda, work2, ldwork2, &alpha,
                    d_W + matrix_offset(0, full_cols, lda), lda);
        cudaDeviceSynchronize();
      }
    } else {
      flag1 = false;
    }
  }
}

oslaStatus_t oslaSgeqrf_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                   int lda, int64_t *lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnSgeqrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  int64_t custom_lwork =
      static_cast<int64_t>(tsqr_n32_n) * tsqr_n32_n +
      2LL * static_cast<int64_t>(m) * static_cast<int64_t>(n);
  *lwork = static_cast<int64_t>(cusolver_lwork);
  if (custom_lwork > *lwork) {
    *lwork = custom_lwork;
  }
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaSgeqrfDb_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                     int lda, int nb, int b, int64_t *lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnSgeqrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  int work2_rows_max = (n > nb) ? (n - nb) : nb;
  int64_t work1_elems = static_cast<int64_t>(nb) * nb;
  int64_t work2_elems =
      static_cast<int64_t>(nb) * static_cast<int64_t>(work2_rows_max);
  int64_t tsqr_work_elems = 2LL * static_cast<int64_t>(m) * b;
  int64_t required = static_cast<int64_t>(b) * b +
                     2LL * static_cast<int64_t>(m) * n + work1_elems +
                     work2_elems + tsqr_work_elems;
  *lwork = static_cast<int64_t>(cusolver_lwork);
  if (required > *lwork) {
    *lwork = required;
  }
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaDgeqrf_bufferSize(oslaHandle_t handle, int m, int n, double *A,
                                   int lda, int64_t *lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnDgeqrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  int64_t custom_lwork =
      static_cast<int64_t>(tsqr_n32_n) * tsqr_n32_n +
      2LL * static_cast<int64_t>(m) * static_cast<int64_t>(n);
  *lwork = static_cast<int64_t>(cusolver_lwork);
  if (custom_lwork > *lwork) {
    *lwork = custom_lwork;
  }
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaSgeqrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *TAU, float *Workspace, int64_t Lwork,
                        int *devInfo) {
  constexpr int kDefaultNb = 128;
  constexpr int kDefaultB = 32;
  return oslaSgeqrf(handle, m, n, A, lda, TAU, Workspace, Lwork, devInfo,
                    kDefaultNb, kDefaultB);
}

oslaStatus_t oslaSgeqrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *TAU, float *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b) {
  GeqrfTiming timing;
  if (Lwork < 0) {
    return OSLA_STATUS_FAILED;
  }
  if (n <= nb || b != 32 || n % nb != 0) {
    if (Lwork < 0 || Lwork > std::numeric_limits<int>::max()) {
      return OSLA_STATUS_FAILED;
    }
    const int lwork_int = static_cast<int>(Lwork);
    cusolverStatus_t status = cusolverDnSgeqrf(
        oslaUnwrapHandle(handle), m, n, A, lda, TAU, Workspace, lwork_int,
        devInfo);
    return oslaStatusFromCusolver(status);
  }
  // size R = n * n
  float *R = Workspace;
  Workspace += b * b;
  float *Y = Workspace;
  Workspace += static_cast<size_t>(m) * static_cast<size_t>(n);
  float *W = Workspace;
  Workspace += static_cast<size_t>(m) * static_cast<size_t>(n);
  float *tsqr_work = Y;
  size_t tsqr_work_elems = static_cast<size_t>(m) * n * 2;
  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);

  timing.TotalStart();
  for (auto outer_index = 0; outer_index < n; outer_index += nb) {
    for (auto inner_index = outer_index; inner_index < outer_index + nb;
         inner_index += b) {
      // tsqr
      auto panel_n = b;
      timing.StageStart();
      float *panel_A = A + matrix_offset(0, inner_index, lda);
      tsqr_n32_float_recursive(cublas_handle, m, panel_A, lda, R, panel_n,
                               tsqr_work, tsqr_work_elems);
      timing.StageStop(timing.tsqr_ms, timing.tsqr_calls);
      dim3 grid((m + tsqr_n32_block_size - 1) / tsqr_n32_block_size);
      timing.StageStart();
      generate_wy_float<<<grid, block>>>(m, n, panel_A, lda, Y, lda, W, lda,
                                         Workspace);
      timing.StageStop(timing.wy_ms, timing.wy_calls);
      // write R to Upper b * b
      write_R_to_upper_block<<<1, block>>>(b, b, R, b, panel_A, lda);
      cudaDeviceSynchronize();
    }
  }
  timing.TotalStop();
  StoreTiming(timing, false);
  cublasDestroy(cublas_handle);
  timing.Print("geqrf");
  return OSLA_STATUS_SUCCESS;
}

oslaStatus_t oslaSgeqrfDb(oslaHandle_t handle, int m, int n, float *A, int lda,
                          float *TAU, float *Workspace, int64_t Lwork,
                          int *devInfo, int nb, int b) {
  GeqrfTiming timing;
  const GeqrfDbPanelBackend panel_backend = GetGeqrfDbPanelBackend();
  int cusolver_lwork = 0;
  cusolverStatus_t lwork_status = cusolverDnSgeqrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (lwork_status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(lwork_status);
  }

  const bool supported_b = (b == tsqr_n32_n);
  const int nb_ratio = (b > 0) ? (nb / b) : 0;
  const bool supported_nb = (nb >= 2 * b) && (n % nb == 0) &&
                            (nb_ratio * b == nb) && is_power_of_two(nb_ratio);
  const bool supported_shape = (m >= n) && (n > 0);
  int work2_rows_max = (n > nb) ? (n - nb) : nb;
  int64_t work1_elems = static_cast<int64_t>(nb) * nb;
  int64_t work2_elems =
      static_cast<int64_t>(nb) * static_cast<int64_t>(work2_rows_max);
  int64_t tsqr_work_elems = 2LL * static_cast<int64_t>(m) * b;
  int64_t required = static_cast<int64_t>(b) * b +
                     2LL * static_cast<int64_t>(m) * n + work1_elems +
                     work2_elems + tsqr_work_elems;

  if (Lwork < 0 || !supported_b || !supported_nb || !supported_shape ||
      Lwork < required) {
    if (Lwork >= static_cast<int64_t>(cusolver_lwork)) {
      if (Lwork > std::numeric_limits<int>::max()) {
        return OSLA_STATUS_FAILED;
      }
      const int lwork_int = static_cast<int>(Lwork);
      cusolverStatus_t status = cusolverDnSgeqrf(
          oslaUnwrapHandle(handle), m, n, A, lda, TAU, Workspace, lwork_int,
          devInfo);
      return oslaStatusFromCusolver(status);
    }
    return OSLA_STATUS_FAILED;
  }

  float *R = Workspace;
  Workspace += b * b;
  float *Y = Workspace;
  Workspace += static_cast<size_t>(m) * n;
  float *W = Workspace;
  Workspace += static_cast<size_t>(m) * n;
  float *work1 = Workspace;
  Workspace += static_cast<size_t>(nb) * nb;
  float *work2 = Workspace;
  Workspace += static_cast<size_t>(nb) *
               static_cast<size_t>(work2_rows_max);
  float *tsqr_work = Workspace;
  size_t tsqr_work_elems_size = static_cast<size_t>(m) * b * 2;

  // Optional panel-geqrf panel-orgqr workspace (for panel backend = cusolver).
  int panel_lwork = 0;
  float *panel_tau = nullptr;
  float *panel_work = nullptr;
  int *panel_info = nullptr;
  bool panel_tau_allocated = false;
  bool panel_work_allocated = false;
  bool panel_info_allocated = false;
  if (panel_backend == GeqrfDbPanelBackend::kCusolver) {
    int panel_lwork_geqrf = 0;
    int panel_lwork_orgqr = 0;
    cusolverDnHandle_t cusolver_handle = oslaUnwrapHandle(handle);
    cusolverStatus_t s_geqrf =
        cusolverDnSgeqrf_bufferSize(cusolver_handle, m, b, A, lda,
                                    &panel_lwork_geqrf);
    if (s_geqrf != CUSOLVER_STATUS_SUCCESS) {
      return oslaStatusFromCusolver(s_geqrf);
    }
    // TAU is valid device memory with at least n entries from caller.
    cusolverStatus_t s_orgqr =
        cusolverDnSorgqr_bufferSize(cusolver_handle, m, b, b, A, lda, TAU,
                                    &panel_lwork_orgqr);
    if (s_orgqr != CUSOLVER_STATUS_SUCCESS) {
      return oslaStatusFromCusolver(s_orgqr);
    }
    panel_lwork = std::max(panel_lwork_geqrf, panel_lwork_orgqr);
    if (panel_lwork <= 0) {
      return OSLA_STATUS_FAILED;
    }
    if (cudaMalloc(&panel_tau, static_cast<size_t>(b) * sizeof(float)) !=
        cudaSuccess) {
      return OSLA_STATUS_FAILED;
    }
    panel_tau_allocated = true;
    if (cudaMalloc(&panel_work, static_cast<size_t>(panel_lwork) *
                                    sizeof(float)) != cudaSuccess) {
      cudaFree(panel_tau);
      return OSLA_STATUS_FAILED;
    }
    panel_work_allocated = true;
    if (cudaMalloc(&panel_info, sizeof(int)) != cudaSuccess) {
      cudaFree(panel_work);
      cudaFree(panel_tau);
      return OSLA_STATUS_FAILED;
    }
    panel_info_allocated = true;
  }

  cublasHandle_t cublas_handle = nullptr;
  cublasStatus_t cublas_create_status = cublasCreate(&cublas_handle);
  if (cublas_create_status != CUBLAS_STATUS_SUCCESS) {
    if (panel_info_allocated) {
      cudaFree(panel_info);
    }
    if (panel_work_allocated) {
      cudaFree(panel_work);
    }
    if (panel_tau_allocated) {
      cudaFree(panel_tau);
    }
    return OSLA_STATUS_FAILED;
  }
  timing.TotalStart();
  iterative_qr_db(A, m, n, nb, b, W, Y, lda, R, work1, work2, nb,
                  work2_rows_max, cublas_handle, tsqr_work, tsqr_work_elems_size,
                  &timing, panel_backend, oslaUnwrapHandle(handle), panel_tau,
                  panel_work, panel_lwork, panel_info);
  timing.TotalStop();
  StoreTiming(timing, true);
  cublasDestroy(cublas_handle);
  if (panel_info_allocated) {
    cudaFree(panel_info);
  }
  if (panel_work_allocated) {
    cudaFree(panel_work);
  }
  if (panel_tau_allocated) {
    cudaFree(panel_tau);
  }
  if (devInfo != nullptr) {
    cudaMemset(devInfo, 0, sizeof(int));
  }
  timing.Print("geqrf_db");
  return OSLA_STATUS_SUCCESS;
}

oslaStatus_t oslaDgeqrf(oslaHandle_t handle, int m, int n, double *A, int lda,
                        double *TAU, double *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b) {
  if (Lwork < 0 || Lwork > std::numeric_limits<int>::max()) {
    return OSLA_STATUS_FAILED;
  }
  const int lwork_int = static_cast<int>(Lwork);
  cusolverStatus_t status = cusolverDnDgeqrf(
      oslaUnwrapHandle(handle), m, n, A, lda, TAU, Workspace, lwork_int,
      devInfo);
  return oslaStatusFromCusolver(status);
}
