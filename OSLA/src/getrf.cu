#include "internal/osla_common.h"
#include "internal/osla_internal.h"
#include "osla.h"
#include <cstddef>
#include <iostream>

namespace {

size_t matrix_offset(int row, int col, int ld) {
  return static_cast<size_t>(row) +
         static_cast<size_t>(col) * static_cast<size_t>(ld);
}

} // namespace

oslaStatus_t oslaSgetrf_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                   int lda, int64_t *Lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnSgetrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  *Lwork = static_cast<int64_t>(cusolver_lwork);
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaDgetrf_bufferSize(oslaHandle_t handle, int m, int n, double *A,
                                   int lda, int64_t *Lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnDgetrf_bufferSize(
      oslaUnwrapHandle(handle), m, n, A, lda, &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  *Lwork = static_cast<int64_t>(cusolver_lwork);
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaSgetrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *Workspace, int *devIpiv, int *devInfo, int nb,
                        int b) {
  if (m <= nb) {
    cusolverStatus_t status = cusolverDnSgetrf(
        oslaUnwrapHandle(handle), m, n, A, lda, Workspace, devIpiv, devInfo);
    return oslaStatusFromCusolver(status);
  }
  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);
  for (auto outer_index = 0; outer_index < n; outer_index += nb) {
    for (auto inner_index = outer_index; inner_index < outer_index + nb;
         inner_index += b) {
      cusolverDnSgetrf(oslaUnwrapHandle(handle), n - inner_index, b,
                       A + matrix_offset(inner_index, inner_index, lda), lda,
                       Workspace,
                       devIpiv, devInfo);
      if (devIpiv != nullptr) {
        std::cout << "devIpiv unsupported now" << std::endl;
        return OSLA_STATUS_FAILED;
      }
      if (inner_index - outer_index + b >= nb)
        continue;
      float alpha = 1.0f;
      cublasStrsm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                  CUBLAS_OP_N, CUBLAS_DIAG_UNIT, b + inner_index - outer_index,
                  b, &alpha, A + matrix_offset(outer_index, outer_index, lda),
                  lda,
                  A + matrix_offset(outer_index, inner_index + b, lda), lda);
      if (n - inner_index - b > 0) {
        alpha = -1.0f;
        float beta = 1.0f;
        cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n - inner_index - b, b, b + inner_index - outer_index,
                    &alpha,
                    A + matrix_offset(inner_index + b, outer_index, lda), lda,
                    A + matrix_offset(outer_index, inner_index + b, lda), lda,
                    &beta,
                    A + matrix_offset(inner_index + b, inner_index + b, lda),
                    lda);
      }
    }
    if (outer_index + nb >= n)
      break;
    float alpha = 1.0f;
    cublasStrsm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N, CUBLAS_DIAG_UNIT, outer_index + nb, nb, &alpha, A,
                lda, A + matrix_offset(0, outer_index + nb, lda), lda);
    alpha = -1.0f;
    float beta = 1.0f;
    if (n - outer_index - nb > 0) {
      cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n - outer_index - nb,
                  nb, outer_index + nb, &alpha,
                  A + matrix_offset(outer_index + nb, 0, lda), lda,
                  A + matrix_offset(0, outer_index + nb, lda), lda, &beta,
                  A + matrix_offset(outer_index + nb, outer_index + nb, lda),
                  lda);
    }
  }
  cublasDestroy(cublas_handle);
  return OSLA_STATUS_SUCCESS;
}

oslaStatus_t oslaDgetrf(oslaHandle_t handle, int m, int n, double *A, int lda,
                        double *Workspace, int *devIpiv, int *devInfo, int nb,
                        int b) {
  if (m <= nb) {
    cusolverStatus_t status = cusolverDnDgetrf(
        oslaUnwrapHandle(handle), m, n, A, lda, Workspace, devIpiv, devInfo);
    return oslaStatusFromCusolver(status);
  }
  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);
  for (auto outer_index = 0; outer_index < n; outer_index += nb) {
    for (auto inner_index = outer_index; inner_index < outer_index + nb;
         inner_index += b) {
      cusolverDnDgetrf(oslaUnwrapHandle(handle), n - inner_index, b,
                       A + matrix_offset(inner_index, inner_index, lda), lda,
                       Workspace,
                       devIpiv, devInfo);
      if (devIpiv != nullptr) {
        std::cout << "devIpiv unsupported now" << std::endl;
        return OSLA_STATUS_FAILED;
      }
      if (inner_index - outer_index + b >= nb)
        continue;
      double alpha = 1.0;
      cublasDtrsm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                  CUBLAS_OP_N, CUBLAS_DIAG_UNIT, b + inner_index - outer_index,
                  b, &alpha, A + matrix_offset(outer_index, outer_index, lda),
                  lda,
                  A + matrix_offset(outer_index, inner_index + b, lda), lda);
      alpha = -1.0;
      double beta = 1.0;
      cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n - inner_index - b,
                  b, b + inner_index - outer_index, &alpha,
                  A + matrix_offset(inner_index + b, outer_index, lda), lda,
                  A + matrix_offset(outer_index, inner_index + b, lda), lda,
                  &beta,
                  A + matrix_offset(inner_index + b, inner_index + b, lda),
                  lda);
    }
    if (outer_index + nb >= n)
      break;
    double alpha = 1.0;
    cublasDtrsm(cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N, CUBLAS_DIAG_UNIT, outer_index + nb, nb, &alpha, A,
                lda, A + matrix_offset(0, outer_index + nb, lda), lda);
    alpha = -1.0;
    double beta = 1.0;
    cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n - outer_index - nb,
                nb, outer_index + nb, &alpha,
                A + matrix_offset(outer_index + nb, 0, lda), lda,
                A + matrix_offset(0, outer_index + nb, lda), lda, &beta,
                A + matrix_offset(outer_index + nb, outer_index + nb, lda),
                lda);
  }
  cublasDestroy(cublas_handle);
  return OSLA_STATUS_SUCCESS;
}
