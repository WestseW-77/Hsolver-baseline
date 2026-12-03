#include "internal/osla_common.h"
#include "internal/osla_internal.h"
#include "osla.h"
#include <cstddef>
#include <limits>

namespace {

size_t matrix_offset(int row, int col, int ld) {
  return static_cast<size_t>(row) +
         static_cast<size_t>(col) * static_cast<size_t>(ld);
}

} // namespace

oslaStatus_t oslaSpotrf_bufferSize(oslaHandle_t handle, oslaFillMode_t uplo,
                                   int n, float *A, int lda, int64_t *Lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnSpotrf_bufferSize(
      oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), n, A, lda,
      &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  *Lwork = static_cast<int64_t>(cusolver_lwork);
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaDpotrf_bufferSize(oslaHandle_t handle, oslaFillMode_t uplo,
                                   int n, double *A, int lda, int64_t *Lwork) {
  int cusolver_lwork = 0;
  cusolverStatus_t status = cusolverDnDpotrf_bufferSize(
      oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), n, A, lda,
      &cusolver_lwork);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return oslaStatusFromCusolver(status);
  }
  *Lwork = static_cast<int64_t>(cusolver_lwork);
  return oslaStatusFromCusolver(status);
}

oslaStatus_t oslaSpotrf(oslaHandle_t handle, oslaFillMode_t uplo, int n,
                        float *A, int lda, float *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b) {
  if (Lwork < 0 || Lwork > std::numeric_limits<int>::max()) {
    return OSLA_STATUS_FAILED;
  }
  const int lwork_int = static_cast<int>(Lwork);
  if (n <= nb) {
    cusolverStatus_t status =
        cusolverDnSpotrf(oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), n,
                         A, lda, Workspace, lwork_int, devInfo);
    return oslaStatusFromCusolver(status);
  }
  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);
  for (auto outer_index = 0; outer_index < n; outer_index += nb) {
    for (auto inner_index = outer_index;
         inner_index < outer_index + nb - 1 && inner_index < n;
         inner_index += b) {
      cusolverDnSpotrf(oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), b,
                       A + matrix_offset(inner_index, inner_index, lda), lda,
                       Workspace,
                       lwork_int, devInfo);
      if (inner_index + b >= n)
        break;
      const int m_total = static_cast<int>(n - inner_index - b);
      const int nb_int = static_cast<int>(b);
      float alpha = 1.0f;
      cublasStrsm(cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                  CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, m_total, nb_int, &alpha,
                  A + matrix_offset(inner_index, inner_index, lda), lda,
                  A + matrix_offset(inner_index + b, inner_index, lda), lda);
      if (inner_index + b >= outer_index + nb - 1)
        break;
      auto k = inner_index + b - outer_index;
      if (m_total > 0 && k > 0) {
        float alpha = -1.0f;
        float beta = 1.0f;
        cublasSgemm_v2(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m_total, b, k,
                       &alpha,
                       A + matrix_offset(inner_index + b, outer_index, lda),
                       lda,
                       A + matrix_offset(inner_index + b, outer_index, lda),
                       lda, &beta,
                       A + matrix_offset(inner_index + b, inner_index + b, lda),
                       lda);
      }
    }
    if (outer_index + nb >= n)
      break;
    float alpha = -1.0f;
    float beta = 1.0f;
    cublasSsyrk(cublas_handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, nb,
                outer_index + nb, &alpha,
                A + matrix_offset(outer_index + nb, 0, lda), lda, &beta,
                A + matrix_offset(outer_index + nb, outer_index + nb, lda),
                lda);
    if (outer_index + 2 * nb >= n)
      continue;
    cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                n - outer_index - 2 * nb, nb, outer_index + nb, &alpha,
                A + matrix_offset(2 * nb, outer_index, lda), lda,
                A + matrix_offset(nb, outer_index, lda), lda, &beta,
                A + matrix_offset(outer_index + 2 * nb, outer_index + nb, lda),
                lda);
  }
  cublasDestroy(cublas_handle);
  return OSLA_STATUS_SUCCESS;
}

oslaStatus_t oslaDpotrf(oslaHandle_t handle, oslaFillMode_t uplo, int n,
                        double *A, int lda, double *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b) {
  if (Lwork < 0 || Lwork > std::numeric_limits<int>::max()) {
    return OSLA_STATUS_FAILED;
  }
  const int lwork_int = static_cast<int>(Lwork);
  if (n <= nb) {
    cusolverStatus_t status =
        cusolverDnDpotrf(oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), n,
                         A, lda, Workspace, lwork_int, devInfo);
    return oslaStatusFromCusolver(status);
  }
  cublasHandle_t cublas_handle = nullptr;
  cublasCreate(&cublas_handle);
  for (auto outer_index = 0; outer_index < n; outer_index += nb) {
    for (auto inner_index = outer_index;
         inner_index < outer_index + nb - 1 && inner_index < n;
         inner_index += b) {
      cusolverDnDpotrf(oslaUnwrapHandle(handle), oslaUnwrapFillMode(uplo), b,
                       A + matrix_offset(inner_index, inner_index, lda), lda,
                       Workspace,
                       lwork_int, devInfo);
      if (inner_index + b >= n)
        break;
      const int m_total = static_cast<int>(n - inner_index - b);
      const int nb_int = static_cast<int>(b);
      double alpha = 1.0;
      cublasDtrsm(cublas_handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER,
                  CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, m_total, nb_int, &alpha,
                  A + matrix_offset(inner_index, inner_index, lda), lda,
                  A + matrix_offset(inner_index + b, inner_index, lda), lda);
      if (inner_index + b >= outer_index + nb - 1)
        break;
      auto k = inner_index + b - outer_index;
      if (m_total > 0 && k > 0) {
        double alpha = -1.0;
        double beta = 1.0;
        cublasDgemm_v2(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, m_total, b, k,
                       &alpha,
                       A + matrix_offset(inner_index + b, outer_index, lda),
                       lda,
                       A + matrix_offset(inner_index + b, outer_index, lda),
                       lda, &beta,
                       A + matrix_offset(inner_index + b, inner_index + b, lda),
                       lda);
      }
    }
    if (outer_index + nb >= n)
      break;
    double alpha = -1.0;
    double beta = 1.0;
    cublasDsyrk(cublas_handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, nb,
                outer_index + nb, &alpha,
                A + matrix_offset(outer_index + nb, 0, lda), lda, &beta,
                A + matrix_offset(outer_index + nb, outer_index + nb, lda),
                lda);
    if (outer_index + 2 * nb >= n)
      continue;
    cublasDgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                n - outer_index - 2 * nb, nb, outer_index + nb, &alpha,
                A + matrix_offset(2 * nb, outer_index, lda), lda,
                A + matrix_offset(nb, outer_index, lda), lda, &beta,
                A + matrix_offset(outer_index + 2 * nb, outer_index + nb, lda),
                lda);
  }
  cublasDestroy(cublas_handle);
  return OSLA_STATUS_SUCCESS;
}
