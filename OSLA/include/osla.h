#include <stdint.h>

#include "./internal/osla_common.h"

void generate_random_matrix_gpu(float *A, int m, int n, int lda);

void generate_random_matrix_gpu(double *A, int m, int n, int lda);

void tril_matrix_gpu(float *A, int m, int n, int lda);

void tril_matrix_gpu(double *A, int m, int n, int lda);

void add_matrix_diag_offset_gpu(float *A, int m, int n, int lda, float offset);

void add_matrix_diag_offset_gpu(double *A, int m, int n, int lda, double offset);

oslaStatus_t oslaSgetrf_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                   int lda, int64_t *Lwork);

oslaStatus_t oslaDgetrf_bufferSize(oslaHandle_t handle, int m, int n, double *A,
                                   int lda, int64_t *Lwork);

oslaStatus_t oslaSgetrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *Workspace, int *devIpiv, int *devInfo, int nb,
                        int b);

oslaStatus_t oslaDgetrf(oslaHandle_t handle, int m, int n, double *A, int lda,
                        double *Workspace, int *devIpiv, int *devInfo, int nb,
                        int b);

oslaStatus_t oslaSgeqrf_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                   int lda, int64_t *lwork);

oslaStatus_t oslaDgeqrf_bufferSize(oslaHandle_t handle, int m, int n, double *A,
                                   int lda, int64_t *lwork);

oslaStatus_t oslaSgeqrfDb_bufferSize(oslaHandle_t handle, int m, int n, float *A,
                                     int lda, int nb, int b, int64_t *lwork);

oslaStatus_t oslaSgeqrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *TAU, float *Workspace, int64_t Lwork,
                        int *devInfo);

oslaStatus_t oslaSgeqrf(oslaHandle_t handle, int m, int n, float *A, int lda,
                        float *TAU, float *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b);

oslaStatus_t oslaSgeqrfDb(oslaHandle_t handle, int m, int n, float *A, int lda,
                          float *TAU, float *Workspace, int64_t Lwork,
                          int *devInfo, int nb, int b);

oslaStatus_t oslaDgeqrf(oslaHandle_t handle, int m, int n, double *A, int lda,
                        double *TAU, double *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b);

oslaStatus_t oslaSgeqrfQr_bufferSize(oslaHandle_t handle, int m, int n,
                                     float *A, int lda, int64_t *lwork);

oslaStatus_t oslaDgeqrfQr_bufferSize(oslaHandle_t handle, int m, int n,
                                     double *A, int lda, int64_t *lwork);

oslaStatus_t oslaSgeqrfQr(oslaHandle_t handle, int m, int n, float *A, int lda,
                          float *R, int ldr, float *Workspace, int64_t Lwork,
                          int *devInfo);

oslaStatus_t oslaDgeqrfQr(oslaHandle_t handle, int m, int n, double *A, int lda,
                          double *R, int ldr, double *Workspace, int64_t Lwork,
                          int *devInfo);

void IterativeQR(float* d_A, int m, int n,
                 int nb, int b,
                 float* d_W, float* d_Y, int lda,
                 float* d_Q, float* d_R, float* work1,
                 float* work2, float* transW, int ldwork1, int ldwork2,
                 cublasHandle_t cublas_handle);

void oslaLaunchGenerateWyFloat(int m, int n, float *A, int lda, float *Y,
                               int ldy, float *W, int ldw, float *workspace);

oslaStatus_t oslaSpotrf_bufferSize(oslaHandle_t handle, oslaFillMode_t uplo,
                                   int n, float *A, int lda, int64_t *Lwork);

oslaStatus_t oslaDpotrf_bufferSize(oslaHandle_t handle, oslaFillMode_t uplo,
                                   int n, double *A, int lda, int64_t *Lwork);

oslaStatus_t oslaSpotrf(oslaHandle_t handle, oslaFillMode_t uplo, int n,
                        float *A, int lda, float *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b);

oslaStatus_t oslaDpotrf(oslaHandle_t handle, oslaFillMode_t uplo, int n,
                        double *A, int lda, double *Workspace, int64_t Lwork,
                        int *devInfo, int nb, int b);
