#include <cusolverDn.h>

void checkOrthogonality(cublasHandle_t cublas_handle, long M, long N, double *dA, long ldA,
                        double *dB, long ldB, double *work);

void checkOrthogonality(cublasHandle_t cublas_handle, long M, long N, float *dA, long ldA,
                        float *dB, long ldB, float *work);
