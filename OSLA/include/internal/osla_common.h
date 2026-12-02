#ifndef OSLA_COMMON_H
#define OSLA_COMMON_H

#include <cublas_v2.h>
#include <cusolverDn.h>

typedef enum {
    OSLA_STATUS_SUCCESS = 0,
    OSLA_STATUS_FAILED = 1
} oslaStatus_t;

typedef struct {
    cusolverDnHandle_t cusolver_handle;
} oslaHandle_t;

typedef struct {
    cublasFillMode_t cublas_fill_mode;
} oslaFillMode_t;

#endif
