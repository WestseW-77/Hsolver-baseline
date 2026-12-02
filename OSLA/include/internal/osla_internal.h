#ifndef OSLA_INTERNAL_H
#define OSLA_INTERNAL_H

#include "osla_common.h"

static inline oslaStatus_t oslaStatusFromCusolver(cusolverStatus_t status) {
    return (status == CUSOLVER_STATUS_SUCCESS) ? OSLA_STATUS_SUCCESS
                                                : OSLA_STATUS_FAILED;
}

static inline cusolverDnHandle_t& oslaUnwrapHandle(oslaHandle_t& handle) {
    return handle.cusolver_handle;
}

static inline cublasFillMode_t& oslaUnwrapFillMode(oslaFillMode_t& mode) {
    return mode.cublas_fill_mode;
}

typedef struct {
    double tsqr_ms;
    double wy_ms;
    double update_ms;
    double total_ms;
    int tsqr_calls;
    int wy_calls;
    int update_calls;
} oslaGeqrfTiming_t;

bool oslaGetLastGeqrfTiming(oslaGeqrfTiming_t *out);
bool oslaGetLastGeqrfDbTiming(oslaGeqrfTiming_t *out);

#endif
