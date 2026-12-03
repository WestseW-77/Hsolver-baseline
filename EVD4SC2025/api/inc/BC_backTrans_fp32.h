#pragma once

#include <cuda_runtime.h>

int my_BC_back_trans_v8_10_noBandU_fp32(float *Q,
                                        long ldQ,
                                        float *U,
                                        long ldU,
                                        long n,
                                        int b,
                                        cudaStream_t stream = nullptr);
