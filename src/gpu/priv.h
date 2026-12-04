#pragma once
#include "gdft/gdft_gpu.h"
#include <stddef.h>
#include <stdint.h>

struct gdft_gpu_dev {
    gdft_gpu_info info;
    gdft_gpu_stats stats;
    gdft_gpu_op_prof op_prof[GDFT_GPU_OP_COUNT];
    const gdft_gpu_ops *ops;
    void *ctx;
    gdft_gpu_buf *ws[4];
    int *host_pairs;
    size_t host_pairs_cap;
    char err[256];
};

struct gdft_gpu_buf {
    gdft_gpu_dev *dev;
    void *handle;
    void *host_ptr;
    size_t bytes;
    int wrapped;
};

static inline void gdft_gpu_set_err(char *err, size_t cap, const char *msg) {
    if (!err || cap == 0)
        return;
    size_t i = 0;
    if (msg) {
        for (; i + 1 < cap && msg[i]; i++)
            err[i] = msg[i];
    }
    err[i] = '\0';
}

const gdft_gpu_ops *gdft_gpu_none_ops(void);
#ifdef GDFT_GPU_METAL
const gdft_gpu_ops *gdft_gpu_metal_ops(void);
int gdft_gpu_metal_available(void);
#endif
#ifdef GDFT_GPU_CUDA
const gdft_gpu_ops *gdft_gpu_cuda_ops(void);
int gdft_gpu_cuda_available(void);
#endif
#ifdef GDFT_GPU_HIP
const gdft_gpu_ops *gdft_gpu_hip_ops(void);
int gdft_gpu_hip_available(void);
#endif
