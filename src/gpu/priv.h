/**
 * @file priv.h
 * @brief Internal GPU device state, buffer wrapper, and backend vtable declarations.
 */
#pragma once
#include "gdft/gdft_gpu.h"
#include <stddef.h>
#include <stdint.h>

#define GDFT_GPU_WS_SLOTS 16

struct gdft_gpu_dev {
    gdft_gpu_info info;
    gdft_gpu_stats stats;
    gdft_gpu_op_prof op_prof[GDFT_GPU_OP_COUNT];
    const gdft_gpu_ops *ops;
    void *ctx;
    gdft_gpu_buf *ws[GDFT_GPU_WS_SLOTS];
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

uint64_t gdft_gpu_host_ns(void);
void gdft_gpu_prof_record(
    gdft_gpu_dev *dev, int kind, uint64_t flops, uint64_t bytes, uint64_t host_ns, uint64_t gpu_ns);
int gdft_gpu_ensure_ws(gdft_gpu_dev *dev, int slot, size_t need, gdft_gpu_buf **out_buf);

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
#ifdef GDFT_GPU_WEBGPU
const gdft_gpu_ops *gdft_gpu_webgpu_ops(void);
int gdft_gpu_webgpu_available(void);
#endif

#include "gdft/gdft_hmat.h"

#ifdef GDFT_GPU_METAL
int gdft_gpu_metal_graph_create(void *ctx, const gdft_gpu_graph_node *nodes, int nnodes,
    void **out_handle, char *err, size_t err_cap);
int gdft_gpu_metal_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns,
    char *err, size_t err_cap);
void gdft_gpu_metal_graph_destroy(void *ctx, void *handle);
#endif
#ifdef GDFT_GPU_CUDA
int gdft_gpu_cuda_graph_create(void *ctx, const gdft_gpu_graph_node *nodes, int nnodes,
    void **out_handle, char *err, size_t err_cap);
int gdft_gpu_cuda_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns,
    char *err, size_t err_cap);
void gdft_gpu_cuda_graph_destroy(void *ctx, void *handle);
#endif
#ifdef GDFT_GPU_HIP
int gdft_gpu_hip_graph_create(void *ctx, const gdft_gpu_graph_node *nodes, int nnodes,
    void **out_handle, char *err, size_t err_cap);
int gdft_gpu_hip_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns,
    char *err, size_t err_cap);
void gdft_gpu_hip_graph_destroy(void *ctx, void *handle);
#endif
