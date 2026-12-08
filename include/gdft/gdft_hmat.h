#pragma once
/* Persistent GPU graph capture and batched Ozaki FP64 GEMM (src/gpu/). */
#include "gdft_blas.h"
#include "gdft_gpu.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Opaque handle for a captured GPU command graph. */
typedef struct gdft_gpu_graph gdft_gpu_graph;

typedef enum {
    GDFT_GPU_GRAPH_OP_SGEMM = 0,
    GDFT_GPU_GRAPH_OP_AXPY = 1,
    GDFT_GPU_GRAPH_OP_SCALE = 2
} gdft_gpu_graph_op_kind;

/** @brief Descriptor for a single node inside a GPU command graph. */
typedef struct {
    gdft_gpu_graph_op_kind kind;
    int transa;
    int transb;
    int64_t m;
    int64_t n;
    int64_t k;
    float alpha;
    float beta;
    gdft_gpu_buf *a;
    gdft_gpu_buf *b;
    gdft_gpu_buf *c;
} gdft_gpu_graph_node;

/* Create a persistent GPU execution graph from `nnodes` operations; returns 0 on success. */
int gdft_gpu_graph_create(gdft_gpu_dev *dev, const gdft_gpu_graph_node *nodes, int nnodes,
    gdft_gpu_graph **out_graph, char *err, size_t err_cap);
/* Replay `graph` for `n_iters` iterations, optionally recording elapsed nanoseconds in `out_ns`; returns 0 on success. */
int gdft_gpu_graph_replay(gdft_gpu_graph *graph, int n_iters, uint64_t *out_ns, char *err, size_t err_cap);
/* Destroy a persistent GPU execution graph and release its backend resources. */
void gdft_gpu_graph_destroy(gdft_gpu_graph *graph);
/* Return the cumulative number of completed replays recorded on `graph`. */
uint64_t gdft_gpu_graph_replays(const gdft_gpu_graph *graph);
/* Return 1 if `graph` uses native backend graph capture, or 0 for sequential fallback replay. */
int gdft_gpu_graph_is_native(const gdft_gpu_graph *graph);

/* Compute FP64 C = A * B (m x n x k) via batched Ozaki FP32 slicing on `dev` (or CPU `blas` when `dev` is NULL); returns 0 on success. */
int gdft_gpu_dgemm_ozaki(gdft_gpu_dev *dev, const gdft_blas *blas, int64_t m, int64_t n, int64_t k,
    const double *restrict A, const double *restrict B, double *restrict C,
    double tol, int max_ref_iters, int *iters_out);

#ifdef __cplusplus
}
#endif
