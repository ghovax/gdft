/**
 * @file gdft_gpu.h
 * @brief Thin C11 GPU backend-vtable ABI for libgdft (Metal, CUDA, HIP, and CPU fallback).
 *
 * Exposes strictly pure C11 types with zero C++, Objective-C, Metal, CUDA, or HIP
 * leakage into core headers. All device state is caller-owned via opaque handles.
 */
#pragma once
#include "gdft_blas.h"
#include <stddef.h>
#include <stdint.h>

typedef enum {
    GDFT_GPU_BACKEND_AUTO = 0,
    GDFT_GPU_BACKEND_NONE = 1,
    GDFT_GPU_BACKEND_METAL = 2,
    GDFT_GPU_BACKEND_CUDA = 3,
    GDFT_GPU_BACKEND_HIP = 4,
    GDFT_GPU_BACKEND_WEBGPU = 5
} gdft_gpu_backend;

typedef enum {
    GDFT_GPU_OK = 0,
    GDFT_GPU_UNAVAILABLE = 1,
    GDFT_GPU_OOM = 2,
    GDFT_GPU_INVALID = 3,
    GDFT_GPU_BACKEND_ERR = 4
} gdft_gpu_status;

typedef enum {
    GDFT_GPU_AUX_JKFIT = 0,
    GDFT_GPU_AUX_RIFIT = 1
} gdft_gpu_aux_role;

/** @brief Opaque handle for an initialized GPU accelerator device. */
typedef struct gdft_gpu_dev gdft_gpu_dev;
/** @brief Opaque handle for a device-resident memory buffer. */
typedef struct gdft_gpu_buf gdft_gpu_buf;

/** @brief Hardware capabilities and memory limits reported by a GPU backend. */
typedef struct {
    int backend;
    int device_index;
    int unified_memory;
    int compute_units;
    int max_threads_per_group;
    int fp16_supported;
    int simdgroup_matrix;
    int mps_supported;
    uint64_t vram_bytes;
    uint64_t max_buffer_bytes;
    float peak_fp32_gflops;
    float peak_fp16_gflops;
    char name[128];
} gdft_gpu_info;

/** @brief Cumulative execution counters and timings collected by a GPU backend. */
typedef struct {
    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t kernel_launches;
    uint64_t blas_launches;
    uint64_t gpu_time_ns;
    uint64_t fallback_count;
    uint64_t active_alloc_bytes;
    uint64_t peak_alloc_bytes;
} gdft_gpu_stats;

typedef enum {
    GDFT_GPU_OP_SGEMM = 0,
    GDFT_GPU_OP_SSYRK = 1,
    GDFT_GPU_OP_SGEMM_BATCHED = 2,
    GDFT_GPU_OP_VMATH = 3,
    GDFT_GPU_OP_PACK = 4,
    GDFT_GPU_OP_DF_J = 5,
    GDFT_GPU_OP_DF_K = 6,
    GDFT_GPU_OP_MP2_E2 = 7,
    GDFT_GPU_OP_XC_RHO = 8,
    GDFT_GPU_OP_XC_VXC = 9,
    GDFT_GPU_OP_DF_TK = 10,
    GDFT_GPU_OP_MP2_PDM = 11,
    GDFT_GPU_OP_CPHF = 12,
    GDFT_GPU_OP_TD_APPLY = 13,
    GDFT_GPU_OP_COUNT = 14
} gdft_gpu_op_kind;

/** @brief Per-operation profiling record for GPU kernel dispatch. */
typedef struct {
    uint64_t calls;
    uint64_t flops;
    uint64_t bytes;
    uint64_t host_ns;
    uint64_t gpu_ns;
    float gflops;
    float bw_gbs;
    float ai_flop_per_byte;
} gdft_gpu_op_prof;

/** @brief Angular-momentum shell-pair bin descriptor for batched GPU ERI evaluation. */
typedef struct {
    int la;
    int lb;
    int64_t offset;
    int64_t count;
} gdft_gpu_shell_bin;

/** @brief Collection of shell-pair bins for GPU integral screening and dispatch. */
typedef struct {
    int nshells;
    int max_l;
    int nbins;
    int64_t npairs;
    gdft_gpu_shell_bin *bins;
    int32_t *pair_i;
    int32_t *pair_j;
} gdft_gpu_shell_bins;

/** @brief Backend function-pointer table implementing the unified GPU accelerator interface. */
typedef struct gdft_gpu_ops {
    int backend_id;
    int (*init)(int device_index, void **out_ctx, gdft_gpu_info *out_info, char *err, size_t err_cap);
    void (*shutdown)(void *ctx);
    int (*sync)(void *ctx, uint64_t *out_gpu_ns, char *err, size_t err_cap);
    int (*alloc)(void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t err_cap);
    int (*wrap_host)(void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err,
        size_t err_cap);
    void (*free_buf)(void *ctx, void *handle);
    int (*upload)(void *ctx, void *dst_handle, const void *src, size_t bytes, char *err, size_t err_cap);
    int (*download)(void *ctx, void *dst, void *src_handle, size_t bytes, uint64_t *out_gpu_ns, char *err,
        size_t err_cap);
    int (*zero)(void *ctx, void *handle, size_t bytes, char *err, size_t err_cap);
    int (*copy)(void *ctx, void *dst_handle, void *src_handle, size_t bytes, char *err, size_t err_cap);
    int (*copy_offset)(void *ctx, void *dst_handle, size_t dst_off, void *src_handle, size_t src_off, size_t bytes,
        char *err, size_t err_cap);
    int (*sgemm)(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, void *a,
        int64_t lda, void *b, int64_t ldb, float beta, void *c, int64_t ldc, char *err, size_t err_cap);
    int (*sgemm_offset)(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, void *a,
        size_t a_off_bytes, int64_t lda, void *b, size_t b_off_bytes, int64_t ldb, float beta, void *c,
        size_t c_off_bytes, int64_t ldc, char *err, size_t err_cap);
    int (*ssyrk)(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, float alpha, void *a, int64_t lda,
        float beta, void *c, int64_t ldc, char *err, size_t err_cap);
    int (*sgemm_strided_batched)(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
        void *a, int64_t lda, int64_t stride_a, void *b, int64_t ldb, int64_t stride_b, float beta, void *c,
        int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t err_cap);
    int (*axpy)(void *ctx, int64_t n, float alpha, void *x, void *y, char *err, size_t err_cap);
    int (*scale)(void *ctx, int64_t n, float alpha, void *x, char *err, size_t err_cap);
    int (*hadamard)(void *ctx, int64_t n, void *a, void *b, void *c, char *err, size_t err_cap);
    int (*inv_sqrt)(void *ctx, int64_t n, void *x, void *y, char *err, size_t err_cap);
    int (*reduce_dot)(void *ctx, int64_t n, void *x, void *y, float *out_dot, uint64_t *out_gpu_ns, char *err,
        size_t err_cap);
    int (*sym_unpack)(void *ctx, int64_t n, int64_t nbatch, void *packed, void *full, char *err, size_t err_cap);
    int (*sym_pack)(void *ctx, int64_t n, int64_t nbatch, void *full, void *packed, char *err, size_t err_cap);
    int (*transpose_pni)(void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_pni, void *out_npi, char *err,
        size_t err_cap);
    int (*transpose_onv)(void *ctx, int64_t nocc, int64_t naux, int64_t nvirt, void *in_onv, void *out_ovn, char *err,
        size_t err_cap);
    int (*transpose_pin)(void *ctx, int64_t naux, int64_t n, int64_t k, void *in_pnk, void *out_pkn, char *err,
        size_t err_cap);
    int (*pack_r_batch)(void *ctx, int64_t cnt, int64_t n, int64_t k, void *in_cnk, void *out_nck, char *err,
        size_t err_cap);
    int (*unpack_half_batch)(void *ctx, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl, void *in_flat,
        void *out_half, char *err, size_t err_cap);
    int (*mp2_e2_reduce)(void *ctx, int64_t nvirt, int64_t npairs, void *k_batch, void *pair_ij, void *eps_occ,
        void *eps_virt, double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err, size_t err_cap);
    int (*mp2_e2_block)(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_blk,
        void *eps_occ, void *eps_virt, void *out_os, void *out_ss, int64_t pair_offset, char *err, size_t err_cap);
    int (*mp2_pair_amp)(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_blk,
        void *eps_occ, void *eps_virt, void *t_out, void *ttilde_out, char *err, size_t err_cap);
    int (*mp2_pair_amp_sym)(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc, int64_t nvirt,
        void *k_blk, void *eps_occ, void *eps_virt, void *t_all, void *ttilde_all, char *err, size_t err_cap);
    int (*xc_rho_grad)(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
        void *dphi_z, void *xmat, void *rho_out, void *grad_out, char *err, size_t err_cap);
    int (*xc_weight_phi)(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
        void *dphi_z, void *w_rho, void *w_gx, void *w_gy, void *w_gz, void *wphi_out, char *err, size_t err_cap);
    int (*xc_weight_phi_t)(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
        void *dphi_z, void *w_rho, void *w_gx, void *w_gy, void *w_gz, void *phi_t_out, void *wphi_t_out, char *err,
        size_t err_cap);
    int (*symmetrize_add_t)(void *ctx, int64_t n, void *in_mat, void *out_mat, char *err, size_t err_cap);
    int (*reduce_sum_sym)(void *ctx, int64_t n, int64_t nchunks, int add_transpose, void *partials, void *out_mat,
        char *err, size_t err_cap);
    int (*reduce_sum_axis0)(void *ctx, int64_t nbatch, int64_t nelem, float beta, void *in_batched, void *out_acc,
        char *err, size_t err_cap);
    int (*td_mo_assemble)(void *ctx, int64_t cnt, int64_t nocc, int64_t nvirt, float exx, int has_j, int paired,
        void *eps_occ, void *eps_virt, void *trial_x, void *j_mo, void *ka_mo, void *kb_mo, void *out_apb,
        void *out_amb, char *err, size_t err_cap);
    int (*sym_dot_rows)(void *ctx, int64_t n, int64_t k, float alpha, void *a, void *b, void *out_mat, char *err,
        size_t err_cap);
    int (*graph_create)(void *ctx, const void *nodes, int nnodes, void **out_handle, char *err, size_t err_cap);
    int (*graph_replay)(void *ctx, void *handle, int n_iters, uint64_t *out_ns, char *err, size_t err_cap);
    void (*graph_destroy)(void *ctx, void *handle);
    int (*dgemm)(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, void *a,
        int64_t lda, void *b, int64_t ldb, double beta, void *c, int64_t ldc, char *err, size_t err_cap);
    int (*dsyrk)(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, double alpha, void *a, int64_t lda,
        double beta, void *c, int64_t ldc, char *err, size_t err_cap);
    int (*dgemm_strided_batched)(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
        void *a, int64_t lda, int64_t stride_a, void *b, int64_t ldb, int64_t stride_b, double beta, void *c,
        int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t err_cap);
    int (*ozaki_dgemm)(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
        const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc,
        int ns_override, int *out_calls);
    int (*ozaki_dsyrk)(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
        const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls);
} gdft_gpu_ops;

/* Lifecycle, discovery, and telemetry */
/* Return 1 if GPU `backend` is compiled and a hardware device is available, or 0 otherwise. */
int gdft_gpu_available(int backend);
/* Initialize a GPU device handle `out_dev` for explicit `backend` and `device_index`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_init(int backend, int device_index, gdft_gpu_dev **out_dev);
/* Initialize the preferred hardware GPU backend at `device_index` into `out_dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_init_hw(int device_index, gdft_gpu_dev **out_dev);
/* Synchronize, release all workspace pools, and destroy GPU device handle `dev`. */
void gdft_gpu_shutdown(gdft_gpu_dev *dev);
/* Block until all queued GPU operations on `dev` complete; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sync(gdft_gpu_dev *dev);
/* Query device capability and memory metadata for `dev` into `out_info`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_get_info(const gdft_gpu_dev *dev, gdft_gpu_info *out_info);
/* Query cumulative dispatch, transfer, and allocation statistics for `dev` into `out_stats`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_get_stats(const gdft_gpu_dev *dev, gdft_gpu_stats *out_stats);
/* Reset all cumulative telemetry and per-operation profiling counters on `dev`. */
void gdft_gpu_reset_stats(gdft_gpu_dev *dev);
/* Query profiling counters for operation kind `op_kind` on `dev` into `out_prof`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_get_op_prof(const gdft_gpu_dev *dev, int op_kind, gdft_gpu_op_prof *out_prof);
/* Return the most recent error message recorded on `dev`, or an empty string if none. */
const char *gdft_gpu_last_error(const gdft_gpu_dev *dev);
/* Return the active backend operation vtable bound to device `dev`. */
const gdft_gpu_ops *gdft_gpu_get_ops(const gdft_gpu_dev *dev);
/* Return the canonical name string for auxiliary basis role `role` (JKFIT or RIFIT). */
const char *gdft_gpu_aux_role_name(int role);
/* Return the caller-attached opt-in default GPU device handle, or NULL when CPU execution is active. */
gdft_gpu_dev *gdft_gpu_default_dev(void);
/* Attach or clear (`dev == NULL`) the process-wide opt-in GPU device handle; returns the previous handle. */
gdft_gpu_dev *gdft_gpu_set_default_dev(gdft_gpu_dev *dev);

/* Memory and zero-copy unified-memory buffers */
/* Allocate a GPU buffer of `bytes` bytes on `dev` into `out_buf`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_alloc(gdft_gpu_dev *dev, size_t bytes, gdft_gpu_buf **out_buf);
/* Wrap an existing page-aligned host allocation `host_ptr` of `bytes` as a zero-copy GPU buffer `out_buf`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_wrap_host(gdft_gpu_dev *dev, void *host_ptr, size_t bytes, gdft_gpu_buf **out_buf);
/* Release GPU buffer handle `buf` allocated or wrapped on `dev`. */
void gdft_gpu_free(gdft_gpu_dev *dev, gdft_gpu_buf *buf);
/* Return the unified-memory host pointer backing `buf`, or NULL if `buf` is device-only. */
void *gdft_gpu_host_ptr(const gdft_gpu_buf *buf);
/* Return the allocated size in bytes of GPU buffer `buf`. */
size_t gdft_gpu_buf_bytes(const gdft_gpu_buf *buf);
/* Copy `bytes` from host pointer `src` into GPU buffer `dst` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_upload(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const void *src, size_t bytes);
/* Copy `bytes` from GPU buffer `src` into host pointer `dst` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_download(gdft_gpu_dev *dev, void *dst, const gdft_gpu_buf *src, size_t bytes);
/* Zero-fill the first `bytes` of GPU buffer `buf` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_zero(gdft_gpu_dev *dev, gdft_gpu_buf *buf, size_t bytes);
/* Copy `bytes` from GPU buffer `src` to `dst` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_copy(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const gdft_gpu_buf *src, size_t bytes);
/* Copy `bytes` from `src` at `src_off` to `dst` at `dst_off` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_copy_offset(gdft_gpu_dev *dev, gdft_gpu_buf *dst, size_t dst_off, const gdft_gpu_buf *src, size_t src_off,
    size_t bytes);

/* BLAS-3 and strided batched GEMM (row-major float32) */
/* Compute FP32 C = alpha * op(A) * op(B) + beta * C on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, const gdft_gpu_buf *b, int64_t ldb, float beta, gdft_gpu_buf *c, int64_t ldc);
/* Compute FP32 C = alpha * op(A) * op(B) + beta * C with byte offsets on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sgemm_offset(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, size_t a_off_bytes, int64_t lda, const gdft_gpu_buf *b, size_t b_off_bytes, int64_t ldb,
    float beta, gdft_gpu_buf *c, size_t c_off_bytes, int64_t ldc);
/* Compute FP32 symmetric rank-k update C = alpha * op(A) * op(A)^T + beta * C on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_ssyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, float beta, gdft_gpu_buf *c, int64_t ldc);
/* Execute `batch_count` strided FP32 matrix multiplications C_b = alpha * op(A_b) * op(B_b) + beta * C_b on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sgemm_strided_batched(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    float alpha, const gdft_gpu_buf *a, int64_t lda, int64_t stride_a, const gdft_gpu_buf *b, int64_t ldb,
    int64_t stride_b, float beta, gdft_gpu_buf *c, int64_t ldc, int64_t stride_c, int64_t batch_count);
/* Compute native FP64 C = alpha * op(A) * op(B) + beta * C on `dev`; returns `GDFT_GPU_UNAVAILABLE` if backend lacks native FP64. */
int gdft_gpu_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
    const gdft_gpu_buf *a, int64_t lda, const gdft_gpu_buf *b, int64_t ldb, double beta, gdft_gpu_buf *c, int64_t ldc);
/* Compute native FP64 symmetric rank-k update C = alpha * op(A) * op(A)^T + beta * C on `dev`; returns `GDFT_GPU_UNAVAILABLE` if backend lacks native FP64. */
int gdft_gpu_dsyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const gdft_gpu_buf *a, int64_t lda, double beta, gdft_gpu_buf *c, int64_t ldc);
/* Execute `batch_count` strided native FP64 matrix multiplications C_b = alpha * op(A_b) * op(B_b) + beta * C_b on `dev`; returns `GDFT_GPU_UNAVAILABLE` if backend lacks native FP64. */
int gdft_gpu_dgemm_strided_batched(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const gdft_gpu_buf *a, int64_t lda, int64_t stride_a, const gdft_gpu_buf *b, int64_t ldb,
    int64_t stride_b, double beta, gdft_gpu_buf *c, int64_t ldc, int64_t stride_c, int64_t batch_count);
/* Compute FP64 C = alpha * op(A) * op(B) + beta * C via native FP64 (CUDA/HIP) or adaptive-bit Ozaki FP32 slicing on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_ozaki_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc, int *out_calls);
/* Compute FP64 symmetric rank-k update C = alpha * op(A) * op(A)^T + beta * C via Ozaki FP32 slicing on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_dsyrk_ozaki(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls);
/* Non-blocking thread-safe FP64 GEMM offload via `dev` (or default device when NULL); returns `GDFT_GPU_UNAVAILABLE` if GPU is absent, below roofline crossover, or busy on another thread. */
int gdft_gpu_ozaki_dgemm_try(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc, int *out_calls);
/* Non-blocking thread-safe FP64 symmetric rank-k offload via `dev` (or default device when NULL); returns `GDFT_GPU_UNAVAILABLE` if GPU is absent, below roofline crossover, or busy on another thread. */
int gdft_gpu_dsyrk_ozaki_try(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls);
/* Thread-safe zero-allocation FP64 GEMM dispatch routing large contractions to GPU Ozaki/native FP64 when idle and falling back to CPU `blas->dgemm`. */
void gdft_runtime_dgemm(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc);
/* Thread-safe zero-allocation FP64 symmetric rank-k dispatch routing large updates to GPU Ozaki/native FP64 when idle and falling back to CPU `blas->dsyrk`. */
void gdft_runtime_dsyrk(const gdft_blas *blas, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc);

/* Elementwise vector math and symmetric pack/unpack */
/* Compute FP32 y = alpha * x + y for `n` elements on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_axpy(gdft_gpu_dev *dev, int64_t n, float alpha, const gdft_gpu_buf *x, gdft_gpu_buf *y);
/* Scale `n` FP32 elements of buffer `x` in-place by `alpha` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_scale(gdft_gpu_dev *dev, int64_t n, float alpha, gdft_gpu_buf *x);
/* Compute element-wise FP32 product c[i] = a[i] * b[i] for `n` elements on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_hadamard(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *a, const gdft_gpu_buf *b, gdft_gpu_buf *c);
/* Compute element-wise FP32 inverse square root y[i] = 1 / sqrt(x[i]) for `n` elements on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_inv_sqrt(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, gdft_gpu_buf *y);
/* Compute FP32 dot product of `n`-element device vectors `x` and `y`, writing `*out_dot`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_reduce_dot(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, const gdft_gpu_buf *y, float *out_dot);
/* Unpack `nbatch` lower-triangular packed n x n FP32 matrices from `packed` into full symmetric `full`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sym_unpack(gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *packed, gdft_gpu_buf *full);
/* Pack `nbatch` full symmetric n x n FP32 matrices from `full` into lower-triangular `packed`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_sym_pack(gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *full, gdft_gpu_buf *packed);

/* Quantum-chemistry device-resident kernels */
/* Build the FP32 density-fitted Coulomb matrix `j_out` on `dev` from 3-index factor `b_full` and density `dens`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_df_j_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, const gdft_gpu_buf *b_full, const gdft_gpu_buf *dens,
    gdft_gpu_buf *j_out, gdft_gpu_buf *scratch);
/* Build the FP32 density-fitted exchange matrix `k_out` on `dev` from 3-index factor `b_full` and occupied MOs `c_occ`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_df_k_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, const gdft_gpu_buf *b_full,
    const gdft_gpu_buf *c_occ, gdft_gpu_buf *k_out, gdft_gpu_buf *scratch);
/* Build `cnt` batched FP32 DF transition-exchange matrices `out_k` on `dev` from `b_full`, `left`, and `right`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_df_tk_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t k, int64_t cnt, const gdft_gpu_buf *b_full,
    const gdft_gpu_buf *left, const gdft_gpu_buf *right, gdft_gpu_buf *out_k, gdft_gpu_buf *scratch);
/* Evaluate opposite-spin (`out_e_os`) and same-spin (`out_e_ss`) DF-MP2 correlation energies (Ha) on `dev` from `b_ov`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_mp2_e2_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, gdft_gpu_buf *scratch, double *out_e_os,
    double *out_e_ss);
/* Compute DF-MP2 pair amplitudes `t_out` and antisymmetrized `ttilde_out` for occupied tile `[i0:i0+bi, j0:j0+bj]` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_mp2_pair_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, int64_t i0, int64_t bi,
    int64_t j0, int64_t bj, const gdft_gpu_buf *b_ov, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt,
    gdft_gpu_buf *t_out, gdft_gpu_buf *ttilde_out, gdft_gpu_buf *scratch);
/* Compute DF-MP2 unrelaxed 1-PDM blocks (`p_oo_out`, `p_vv_out`) and 3-index 2-PDM `gamma_out` on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_mp2_pdm_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, gdft_gpu_buf *p_oo_out, gdft_gpu_buf *p_vv_out,
    gdft_gpu_buf *gamma_out, gdft_gpu_buf *scratch);
/* Evaluate FP32 electron density `rho_out` and optional GGA gradient `grad_out` on `np` grid points on `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_xc_rho_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *dens,
    gdft_gpu_buf *rho_out, gdft_gpu_buf *grad_out, gdft_gpu_buf *scratch);
/* Assemble FP32 AO exchange-correlation matrix `vxc_out` on `dev` from grid basis values and weighted potentials; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_xc_vxc_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *w_rho,
    const gdft_gpu_buf *w_gx, const gdft_gpu_buf *w_gy, const gdft_gpu_buf *w_gz, gdft_gpu_buf *vxc_out,
    gdft_gpu_buf *scratch);
/* Solve `cnt` coupled-perturbed HF response vectors on `dev` in FP32 to relative tolerance `tol`, writing `sol_out`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_cphf_solve_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *rhs, float tol, int maxit,
    gdft_gpu_buf *sol_out, int *out_iters, float *out_max_rel);
/* Transform 3-index JKFIT tensor `b_jkfit` into device-resident MO factors `b_oo_out` and `b_ov_out`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_mo_df_build_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt,
    const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt, gdft_gpu_buf *b_oo_out,
    gdft_gpu_buf *b_ov_out, gdft_gpu_buf *scratch);
/* Apply TD-DFT/TDA `(A+B)` and `(A-B)` response operators to `cnt` trial vectors on `dev` using prebuilt MO DF factors; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_td_apply_mo_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, int triplet, int paired, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *b_oo, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *c_virt, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *trial_x,
    gdft_gpu_buf *out_apb, gdft_gpu_buf *out_amb, gdft_gpu_buf *scratch);
/* Apply TD-DFT/TDA `(A+B)` and `(A-B)` response operators to `cnt` trial vectors on `dev` from AO-basis `b_jkfit`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_td_apply_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, int triplet, int paired, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ,
    const gdft_gpu_buf *c_virt, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *trial_x,
    gdft_gpu_buf *out_apb, gdft_gpu_buf *out_amb, gdft_gpu_buf *scratch);

/* Persistent GPU-resident workspace across SCF/CPHF iterations (eliminates per-iteration
 * host-device transfers of the 3-center DF tensor and repeated device allocations). */
typedef struct gdft_gpu_scf_ws {
    gdft_gpu_dev *dev;
    int64_t naux;
    int64_t n;
    int64_t max_occ;
    gdft_gpu_buf *b_full;
    gdft_gpu_buf *d_dens;
    gdft_gpu_buf *d_cocc;
    gdft_gpu_buf *d_j;
    gdft_gpu_buf *d_k;
    gdft_gpu_buf *d_scratch;
    float *h_tmp;
} gdft_gpu_scf_ws;

/* Initialize persistent GPU SCF JK workspace `ws` by uploading 3-index DF tensor `b_full_d` to `dev`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_scf_ws_init(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t max_occ,
    const double *b_full_d, gdft_gpu_scf_ws *ws);
/* Evaluate Coulomb `J_out` and scaled exchange `K_out` matrices using persistent GPU SCF workspace `ws`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_scf_ws_jk(gdft_gpu_scf_ws *ws, int64_t nocc, const double *D_d, const double *C_occ_d,
    double exx, double *J_out, double *K_out);
/* Release all device and host buffers owned by persistent GPU SCF workspace `ws`. */
void gdft_gpu_scf_ws_free(gdft_gpu_scf_ws *ws);

/* Mixed-precision iterative refinement CPHF solver: computes residuals in float64 via apply_fp64,
 * solves preconditioned corrections in float32 on GPU, and accumulates solution in float64. */
typedef int (*gdft_fp64_apply_fn)(void *ctx, int64_t cnt, const double *x, double *ax);
/* Solve `cnt` CPHF equations to FP64 tolerance `tol_fp64` via defect-correction outer iterations preconditioned by FP32 GPU CPHF; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_cphf_refine_d(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    double exx, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const double *rhs_d, gdft_fp64_apply_fn apply_fp64,
    void *ctx, double tol_fp64, int max_outer, double *sol_d, int *out_outer_iters, double *out_rel_res);

/* Build angular-momentum shell-pair bins in `out_bins` for `nshells` shells above screening threshold `thresh`; returns `GDFT_GPU_OK` on success. */
int gdft_gpu_shell_bins_build(int nshells, const int *shell_l, const float *pair_screen, float thresh,
    gdft_gpu_shell_bins *out_bins);
/* Release angular-momentum shell-pair binning buffers owned by `bins`. */
void gdft_gpu_shell_bins_free(gdft_gpu_shell_bins *bins);
