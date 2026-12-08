/**
 * @file cpu.c
 * @brief CPU fallback backend (GDFT_GPU_BACKEND_NONE) implementing the full gdft_gpu_ops vtable.
 */
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int dummy;
} none_ctx;

static void cpu_dgemm_impl(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
    const double *restrict a, int64_t lda, const double *restrict b, int64_t ldb, double beta, double *restrict c,
    int64_t ldc) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; p++) {
                double av = trans_a ? a[p * lda + i] : a[i * lda + p];
                double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
                acc += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0) ? (alpha * acc) : (alpha * acc + beta * c[i * ldc + j]);
        }
    }
}

static void cpu_sgemm_impl(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const float *restrict a, int64_t lda, const float *restrict b, int64_t ldb, float beta, float *restrict c,
    int64_t ldc) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (int64_t p = 0; p < k; p++) {
                float av = trans_a ? a[p * lda + i] : a[i * lda + p];
                float bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
                acc += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * c[i * ldc + j]);
        }
    }
}


typedef struct {
    void *ptr;
    size_t bytes;
    int owned;
} none_buf;

static int none_init(int device_index, void **out_ctx, gdft_gpu_info *info, char *err, size_t err_cap) {
    (void)device_index;
    none_ctx *c = (none_ctx *)calloc(1, sizeof(none_ctx));
    if (!c) {
        gdft_gpu_set_err(err, err_cap, "OOM allocating CPU fallback context");
        return GDFT_GPU_OOM;
    }
    c->dummy = 1;
    memset(info, 0, sizeof(*info));
    info->backend = GDFT_GPU_BACKEND_NONE;
    info->device_index = 0;
    info->unified_memory = 1;
    info->compute_units = 1;
    info->max_threads_per_group = 256;
    info->max_buffer_bytes = (uint64_t)1ULL << 32;
    {
        const char *nm = "CPU Fallback (NONE)";
        size_t len = strlen(nm);
        if (len >= sizeof(info->name))
            len = sizeof(info->name) - 1;
        memcpy(info->name, nm, len);
        info->name[len] = '\0';
    }
    (void)0;
    *out_ctx = c;
    return GDFT_GPU_OK;
}

static void none_shutdown(void *ctx) { free(ctx); }

static int none_sync(void *ctx, uint64_t *out_gpu_ns, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    return GDFT_GPU_OK;
}

static int none_alloc(void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t err_cap) {
    (void)ctx;
    none_buf *b = (none_buf *)calloc(1, sizeof(none_buf));
    if (!b) {
        gdft_gpu_set_err(err, err_cap, "OOM allocating CPU buffer descriptor");
        return GDFT_GPU_OOM;
    }
    size_t sz = bytes > 0 ? bytes : 64;
    size_t aligned = (sz + 63U) & ~(size_t)63U;
    void *p = NULL;
    if (posix_memalign(&p, 64, aligned) != 0 || !p) {
        free(b);
        gdft_gpu_set_err(err, err_cap, "OOM allocating 64-byte aligned CPU buffer");
        return GDFT_GPU_OOM;
    }
    memset(p, 0, aligned);
    b->ptr = p;
    b->bytes = bytes;
    b->owned = 1;
    *out_handle = b;
    *out_host_ptr = p;
    return GDFT_GPU_OK;
}

static int none_wrap_host(
    void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err, size_t err_cap) {
    (void)ctx;
    none_buf *b = (none_buf *)calloc(1, sizeof(none_buf));
    if (!b) {
        gdft_gpu_set_err(err, err_cap, "OOM wrapping host buffer");
        return GDFT_GPU_OOM;
    }
    b->ptr = host_ptr;
    b->bytes = bytes;
    b->owned = 0;
    *out_handle = b;
    *out_mapped_ptr = host_ptr;
    return GDFT_GPU_OK;
}

static void none_free_buf(void *ctx, void *handle) {
    (void)ctx;
    none_buf *b = (none_buf *)handle;
    if (!b)
        return;
    if (b->owned)
        free(b->ptr);
    free(b);
}

static int none_upload(void *ctx, void *dst_h, const void *src, size_t bytes, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    none_buf *d = (none_buf *)dst_h;
    if (bytes > 0 && d->ptr != src)
        memcpy(d->ptr, src, bytes);
    return GDFT_GPU_OK;
}

static int none_download(
    void *ctx, void *dst, void *src_h, size_t bytes, uint64_t *out_gpu_ns, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    none_buf *s = (none_buf *)src_h;
    if (bytes > 0 && dst != s->ptr)
        memcpy(dst, s->ptr, bytes);
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    return GDFT_GPU_OK;
}

static int none_zero(void *ctx, void *h, size_t bytes, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    none_buf *b = (none_buf *)h;
    if (bytes > 0)
        memset(b->ptr, 0, bytes);
    return GDFT_GPU_OK;
}

static int none_copy_offset(
    void *ctx, void *dst_h, size_t dst_off, void *src_h, size_t src_off, size_t bytes, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    none_buf *d = (none_buf *)dst_h;
    none_buf *s = (none_buf *)src_h;
    if (bytes > 0)
        memmove((char *)d->ptr + dst_off, (const char *)s->ptr + src_off, bytes);
    return GDFT_GPU_OK;
}

static int none_copy(void *ctx, void *dst_h, void *src_h, size_t bytes, char *err, size_t err_cap) {
    return none_copy_offset(ctx, dst_h, 0, src_h, 0, bytes, err, err_cap);
}

static int none_sgemm_offset(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    void *a_h, size_t a_off, int64_t lda, void *b_h, size_t b_off, int64_t ldb, float beta, void *c_h, size_t c_off,
    int64_t ldc, char *err, size_t err_cap) {
    (void)err;
    (void)err_cap;
    (void)ctx;
    const float *a = (const float *)((const char *)((none_buf *)a_h)->ptr + a_off);
    const float *b = (const float *)((const char *)((none_buf *)b_h)->ptr + b_off);
    float *out = (float *)((char *)((none_buf *)c_h)->ptr + c_off);
    cpu_sgemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, out, ldc);
    return GDFT_GPU_OK;
}

static int none_sgemm(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, void *a_h,
    int64_t lda, void *b_h, int64_t ldb, float beta, void *c_h, int64_t ldc, char *err, size_t err_cap) {
    return none_sgemm_offset(ctx, trans_a, trans_b, m, n, k, alpha, a_h, 0, lda, b_h, 0, ldb, beta, c_h, 0, ldc, err,
        err_cap);
}

static int none_ssyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, float alpha, void *a_h, int64_t lda,
    float beta, void *c_h, int64_t ldc, char *err, size_t err_cap) {
    (void)uplo_lower;
    return none_sgemm_offset(ctx, trans ? 1 : 0, trans ? 0 : 1, n, n, k, alpha, a_h, 0, lda, a_h, 0, lda, beta, c_h, 0,
        ldc, err, err_cap);
}

static int none_sgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    void *a_h, int64_t lda, int64_t stride_a, void *b_h, int64_t ldb, int64_t stride_b, float beta, void *c_h,
    int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t err_cap) {
    (void)err;
    (void)err_cap;
    (void)ctx;
    const float *a = (const float *)((none_buf *)a_h)->ptr;
    const float *b = (const float *)((none_buf *)b_h)->ptr;
    float *out = (float *)((none_buf *)c_h)->ptr;
    for (int64_t bi = 0; bi < batch_count; bi++) {
        cpu_sgemm_impl(trans_a, trans_b, m, n, k, alpha, a + bi * stride_a, lda, b + bi * stride_b, ldb, beta,
            out + bi * stride_c, ldc);
    }
    return GDFT_GPU_OK;
}

static int none_dgemm(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, void *a_h,
    int64_t lda, void *b_h, int64_t ldb, double beta, void *c_h, int64_t ldc, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const double *a = (const double *)((none_buf *)a_h)->ptr;
    const double *b = (const double *)((none_buf *)b_h)->ptr;
    double *out = (double *)((none_buf *)c_h)->ptr;
    cpu_dgemm_impl(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, out, ldc);
    return GDFT_GPU_OK;
}

static int none_dsyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, double alpha, void *a_h, int64_t lda,
    double beta, void *c_h, int64_t ldc, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const double *a = (const double *)((none_buf *)a_h)->ptr;
    double *out = (double *)((none_buf *)c_h)->ptr;
    for (int64_t i = 0; i < n; i++) {
        int64_t j0 = uplo_lower ? 0 : i;
        int64_t j1 = uplo_lower ? (i + 1) : n;
        for (int64_t j = j0; j < j1; j++) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; p++) {
                double ai = trans ? a[p * lda + i] : a[i * lda + p];
                double aj = trans ? a[p * lda + j] : a[j * lda + p];
                acc += ai * aj;
            }
            out[i * ldc + j] = (beta == 0.0) ? (alpha * acc) : (alpha * acc + beta * out[i * ldc + j]);
        }
    }
    return GDFT_GPU_OK;
}

static int none_dgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, void *a_h, int64_t lda, int64_t stride_a, void *b_h, int64_t ldb, int64_t stride_b, double beta,
    void *c_h, int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const double *a = (const double *)((none_buf *)a_h)->ptr;
    const double *b = (const double *)((none_buf *)b_h)->ptr;
    double *out = (double *)((none_buf *)c_h)->ptr;
    for (int64_t bi = 0; bi < batch_count; bi++) {
        cpu_dgemm_impl(trans_a, trans_b, m, n, k, alpha, a + bi * stride_a, lda, b + bi * stride_b, ldb, beta,
            out + bi * stride_c, ldc);
    }
    return GDFT_GPU_OK;
}

static int none_axpy(void *ctx, int64_t n, float alpha, void *x_h, void *y_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    float *restrict y = (float *)((none_buf *)y_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        y[i] += alpha * x[i];
    return GDFT_GPU_OK;
}

static int none_scale(void *ctx, int64_t n, float alpha, void *x_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    float *restrict x = (float *)((none_buf *)x_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        x[i] *= alpha;
    return GDFT_GPU_OK;
}

static int none_hadamard(void *ctx, int64_t n, void *a_h, void *b_h, void *c_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *restrict a = (const float *)((none_buf *)a_h)->ptr;
    const float *restrict b = (const float *)((none_buf *)b_h)->ptr;
    float *restrict out = (float *)((none_buf *)c_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        out[i] = a[i] * b[i];
    return GDFT_GPU_OK;
}

static int none_inv_sqrt(void *ctx, int64_t n, void *x_h, void *y_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    float *restrict y = (float *)((none_buf *)y_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        y[i] = 1.0f / sqrtf(x[i]);
    return GDFT_GPU_OK;
}

static int none_reduce_dot(
    void *ctx, int64_t n, void *x_h, void *y_h, float *out_dot, uint64_t *out_gpu_ns, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    const float *restrict y = (const float *)((none_buf *)y_h)->ptr;
    float acc = 0.0f;
    for (int64_t i = 0; i < n; i++)
        acc += x[i] * y[i];
    *out_dot = acc;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    return GDFT_GPU_OK;
}

static int none_sym_unpack(
    void *ctx, int64_t n, int64_t nbatch, void *packed_h, void *full_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *packed = (const float *)((none_buf *)packed_h)->ptr;
    float *full = (float *)((none_buf *)full_h)->ptr;
    int64_t tri = n * (n + 1) / 2;
    for (int64_t b = 0; b < nbatch; b++) {
        const float *pb = packed + b * tri;
        float *fb = full + b * n * n;
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j <= i; j++) {
                float v = pb[i * (i + 1) / 2 + j];
                fb[i * n + j] = v;
                fb[j * n + i] = v;
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_sym_pack(
    void *ctx, int64_t n, int64_t nbatch, void *full_h, void *packed_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *full = (const float *)((none_buf *)full_h)->ptr;
    float *packed = (float *)((none_buf *)packed_h)->ptr;
    int64_t tri = n * (n + 1) / 2;
    for (int64_t b = 0; b < nbatch; b++) {
        const float *fb = full + b * n * n;
        float *pb = packed + b * tri;
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j <= i; j++)
                pb[i * (i + 1) / 2 + j] = fb[i * n + j];
        }
    }
    return GDFT_GPU_OK;
}

static int none_transpose_pni(
    void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t mu = 0; mu < n; mu++) {
            const float *src = in + (p * n + mu) * nocc;
            float *dst = out + (mu * naux + p) * nocc;
            memcpy(dst, src, (size_t)nocc * sizeof(float));
        }
    }
    return GDFT_GPU_OK;
}

static int none_transpose_onv(
    void *ctx, int64_t nocc, int64_t naux, int64_t nvirt, void *in_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t i = 0; i < nocc; i++) {
        const float *bi = in + i * naux * nvirt;
        float *bo = out + i * nvirt * naux;
        for (int64_t p = 0; p < naux; p++) {
            for (int64_t a = 0; a < nvirt; a++)
                bo[a * naux + p] = bi[p * nvirt + a];
        }
    }
    return GDFT_GPU_OK;
}

static int none_transpose_pin(
    void *ctx, int64_t naux, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < k; i++)
                out[(p * k + i) * n + mu] = in[(p * n + mu) * k + i];
        }
    }
    return GDFT_GPU_OK;
}

static int none_pack_r_batch(
    void *ctx, int64_t cnt, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t mu = 0; mu < n; mu++) {
        float *dst = out + mu * cnt * k;
        for (int64_t c = 0; c < cnt; c++)
            memcpy(dst + c * k, in + (c * n + mu) * k, (size_t)k * sizeof(float));
    }
    return GDFT_GPU_OK;
}

static int none_unpack_half_batch(void *ctx, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl, void *in_h,
    void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    int64_t cwk = cw * k;
    int64_t cols = naux * k;
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(out + mu * cols + p * k, in + (p * n + mu) * cwk + cl * k, (size_t)k * sizeof(float));
        }
    }
    return GDFT_GPU_OK;
}

static int none_mp2_e2_reduce(void *ctx, int64_t nvirt, int64_t npairs, void *k_h, void *pair_h, void *eo_h, void *ev_h,
    double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *k_batch = (const float *)((none_buf *)k_h)->ptr;
    const int *pair_ij = (const int *)((none_buf *)pair_h)->ptr;
    const float *eo = (const float *)((none_buf *)eo_h)->ptr;
    const float *ev = (const float *)((none_buf *)ev_h)->ptr;
    int64_t vv = nvirt * nvirt;
    /* double API energy accumulator matching src/drv/mp2/mp2.c */
    double tot_os = 0.0, tot_ss = 0.0;
    for (int64_t p = 0; p < npairs; p++) {
        int oi = pair_ij[2 * p];
        int oj = pair_ij[2 * p + 1];
        float wt = (oi == oj) ? 1.0f : 2.0f;
        float eij = eo[oi] + eo[oj];
        const float *km = k_batch + p * vv;
        float os = 0.0f, ss = 0.0f;
        for (int64_t a = 0; a < nvirt; a++) {
            float ea = ev[a];
            for (int64_t b = 0; b < nvirt; b++) {
                float kab = km[a * nvirt + b];
                float kba = km[b * nvirt + a];
                float inv_d = 1.0f / (eij - ea - ev[b]);
                os += (kab * kab) * inv_d;
                ss += (kab * (kab - kba)) * inv_d;
            }
        }
        tot_os += (double)(wt * os);
        tot_ss += (double)(wt * ss);
    }
    *out_e_os = tot_os;
    *out_e_ss = tot_ss;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    return GDFT_GPU_OK;
}

static int none_mp2_e2_block(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *out_os_h, void *out_ss_h, int64_t pair_offset, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *k_blk = (const float *)((none_buf *)k_h)->ptr;
    const float *eo = (const float *)((none_buf *)eo_h)->ptr;
    const float *ev = (const float *)((none_buf *)ev_h)->ptr;
    float *out_os = (float *)((none_buf *)out_os_h)->ptr;
    float *out_ss = (float *)((none_buf *)out_ss_h)->ptr;
    int64_t ldk = bj * nvirt;
    int64_t pidx = pair_offset;
    for (int64_t li = 0; li < bi; li++) {
        int64_t gi = i0 + li;
        int64_t lj_start = (i0 == j0) ? li : 0;
        for (int64_t lj = lj_start; lj < bj; lj++) {
            int64_t gj = j0 + lj;
            float wt = (gi == gj) ? 1.0f : 2.0f;
            float eij = eo[gi] + eo[gj];
            float os = 0.0f, ss = 0.0f;
            for (int64_t a = 0; a < nvirt; a++) {
                float ea = ev[a];
                const float *row_a = k_blk + (li * nvirt + a) * ldk + lj * nvirt;
                float kaa = row_a[a];
                os += (kaa * kaa) / (eij - ea - ea);
                for (int64_t b = a + 1; b < nvirt; b++) {
                    float kab = row_a[b];
                    float kba = k_blk[(li * nvirt + b) * ldk + lj * nvirt + a];
                    float inv_d = 1.0f / (eij - ea - ev[b]);
                    float d = kab - kba;
                    os += (kab * kab + kba * kba) * inv_d;
                    ss += (d * d) * inv_d;
                }
            }
            out_os[pidx] = wt * os;
            out_ss[pidx] = wt * ss;
            pidx++;
        }
    }
    return GDFT_GPU_OK;
}

static int none_mp2_pair_amp(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *k_blk = (const float *)((none_buf *)k_h)->ptr;
    const float *eo = (const float *)((none_buf *)eo_h)->ptr;
    const float *ev = (const float *)((none_buf *)ev_h)->ptr;
    float *t_out = (float *)((none_buf *)t_h)->ptr;
    float *tt_out = tt_h ? (float *)((none_buf *)tt_h)->ptr : NULL;
    int64_t ldk = bj * nvirt;
    for (int64_t li = 0; li < bi; li++) {
        float ei = eo[i0 + li];
        for (int64_t lj = 0; lj < bj; lj++) {
            float eij = ei + eo[j0 + lj];
            for (int64_t a = 0; a < nvirt; a++) {
                float ea = ev[a];
                for (int64_t b = 0; b < nvirt; b++) {
                    int64_t idx = (li * nvirt + a) * ldk + lj * nvirt + b;
                    int64_t idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
                    float inv_d = 1.0f / (eij - ea - ev[b]);
                    float tab = k_blk[idx] * inv_d;
                    t_out[idx] = tab;
                    if (tt_out) {
                        float tba = k_blk[idx_t] * inv_d;
                        tt_out[idx] = 2.0f * tab - tba;
                    }
                }
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_xc_rho_grad(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *xmat_h, void *rho_h, void *grad_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *phi = (const float *)((none_buf *)phi_h)->ptr;
    const float *dx = dx_h ? (const float *)((none_buf *)dx_h)->ptr : NULL;
    const float *dy = dy_h ? (const float *)((none_buf *)dy_h)->ptr : NULL;
    const float *dz = dz_h ? (const float *)((none_buf *)dz_h)->ptr : NULL;
    const float *xm = (const float *)((none_buf *)xmat_h)->ptr;
    float *rho = (float *)((none_buf *)rho_h)->ptr;
    float *grad = grad_h ? (float *)((none_buf *)grad_h)->ptr : NULL;
    for (int64_t p = 0; p < np; p++) {
        float r = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (int64_t mu = 0; mu < n; mu++) {
            int64_t idx = mu * np + p;
            float xv = xm[idx];
            r += phi[idx] * xv;
            if (is_gga) {
                gx += dx[idx] * xv;
                gy += dy[idx] * xv;
                gz += dz[idx] * xv;
            }
        }
        rho[p] = r;
        if (is_gga) {
            grad[p] = 2.0f * gx;
            grad[np + p] = 2.0f * gy;
            grad[2 * np + p] = 2.0f * gz;
        }
    }
    return GDFT_GPU_OK;
}

static int none_xc_weight_phi(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *phi = (const float *)((none_buf *)phi_h)->ptr;
    const float *dx = dx_h ? (const float *)((none_buf *)dx_h)->ptr : NULL;
    const float *dy = dy_h ? (const float *)((none_buf *)dy_h)->ptr : NULL;
    const float *dz = dz_h ? (const float *)((none_buf *)dz_h)->ptr : NULL;
    const float *wr = (const float *)((none_buf *)wr_h)->ptr;
    const float *wgx = wgx_h ? (const float *)((none_buf *)wgx_h)->ptr : NULL;
    const float *wgy = wgy_h ? (const float *)((none_buf *)wgy_h)->ptr : NULL;
    const float *wgz = wgz_h ? (const float *)((none_buf *)wgz_h)->ptr : NULL;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t p = 0; p < np; p++) {
            int64_t idx = mu * np + p;
            if (is_gga) {
                out[idx] = 0.5f * wr[p] * phi[idx] + wgx[p] * dx[idx] + wgy[p] * dy[idx] + wgz[p] * dz[idx];
            } else {
                out[idx] = wr[p] * phi[idx];
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_xc_weight_phi_t(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *phi_t_h, void *wphi_t_h, char *err,
    size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *phi = (const float *)((none_buf *)phi_h)->ptr;
    const float *dx = dx_h ? (const float *)((none_buf *)dx_h)->ptr : NULL;
    const float *dy = dy_h ? (const float *)((none_buf *)dy_h)->ptr : NULL;
    const float *dz = dz_h ? (const float *)((none_buf *)dz_h)->ptr : NULL;
    const float *wr = (const float *)((none_buf *)wr_h)->ptr;
    const float *wgx = wgx_h ? (const float *)((none_buf *)wgx_h)->ptr : NULL;
    const float *wgy = wgy_h ? (const float *)((none_buf *)wgy_h)->ptr : NULL;
    const float *wgz = wgz_h ? (const float *)((none_buf *)wgz_h)->ptr : NULL;
    float *phi_t = (float *)((none_buf *)phi_t_h)->ptr;
    float *wphi_t = (float *)((none_buf *)wphi_t_h)->ptr;
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t p = 0; p < np; p++) {
            int64_t idx = mu * np + p;
            int64_t oidx = p * n + mu;
            phi_t[oidx] = phi[idx];
            if (is_gga)
                wphi_t[oidx] = 0.5f * wr[p] * phi[idx] + wgx[p] * dx[idx] + wgy[p] * dy[idx] + wgz[p] * dz[idx];
            else
                wphi_t[oidx] = wr[p] * phi[idx];
        }
    }
    return GDFT_GPU_OK;
}

static int none_symmetrize_add_t(void *ctx, int64_t n, void *in_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *in = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++)
            out[i * n + j] = in[i * n + j] + in[j * n + i];
    }
    return GDFT_GPU_OK;
}

static int none_reduce_sum_sym(
    void *ctx, int64_t n, int64_t nchunks, int add_transpose, void *partials_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *parts = (const float *)((none_buf *)partials_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    int64_t nn = n * n;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            float acc = 0.0f;
            int64_t ij = i * n + j;
            int64_t ji = j * n + i;
            for (int64_t c = 0; c < nchunks; c++) {
                acc += parts[c * nn + ij];
                if (add_transpose)
                    acc += parts[c * nn + ji];
            }
            out[ij] = acc;
        }
    }
    return GDFT_GPU_OK;
}

static int none_mp2_pair_amp_sym(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc, int64_t nvirt,
    void *k_h, void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *kb = (const float *)((none_buf *)k_h)->ptr;
    const float *eo = (const float *)((none_buf *)eo_h)->ptr;
    const float *ev = (const float *)((none_buf *)ev_h)->ptr;
    float *ta = (float *)((none_buf *)t_h)->ptr;
    float *tta = (float *)((none_buf *)tt_h)->ptr;
    int64_t ldk = bj * nvirt;
    int64_t ov = nocc * nvirt;
    for (int64_t li = 0; li < bi; li++) {
        int64_t ii = i0 + li;
        for (int64_t lj = 0; lj < bj; lj++) {
            int64_t jj = j0 + lj;
            if (ii > jj)
                continue;
            float eij = eo[ii] + eo[jj];
            for (int64_t a = 0; a < nvirt; a++) {
                float eija = eij - ev[a];
                for (int64_t b = 0; b < nvirt; b++) {
                    float inv_d = 1.0f / (eija - ev[b]);
                    float tab = kb[(li * nvirt + a) * ldk + lj * nvirt + b] * inv_d;
                    float tba = kb[(li * nvirt + b) * ldk + lj * nvirt + a] * inv_d;
                    float ttab = 2.0f * tab - tba;
                    int64_t dst1 = (ii * nvirt + a) * ov + (jj * nvirt + b);
                    ta[dst1] = tab;
                    tta[dst1] = ttab;
                    if (ii < jj) {
                        int64_t dst2 = (jj * nvirt + b) * ov + (ii * nvirt + a);
                        ta[dst2] = tab;
                        tta[dst2] = ttab;
                    }
                }
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_reduce_sum_axis0(void *ctx, int64_t nbatch, int64_t nelem, float beta, void *in_h, void *out_h,
    char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *inp = (const float *)((none_buf *)in_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t e = 0; e < nelem; e++) {
        float acc = (beta != 0.0f) ? (beta * out[e]) : 0.0f;
        for (int64_t b = 0; b < nbatch; b++)
            acc += inp[b * nelem + e];
        out[e] = acc;
    }
    return GDFT_GPU_OK;
}

static int none_td_mo_assemble(void *ctx, int64_t cnt, int64_t nocc, int64_t nvirt, float exx, int has_j, int paired,
    void *eo_h, void *ev_h, void *x_h, void *j_h, void *ka_h, void *kb_h, void *apb_h, void *amb_h, char *err,
    size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *eo = (const float *)((none_buf *)eo_h)->ptr;
    const float *ev = (const float *)((none_buf *)ev_h)->ptr;
    const float *x = (const float *)((none_buf *)x_h)->ptr;
    const float *jm = j_h ? (const float *)((none_buf *)j_h)->ptr : NULL;
    const float *ka = ka_h ? (const float *)((none_buf *)ka_h)->ptr : NULL;
    const float *kb = kb_h ? (const float *)((none_buf *)kb_h)->ptr : NULL;
    float *apb = (float *)((none_buf *)apb_h)->ptr;
    float *amb = amb_h ? (float *)((none_buf *)amb_h)->ptr : NULL;
    int64_t dim = nocc * nvirt;
    for (int64_t c = 0; c < cnt; c++) {
        for (int64_t i = 0; i < nocc; i++) {
            for (int64_t a = 0; a < nvirt; a++) {
                int64_t idx = c * dim + i * nvirt + a;
                float d = (ev[a] - eo[i]) * x[idx];
                float jv = (has_j && jm) ? jm[idx] : 0.0f;
                float vp = d + jv;
                float vm = d;
                if (exx != 0.0f) {
                    float vka = ka[idx];
                    if (paired) {
                        float vkb = kb[idx];
                        vp -= exx * (vka + vkb);
                        vm -= exx * (vka - vkb);
                    } else {
                        vp -= exx * vka;
                    }
                }
                apb[idx] = vp;
                if (paired && amb)
                    amb[idx] = vm;
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_sym_dot_rows(
    void *ctx, int64_t n, int64_t k, float alpha, void *a_h, void *b_h, void *out_h, char *err, size_t err_cap) {
    (void)ctx;
    (void)err;
    (void)err_cap;
    const float *a = (const float *)((none_buf *)a_h)->ptr;
    const float *b = (const float *)((none_buf *)b_h)->ptr;
    float *out = (float *)((none_buf *)out_h)->ptr;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = i; j < n; j++) {
            float acc = 0.0f;
            const float *ai = a + i * k;
            const float *bj = b + j * k;
            for (int64_t e = 0; e < k; e++)
                acc += ai[e] * bj[e];
            float val = alpha * acc;
            out[i * n + j] = val;
            if (i < j)
                out[j * n + i] = val;
        }
    }
    return GDFT_GPU_OK;
}

static const gdft_gpu_ops NONE_OPS = {
    .backend_id = GDFT_GPU_BACKEND_NONE,
    .init = none_init,
    .shutdown = none_shutdown,
    .sync = none_sync,
    .alloc = none_alloc,
    .wrap_host = none_wrap_host,
    .free_buf = none_free_buf,
    .upload = none_upload,
    .download = none_download,
    .zero = none_zero,
    .copy = none_copy,
    .copy_offset = none_copy_offset,
    .sgemm = none_sgemm,
    .sgemm_offset = none_sgemm_offset,
    .ssyrk = none_ssyrk,
    .sgemm_strided_batched = none_sgemm_strided_batched,
    .axpy = none_axpy,
    .scale = none_scale,
    .hadamard = none_hadamard,
    .inv_sqrt = none_inv_sqrt,
    .reduce_dot = none_reduce_dot,
    .sym_unpack = none_sym_unpack,
    .sym_pack = none_sym_pack,
    .transpose_pni = none_transpose_pni,
    .transpose_onv = none_transpose_onv,
    .transpose_pin = none_transpose_pin,
    .pack_r_batch = none_pack_r_batch,
    .unpack_half_batch = none_unpack_half_batch,
    .mp2_e2_reduce = none_mp2_e2_reduce,
    .mp2_e2_block = none_mp2_e2_block,
    .mp2_pair_amp = none_mp2_pair_amp,
    .mp2_pair_amp_sym = none_mp2_pair_amp_sym,
    .xc_rho_grad = none_xc_rho_grad,
    .xc_weight_phi = none_xc_weight_phi,
    .xc_weight_phi_t = none_xc_weight_phi_t,
    .symmetrize_add_t = none_symmetrize_add_t,
    .reduce_sum_sym = none_reduce_sum_sym,
    .reduce_sum_axis0 = none_reduce_sum_axis0,
    .td_mo_assemble = none_td_mo_assemble,
    .sym_dot_rows = none_sym_dot_rows,
    .graph_create = NULL,
    .graph_replay = NULL,
    .graph_destroy = NULL,
    .dgemm = none_dgemm,
    .dsyrk = none_dsyrk,
    .dgemm_strided_batched = none_dgemm_strided_batched,
};

const gdft_gpu_ops *gdft_gpu_none_ops(void) { return &NONE_OPS; }
