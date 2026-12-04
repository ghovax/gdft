#include "gdft/gdft_trc.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- CPU fallback backend (GDFT_GPU_BACKEND_NONE) ---------------- */

typedef struct {
    void *ptr;
    int owned;
} none_buf;

static int none_init(int device_index, void **out_ctx, gdft_gpu_info *info, char *err, size_t cap) {
    (void)device_index;
    (void)err;
    (void)cap;
    *out_ctx = NULL;
    if (info) {
        memset(info, 0, sizeof(*info));
        info->backend = GDFT_GPU_BACKEND_NONE;
        info->unified_memory = 1;
        info->compute_units = 1;
        info->max_threads_per_group = 1;
        const char *nm = "CPU Fallback (NONE)";
        memcpy(info->name, nm, strlen(nm) + 1);
    }
    return GDFT_GPU_OK;
}

static void none_shutdown(void *ctx) { (void)ctx; }

static int none_sync(void *ctx, uint64_t *out_gpu_ns, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    return GDFT_GPU_OK;
}

static int none_alloc(void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t cap) {
    (void)ctx;
    none_buf *nb = (none_buf *)calloc(1, sizeof(none_buf));
    if (!nb) {
        gdft_gpu_set_err(err, cap, "out of host memory");
        return GDFT_GPU_OOM;
    }
    size_t sz = bytes > 0 ? bytes : 16;
    nb->ptr = calloc(1, sz);
    if (!nb->ptr) {
        free(nb);
        gdft_gpu_set_err(err, cap, "out of host memory");
        return GDFT_GPU_OOM;
    }
    nb->owned = 1;
    *out_handle = nb;
    *out_host_ptr = nb->ptr;
    return GDFT_GPU_OK;
}

static int none_wrap_host(
    void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err, size_t cap) {
    (void)ctx;
    (void)bytes;
    if (!host_ptr) {
        gdft_gpu_set_err(err, cap, "null host_ptr");
        return GDFT_GPU_INVALID;
    }
    none_buf *nb = (none_buf *)calloc(1, sizeof(none_buf));
    if (!nb)
        return GDFT_GPU_OOM;
    nb->ptr = host_ptr;
    nb->owned = 0;
    *out_handle = nb;
    *out_mapped_ptr = host_ptr;
    return GDFT_GPU_OK;
}

static void none_free_buf(void *ctx, void *handle) {
    (void)ctx;
    if (!handle)
        return;
    none_buf *nb = (none_buf *)handle;
    if (nb->owned)
        free(nb->ptr);
    free(nb);
}

static int none_upload(void *ctx, void *dst_h, const void *src, size_t bytes, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    none_buf *d = (none_buf *)dst_h;
    if (d->ptr != src && bytes > 0)
        memcpy(d->ptr, src, bytes);
    return GDFT_GPU_OK;
}

static int none_download(
    void *ctx, void *dst, void *src_h, size_t bytes, uint64_t *out_gpu_ns, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    none_buf *s = (none_buf *)src_h;
    if (dst != s->ptr && bytes > 0)
        memcpy(dst, s->ptr, bytes);
    return GDFT_GPU_OK;
}

static int none_zero(void *ctx, void *h, size_t bytes, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    none_buf *b = (none_buf *)h;
    if (bytes > 0)
        memset(b->ptr, 0, bytes);
    return GDFT_GPU_OK;
}

static int none_copy_offset(void *ctx, void *dst_h, size_t dst_off, void *src_h, size_t src_off, size_t bytes,
    char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    none_buf *d = (none_buf *)dst_h, *s = (none_buf *)src_h;
    if (bytes > 0)
        memmove((char *)d->ptr + dst_off, (const char *)s->ptr + src_off, bytes);
    return GDFT_GPU_OK;
}

static int none_copy(void *ctx, void *dst_h, void *src_h, size_t bytes, char *err, size_t cap) {
    return none_copy_offset(ctx, dst_h, 0, src_h, 0, bytes, err, cap);
}

static void cpu_sgemm_raw(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float *restrict a,
    int64_t lda, const float *restrict b, int64_t ldb, float beta, float *restrict c, int64_t ldc) {
#pragma omp parallel for schedule(static) if (m * n >= 4096)
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (int64_t p = 0; p < k; p++) {
                float av = ta ? a[p * lda + i] : a[i * lda + p];
                float bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                acc = fmaf(av, bv, acc);
            }
            c[i * ldc + j] = beta == 0.0f ? alpha * acc : fmaf(alpha, acc, beta * c[i * ldc + j]);
        }
    }
}

static int none_sgemm(void *ctx, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, void *a_h, int64_t lda,
    void *b_h, int64_t ldb, float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    cpu_sgemm_raw(ta, tb, m, n, k, alpha, (const float *)((none_buf *)a_h)->ptr, lda,
        (const float *)((none_buf *)b_h)->ptr, ldb, beta, (float *)((none_buf *)c_h)->ptr, ldc);
    return GDFT_GPU_OK;
}

static int none_ssyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, float alpha, void *a_h, int64_t lda,
    float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    (void)uplo_lower;
    return none_sgemm(ctx, trans ? 1 : 0, trans ? 0 : 1, n, n, k, alpha, a_h, lda, a_h, lda, beta, c_h, ldc, err, cap);
}

static int none_sgemm_strided_batched(void *ctx, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
    void *a_h, int64_t lda, int64_t stride_a, void *b_h, int64_t ldb, int64_t stride_b, float beta, void *c_h,
    int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *a = (const float *)((none_buf *)a_h)->ptr;
    const float *b = (const float *)((none_buf *)b_h)->ptr;
    float *c = (float *)((none_buf *)c_h)->ptr;
    for (int64_t bi = 0; bi < batch_count; bi++) {
        cpu_sgemm_raw(
            ta, tb, m, n, k, alpha, a + bi * stride_a, lda, b + bi * stride_b, ldb, beta, c + bi * stride_c, ldc);
    }
    return GDFT_GPU_OK;
}

static int none_axpy(void *ctx, int64_t n, float alpha, void *x_h, void *y_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    float *restrict y = (float *)((none_buf *)y_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        y[i] = fmaf(alpha, x[i], y[i]);
    return GDFT_GPU_OK;
}

static int none_scale(void *ctx, int64_t n, float alpha, void *x_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    float *restrict x = (float *)((none_buf *)x_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        x[i] *= alpha;
    return GDFT_GPU_OK;
}

static int none_hadamard(void *ctx, int64_t n, void *a_h, void *b_h, void *c_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict a = (const float *)((none_buf *)a_h)->ptr;
    const float *restrict b = (const float *)((none_buf *)b_h)->ptr;
    float *restrict c = (float *)((none_buf *)c_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        c[i] = a[i] * b[i];
    return GDFT_GPU_OK;
}

static int none_inv_sqrt(void *ctx, int64_t n, void *x_h, void *y_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    float *restrict y = (float *)((none_buf *)y_h)->ptr;
    for (int64_t i = 0; i < n; i++)
        y[i] = 1.0f / sqrtf(x[i]);
    return GDFT_GPU_OK;
}

static int none_reduce_dot(
    void *ctx, int64_t n, void *x_h, void *y_h, float *out_dot, uint64_t *out_gpu_ns, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    const float *restrict x = (const float *)((none_buf *)x_h)->ptr;
    const float *restrict y = (const float *)((none_buf *)y_h)->ptr;
    float acc = 0.0f;
    for (int64_t i = 0; i < n; i++)
        acc = fmaf(x[i], y[i], acc);
    *out_dot = acc;
    return GDFT_GPU_OK;
}

static int none_sym_unpack(void *ctx, int64_t n, int64_t nb, void *packed_h, void *full_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict pk = (const float *)((none_buf *)packed_h)->ptr;
    float *restrict fl = (float *)((none_buf *)full_h)->ptr;
    int64_t tri = n * (n + 1) / 2;
    for (int64_t b = 0; b < nb; b++) {
        const float *p = pk + b * tri;
        float *f = fl + b * n * n;
        for (int64_t r = 0; r < n; r++) {
            for (int64_t c = 0; c <= r; c++) {
                float v = p[r * (r + 1) / 2 + c];
                f[r * n + c] = v;
                f[c * n + r] = v;
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_sym_pack(void *ctx, int64_t n, int64_t nb, void *full_h, void *packed_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict fl = (const float *)((none_buf *)full_h)->ptr;
    float *restrict pk = (float *)((none_buf *)packed_h)->ptr;
    int64_t tri = n * (n + 1) / 2;
    for (int64_t b = 0; b < nb; b++) {
        const float *f = fl + b * n * n;
        float *p = pk + b * tri;
        for (int64_t r = 0; r < n; r++) {
            for (int64_t c = 0; c <= r; c++)
                p[r * (r + 1) / 2 + c] = f[r * n + c];
        }
    }
    return GDFT_GPU_OK;
}

static int none_transpose_pni(
    void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_h, void *out_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict src = (const float *)((none_buf *)in_h)->ptr;
    float *restrict dst = (float *)((none_buf *)out_h)->ptr;
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(dst + (mu * naux + p) * nocc, src + (p * n + mu) * nocc, (size_t)nocc * sizeof(float));
    }
    return GDFT_GPU_OK;
}

static int none_mp2_e2_reduce(void *ctx, int64_t nvirt, int64_t npairs, void *k_batch_h, void *pair_ij_h,
    void *eps_occ_h, void *eps_virt_h, double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err,
    size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    const float *k_batch = (const float *)((none_buf *)k_batch_h)->ptr;
    const int *pair_ij = (const int *)((none_buf *)pair_ij_h)->ptr;
    const float *eo = (const float *)((none_buf *)eps_occ_h)->ptr;
    const float *ev = (const float *)((none_buf *)eps_virt_h)->ptr;
    /* double API energy accumulator matching src/drv/mp2/mp2.c */
    double sos = 0.0, sss = 0.0;
    int64_t vv = nvirt * nvirt;
    for (int64_t p = 0; p < npairs; p++) {
        int oi = pair_ij[2 * p], oj = pair_ij[2 * p + 1];
        float wt = (oi == oj) ? 1.0f : 2.0f;
        float eij = eo[oi] + eo[oj];
        const float *km = k_batch + p * vv;
        float pos = 0.0f, pss = 0.0f;
        for (int64_t a = 0; a < nvirt; a++) {
            float eija = eij - ev[a];
            for (int64_t b = 0; b < nvirt; b++) {
                float kab = km[a * nvirt + b], kba = km[b * nvirt + a];
                float inv_d = 1.0f / (eija - ev[b]);
                pos = fmaf(kab * kab, inv_d, pos);
                pss = fmaf(kab * (kab - kba), inv_d, pss);
            }
        }
        sos += (double)(wt * pos);
        sss += (double)(wt * pss);
    }
    *out_e_os = sos;
    *out_e_ss = sss;
    return GDFT_GPU_OK;
}

static int none_xc_rho_grad(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *xmat_h, void *rho_h, void *grad_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *phi = (const float *)((none_buf *)phi_h)->ptr;
    const float *dx = dx_h ? (const float *)((none_buf *)dx_h)->ptr : NULL;
    const float *dy = dy_h ? (const float *)((none_buf *)dy_h)->ptr : NULL;
    const float *dz = dz_h ? (const float *)((none_buf *)dz_h)->ptr : NULL;
    const float *xmat = (const float *)((none_buf *)xmat_h)->ptr;
    float *rho = (float *)((none_buf *)rho_h)->ptr;
    float *grad = grad_h ? (float *)((none_buf *)grad_h)->ptr : NULL;
    for (int64_t p = 0; p < np; p++) {
        float r = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (int64_t mu = 0; mu < n; mu++) {
            int64_t idx = mu * np + p;
            float xv = xmat[idx];
            r = fmaf(phi[idx], xv, r);
            if (is_gga) {
                gx = fmaf(dx[idx], xv, gx);
                gy = fmaf(dy[idx], xv, gy);
                gz = fmaf(dz[idx], xv, gz);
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
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *out_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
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
                float v = 0.5f * wr[p] * phi[idx];
                v = fmaf(wgx[p], dx[idx], v);
                v = fmaf(wgy[p], dy[idx], v);
                v = fmaf(wgz[p], dz[idx], v);
                out[idx] = v;
            } else {
                out[idx] = wr[p] * phi[idx];
            }
        }
    }
    return GDFT_GPU_OK;
}

static int none_symmetrize_add_t(void *ctx, int64_t n, void *in_h, void *out_h, char *err, size_t cap) {
    (void)ctx;
    (void)err;
    (void)cap;
    const float *restrict in_m = (const float *)((none_buf *)in_h)->ptr;
    float *restrict out_m = (float *)((none_buf *)out_h)->ptr;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < n; c++)
            out_m[r * n + c] = in_m[r * n + c] + in_m[c * n + r];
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
    .mp2_e2_reduce = none_mp2_e2_reduce,
    .xc_rho_grad = none_xc_rho_grad,
    .xc_weight_phi = none_xc_weight_phi,
    .symmetrize_add_t = none_symmetrize_add_t,
};

const gdft_gpu_ops *gdft_gpu_none_ops(void) { return &NONE_OPS; }

/* ---------------- Public Pure-C11 Vtable Dispatcher ---------------- */

int gdft_gpu_available(int backend) {
    switch (backend) {
    case GDFT_GPU_BACKEND_NONE:
        return 1;
    case GDFT_GPU_BACKEND_METAL:
#ifdef GDFT_GPU_METAL
        return gdft_gpu_metal_available();
#else
        return 0;
#endif
    case GDFT_GPU_BACKEND_CUDA:
#ifdef GDFT_GPU_CUDA
        return gdft_gpu_cuda_available();
#else
        return 0;
#endif
    case GDFT_GPU_BACKEND_HIP:
#ifdef GDFT_GPU_HIP
        return gdft_gpu_hip_available();
#else
        return 0;
#endif
    case GDFT_GPU_BACKEND_AUTO:
#ifdef GDFT_GPU_METAL
        if (gdft_gpu_metal_available())
            return GDFT_GPU_BACKEND_METAL;
#endif
#ifdef GDFT_GPU_CUDA
        if (gdft_gpu_cuda_available())
            return GDFT_GPU_BACKEND_CUDA;
#endif
#ifdef GDFT_GPU_HIP
        if (gdft_gpu_hip_available())
            return GDFT_GPU_BACKEND_HIP;
#endif
        return GDFT_GPU_BACKEND_NONE;
    default:
        return 0;
    }
}

static const gdft_gpu_ops *select_ops(int backend) {
    if (backend == GDFT_GPU_BACKEND_AUTO) {
        int chosen = gdft_gpu_available(GDFT_GPU_BACKEND_AUTO);
        backend = chosen > 0 ? chosen : GDFT_GPU_BACKEND_NONE;
    }
    switch (backend) {
    case GDFT_GPU_BACKEND_NONE:
        return gdft_gpu_none_ops();
#ifdef GDFT_GPU_METAL
    case GDFT_GPU_BACKEND_METAL:
        return gdft_gpu_metal_ops();
#endif
#ifdef GDFT_GPU_CUDA
    case GDFT_GPU_BACKEND_CUDA:
        return gdft_gpu_cuda_ops();
#endif
#ifdef GDFT_GPU_HIP
    case GDFT_GPU_BACKEND_HIP:
        return gdft_gpu_hip_ops();
#endif
    default:
        return NULL;
    }
}

int gdft_gpu_init(int backend, int device_index, gdft_gpu_dev **out_dev) {
    GDFT_SPAN_STAGE(sp, "gpu", "init");
    if (!out_dev)
        return GDFT_GPU_INVALID;
    *out_dev = NULL;
    const gdft_gpu_ops *ops = select_ops(backend);
    int fell_back = 0;
    if (!ops) {
        if (backend == GDFT_GPU_BACKEND_AUTO) {
            ops = gdft_gpu_none_ops();
            fell_back = 1;
        } else {
            return GDFT_GPU_UNAVAILABLE;
        }
    }
    gdft_gpu_dev *dev = (gdft_gpu_dev *)calloc(1, sizeof(gdft_gpu_dev));
    if (!dev)
        return GDFT_GPU_OOM;
    dev->ops = ops;
    int rc = ops->init(device_index, &dev->ctx, &dev->info, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK && backend == GDFT_GPU_BACKEND_AUTO && ops->backend_id != GDFT_GPU_BACKEND_NONE) {
        ops = gdft_gpu_none_ops();
        dev->ops = ops;
        dev->err[0] = '\0';
        rc = ops->init(device_index, &dev->ctx, &dev->info, dev->err, sizeof(dev->err));
        fell_back = 1;
    }
    if (rc != GDFT_GPU_OK) {
        free(dev);
        return rc;
    }
    if (fell_back || ops->backend_id == GDFT_GPU_BACKEND_NONE)
        dev->stats.fallback_count++;
    *out_dev = dev;
    return GDFT_GPU_OK;
}

void gdft_gpu_shutdown(gdft_gpu_dev *dev) {
    if (!dev)
        return;
    for (int i = 0; i < 4; i++) {
        if (dev->ws[i]) {
            gdft_gpu_free(dev, dev->ws[i]);
            dev->ws[i] = NULL;
        }
    }
    free(dev->host_pairs);
    dev->host_pairs = NULL;
    dev->host_pairs_cap = 0;
    if (dev->ops && dev->ops->shutdown)
        dev->ops->shutdown(dev->ctx);
    free(dev);
}

int gdft_gpu_sync(gdft_gpu_dev *dev) {
    if (!dev)
        return GDFT_GPU_INVALID;
    uint64_t ns = 0;
    int rc = dev->ops->sync(dev->ctx, &ns, dev->err, sizeof(dev->err));
    dev->stats.gpu_time_ns += ns;
    return rc;
}

int gdft_gpu_get_info(const gdft_gpu_dev *dev, gdft_gpu_info *out_info) {
    if (!dev || !out_info)
        return GDFT_GPU_INVALID;
    *out_info = dev->info;
    return GDFT_GPU_OK;
}

int gdft_gpu_get_stats(const gdft_gpu_dev *dev, gdft_gpu_stats *out_stats) {
    if (!dev || !out_stats)
        return GDFT_GPU_INVALID;
    *out_stats = dev->stats;
    return GDFT_GPU_OK;
}

static uint64_t gpu_host_ns(void) {
    /* double timestamp from gdft_trc_now() converted to integer nanoseconds */
    double s = gdft_trc_now();
    return s > 0.0 ? (uint64_t)(s * 1.0e9) : 0ULL;
}

static void prof_record(gdft_gpu_dev *dev, int kind, uint64_t flops, uint64_t bytes, uint64_t host_ns, uint64_t gpu_ns) {
    if (!dev || kind < 0 || kind >= GDFT_GPU_OP_COUNT)
        return;
    gdft_gpu_op_prof *p = &dev->op_prof[kind];
    p->calls++;
    p->flops += flops;
    p->bytes += bytes;
    p->host_ns += host_ns;
    p->gpu_ns += gpu_ns;
    uint64_t eff_ns = p->gpu_ns > 0 ? p->gpu_ns : p->host_ns;
    if (eff_ns > 0) {
        p->gflops = (float)((double)p->flops / (double)eff_ns);
        p->bw_gbs = (float)((double)p->bytes / (double)eff_ns);
    }
    if (p->bytes > 0)
        p->ai_flop_per_byte = (float)((double)p->flops / (double)p->bytes);
}

int gdft_gpu_get_op_prof(const gdft_gpu_dev *dev, int op_kind, gdft_gpu_op_prof *out_prof) {
    if (!dev || !out_prof || op_kind < 0 || op_kind >= GDFT_GPU_OP_COUNT)
        return GDFT_GPU_INVALID;
    *out_prof = dev->op_prof[op_kind];
    return GDFT_GPU_OK;
}

void gdft_gpu_reset_stats(gdft_gpu_dev *dev) {
    if (!dev)
        return;
    uint64_t active = dev->stats.active_alloc_bytes;
    memset(&dev->stats, 0, sizeof(dev->stats));
    memset(dev->op_prof, 0, sizeof(dev->op_prof));
    dev->stats.active_alloc_bytes = active;
    dev->stats.peak_alloc_bytes = active;
}

const char *gdft_gpu_last_error(const gdft_gpu_dev *dev) { return dev ? dev->err : "null device"; }

const gdft_gpu_ops *gdft_gpu_get_ops(const gdft_gpu_dev *dev) { return dev ? dev->ops : NULL; }

/* ---------------- Memory Management ---------------- */

int gdft_gpu_alloc(gdft_gpu_dev *dev, size_t bytes, gdft_gpu_buf **out_buf) {
    if (!dev || !out_buf)
        return GDFT_GPU_INVALID;
    *out_buf = NULL;
    gdft_gpu_buf *b = (gdft_gpu_buf *)calloc(1, sizeof(gdft_gpu_buf));
    if (!b)
        return GDFT_GPU_OOM;
    int rc = dev->ops->alloc(dev->ctx, bytes, &b->handle, &b->host_ptr, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK) {
        free(b);
        return rc;
    }
    b->dev = dev;
    b->bytes = bytes;
    b->wrapped = 0;
    dev->stats.active_alloc_bytes += bytes;
    if (dev->stats.active_alloc_bytes > dev->stats.peak_alloc_bytes)
        dev->stats.peak_alloc_bytes = dev->stats.active_alloc_bytes;
    *out_buf = b;
    return GDFT_GPU_OK;
}

int gdft_gpu_wrap_host(gdft_gpu_dev *dev, void *host_ptr, size_t bytes, gdft_gpu_buf **out_buf) {
    if (!dev || !host_ptr || bytes == 0 || !out_buf)
        return GDFT_GPU_INVALID;
    *out_buf = NULL;
    gdft_gpu_buf *b = (gdft_gpu_buf *)calloc(1, sizeof(gdft_gpu_buf));
    if (!b)
        return GDFT_GPU_OOM;
    int rc = dev->ops->wrap_host(dev->ctx, host_ptr, bytes, &b->handle, &b->host_ptr, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK) {
        free(b);
        return rc;
    }
    b->dev = dev;
    b->bytes = bytes;
    b->wrapped = 1;
    *out_buf = b;
    return GDFT_GPU_OK;
}

void gdft_gpu_free(gdft_gpu_dev *dev, gdft_gpu_buf *buf) {
    if (!buf)
        return;
    gdft_gpu_dev *d = dev ? dev : buf->dev;
    if (d && d->ops && d->ops->free_buf)
        d->ops->free_buf(d->ctx, buf->handle);
    if (d && !buf->wrapped && d->stats.active_alloc_bytes >= buf->bytes)
        d->stats.active_alloc_bytes -= buf->bytes;
    free(buf);
}

void *gdft_gpu_host_ptr(const gdft_gpu_buf *buf) { return buf ? buf->host_ptr : NULL; }

size_t gdft_gpu_buf_bytes(const gdft_gpu_buf *buf) { return buf ? buf->bytes : 0; }

int gdft_gpu_upload(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const void *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > dst->bytes)
        return GDFT_GPU_INVALID;
    int rc = dev->ops->upload(dev->ctx, dst->handle, src, bytes, dev->err, sizeof(dev->err));
    if (rc == GDFT_GPU_OK)
        dev->stats.h2d_bytes += bytes;
    return rc;
}

int gdft_gpu_download(gdft_gpu_dev *dev, void *dst, const gdft_gpu_buf *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > src->bytes)
        return GDFT_GPU_INVALID;
    uint64_t ns = 0;
    int rc = dev->ops->download(dev->ctx, dst, src->handle, bytes, &ns, dev->err, sizeof(dev->err));
    dev->stats.gpu_time_ns += ns;
    if (rc == GDFT_GPU_OK)
        dev->stats.d2h_bytes += bytes;
    return rc;
}

int gdft_gpu_zero(gdft_gpu_dev *dev, gdft_gpu_buf *buf, size_t bytes) {
    if (!dev || !buf || bytes > buf->bytes)
        return GDFT_GPU_INVALID;
    return dev->ops->zero(dev->ctx, buf->handle, bytes, dev->err, sizeof(dev->err));
}

int gdft_gpu_copy(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const gdft_gpu_buf *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > dst->bytes || bytes > src->bytes)
        return GDFT_GPU_INVALID;
    return dev->ops->copy(dev->ctx, dst->handle, src->handle, bytes, dev->err, sizeof(dev->err));
}

/* ---------------- BLAS-3 & Elementwise Dispatch ---------------- */

int gdft_gpu_sgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, const gdft_gpu_buf *b, int64_t ldb, float beta, gdft_gpu_buf *c, int64_t ldc) {
    GDFT_SPAN_STAGE(sp, "gpu", "sgemm");
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || lda <= 0 || ldb <= 0 || ldc <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.blas_launches++;
    uint64_t t0 = gpu_host_ns();
    int rc = dev->ops->sgemm(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, b->handle, ldb, beta,
        c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + 2ULL * (uint64_t)m * (uint64_t)n);
    prof_record(dev, GDFT_GPU_OP_SGEMM, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_ssyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, float beta, gdft_gpu_buf *c, int64_t ldc) {
    GDFT_SPAN_STAGE(sp, "gpu", "ssyrk");
    if (!dev || !a || !c || n <= 0 || k <= 0 || lda <= 0 || ldc <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.blas_launches++;
    uint64_t t0 = gpu_host_ns();
    int rc = dev->ops->ssyrk(
        dev->ctx, uplo_lower, trans, n, k, alpha, a->handle, lda, beta, c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)n * (uint64_t)k + (uint64_t)n * (uint64_t)n);
    prof_record(dev, GDFT_GPU_OP_SSYRK, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_sgemm_strided_batched(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    float alpha, const gdft_gpu_buf *a, int64_t lda, int64_t stride_a, const gdft_gpu_buf *b, int64_t ldb,
    int64_t stride_b, float beta, gdft_gpu_buf *c, int64_t ldc, int64_t stride_c, int64_t batch_count) {
    GDFT_SPAN_STAGE(sp, "gpu", "sgemm_batched");
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || batch_count <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.blas_launches++;
    uint64_t t0 = gpu_host_ns();
    int rc = dev->ops->sgemm_strided_batched(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, stride_a,
        b->handle, ldb, stride_b, beta, c->handle, ldc, stride_c, batch_count, dev->err, sizeof(dev->err));
    uint64_t dt = gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)batch_count * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * (uint64_t)batch_count * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
    prof_record(dev, GDFT_GPU_OP_SGEMM_BATCHED, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_axpy(gdft_gpu_dev *dev, int64_t n, float alpha, const gdft_gpu_buf *x, gdft_gpu_buf *y) {
    if (!dev || !x || !y || n <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->axpy(dev->ctx, n, alpha, x->handle, y->handle, dev->err, sizeof(dev->err));
}

int gdft_gpu_scale(gdft_gpu_dev *dev, int64_t n, float alpha, gdft_gpu_buf *x) {
    if (!dev || !x || n <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->scale(dev->ctx, n, alpha, x->handle, dev->err, sizeof(dev->err));
}

int gdft_gpu_hadamard(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *a, const gdft_gpu_buf *b, gdft_gpu_buf *c) {
    if (!dev || !a || !b || !c || n <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->hadamard(dev->ctx, n, a->handle, b->handle, c->handle, dev->err, sizeof(dev->err));
}

int gdft_gpu_inv_sqrt(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, gdft_gpu_buf *y) {
    if (!dev || !x || !y || n <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->inv_sqrt(dev->ctx, n, x->handle, y->handle, dev->err, sizeof(dev->err));
}

int gdft_gpu_reduce_dot(
    gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, const gdft_gpu_buf *y, float *out_dot) {
    if (!dev || !x || !y || !out_dot || n <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    uint64_t ns = 0;
    int rc = dev->ops->reduce_dot(dev->ctx, n, x->handle, y->handle, out_dot, &ns, dev->err, sizeof(dev->err));
    dev->stats.gpu_time_ns += ns;
    return rc;
}

int gdft_gpu_sym_unpack(
    gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *packed, gdft_gpu_buf *full) {
    if (!dev || !packed || !full || n <= 0 || nbatch <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->sym_unpack(dev->ctx, n, nbatch, packed->handle, full->handle, dev->err, sizeof(dev->err));
}

int gdft_gpu_sym_pack(
    gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *full, gdft_gpu_buf *packed) {
    if (!dev || !full || !packed || n <= 0 || nbatch <= 0)
        return GDFT_GPU_INVALID;
    dev->stats.kernel_launches++;
    return dev->ops->sym_pack(dev->ctx, n, nbatch, full->handle, packed->handle, dev->err, sizeof(dev->err));
}

static int gpu_ensure_ws(gdft_gpu_dev *dev, int slot, size_t need, gdft_gpu_buf **out_buf) {
    if (slot < 0 || slot >= 4)
        return GDFT_GPU_INVALID;
    if (dev->ws[slot] && dev->ws[slot]->bytes >= need) {
        *out_buf = dev->ws[slot];
        return GDFT_GPU_OK;
    }
    gdft_gpu_buf *nb = NULL;
    int rc = gdft_gpu_alloc(dev, need, &nb);
    if (rc != GDFT_GPU_OK)
        return rc;
    /* Internal workspace does not inflate caller active_alloc_bytes */
    if (dev->stats.active_alloc_bytes >= nb->bytes)
        dev->stats.active_alloc_bytes -= nb->bytes;
    nb->wrapped = 1;
    if (dev->ws[slot])
        gdft_gpu_free(dev, dev->ws[slot]);
    dev->ws[slot] = nb;
    *out_buf = nb;
    return GDFT_GPU_OK;
}

static int gpu_ensure_pairs(gdft_gpu_dev *dev, size_t count) {
    if (dev->host_pairs && dev->host_pairs_cap >= count)
        return GDFT_GPU_OK;
    int *np = (int *)malloc(count * sizeof(int));
    if (!np)
        return GDFT_GPU_OOM;
    free(dev->host_pairs);
    dev->host_pairs = np;
    dev->host_pairs_cap = count;
    return GDFT_GPU_OK;
}

/* ---------------- Device-Resident Quantum-Chemistry Drivers ---------------- */

int gdft_gpu_df_j_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, const gdft_gpu_buf *b_full, const gdft_gpu_buf *dens,
    gdft_gpu_buf *j_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "df_j");
    if (!dev || !b_full || !dens || !j_out || naux <= 0 || n <= 0)
        return GDFT_GPU_INVALID;
    int64_t nn = n * n;
    size_t need = (size_t)naux * sizeof(float);
    gdft_gpu_buf *v_buf = scratch;
    if (!v_buf || v_buf->bytes < need) {
        int rc = gpu_ensure_ws(dev, 0, need, &v_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gpu_host_ns();
    int rc = gdft_gpu_sgemm(dev, 0, 0, naux, 1, nn, 1.0f, b_full, nn, dens, 1, 0.0f, v_buf, 1);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_sgemm(dev, 0, 0, 1, nn, naux, 1.0f, v_buf, naux, b_full, nn, 0.0f, j_out, nn);
    uint64_t dt = gpu_host_ns() - t0;
    prof_record(dev, GDFT_GPU_OP_DF_J, 4ULL * (uint64_t)naux * (uint64_t)nn,
        8ULL * (uint64_t)naux * (uint64_t)nn + 8ULL * (uint64_t)nn, dt, 0);
    return rc;
}

int gdft_gpu_df_k_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, const gdft_gpu_buf *b_full,
    const gdft_gpu_buf *c_occ, gdft_gpu_buf *k_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "df_k");
    if (!dev || !b_full || !c_occ || !k_out || naux <= 0 || n <= 0 || nocc <= 0)
        return GDFT_GPU_INVALID;
    size_t w_bytes = (size_t)(naux * n * nocc) * sizeof(float);
    gdft_gpu_buf *w_buf = NULL, *wt_buf = NULL;
    int rc = GDFT_GPU_OK;
    if (scratch && scratch->bytes >= w_bytes) {
        w_buf = scratch;
    } else {
        rc = gpu_ensure_ws(dev, 0, w_bytes, &w_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    rc = gpu_ensure_ws(dev, 1, w_bytes, &wt_buf);
    if (rc != GDFT_GPU_OK)
        return rc;
    uint64_t t0 = gpu_host_ns();
    rc = gdft_gpu_sgemm(dev, 0, 0, naux * n, nocc, n, 1.0f, b_full, n, c_occ, nocc, 0.0f, w_buf, nocc);
    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->transpose_pni(
            dev->ctx, naux, n, nocc, w_buf->handle, wt_buf->handle, dev->err, sizeof(dev->err));
    }
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ssyrk(dev, 1, 0, n, naux * nocc, 1.0f, wt_buf, naux * nocc, 0.0f, k_out, n);
    uint64_t dt = gpu_host_ns() - t0;
    prof_record(dev, GDFT_GPU_OP_DF_K, 4ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)n * (uint64_t)nocc,
        4ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)n + 12ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)nocc, dt, 0);
    return rc;
}

int gdft_gpu_mp2_e2_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, gdft_gpu_buf *scratch, double *out_e_os,
    double *out_e_ss) {
    GDFT_SPAN_STAGE(sp, "gpu", "mp2_e2");
    if (!dev || !b_ov || !eps_occ || !eps_virt || !out_e_os || !out_e_ss || naux <= 0 || nocc <= 0 || nvirt <= 0)
        return GDFT_GPU_INVALID;
    int64_t vv = nvirt * nvirt;
    int64_t b_stride = naux * nvirt;
    size_t bi_bytes = (size_t)b_stride * sizeof(float);
    int64_t max_chunk = (int64_t)((64ULL * 1024ULL * 1024ULL) / ((size_t)vv * sizeof(float)));
    if (max_chunk < 1)
        max_chunk = 1;
    if (max_chunk > nocc)
        max_chunk = nocc;
    size_t k_bytes = (size_t)max_chunk * (size_t)vv * sizeof(float);
    gdft_gpu_buf *k_buf = NULL, *bi_buf = NULL, *bj_buf = NULL, *pair_buf = NULL;
    int rc = GDFT_GPU_OK;
    if (scratch && scratch->bytes >= k_bytes) {
        k_buf = scratch;
    } else {
        rc = gpu_ensure_ws(dev, 0, k_bytes, &k_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    rc = gpu_ensure_ws(dev, 1, bi_bytes, &bi_buf);
    if (rc == GDFT_GPU_OK)
        rc = gpu_ensure_ws(dev, 2, (size_t)max_chunk * bi_bytes, &bj_buf);
    if (rc == GDFT_GPU_OK)
        rc = gpu_ensure_ws(dev, 3, (size_t)(2 * max_chunk) * sizeof(int), &pair_buf);
    if (rc == GDFT_GPU_OK)
        rc = gpu_ensure_pairs(dev, (size_t)(2 * max_chunk));
    if (rc != GDFT_GPU_OK)
        return rc;
    int *host_pairs = dev->host_pairs;
    uint64_t t0 = gpu_host_ns(), acc_gpu_ns = 0;
    /* double API energy accumulator matching src/drv/mp2/mp2.c */
    double tot_os = 0.0, tot_ss = 0.0;
    for (int64_t i = 0; i < nocc && rc == GDFT_GPU_OK; i++) {
        rc = dev->ops->copy_offset(
            dev->ctx, bi_buf->handle, 0, b_ov->handle, (size_t)i * bi_bytes, bi_bytes, dev->err, sizeof(dev->err));
        for (int64_t j = i; j < nocc && rc == GDFT_GPU_OK; j += max_chunk) {
            int64_t cnt = nocc - j;
            if (cnt > max_chunk)
                cnt = max_chunk;
            for (int64_t c = 0; c < cnt; c++) {
                host_pairs[2 * c] = (int)i;
                host_pairs[2 * c + 1] = (int)(j + c);
            }
            rc = dev->ops->copy_offset(dev->ctx, bj_buf->handle, 0, b_ov->handle, (size_t)j * bi_bytes,
                (size_t)cnt * bi_bytes, dev->err, sizeof(dev->err));
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_upload(dev, pair_buf, host_pairs, (size_t)(2 * cnt) * sizeof(int));
            if (rc == GDFT_GPU_OK) {
                rc = gdft_gpu_sgemm_strided_batched(dev, 1, 0, nvirt, nvirt, naux, 1.0f, bi_buf, nvirt, 0, bj_buf,
                    nvirt, b_stride, 0.0f, k_buf, nvirt, vv, cnt);
            }
            if (rc == GDFT_GPU_OK) {
                /* double API partial accumulators */
                double pos = 0.0, pss = 0.0;
                uint64_t ns = 0;
                dev->stats.kernel_launches++;
                rc = dev->ops->mp2_e2_reduce(dev->ctx, nvirt, cnt, k_buf->handle, pair_buf->handle, eps_occ->handle,
                    eps_virt->handle, &pos, &pss, &ns, dev->err, sizeof(dev->err));
                dev->stats.gpu_time_ns += ns;
                acc_gpu_ns += ns;
                tot_os += pos;
                tot_ss += pss;
            }
        }
    }

    uint64_t dt = gpu_host_ns() - t0;
    uint64_t npairs_tot = (uint64_t)nocc * (uint64_t)(nocc + 1) / 2ULL;
    prof_record(dev, GDFT_GPU_OP_MP2_E2, npairs_tot * (2ULL * (uint64_t)vv * (uint64_t)naux + 8ULL * (uint64_t)vv),
        4ULL * npairs_tot * (uint64_t)vv, dt, acc_gpu_ns);
    *out_e_os = tot_os;
    *out_e_ss = tot_ss;
    return rc;
}

int gdft_gpu_xc_rho_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *dens,
    gdft_gpu_buf *rho_out, gdft_gpu_buf *grad_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "xc_rho");
    if (!dev || !phi || !dens || !rho_out || n <= 0 || np <= 0)
        return GDFT_GPU_INVALID;
    if (is_gga && (!dphi_x || !dphi_y || !dphi_z || !grad_out))
        return GDFT_GPU_INVALID;
    size_t x_bytes = (size_t)(n * np) * sizeof(float);
    gdft_gpu_buf *x_buf = scratch;
    if (!x_buf || x_buf->bytes < x_bytes) {
        int rc = gpu_ensure_ws(dev, 0, x_bytes, &x_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gpu_host_ns();
    int rc = gdft_gpu_sgemm(dev, 0, 0, n, np, n, 1.0f, dens, n, phi, np, 0.0f, x_buf, np);
    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->xc_rho_grad(dev->ctx, n, np, is_gga, phi->handle, dphi_x ? dphi_x->handle : NULL,
            dphi_y ? dphi_y->handle : NULL, dphi_z ? dphi_z->handle : NULL, x_buf->handle, rho_out->handle,
            grad_out ? grad_out->handle : NULL, dev->err, sizeof(dev->err));
    }
    uint64_t dt = gpu_host_ns() - t0;
    prof_record(dev, GDFT_GPU_OP_XC_RHO, 2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)np + (is_gga ? 8ULL : 2ULL) * (uint64_t)n * (uint64_t)np,
        4ULL * ((uint64_t)n * (uint64_t)n + (is_gga ? 6ULL : 3ULL) * (uint64_t)n * (uint64_t)np), dt, 0);
    return rc;
}

int gdft_gpu_xc_vxc_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *w_rho,
    const gdft_gpu_buf *w_gx, const gdft_gpu_buf *w_gy, const gdft_gpu_buf *w_gz, gdft_gpu_buf *vxc_out,
    gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "xc_vxc");
    if (!dev || !phi || !w_rho || !vxc_out || n <= 0 || np <= 0)
        return GDFT_GPU_INVALID;
    if (is_gga && (!dphi_x || !dphi_y || !dphi_z || !w_gx || !w_gy || !w_gz))
        return GDFT_GPU_INVALID;
    size_t w_bytes = (size_t)(n * np) * sizeof(float);
    gdft_gpu_buf *wphi = scratch;
    if (!wphi || wphi->bytes < w_bytes) {
        int rc = gpu_ensure_ws(dev, 0, w_bytes, &wphi);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    gdft_gpu_buf *tmp = NULL;
    if (is_gga) {
        int rc = gpu_ensure_ws(dev, 1, (size_t)(n * n) * sizeof(float), &tmp);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->xc_weight_phi(dev->ctx, n, np, is_gga, phi->handle, dphi_x ? dphi_x->handle : NULL,
        dphi_y ? dphi_y->handle : NULL, dphi_z ? dphi_z->handle : NULL, w_rho->handle, w_gx ? w_gx->handle : NULL,
        w_gy ? w_gy->handle : NULL, w_gz ? w_gz->handle : NULL, wphi->handle, dev->err, sizeof(dev->err));
    if (rc == GDFT_GPU_OK) {
        if (is_gga) {
            rc = gdft_gpu_sgemm(dev, 0, 1, n, n, np, 1.0f, phi, np, wphi, np, 0.0f, tmp, n);
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->symmetrize_add_t(
                    dev->ctx, n, tmp->handle, vxc_out->handle, dev->err, sizeof(dev->err));
            }
        } else {
            rc = gdft_gpu_sgemm(dev, 0, 1, n, n, np, 1.0f, phi, np, wphi, np, 0.0f, vxc_out, n);
        }
    }
    uint64_t dt = gpu_host_ns() - t0;
    prof_record(dev, GDFT_GPU_OP_XC_VXC, 2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)np + (is_gga ? 8ULL : 1ULL) * (uint64_t)n * (uint64_t)np,
        4ULL * ((uint64_t)n * (uint64_t)n + (is_gga ? 6ULL : 3ULL) * (uint64_t)n * (uint64_t)np), dt, 0);
    return rc;
}

/* ---------------- Angular-Momentum Shell-Pair Binning Plan ---------------- */

int gdft_gpu_shell_bins_build(
    int nshells, const int *shell_l, const float *pair_screen, float thresh, gdft_gpu_shell_bins *out_bins) {
    GDFT_SPAN_STAGE(sp, "gpu", "shell_bins");
    if (!shell_l || !out_bins || nshells <= 0)
        return GDFT_GPU_INVALID;
    memset(out_bins, 0, sizeof(*out_bins));
    int max_l = 0;
    for (int i = 0; i < nshells; i++) {
        if (shell_l[i] < 0)
            return GDFT_GPU_INVALID;
        if (shell_l[i] > max_l)
            max_l = shell_l[i];
    }
    int ncls = (max_l + 1) * (max_l + 2) / 2;
    int64_t *counts = (int64_t *)calloc((size_t)ncls, sizeof(int64_t));
    if (!counts)
        return GDFT_GPU_OOM;
    int64_t total = 0;
    for (int i = 0; i < nshells; i++) {
        for (int j = 0; j <= i; j++) {
            if (pair_screen && pair_screen[(size_t)i * (size_t)nshells + (size_t)j] < thresh)
                continue;
            int la = shell_l[i] >= shell_l[j] ? shell_l[i] : shell_l[j];
            int lb = shell_l[i] >= shell_l[j] ? shell_l[j] : shell_l[i];
            int cls = la * (la + 1) / 2 + lb;
            counts[cls]++;
            total++;
        }
    }
    int nbins = 0;
    for (int c = 0; c < ncls; c++) {
        if (counts[c] > 0)
            nbins++;
    }
    gdft_gpu_shell_bin *bins = nbins > 0 ? (gdft_gpu_shell_bin *)calloc((size_t)nbins, sizeof(gdft_gpu_shell_bin)) : NULL;
    int32_t *pi = total > 0 ? (int32_t *)malloc((size_t)total * sizeof(int32_t)) : NULL;
    int32_t *pj = total > 0 ? (int32_t *)malloc((size_t)total * sizeof(int32_t)) : NULL;
    int64_t *cursor = (int64_t *)calloc((size_t)ncls, sizeof(int64_t));
    if ((nbins > 0 && !bins) || (total > 0 && (!pi || !pj)) || !cursor) {
        free(counts);
        free(bins);
        free(pi);
        free(pj);
        free(cursor);
        return GDFT_GPU_OOM;
    }
    int bi = 0;
    int64_t off = 0;
    for (int la = 0; la <= max_l; la++) {
        for (int lb = 0; lb <= la; lb++) {
            int cls = la * (la + 1) / 2 + lb;
            if (counts[cls] == 0)
                continue;
            bins[bi].la = la;
            bins[bi].lb = lb;
            bins[bi].offset = off;
            bins[bi].count = counts[cls];
            cursor[cls] = off;
            off += counts[cls];
            bi++;
        }
    }
    for (int i = 0; i < nshells; i++) {
        for (int j = 0; j <= i; j++) {
            if (pair_screen && pair_screen[(size_t)i * (size_t)nshells + (size_t)j] < thresh)
                continue;
            int si = shell_l[i] >= shell_l[j] ? i : j;
            int sj = shell_l[i] >= shell_l[j] ? j : i;
            int la = shell_l[si], lb = shell_l[sj];
            int cls = la * (la + 1) / 2 + lb;
            int64_t pos = cursor[cls]++;
            pi[pos] = (int32_t)si;
            pj[pos] = (int32_t)sj;
        }
    }
    free(counts);
    free(cursor);
    out_bins->nshells = nshells;
    out_bins->max_l = max_l;
    out_bins->nbins = nbins;
    out_bins->npairs = total;
    out_bins->bins = bins;
    out_bins->pair_i = pi;
    out_bins->pair_j = pj;
    return GDFT_GPU_OK;
}

void gdft_gpu_shell_bins_free(gdft_gpu_shell_bins *bins) {
    if (!bins)
        return;
    free(bins->bins);
    free(bins->pair_i);
    free(bins->pair_j);
    memset(bins, 0, sizeof(*bins));
}
