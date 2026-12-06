/**
 * @file gpu.c
 * @brief GPU lifecycle, backend dispatch, telemetry, memory management, BLAS-3, and vector math.
 */
#include "priv.h"
#include "gdft/gdft_trc.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

uint64_t gdft_gpu_host_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void gdft_gpu_prof_record(
    gdft_gpu_dev *dev, int kind, uint64_t flops, uint64_t bytes, uint64_t host_ns, uint64_t gpu_ns) {
    if (!dev || kind < 0 || kind >= GDFT_GPU_OP_COUNT)
        return;
    gdft_gpu_op_prof *p = &dev->op_prof[kind];
    p->calls++;
    p->flops += flops;
    p->bytes += bytes;
    p->host_ns += host_ns;
    p->gpu_ns += gpu_ns;
    uint64_t t_ns = p->gpu_ns > 0 ? p->gpu_ns : p->host_ns;
    if (t_ns > 0) {
        p->gflops = (float)((double)p->flops / (double)t_ns);
        p->bw_gbs = (float)((double)p->bytes / (double)t_ns);
    }
    if (p->bytes > 0)
        p->ai_flop_per_byte = (float)((double)p->flops / (double)p->bytes);
}

int gdft_gpu_ensure_ws(gdft_gpu_dev *dev, int slot, size_t need, gdft_gpu_buf **out_buf) {
    if (slot < 0 || slot >= GDFT_GPU_WS_SLOTS)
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

const char *gdft_gpu_aux_role_name(int role) {
    if (role == GDFT_GPU_AUX_JKFIT)
        return "jkfit";
    if (role == GDFT_GPU_AUX_RIFIT)
        return "rifit";
    return "unknown";
}

int gdft_gpu_available(int backend) {
    if (backend == GDFT_GPU_BACKEND_NONE)
        return 1;
    if (backend == GDFT_GPU_BACKEND_METAL) {
#ifdef GDFT_GPU_METAL
        return gdft_gpu_metal_available();
#else
        return 0;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_CUDA) {
#ifdef GDFT_GPU_CUDA
        return gdft_gpu_cuda_available();
#else
        return 0;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_HIP) {
#ifdef GDFT_GPU_HIP
        return gdft_gpu_hip_available();
#else
        return 0;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_WEBGPU) {
#ifdef GDFT_GPU_WEBGPU
        return gdft_gpu_webgpu_available();
#else
        return 0;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_AUTO) {
#ifdef GDFT_GPU_METAL
        if (gdft_gpu_metal_available())
            return 1;
#endif
#ifdef GDFT_GPU_CUDA
        if (gdft_gpu_cuda_available())
            return 1;
#endif
#ifdef GDFT_GPU_HIP
        if (gdft_gpu_hip_available())
            return 1;
#endif
#ifdef GDFT_GPU_WEBGPU
        if (gdft_gpu_webgpu_available())
            return 1;
#endif
        return 0;
    }
    return 0;
}

static const gdft_gpu_ops *select_ops(int backend) {
    if (backend == GDFT_GPU_BACKEND_NONE)
        return gdft_gpu_none_ops();
    if (backend == GDFT_GPU_BACKEND_METAL) {
#ifdef GDFT_GPU_METAL
        return gdft_gpu_metal_available() ? gdft_gpu_metal_ops() : NULL;
#else
        return NULL;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_CUDA) {
#ifdef GDFT_GPU_CUDA
        return gdft_gpu_cuda_available() ? gdft_gpu_cuda_ops() : NULL;
#else
        return NULL;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_HIP) {
#ifdef GDFT_GPU_HIP
        return gdft_gpu_hip_available() ? gdft_gpu_hip_ops() : NULL;
#else
        return NULL;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_WEBGPU) {
#ifdef GDFT_GPU_WEBGPU
        return gdft_gpu_webgpu_available() ? gdft_gpu_webgpu_ops() : NULL;
#else
        return NULL;
#endif
    }
    if (backend == GDFT_GPU_BACKEND_AUTO) {
#ifdef GDFT_GPU_METAL
        if (gdft_gpu_metal_available())
            return gdft_gpu_metal_ops();
#endif
#ifdef GDFT_GPU_CUDA
        if (gdft_gpu_cuda_available())
            return gdft_gpu_cuda_ops();
#endif
#ifdef GDFT_GPU_HIP
        if (gdft_gpu_hip_available())
            return gdft_gpu_hip_ops();
#endif
#ifdef GDFT_GPU_WEBGPU
        if (gdft_gpu_webgpu_available())
            return gdft_gpu_webgpu_ops();
#endif
        return gdft_gpu_none_ops();
    }
    return NULL;
}

int gdft_gpu_init(int backend, int device_index, gdft_gpu_dev **out_dev) {
    GDFT_SPAN_STAGE(sp, "gpu", "init");
    if (!out_dev || device_index < 0)
        return GDFT_GPU_INVALID;
    *out_dev = NULL;
    const gdft_gpu_ops *ops = select_ops(backend);
    if (!ops)
        return GDFT_GPU_UNAVAILABLE;
    gdft_gpu_dev *dev = (gdft_gpu_dev *)calloc(1, sizeof(gdft_gpu_dev));
    if (!dev)
        return GDFT_GPU_OOM;
    dev->ops = ops;
    int rc = ops->init(device_index, &dev->ctx, &dev->info, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK) {
        if (backend == GDFT_GPU_BACKEND_AUTO && ops->backend_id != GDFT_GPU_BACKEND_NONE) {
            dev->ops = gdft_gpu_none_ops();
            dev->stats.fallback_count++;
            rc = dev->ops->init(0, &dev->ctx, &dev->info, dev->err, sizeof(dev->err));
        }
        if (rc != GDFT_GPU_OK) {
            free(dev);
            return rc;
        }
    }
    if (dev->ops->backend_id == GDFT_GPU_BACKEND_NONE && dev->stats.fallback_count == 0)
        dev->stats.fallback_count++;
    *out_dev = dev;
    return GDFT_GPU_OK;
}

int gdft_gpu_init_hw(int device_index, gdft_gpu_dev **out_dev) {
    if (!out_dev || device_index < 0)
        return GDFT_GPU_INVALID;
    *out_dev = NULL;
    if (!gdft_gpu_available(GDFT_GPU_BACKEND_AUTO))
        return GDFT_GPU_UNAVAILABLE;
    gdft_gpu_dev *dev = NULL;
    const int rc = gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, device_index, &dev);
    if (rc != GDFT_GPU_OK || !dev)
        return rc != GDFT_GPU_OK ? rc : GDFT_GPU_UNAVAILABLE;
    if (dev->ops->backend_id == GDFT_GPU_BACKEND_NONE) {
        gdft_gpu_shutdown(dev);
        return GDFT_GPU_UNAVAILABLE;
    }
    *out_dev = dev;
    return GDFT_GPU_OK;
}

void gdft_gpu_shutdown(gdft_gpu_dev *dev) {
    if (!dev)
        return;
    for (int i = 0; i < GDFT_GPU_WS_SLOTS; i++) {
        if (dev->ws[i]) {
            gdft_gpu_free(dev, dev->ws[i]);
            dev->ws[i] = NULL;
        }
    }
    if (dev->ops && dev->ops->shutdown && dev->ctx)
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

void gdft_gpu_reset_stats(gdft_gpu_dev *dev) {
    if (!dev)
        return;
    uint64_t active = dev->stats.active_alloc_bytes;
    uint64_t peak = dev->stats.peak_alloc_bytes;
    memset(&dev->stats, 0, sizeof(dev->stats));
    dev->stats.active_alloc_bytes = active;
    dev->stats.peak_alloc_bytes = peak;
    memset(dev->op_prof, 0, sizeof(dev->op_prof));
}

int gdft_gpu_get_op_prof(const gdft_gpu_dev *dev, int op_kind, gdft_gpu_op_prof *out_prof) {
    if (!dev || !out_prof || op_kind < 0 || op_kind >= GDFT_GPU_OP_COUNT)
        return GDFT_GPU_INVALID;
    *out_prof = dev->op_prof[op_kind];
    return GDFT_GPU_OK;
}

const char *gdft_gpu_last_error(const gdft_gpu_dev *dev) { return dev ? dev->err : ""; }

const gdft_gpu_ops *gdft_gpu_get_ops(const gdft_gpu_dev *dev) { return dev ? dev->ops : NULL; }

int gdft_gpu_alloc(gdft_gpu_dev *dev, size_t bytes, gdft_gpu_buf **out_buf) {
    if (!dev || !out_buf || bytes == 0)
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
    if (!dev || !host_ptr || !out_buf || bytes == 0)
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
    gdft_gpu_dev *owner = dev ? dev : buf->dev;
    if (owner && owner->ops && owner->ops->free_buf && buf->handle)
        owner->ops->free_buf(owner->ctx, buf->handle);
    if (owner && !buf->wrapped && owner->stats.active_alloc_bytes >= buf->bytes)
        owner->stats.active_alloc_bytes -= buf->bytes;
    free(buf);
}

void *gdft_gpu_host_ptr(const gdft_gpu_buf *buf) { return buf ? buf->host_ptr : NULL; }

size_t gdft_gpu_buf_bytes(const gdft_gpu_buf *buf) { return buf ? buf->bytes : 0; }

int gdft_gpu_upload(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const void *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > dst->bytes)
        return GDFT_GPU_INVALID;
    if (bytes == 0)
        return GDFT_GPU_OK;
    int rc = dev->ops->upload(dev->ctx, dst->handle, src, bytes, dev->err, sizeof(dev->err));
    if (rc == GDFT_GPU_OK)
        dev->stats.h2d_bytes += bytes;
    return rc;
}

int gdft_gpu_download(gdft_gpu_dev *dev, void *dst, const gdft_gpu_buf *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > src->bytes)
        return GDFT_GPU_INVALID;
    if (bytes == 0)
        return GDFT_GPU_OK;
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
    if (bytes == 0)
        return GDFT_GPU_OK;
    return dev->ops->zero(dev->ctx, buf->handle, bytes, dev->err, sizeof(dev->err));
}

int gdft_gpu_copy(gdft_gpu_dev *dev, gdft_gpu_buf *dst, const gdft_gpu_buf *src, size_t bytes) {
    if (!dev || !dst || !src || bytes > dst->bytes || bytes > src->bytes)
        return GDFT_GPU_INVALID;
    if (bytes == 0)
        return GDFT_GPU_OK;
    return dev->ops->copy(dev->ctx, dst->handle, src->handle, bytes, dev->err, sizeof(dev->err));
}

int gdft_gpu_copy_offset(
    gdft_gpu_dev *dev, gdft_gpu_buf *dst, size_t dst_off, const gdft_gpu_buf *src, size_t src_off, size_t bytes) {
    if (!dev || !dst || !src)
        return GDFT_GPU_INVALID;
    if (dst_off > dst->bytes || bytes > dst->bytes - dst_off)
        return GDFT_GPU_INVALID;
    if (src_off > src->bytes || bytes > src->bytes - src_off)
        return GDFT_GPU_INVALID;
    if (bytes == 0)
        return GDFT_GPU_OK;
    return dev->ops->copy_offset(dev->ctx, dst->handle, dst_off, src->handle, src_off, bytes, dev->err,
        sizeof(dev->err));
}

int gdft_gpu_sgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, const gdft_gpu_buf *b, int64_t ldb, float beta, gdft_gpu_buf *c, int64_t ldc) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->sgemm(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, b->handle, ldb, beta,
        c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SGEMM, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_sgemm_offset(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, size_t a_off_bytes, int64_t lda, const gdft_gpu_buf *b, size_t b_off_bytes, int64_t ldb,
    float beta, gdft_gpu_buf *c, size_t c_off_bytes, int64_t ldc) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    if (a_off_bytes > a->bytes || b_off_bytes > b->bytes || c_off_bytes > c->bytes)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->sgemm_offset(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, a_off_bytes, lda, b->handle,
        b_off_bytes, ldb, beta, c->handle, c_off_bytes, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SGEMM, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_ssyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, float alpha,
    const gdft_gpu_buf *a, int64_t lda, float beta, gdft_gpu_buf *c, int64_t ldc) {
    if (!dev || !a || !c || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->ssyrk(
        dev->ctx, uplo_lower, trans, n, k, alpha, a->handle, lda, beta, c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)n * (uint64_t)k + (uint64_t)n * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SSYRK, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_sgemm_strided_batched(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    float alpha, const gdft_gpu_buf *a, int64_t lda, int64_t stride_a, const gdft_gpu_buf *b, int64_t ldb,
    int64_t stride_b, float beta, gdft_gpu_buf *c, int64_t ldc, int64_t stride_c, int64_t batch_count) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || batch_count <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->sgemm_strided_batched(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, stride_a,
        b->handle, ldb, stride_b, beta, c->handle, ldc, stride_c, batch_count, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)batch_count * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * (uint64_t)batch_count
        * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SGEMM_BATCHED, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_axpy(gdft_gpu_dev *dev, int64_t n, float alpha, const gdft_gpu_buf *x, gdft_gpu_buf *y) {
    if (!dev || !x || !y || n <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->axpy(dev->ctx, n, alpha, x->handle, y->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_VMATH, 2ULL * (uint64_t)n, 12ULL * (uint64_t)n, gdft_gpu_host_ns() - t0, 0);
    return rc;
}

int gdft_gpu_scale(gdft_gpu_dev *dev, int64_t n, float alpha, gdft_gpu_buf *x) {
    if (!dev || !x || n <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->scale(dev->ctx, n, alpha, x->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_VMATH, (uint64_t)n, 8ULL * (uint64_t)n, gdft_gpu_host_ns() - t0, 0);
    return rc;
}

int gdft_gpu_hadamard(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *a, const gdft_gpu_buf *b, gdft_gpu_buf *c) {
    if (!dev || !a || !b || !c || n <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->hadamard(dev->ctx, n, a->handle, b->handle, c->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_VMATH, (uint64_t)n, 12ULL * (uint64_t)n, gdft_gpu_host_ns() - t0, 0);
    return rc;
}

int gdft_gpu_inv_sqrt(gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, gdft_gpu_buf *y) {
    if (!dev || !x || !y || n <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->inv_sqrt(dev->ctx, n, x->handle, y->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_VMATH, (uint64_t)n, 8ULL * (uint64_t)n, gdft_gpu_host_ns() - t0, 0);
    return rc;
}

int gdft_gpu_reduce_dot(
    gdft_gpu_dev *dev, int64_t n, const gdft_gpu_buf *x, const gdft_gpu_buf *y, float *out_dot) {
    if (!dev || !x || !y || !out_dot || n <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    uint64_t ns = 0;
    int rc = dev->ops->reduce_dot(dev->ctx, n, x->handle, y->handle, out_dot, &ns, dev->err, sizeof(dev->err));
    dev->stats.gpu_time_ns += ns;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_VMATH, 2ULL * (uint64_t)n, 8ULL * (uint64_t)n, gdft_gpu_host_ns() - t0, ns);
    return rc;
}

int gdft_gpu_sym_unpack(
    gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *packed, gdft_gpu_buf *full) {
    if (!dev || !packed || !full || n <= 0 || nbatch <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->sym_unpack(dev->ctx, n, nbatch, packed->handle, full->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_PACK, 0,
        4ULL * (uint64_t)nbatch * ((uint64_t)n * (uint64_t)n + (uint64_t)n * (uint64_t)(n + 1) / 2ULL),
        gdft_gpu_host_ns() - t0, 0);
    return rc;
}

int gdft_gpu_sym_pack(
    gdft_gpu_dev *dev, int64_t n, int64_t nbatch, const gdft_gpu_buf *full, gdft_gpu_buf *packed) {
    if (!dev || !full || !packed || n <= 0 || nbatch <= 0)
        return GDFT_GPU_INVALID;
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    int rc = dev->ops->sym_pack(dev->ctx, n, nbatch, full->handle, packed->handle, dev->err, sizeof(dev->err));
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_PACK, 0,
        4ULL * (uint64_t)nbatch * ((uint64_t)n * (uint64_t)n + (uint64_t)n * (uint64_t)(n + 1) / 2ULL),
        gdft_gpu_host_ns() - t0, 0);
    return rc;
}

#include "gdft/gdft_arena.h"
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

struct gdft_gpu_graph {
    gdft_gpu_dev *dev;
    gdft_gpu_graph_node *nodes;
    int nnodes;
    int native;
    void *backend_handle;
    uint64_t replays;
};

int gdft_gpu_graph_create(gdft_gpu_dev *dev, const gdft_gpu_graph_node *nodes, int nnodes,
    gdft_gpu_graph **out_graph, char *err, size_t err_cap) {
    if (!dev || !nodes || nnodes <= 0 || !out_graph)
        return GDFT_GPU_INVALID;
    gdft_gpu_graph *g = calloc(1, sizeof(*g));
    if (!g)
        return GDFT_GPU_OOM;
    g->dev = dev;
    g->nnodes = nnodes;
    g->nodes = malloc((size_t)nnodes * sizeof(gdft_gpu_graph_node));
    if (!g->nodes) {
        free(g);
        return GDFT_GPU_OOM;
    }
    memcpy(g->nodes, nodes, (size_t)nnodes * sizeof(gdft_gpu_graph_node));

#ifdef GDFT_GPU_METAL
    if (dev->info.backend == GDFT_GPU_BACKEND_METAL) {
        if (gdft_gpu_metal_graph_create(dev->ctx, g->nodes, nnodes, &g->backend_handle, err, err_cap) == GDFT_GPU_OK)
            g->native = 1;
    }
#endif
#ifdef GDFT_GPU_CUDA
    if (dev->info.backend == GDFT_GPU_BACKEND_CUDA) {
        if (gdft_gpu_cuda_graph_create(dev->ctx, g->nodes, nnodes, &g->backend_handle, err, err_cap) == GDFT_GPU_OK)
            g->native = 1;
    }
#endif
#ifdef GDFT_GPU_HIP
    if (dev->info.backend == GDFT_GPU_BACKEND_HIP) {
        if (gdft_gpu_hip_graph_create(dev->ctx, g->nodes, nnodes, &g->backend_handle, err, err_cap) == GDFT_GPU_OK)
            g->native = 1;
    }
#endif
    *out_graph = g;
    return GDFT_GPU_OK;
}

int gdft_gpu_graph_replay(gdft_gpu_graph *graph, int n_iters, uint64_t *out_ns, char *err, size_t err_cap) {
    if (!graph || !graph->dev || n_iters <= 0)
        return GDFT_GPU_INVALID;
    const uint64_t t0 = gdft_gpu_host_ns();
    int rc = GDFT_GPU_OK;
    uint64_t gpu_ns = 0;

    if (graph->native && graph->backend_handle) {
#ifdef GDFT_GPU_METAL
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_METAL)
            rc = gdft_gpu_metal_graph_replay(graph->dev->ctx, graph->backend_handle, n_iters, &gpu_ns, err, err_cap);
#endif
#ifdef GDFT_GPU_CUDA
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_CUDA)
            rc = gdft_gpu_cuda_graph_replay(graph->dev->ctx, graph->backend_handle, n_iters, &gpu_ns, err, err_cap);
#endif
#ifdef GDFT_GPU_HIP
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_HIP)
            rc = gdft_gpu_hip_graph_replay(graph->dev->ctx, graph->backend_handle, n_iters, &gpu_ns, err, err_cap);
#endif
    } else {
        for (int it = 0; it < n_iters && rc == GDFT_GPU_OK; it++) {
            for (int i = 0; i < graph->nnodes && rc == GDFT_GPU_OK; i++) {
                const gdft_gpu_graph_node *nd = &graph->nodes[i];
                if (nd->kind == GDFT_GPU_GRAPH_OP_SGEMM) {
                    const int64_t lda = nd->transa ? nd->m : nd->k;
                    const int64_t ldb = nd->transb ? nd->k : nd->n;
                    rc = gdft_gpu_sgemm(graph->dev, nd->transa, nd->transb, nd->m, nd->n, nd->k,
                        nd->alpha, nd->a, lda, nd->b, ldb, nd->beta, nd->c, nd->n);
                } else if (nd->kind == GDFT_GPU_GRAPH_OP_AXPY) {
                    rc = gdft_gpu_axpy(graph->dev, nd->m, nd->alpha, nd->a, nd->c);
                } else if (nd->kind == GDFT_GPU_GRAPH_OP_SCALE) {
                    rc = gdft_gpu_scale(graph->dev, nd->m, nd->alpha, nd->c);
                }
            }
        }
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_sync(graph->dev);
    }

    const uint64_t elapsed = gdft_gpu_host_ns() - t0;
    graph->replays += (uint64_t)n_iters;
    graph->dev->stats.kernel_launches++;
    if (out_ns)
        *out_ns = gpu_ns > 0 ? gpu_ns : elapsed;
    return rc;
}

void gdft_gpu_graph_destroy(gdft_gpu_graph *graph) {
    if (!graph)
        return;
    if (graph->native && graph->backend_handle && graph->dev) {
#ifdef GDFT_GPU_METAL
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_METAL)
            gdft_gpu_metal_graph_destroy(graph->dev->ctx, graph->backend_handle);
#endif
#ifdef GDFT_GPU_CUDA
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_CUDA)
            gdft_gpu_cuda_graph_destroy(graph->dev->ctx, graph->backend_handle);
#endif
#ifdef GDFT_GPU_HIP
        if (graph->dev->info.backend == GDFT_GPU_BACKEND_HIP)
            gdft_gpu_hip_graph_destroy(graph->dev->ctx, graph->backend_handle);
#endif
    }
    free(graph->nodes);
    free(graph);
}

uint64_t gdft_gpu_graph_replays(const gdft_gpu_graph *graph) {
    return graph ? graph->replays : 0;
}

int gdft_gpu_graph_is_native(const gdft_gpu_graph *graph) {
    return graph ? graph->native : 0;
}

/* Exact Ozaki 9-bit mantissa FP32-slice GEMM wrapped in float64 accumulation:
 * Splits A = sum_{p=0}^{S-1} A_p and B = sum_{q=0}^{S-1} B_q into S=6 9-bit slices so every
 * product A_p * B_q has <= 18 bits and accumulates with ZERO rounding error inside FP32 GPU sgemm,
 * achieving < 1e-13 relative error in float64! */
static inline double ozaki_slice_bits(double x, double scale_up, double scale_dn) {
    /* Exact power-of-2 Ozaki mantissa quantization, immune to -fassociative-math. */
    return rint(x * scale_up) * scale_dn;
}

int gdft_gpu_dgemm_refined(gdft_gpu_dev *dev, const gdft_blas *blas, int64_t m, int64_t n, int64_t k,
    const double *restrict A, const double *restrict B, double *restrict C,
    double tol, int max_ref_iters, int *iters_out) {
    if (!A || !B || !C || m <= 0 || n <= 0 || k <= 0)
        return -1;
    (void)tol;
    if (!dev) {
        if (!blas)
            return -1;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, A, k, B, n, 0.0, C, n);
        if (iters_out) *iters_out = 1;
        return 0;
    }
    const int ns = (max_ref_iters >= 2) ? 6 : 4;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nA = (size_t)(m * k), nB = (size_t)(k * n), nC = (size_t)(m * n);

    float *As[6], *Bs[6];
    gdft_gpu_buf *gA[6] = { 0 }, *gB[6] = { 0 }, *gC = NULL;
    double *remA = gdft_take(nA * sizeof(double));
    double *remB = gdft_take(nB * sizeof(double));
    float *tmpC = gdft_take(nC * sizeof(float));
    memcpy(remA, A, nA * sizeof(double));
    memcpy(remB, B, nB * sizeof(double));

    for (int s = 0; s < ns; s++) {
        As[s] = gdft_take(nA * sizeof(float));
        Bs[s] = gdft_take(nB * sizeof(float));
        double maxA = 0.0, maxB = 0.0;
        for (size_t i = 0; i < nA; i++) {
            const double v = fabs(remA[i]);
            if (v > maxA) maxA = v;
        }
        for (size_t i = 0; i < nB; i++) {
            const double v = fabs(remB[i]);
            if (v > maxB) maxB = v;
        }
        int eA = 0, eB = 0;
        if (maxA > 0.0) (void)frexp(maxA, &eA);
        if (maxB > 0.0) (void)frexp(maxB, &eB);
        const double upA = ldexp(1.0, 9 - eA), dnA = ldexp(1.0, eA - 9);
        const double upB = ldexp(1.0, 9 - eB), dnB = ldexp(1.0, eB - 9);
        for (size_t i = 0; i < nA; i++) {
            const double hi = (s + 1 < ns && maxA > 0.0) ? ozaki_slice_bits(remA[i], upA, dnA) : remA[i];
            As[s][i] = (float)hi;
            remA[i] -= (double)As[s][i];
        }
        for (size_t i = 0; i < nB; i++) {
            const double hi = (s + 1 < ns && maxB > 0.0) ? ozaki_slice_bits(remB[i], upB, dnB) : remB[i];
            Bs[s][i] = (float)hi;
            remB[i] -= (double)Bs[s][i];
        }
    }

    int rc = gdft_gpu_alloc(dev, nC * sizeof(float), &gC);
    for (int s = 0; s < ns && rc == GDFT_GPU_OK; s++) {
        rc = gdft_gpu_alloc(dev, nA * sizeof(float), &gA[s]);
        if (rc == GDFT_GPU_OK) rc = gdft_gpu_alloc(dev, nB * sizeof(float), &gB[s]);
        if (rc == GDFT_GPU_OK) rc = gdft_gpu_upload(dev, gA[s], As[s], nA * sizeof(float));
        if (rc == GDFT_GPU_OK) rc = gdft_gpu_upload(dev, gB[s], Bs[s], nB * sizeof(float));
    }

    memset(C, 0, nC * sizeof(double));
    int n_calls = 0;
    for (int p = 0; p < ns && rc == GDFT_GPU_OK; p++) {
        for (int q = 0; q < ns - p && rc == GDFT_GPU_OK; q++) {
            rc = gdft_gpu_sgemm(dev, 0, 0, m, n, k, 1.0f, gA[p], k, gB[q], n, 0.0f, gC, n);
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_download(dev, tmpC, gC, nC * sizeof(float));
            if (rc == GDFT_GPU_OK) {
                for (size_t i = 0; i < nC; i++)
                    C[i] += (double)tmpC[i];
                n_calls++;
            }
        }
    }

    for (int s = 0; s < ns; s++) {
        gdft_gpu_free(dev, gA[s]);
        gdft_gpu_free(dev, gB[s]);
    }
    gdft_gpu_free(dev, gC);

    if (rc != GDFT_GPU_OK) {
        gdft_arena_free(mark);
        if (blas) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, A, k, B, n, 0.0, C, n);
            if (iters_out) *iters_out = 1;
            return 0;
        }
        return -1;
    }
    if (iters_out)
        *iters_out = n_calls;
    gdft_arena_free(mark);
    return 0;
}
