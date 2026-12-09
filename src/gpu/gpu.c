/**
 * @file gpu.c
 * @brief GPU lifecycle, backend dispatch, telemetry, memory management, BLAS-3, and vector math.
 */
#include "priv.h"
#include "gdft/gdft_trc.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE _gpu_mtx_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION _gpu_ozaki_cs;
static CRITICAL_SECTION _gpu_auto_cs;
static BOOL CALLBACK gpu_mtx_init_cb(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&_gpu_ozaki_cs);
    InitializeCriticalSection(&_gpu_auto_cs);
    return TRUE;
}
static void gpu_ozaki_lock(void) {
    InitOnceExecuteOnce(&_gpu_mtx_once, gpu_mtx_init_cb, NULL, NULL);
    EnterCriticalSection(&_gpu_ozaki_cs);
}
static int gpu_ozaki_trylock(void) {
    InitOnceExecuteOnce(&_gpu_mtx_once, gpu_mtx_init_cb, NULL, NULL);
    return TryEnterCriticalSection(&_gpu_ozaki_cs) ? 1 : 0;
}
static void gpu_ozaki_unlock(void) { LeaveCriticalSection(&_gpu_ozaki_cs); }
static void gpu_auto_lock(void) {
    InitOnceExecuteOnce(&_gpu_mtx_once, gpu_mtx_init_cb, NULL, NULL);
    EnterCriticalSection(&_gpu_auto_cs);
}
static void gpu_auto_unlock(void) { LeaveCriticalSection(&_gpu_auto_cs); }
#else
#include <pthread.h>
static pthread_mutex_t _gpu_ozaki_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t _gpu_auto_mtx = PTHREAD_MUTEX_INITIALIZER;
static void gpu_ozaki_lock(void) { pthread_mutex_lock(&_gpu_ozaki_mtx); }
static int gpu_ozaki_trylock(void) { return pthread_mutex_trylock(&_gpu_ozaki_mtx) == 0 ? 1 : 0; }
static void gpu_ozaki_unlock(void) { pthread_mutex_unlock(&_gpu_ozaki_mtx); }
static void gpu_auto_lock(void) { pthread_mutex_lock(&_gpu_auto_mtx); }
static void gpu_auto_unlock(void) { pthread_mutex_unlock(&_gpu_auto_mtx); }
void gdft_gpu_atfork_prepare(void) {
    pthread_mutex_lock(&_gpu_auto_mtx);
    pthread_mutex_lock(&_gpu_ozaki_mtx);
}
void gdft_gpu_atfork_parent(void) {
    pthread_mutex_unlock(&_gpu_ozaki_mtx);
    pthread_mutex_unlock(&_gpu_auto_mtx);
}
void gdft_gpu_atfork_child(void) {
    pthread_mutex_unlock(&_gpu_ozaki_mtx);
    pthread_mutex_unlock(&_gpu_auto_mtx);
}
#endif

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

typedef struct {
    int id;
    int (*available)(void);
    const gdft_gpu_ops *(*ops)(void);
} gpu_backend_entry;

static int none_available(void) { return 1; }

static const gpu_backend_entry GPU_BACKENDS[] = {
#ifdef GDFT_GPU_METAL
    { GDFT_GPU_BACKEND_METAL, gdft_gpu_metal_available, gdft_gpu_metal_ops },
#endif
#ifdef GDFT_GPU_CUDA
    { GDFT_GPU_BACKEND_CUDA, gdft_gpu_cuda_available, gdft_gpu_cuda_ops },
#endif
#ifdef GDFT_GPU_HIP
    { GDFT_GPU_BACKEND_HIP, gdft_gpu_hip_available, gdft_gpu_hip_ops },
#endif
#ifdef GDFT_GPU_WEBGPU
    { GDFT_GPU_BACKEND_WEBGPU, gdft_gpu_webgpu_available, gdft_gpu_webgpu_ops },
#endif
    { GDFT_GPU_BACKEND_NONE, none_available, gdft_gpu_none_ops },
};

static const size_t GPU_BACKEND_COUNT = sizeof(GPU_BACKENDS) / sizeof(GPU_BACKENDS[0]);

int gdft_gpu_available(int backend) {
    if (backend == GDFT_GPU_BACKEND_AUTO) {
        for (size_t i = 0; i < GPU_BACKEND_COUNT; i++) {
            if (GPU_BACKENDS[i].id != GDFT_GPU_BACKEND_NONE && GPU_BACKENDS[i].available())
                return 1;
        }
        return 0;
    }
    for (size_t i = 0; i < GPU_BACKEND_COUNT; i++) {
        if (GPU_BACKENDS[i].id == backend)
            return GPU_BACKENDS[i].available();
    }
    return 0;
}

static const gdft_gpu_ops *select_ops(int backend) {
    if (backend == GDFT_GPU_BACKEND_AUTO) {
        for (size_t i = 0; i < GPU_BACKEND_COUNT; i++) {
            if (GPU_BACKENDS[i].available())
                return GPU_BACKENDS[i].ops();
        }
        return gdft_gpu_none_ops();
    }
    for (size_t i = 0; i < GPU_BACKEND_COUNT; i++) {
        if (GPU_BACKENDS[i].id == backend)
            return GPU_BACKENDS[i].available() ? GPU_BACKENDS[i].ops() : NULL;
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

static gdft_gpu_dev *g_default_gpu_dev = NULL;
static gdft_gpu_dev *g_auto_gpu_dev = NULL;
/* 0 = unprobed, 1 = auto-init succeeded, -1 = probed & unavailable or shutdown */
static int g_auto_gpu_state = 0;
static int g_auto_atexit_reg = 0;

static void gpu_auto_shutdown_atexit(void) {
    gpu_auto_lock();
    gdft_gpu_dev *dev = g_auto_gpu_dev;
    g_auto_gpu_dev = NULL;
    __atomic_store_n(&g_auto_gpu_state, -1, __ATOMIC_RELEASE);
    gpu_auto_unlock();
    if (dev)
        gdft_gpu_shutdown(dev);
}

static gdft_gpu_dev *gpu_auto_ensure_default_dev(void) {
    gdft_gpu_dev *d = __atomic_load_n(&g_default_gpu_dev, __ATOMIC_ACQUIRE);
    if (d)
        return d;
    if (__atomic_load_n(&g_auto_gpu_state, __ATOMIC_ACQUIRE) != 0)
        return NULL;
    gpu_auto_lock();
    d = __atomic_load_n(&g_default_gpu_dev, __ATOMIC_ACQUIRE);
    if (!d && __atomic_load_n(&g_auto_gpu_state, __ATOMIC_RELAXED) == 0) {
        gdft_gpu_dev *hw = NULL;
        if (gdft_gpu_init_hw(0, &hw) == GDFT_GPU_OK && hw) {
            g_auto_gpu_dev = hw;
            if (!g_auto_atexit_reg) {
                atexit(gpu_auto_shutdown_atexit);
                g_auto_atexit_reg = 1;
            }
            gdft_gpu_dev *expected = NULL;
            if (__atomic_compare_exchange_n(&g_default_gpu_dev, &expected, hw, 0,
                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                d = hw;
            } else {
                d = expected;
            }
            __atomic_store_n(&g_auto_gpu_state, 1, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&g_auto_gpu_state, -1, __ATOMIC_RELEASE);
        }
    }
    gpu_auto_unlock();
    return d;
}

void gdft_gpu_after_fork(void) {
    __atomic_store_n(&g_default_gpu_dev, NULL, __ATOMIC_RELEASE);
    g_auto_gpu_dev = NULL;
    __atomic_store_n(&g_auto_gpu_state, 0, __ATOMIC_RELEASE);
}

gdft_gpu_dev *gdft_gpu_default_dev(void) {
    return __atomic_load_n(&g_default_gpu_dev, __ATOMIC_ACQUIRE);
}

gdft_gpu_dev *gdft_gpu_set_default_dev(gdft_gpu_dev *dev) {
    return __atomic_exchange_n(&g_default_gpu_dev, dev, __ATOMIC_ACQ_REL);
}

void gdft_gpu_shutdown(gdft_gpu_dev *dev) {
    if (!dev)
        return;
    gpu_auto_lock();
    if (g_auto_gpu_dev == dev)
        g_auto_gpu_dev = NULL;
    gpu_auto_unlock();
    gdft_gpu_dev *expected = dev;
    (void)__atomic_compare_exchange_n(&g_default_gpu_dev, &expected, NULL, 0,
        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    gpu_ozaki_lock();
    for (int i = 0; i < GDFT_GPU_WS_SLOTS; i++) {
        if (dev->ws[i]) {
            gdft_gpu_free(dev, dev->ws[i]);
            dev->ws[i] = NULL;
        }
    }
    if (dev->ops && dev->ops->shutdown && dev->ctx)
        dev->ops->shutdown(dev->ctx);
    gpu_ozaki_unlock();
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

int gdft_gpu_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
    const gdft_gpu_buf *a, int64_t lda, const gdft_gpu_buf *b, int64_t ldb, double beta, gdft_gpu_buf *c, int64_t ldc) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    if (!dev->ops || !dev->ops->dgemm) {
        gdft_gpu_set_err(dev->err, sizeof(dev->err), "native FP64 dgemm unavailable on this backend");
        return GDFT_GPU_UNAVAILABLE;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->dgemm(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, b->handle, ldb, beta,
        c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 8ULL * ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SGEMM, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_dsyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const gdft_gpu_buf *a, int64_t lda, double beta, gdft_gpu_buf *c, int64_t ldc) {
    if (!dev || !a || !c || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    if (!dev->ops || !dev->ops->dsyrk) {
        gdft_gpu_set_err(dev->err, sizeof(dev->err), "native FP64 dsyrk unavailable on this backend");
        return GDFT_GPU_UNAVAILABLE;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->dsyrk(
        dev->ctx, uplo_lower, trans, n, k, alpha, a->handle, lda, beta, c->handle, ldc, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = (uint64_t)n * (uint64_t)n * (uint64_t)k;
    uint64_t by = 8ULL * ((uint64_t)n * (uint64_t)k + (uint64_t)n * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_SSYRK, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_dgemm_strided_batched(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const gdft_gpu_buf *a, int64_t lda, int64_t stride_a, const gdft_gpu_buf *b, int64_t ldb,
    int64_t stride_b, double beta, gdft_gpu_buf *c, int64_t ldc, int64_t stride_c, int64_t batch_count) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0 || batch_count <= 0)
        return GDFT_GPU_INVALID;
    if (!dev->ops || !dev->ops->dgemm_strided_batched) {
        gdft_gpu_set_err(dev->err, sizeof(dev->err), "native FP64 dgemm_strided_batched unavailable on this backend");
        return GDFT_GPU_UNAVAILABLE;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.blas_launches++;
    int rc = dev->ops->dgemm_strided_batched(dev->ctx, trans_a, trans_b, m, n, k, alpha, a->handle, lda, stride_a,
        b->handle, ldb, stride_b, beta, c->handle, ldc, stride_c, batch_count, dev->err, sizeof(dev->err));
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = 2ULL * (uint64_t)batch_count * (uint64_t)m * (uint64_t)n * (uint64_t)k;
    uint64_t by = 8ULL * (uint64_t)batch_count *
        ((uint64_t)m * (uint64_t)k + (uint64_t)k * (uint64_t)n + (uint64_t)m * (uint64_t)n);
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
    if (dev->ops->graph_create &&
        dev->ops->graph_create(dev->ctx, g->nodes, nnodes, &g->backend_handle, err, err_cap) == GDFT_GPU_OK) {
        g->native = 1;
    }
    *out_graph = g;
    return GDFT_GPU_OK;
}

int gdft_gpu_graph_replay(gdft_gpu_graph *graph, int n_iters, uint64_t *out_ns, char *err, size_t err_cap) {
    if (!graph || !graph->dev || n_iters <= 0)
        return GDFT_GPU_INVALID;
    const uint64_t t0 = gdft_gpu_host_ns();
    int rc = GDFT_GPU_OK;
    uint64_t gpu_ns = 0;

    if (graph->native && graph->backend_handle && graph->dev->ops->graph_replay) {
        rc = graph->dev->ops->graph_replay(graph->dev->ctx, graph->backend_handle, n_iters, &gpu_ns, err, err_cap);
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
        gpu_ns = gdft_gpu_host_ns() - t0;
    }
    if (rc == GDFT_GPU_OK) {
        graph->replays += (uint64_t)n_iters;
        if (out_ns)
            *out_ns = gpu_ns;
    }
    return rc;
}

void gdft_gpu_graph_destroy(gdft_gpu_graph *graph) {
    if (!graph)
        return;
    if (graph->native && graph->backend_handle && graph->dev && graph->dev->ops->graph_destroy)
        graph->dev->ops->graph_destroy(graph->dev->ctx, graph->backend_handle);
    free(graph->nodes);
    free(graph);
}

uint64_t gdft_gpu_graph_replays(const gdft_gpu_graph *graph) {
    return graph ? graph->replays : 0;
}

int gdft_gpu_graph_is_native(const gdft_gpu_graph *graph) {
    return graph ? graph->native : 0;
}

/* Ozaki-scheme FP64-exact matrix multiplication and symmetric rank-k update via
 * adaptive-bit FP32 GPU GEMM with row/column exponent scaling and float64 accumulation. */
#define _OZAKI_K_BLK 256
#define _OZAKI_C_ELEM_TILE 16777216LL
#define _OZAKI_MANT_BITS 54
#define _OZAKI_EXP_SAFE 480

static inline double ozaki_slice_bits(double x, double scale_up, double scale_dn) {
    return rint(x * scale_up) * scale_dn;
}

static int ozaki_slice_bits_k(int64_t kb) {
    int lgk = 0;
    while ((1LL << lgk) < kb)
        lgk++;
    int b = (24 - lgk) / 2;
    if (b > 9)
        b = 9;
    if (b < 7)
        b = 7;
    return b;
}

static int ozaki_num_slices(int b, int ns_override) {
    if (ns_override > 0)
        return ns_override;
    return (_OZAKI_MANT_BITS + b - 1) / b;
}

/* Split logical (rows x kb) matrix into `ns` contiguous (rows x kb) FP32 slices with per-row
 * power-of-two normalization into [-1, 1]. When `row_major` is 1, logical (i, l) is src[i*ld + l];
 * when 0, logical (i, l) is src[l*ld + i]. */
static int ozaki_split_rows(const double *restrict src, int64_t rows, int64_t kb, int64_t ld,
    int row_major, int ns, int bits, int *restrict exps, double *restrict scales, float *restrict dst_slices) {
    const size_t plane = (size_t)rows * (size_t)kb;
    double up_tab[16], dn_tab[16];
    for (int s = 0; s < ns && s < 16; s++) {
        const int sh = (s + 1) * bits;
        up_tab[s] = ldexp(1.0, sh);
        dn_tab[s] = ldexp(1.0, -sh);
    }
    int all_normal = 1;
#pragma omp parallel for schedule(static) reduction(&:all_normal)
    for (int64_t i = 0; i < rows; i++) {
        double rem[_OZAKI_K_BLK];
        double maxv = 0.0;
        if (row_major) {
            const double *row = src + i * ld;
            for (int64_t l = 0; l < kb; l++) {
                const double v = row[l];
                rem[l] = v;
                const double av = fabs(v);
                if (av > maxv)
                    maxv = av;
            }
        } else {
            for (int64_t l = 0; l < kb; l++) {
                const double v = src[l * ld + i];
                rem[l] = v;
                const double av = fabs(v);
                if (av > maxv)
                    maxv = av;
            }
        }
        int e = 0;
        if (maxv > 0.0) {
            (void)frexp(maxv, &e);
            const double inv = ldexp(1.0, -e);
            for (int64_t l = 0; l < kb; l++)
                rem[l] *= inv;
        }
        exps[i] = e;
        if (e <= -_OZAKI_EXP_SAFE || e >= _OZAKI_EXP_SAFE) {
            all_normal = 0;
            scales[i] = 0.0;
        } else {
            scales[i] = (maxv > 0.0) ? ldexp(1.0, e) : 0.0;
        }
        for (int s = 0; s < ns; s++) {
            float *dst = dst_slices + (size_t)s * plane + (size_t)i * (size_t)kb;
            if (maxv == 0.0) {
                memset(dst, 0, (size_t)kb * sizeof(float));
                continue;
            }
            const double up = up_tab[s], dn = dn_tab[s];
            for (int64_t l = 0; l < kb; l++) {
                const double hi = ozaki_slice_bits(rem[l], up, dn);
                dst[l] = (float)hi;
                rem[l] -= (double)dst[l];
            }
        }
    }
    return all_normal;
}

static int ozaki_dgemm_core(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *restrict a, int64_t lda, const double *restrict b, int64_t ldb,
    double beta, double *restrict c, int64_t ldc, int ns_override, int *out_calls) {
    if (!dev || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    const int64_t min_lda = trans_a ? m : k;
    const int64_t min_ldb = trans_b ? k : n;
    if (lda < min_lda || ldb < min_ldb || ldc < n)
        return GDFT_GPU_INVALID;

    if (dev->ops && dev->ops->ozaki_dgemm && dev->info.unified_memory)
        return dev->ops->ozaki_dgemm(dev, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            ns_override, out_calls);
    /* Native FP64 hardware path (CUDA cuBLAS / ROCm rocBLAS) via persistent workspace slots. */
    if ((dev->info.backend == GDFT_GPU_BACKEND_CUDA || dev->info.backend == GDFT_GPU_BACKEND_HIP) &&
        dev->ops && dev->ops->dgemm) {
        const int64_t a_rows = trans_a ? k : m, a_cols = trans_a ? m : k;
        const int64_t b_rows = trans_b ? n : k, b_cols = trans_b ? k : n;
        const size_t ba = (size_t)a_rows * (size_t)a_cols * sizeof(double);
        const size_t bb = (size_t)b_rows * (size_t)b_cols * sizeof(double);
        const size_t bc = (size_t)m * (size_t)n * sizeof(double);
        gdft_gpu_buf *gA = NULL, *gB = NULL, *gC = NULL;
        int rc = gdft_gpu_ensure_ws(dev, 0, ba, &gA);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 1, bb, &gB);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 2, bc, &gC);
        if (rc != GDFT_GPU_OK)
            return rc;
        const gdft_mark mark = gdft_arena_mark();
        const double *pa = a, *pb = b;
        double *pc = c;
        if (lda != a_cols) {
            double *tmp = (double *)gdft_take(ba);
            if (!tmp) { gdft_arena_free(mark); return GDFT_GPU_OOM; }
            for (int64_t i = 0; i < a_rows; i++)
                memcpy(tmp + i * a_cols, a + i * lda, (size_t)a_cols * sizeof(double));
            pa = tmp;
        }
        if (ldb != b_cols) {
            double *tmp = (double *)gdft_take(bb);
            if (!tmp) { gdft_arena_free(mark); return GDFT_GPU_OOM; }
            for (int64_t i = 0; i < b_rows; i++)
                memcpy(tmp + i * b_cols, b + i * ldb, (size_t)b_cols * sizeof(double));
            pb = tmp;
        }
        if (ldc != n) {
            pc = (double *)gdft_take(bc);
            if (!pc) { gdft_arena_free(mark); return GDFT_GPU_OOM; }
            if (beta != 0.0) {
                for (int64_t i = 0; i < m; i++)
                    memcpy(pc + i * n, c + i * ldc, (size_t)n * sizeof(double));
            }
        }
        rc = gdft_gpu_upload(dev, gA, pa, ba);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_upload(dev, gB, pb, bb);
        if (rc == GDFT_GPU_OK && beta != 0.0)
            rc = gdft_gpu_upload(dev, gC, pc, bc);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_dgemm(dev, trans_a, trans_b, m, n, k, alpha, gA, a_cols, gB, b_cols, beta, gC, n);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_download(dev, pc, gC, bc);
        if (rc == GDFT_GPU_OK && ldc != n) {
            for (int64_t i = 0; i < m; i++)
                memcpy(c + i * ldc, pc + i * n, (size_t)n * sizeof(double));
        }
        gdft_arena_free(mark);
        if (rc == GDFT_GPU_OK && out_calls)
            *out_calls = 1;
        return rc;
    }

    const int64_t kb_max = k < _OZAKI_K_BLK ? k : _OZAKI_K_BLK;
    const int b_max = ozaki_slice_bits_k(kb_max);
    const int ns_max = ozaki_num_slices(b_max, ns_override);
    const int np_max = ns_max * (ns_max + 1) / 2;
    int64_t m_blk = _OZAKI_C_ELEM_TILE / ((int64_t)np_max * n);
    if (m_blk < 1) m_blk = 1;
    if (m_blk >= 16) m_blk &= ~(int64_t)15;
    if (m_blk > m) m_blk = m;
    const size_t bytesA_max = (size_t)ns_max * (size_t)m_blk * (size_t)kb_max * sizeof(float);
    const size_t bytesB_max = (size_t)ns_max * (size_t)n * (size_t)kb_max * sizeof(float);
    const size_t bytesC_max = (size_t)np_max * (size_t)m_blk * (size_t)n * sizeof(float);

    gdft_gpu_buf *gA = NULL, *gB = NULL, *gC = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 0, bytesA_max, &gA);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 1, bytesB_max, &gB);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 2, bytesC_max, &gC);
    if (rc != GDFT_GPU_OK)
        return rc;

    const gdft_mark mark = gdft_arena_mark();
    int *ea = (int *)gdft_take((size_t)m_blk * sizeof(int));
    int *eb = (int *)gdft_take((size_t)n * sizeof(int));
    double *sa = (double *)gdft_take((size_t)m_blk * sizeof(double));
    double *sb = (double *)gdft_take((size_t)n * sizeof(double));
    const int direct = dev->info.unified_memory && gA->host_ptr && gB->host_ptr && gC->host_ptr;
    float *hA = direct ? NULL : (float *)gdft_take(bytesA_max);
    float *hB = direct ? NULL : (float *)gdft_take(bytesB_max);
    float *hC = direct ? NULL : (float *)gdft_take(bytesC_max);

    if (!ea || !eb || !sa || !sb || (!direct && (!hA || !hB || !hC))) {
        gdft_arena_free(mark);
        return GDFT_GPU_OOM;
    }

    int total_pairs = 0;
    for (int64_t k0 = 0; k0 < k && rc == GDFT_GPU_OK; k0 += _OZAKI_K_BLK) {
        const int64_t kb = (k - k0 < _OZAKI_K_BLK) ? (k - k0) : _OZAKI_K_BLK;
        const int bits = ozaki_slice_bits_k(kb);
        const int ns = ozaki_num_slices(bits, ns_override);
        const int n_pairs = ns * (ns + 1) / 2;
        const size_t nB = (size_t)n * (size_t)kb;
        const size_t bytesB = (size_t)ns * nB * sizeof(float);
        const double *ak_base = trans_a ? (a + k0 * lda) : (a + k0);
        const double *bk = trans_b ? (b + k0) : (b + k0 * ldb);

        if (direct && k0 == 0)
            rc = gdft_gpu_sync(dev);
        if (rc != GDFT_GPU_OK)
            break;

        float *dstB = direct ? (float *)gB->host_ptr : hB;
        const int norm_b = ozaki_split_rows(bk, n, kb, ldb, trans_b, ns, bits, eb, sb, dstB);
        if (!direct)
            rc = gdft_gpu_upload(dev, gB, hB, bytesB);

        const int first_blk = (k0 == 0);
        for (int64_t m0 = 0; m0 < m && rc == GDFT_GPU_OK; m0 += m_blk) {
            const int64_t mb = (m - m0 < m_blk) ? (m - m0) : m_blk;
            const size_t nA = (size_t)mb * (size_t)kb;
            const size_t nC = (size_t)mb * (size_t)n;
            const size_t bytesA = (size_t)ns * nA * sizeof(float);
            const size_t bytesC = (size_t)n_pairs * nC * sizeof(float);
            const double *ak = trans_a ? (ak_base + m0) : (ak_base + m0 * lda);

            float *dstA = direct ? (float *)gA->host_ptr : hA;
            const int norm_a = ozaki_split_rows(ak, mb, kb, lda, !trans_a, ns, bits, ea, sa, dstA);
            const int all_normal = norm_a && norm_b;
            if (!direct)
                rc = gdft_gpu_upload(dev, gA, hA, bytesA);

            size_t pair_off = 0;
            for (int p = 0; p < ns && rc == GDFT_GPU_OK; p++) {
                const int cnt = ns - p;
                const size_t offA = (size_t)p * nA * sizeof(float);
                const size_t offC = pair_off * nC * sizeof(float);
                rc = gdft_gpu_sgemm_offset(dev, 0, 1, mb, (int64_t)cnt * n, kb, 1.0f,
                    gA, offA, kb, gB, 0, kb, 0.0f, gC, offC, (int64_t)cnt * n);
                pair_off += (size_t)cnt;
            }
            if (rc != GDFT_GPU_OK)
                break;

            const float *c_all = NULL;
            if (direct) {
                rc = gdft_gpu_sync(dev);
                c_all = (const float *)gC->host_ptr;
            } else {
                rc = gdft_gpu_download(dev, hC, gC, bytesC);
                c_all = hC;
            }
            if (rc != GDFT_GPU_OK)
                break;

            const int64_t jtile = 64;
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < mb; i++) {
                double *ci = c + (m0 + i) * ldc;
                const double sai = alpha * sa[i];
                const int eai = ea[i];
                if (all_normal && sai == 0.0) {
                    if (first_blk) {
                        if (beta == 0.0) {
                            memset(ci, 0, (size_t)n * sizeof(double));
                        } else if (beta != 1.0) {
                            for (int64_t j = 0; j < n; j++)
                                ci[j] *= beta;
                        }
                    }
                    continue;
                }
                for (int64_t j0 = 0; j0 < n; j0 += jtile) {
                    const int64_t dj = (j0 + jtile < n) ? jtile : (n - j0);
                    double acc[64];
                    memset(acc, 0, (size_t)dj * sizeof(double));
                    size_t poff = 0;
                    for (int p = 0; p < ns; p++) {
                        const int cnt = ns - p;
                        const int64_t row_stride = (int64_t)cnt * n;
                        const float *cp_row = c_all + poff * nC + (size_t)i * (size_t)row_stride + (size_t)j0;
                        for (int q = 0; q < cnt; q++) {
                            const float *cpq = cp_row + (size_t)q * (size_t)n;
                            for (int64_t jj = 0; jj < dj; jj++)
                                acc[jj] += (double)cpq[jj];
                        }
                        poff += (size_t)cnt;
                    }
                    if (all_normal) {
                        const double *sbj = sb + j0;
                        if (first_blk && beta == 0.0) {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] = (sai * sbj[jj]) * acc[jj];
                        } else if (first_blk && beta != 1.0) {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] = beta * ci[j0 + jj] + (sai * sbj[jj]) * acc[jj];
                        } else {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] += (sai * sbj[jj]) * acc[jj];
                        }
                    } else {
                        const int *ebj = eb + j0;
                        if (first_blk && beta == 0.0) {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] = alpha * ldexp(acc[jj], eai + ebj[jj]);
                        } else if (first_blk && beta != 1.0) {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] = beta * ci[j0 + jj] + alpha * ldexp(acc[jj], eai + ebj[jj]);
                        } else {
                            for (int64_t jj = 0; jj < dj; jj++)
                                ci[j0 + jj] += alpha * ldexp(acc[jj], eai + ebj[jj]);
                        }
                    }
                }
            }
            total_pairs += n_pairs;
        }
    }

    gdft_arena_free(mark);
    if (rc == GDFT_GPU_OK && out_calls)
        *out_calls = total_pairs;
    return rc;
}

int gdft_gpu_ozaki_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc, int *out_calls) {
    gpu_ozaki_lock();
    const int rc = ozaki_dgemm_core(dev, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 0, out_calls);
    gpu_ozaki_unlock();
    return rc;
}

#define _GPU_AUTO_MIN_DIM_CUDA 128LL
#define _GPU_AUTO_MIN_WORK_CUDA 16777216.0
#define _GPU_AUTO_MIN_DIM_METAL 256LL
#define _GPU_AUTO_MIN_WORK_METAL 134217728.0
#define _GPU_OFFLOAD_MIN_WORK_METAL 4294967296.0

static int gpu_shape_worth_auto_init(int64_t m, int64_t n, int64_t k) {
    if (m <= 0 || n <= 0 || k <= 0)
        return 0;
#if defined(GDFT_GPU_CUDA) || defined(GDFT_GPU_HIP) || (defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL)))
    const double work = (double)m * (double)n * (double)k;
#if defined(GDFT_GPU_CUDA) || defined(GDFT_GPU_HIP)
    if (m >= _GPU_AUTO_MIN_DIM_CUDA && n >= _GPU_AUTO_MIN_DIM_CUDA && k >= _GPU_AUTO_MIN_DIM_CUDA &&
        work >= _GPU_AUTO_MIN_WORK_CUDA)
        return 1;
#endif
#if defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL))
    if (m >= _GPU_AUTO_MIN_DIM_METAL && n >= _GPU_AUTO_MIN_DIM_METAL && k >= _GPU_AUTO_MIN_DIM_METAL &&
        work >= _GPU_AUTO_MIN_WORK_METAL)
        return 1;
#endif
#endif
    return 0;
}

static int gpu_ozaki_worth_offload(const gdft_gpu_dev *dev, int64_t m, int64_t n, int64_t k) {
    if (!dev || m <= 0 || n <= 0 || k <= 0)
        return 0;
    const double work = (double)m * (double)n * (double)k;
    if (dev->info.backend == GDFT_GPU_BACKEND_CUDA || dev->info.backend == GDFT_GPU_BACKEND_HIP)
        return (m >= _GPU_AUTO_MIN_DIM_CUDA && n >= _GPU_AUTO_MIN_DIM_CUDA && k >= _GPU_AUTO_MIN_DIM_CUDA &&
            work >= _GPU_AUTO_MIN_WORK_CUDA);
#if defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL))
    if (dev->info.backend == GDFT_GPU_BACKEND_METAL)
        return (m >= _GPU_AUTO_MIN_DIM_METAL && n >= _GPU_AUTO_MIN_DIM_METAL && k >= _GPU_AUTO_MIN_DIM_METAL &&
            work >= _GPU_OFFLOAD_MIN_WORK_METAL);
#endif
    return 0;
}

int gdft_gpu_ozaki_dgemm_try(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc, int *out_calls) {
    gdft_gpu_dev *d = dev;
    if (!d) {
        if (!gpu_shape_worth_auto_init(m, n, k))
            return GDFT_GPU_UNAVAILABLE;
        d = gpu_auto_ensure_default_dev();
    }
    if (!d || !gpu_ozaki_worth_offload(d, m, n, k))
        return GDFT_GPU_UNAVAILABLE;
    if (!gpu_ozaki_trylock())
        return GDFT_GPU_UNAVAILABLE;
    if (!dev && d != gdft_gpu_default_dev()) {
        gpu_ozaki_unlock();
        return GDFT_GPU_UNAVAILABLE;
    }
    const int rc = ozaki_dgemm_core(d, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 0, out_calls);
    gpu_ozaki_unlock();
    return rc;
}

static int ozaki_dsyrk_core(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls) {
    if (!dev || !a || !c || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    const int64_t min_lda = trans ? n : k;
    if (lda < min_lda || ldc < n)
        return GDFT_GPU_INVALID;

    if (dev->ops && dev->ops->ozaki_dsyrk && dev->info.unified_memory)
        return dev->ops->ozaki_dsyrk(dev, uplo_lower, trans, n, k, alpha, a, lda, beta, c, ldc, out_calls);
    /* Native FP64 hardware path (CUDA cuBLAS / ROCm rocBLAS) via persistent workspace slots. */
    if ((dev->info.backend == GDFT_GPU_BACKEND_CUDA || dev->info.backend == GDFT_GPU_BACKEND_HIP) &&
        dev->ops && dev->ops->dsyrk) {
        const int64_t a_rows = trans ? k : n, a_cols = trans ? n : k;
        const size_t ba = (size_t)a_rows * (size_t)a_cols * sizeof(double);
        const size_t bc = (size_t)n * (size_t)n * sizeof(double);
        gdft_gpu_buf *gA = NULL, *gC = NULL;
        int rc = gdft_gpu_ensure_ws(dev, 0, ba, &gA);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 2, bc, &gC);
        if (rc != GDFT_GPU_OK)
            return rc;
        const gdft_mark mark = gdft_arena_mark();
        const double *pa = a;
        double *pc = c;
        if (lda != a_cols) {
            double *tmp = (double *)gdft_take(ba);
            if (!tmp) { gdft_arena_free(mark); return GDFT_GPU_OOM; }
            for (int64_t i = 0; i < a_rows; i++)
                memcpy(tmp + i * a_cols, a + i * lda, (size_t)a_cols * sizeof(double));
            pa = tmp;
        }
        if (ldc != n) {
            pc = (double *)gdft_take(bc);
            if (!pc) { gdft_arena_free(mark); return GDFT_GPU_OOM; }
            if (beta != 0.0) {
                for (int64_t i = 0; i < n; i++)
                    memcpy(pc + i * n, c + i * ldc, (size_t)n * sizeof(double));
            }
        }
        rc = gdft_gpu_upload(dev, gA, pa, ba);
        if (rc == GDFT_GPU_OK && beta != 0.0)
            rc = gdft_gpu_upload(dev, gC, pc, bc);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_dsyrk(dev, uplo_lower, trans, n, k, alpha, gA, a_cols, beta, gC, n);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_download(dev, pc, gC, bc);
        if (rc == GDFT_GPU_OK && ldc != n) {
            for (int64_t i = 0; i < n; i++) {
                int64_t j0 = uplo_lower ? 0 : i;
                int64_t j1 = uplo_lower ? (i + 1) : n;
                memcpy(c + i * ldc + j0, pc + i * n + j0, (size_t)(j1 - j0) * sizeof(double));
            }
        }
        gdft_arena_free(mark);
        if (rc == GDFT_GPU_OK && out_calls)
            *out_calls = 1;
        return rc;
    }

    const int64_t kb_max = k < _OZAKI_K_BLK ? k : _OZAKI_K_BLK;
    const int b_max = ozaki_slice_bits_k(kb_max);
    const int ns_max = ozaki_num_slices(b_max, 0);
    const int n_half_max = (ns_max + 1) / 2;
    int np_sym_max = 0;
    for (int p = 0; p < n_half_max; p++)
        np_sym_max += (ns_max - 2 * p);

    const size_t bytesA_max = (size_t)ns_max * (size_t)n * (size_t)kb_max * sizeof(float);
    const size_t bytesC_max = (size_t)np_sym_max * (size_t)n * (size_t)n * sizeof(float);

    gdft_gpu_buf *gA = NULL, *gC = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 0, bytesA_max, &gA);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 2, bytesC_max, &gC);
    if (rc != GDFT_GPU_OK)
        return rc;

    const gdft_mark mark = gdft_arena_mark();
    int *ea = (int *)gdft_take((size_t)n * sizeof(int));
    double *sa = (double *)gdft_take((size_t)n * sizeof(double));
    const int direct = dev->info.unified_memory && gA->host_ptr && gC->host_ptr;
    float *hA = direct ? NULL : (float *)gdft_take(bytesA_max);
    float *hC = direct ? NULL : (float *)gdft_take(bytesC_max);
    if (!ea || !sa || (!direct && (!hA || !hC))) {
        gdft_arena_free(mark);
        return GDFT_GPU_OOM;
    }

    int total_pairs = 0;
    for (int64_t k0 = 0; k0 < k && rc == GDFT_GPU_OK; k0 += _OZAKI_K_BLK) {
        const int64_t kb = (k - k0 < _OZAKI_K_BLK) ? (k - k0) : _OZAKI_K_BLK;
        const int bits = ozaki_slice_bits_k(kb);
        const int ns = ozaki_num_slices(bits, 0);
        const int n_half = (ns + 1) / 2;
        int np_sym = 0;
        for (int p = 0; p < n_half; p++)
            np_sym += (ns - 2 * p);
        const size_t nA = (size_t)n * (size_t)kb;
        const size_t nC = (size_t)n * (size_t)n;
        const size_t bytesA = (size_t)ns * nA * sizeof(float);
        const size_t bytesC = (size_t)np_sym * nC * sizeof(float);
        const double *ak = trans ? (a + k0 * lda) : (a + k0);

        if (direct && k0 == 0)
            rc = gdft_gpu_sync(dev);
        if (rc != GDFT_GPU_OK)
            break;

        float *dstA = direct ? (float *)gA->host_ptr : hA;
        const int all_normal = ozaki_split_rows(ak, n, kb, lda, !trans, ns, bits, ea, sa, dstA);

        if (!direct)
            rc = gdft_gpu_upload(dev, gA, hA, bytesA);

        size_t pair_off = 0;
        for (int p = 0; p < n_half && rc == GDFT_GPU_OK; p++) {
            const int cnt = ns - 2 * p;
            const size_t offA = (size_t)p * nA * sizeof(float);
            const size_t offC = pair_off * nC * sizeof(float);
            rc = gdft_gpu_sgemm_offset(dev, 0, 1, n, (int64_t)cnt * n, kb, 1.0f,
                gA, offA, kb, gA, offA, kb, 0.0f, gC, offC, (int64_t)cnt * n);
            pair_off += (size_t)cnt;
        }
        if (rc != GDFT_GPU_OK)
            break;

        const float *c_all = NULL;
        if (direct) {
            rc = gdft_gpu_sync(dev);
            c_all = (const float *)gC->host_ptr;
        } else {
            rc = gdft_gpu_download(dev, hC, gC, bytesC);
            c_all = hC;
        }
        if (rc != GDFT_GPU_OK)
            break;

        const int first_blk = (k0 == 0);
        const int64_t tile = 32;
        const int64_t nb = (n + tile - 1) / tile;
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t bi = 0; bi < nb; bi++) {
            const int64_t i0 = bi * tile;
            const int64_t i1 = (i0 + tile < n) ? (i0 + tile) : n;
            const int64_t bj0 = uplo_lower ? 0 : bi;
            const int64_t bj1 = uplo_lower ? (bi + 1) : nb;
            for (int64_t bj = bj0; bj < bj1; bj++) {
                const int64_t j0 = bj * tile;
                const int64_t j1 = (j0 + tile < n) ? (j0 + tile) : n;
                const int64_t di = i1 - i0, dj = j1 - j0;
                double tbuf[32 * 32];
                memset(tbuf, 0, (size_t)(di * dj) * sizeof(double));
                size_t poff = 0;
                for (int p = 0; p < n_half; p++) {
                    const int cnt = ns - 2 * p;
                    const int64_t row_stride = (int64_t)cnt * n;
                    const float *cp_base = c_all + poff * nC;
                    /* Diagonal slice (rq = 0): contiguous in j */
                    for (int64_t ii = 0; ii < di; ii++) {
                        const float *src = cp_base + (size_t)(i0 + ii) * (size_t)row_stride + (size_t)j0;
                        double *dst = tbuf + ii * dj;
                        for (int64_t jj = 0; jj < dj; jj++)
                            dst[jj] += (double)src[jj];
                    }
                    /* Off-diagonal slices (rq >= 1): C_pq[i, j] + C_pq[j, i] */
                    for (int rq = 1; rq < cnt; rq++) {
                        const size_t qoff = (size_t)rq * (size_t)n;
                        for (int64_t ii = 0; ii < di; ii++) {
                            const float *src = cp_base + (size_t)(i0 + ii) * (size_t)row_stride + qoff + (size_t)j0;
                            double *dst = tbuf + ii * dj;
                            for (int64_t jj = 0; jj < dj; jj++)
                                dst[jj] += (double)src[jj];
                        }
                        for (int64_t jj = 0; jj < dj; jj++) {
                            const float *src = cp_base + (size_t)(j0 + jj) * (size_t)row_stride + qoff + (size_t)i0;
                            for (int64_t ii = 0; ii < di; ii++)
                                tbuf[ii * dj + jj] += (double)src[ii];
                        }
                    }
                    poff += (size_t)cnt;
                }
                for (int64_t ii = 0; ii < di; ii++) {
                    const int64_t i = i0 + ii;
                    double *ci = c + i * ldc;
                    const double sai = alpha * sa[i];
                    const int eai = ea[i];
                    const int64_t jj_lo = uplo_lower ? 0 : ((i > j0) ? (i - j0) : 0);
                    const int64_t jj_hi = uplo_lower ? ((i - j0 + 1 < dj) ? (i - j0 + 1) : dj) : dj;
                    for (int64_t jj = jj_lo; jj < jj_hi; jj++) {
                        const int64_t j = j0 + jj;
                        double prev = first_blk ? ((beta == 0.0) ? 0.0 : beta * ci[j]) : ci[j];
                        const double term = all_normal ? (sai * sa[j]) * tbuf[ii * dj + jj]
                                                       : alpha * ldexp(tbuf[ii * dj + jj], eai + ea[j]);
                        ci[j] = prev + term;
                    }
                }
            }
        }
        total_pairs += np_sym;
    }

    gdft_arena_free(mark);
    if (rc == GDFT_GPU_OK && out_calls)
        *out_calls = total_pairs;
    return rc;
}

int gdft_gpu_dsyrk_ozaki(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls) {
    gpu_ozaki_lock();
    const int rc = ozaki_dsyrk_core(dev, uplo_lower, trans, n, k, alpha, a, lda, beta, c, ldc, out_calls);
    gpu_ozaki_unlock();
    return rc;
}

int gdft_gpu_dsyrk_ozaki_try(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls) {
    gdft_gpu_dev *d = dev;
    if (!d) {
        if (!gpu_shape_worth_auto_init(n, n, k))
            return GDFT_GPU_UNAVAILABLE;
        d = gpu_auto_ensure_default_dev();
    }
    if (!d || !gpu_ozaki_worth_offload(d, n, n, k))
        return GDFT_GPU_UNAVAILABLE;
    if (!gpu_ozaki_trylock())
        return GDFT_GPU_UNAVAILABLE;
    if (!dev && d != gdft_gpu_default_dev()) {
        gpu_ozaki_unlock();
        return GDFT_GPU_UNAVAILABLE;
    }
    const int rc = ozaki_dsyrk_core(d, uplo_lower, trans, n, k, alpha, a, lda, beta, c, ldc, out_calls);
    gpu_ozaki_unlock();
    return rc;
}

int gdft_gpu_dgemm_ozaki(gdft_gpu_dev *dev, const gdft_blas *blas, int64_t m, int64_t n, int64_t k,
    const double *restrict A, const double *restrict B, double *restrict C,
    double tol, int max_ref_iters, int *iters_out) {
    if (!A || !B || !C || m <= 0 || n <= 0 || k <= 0)
        return -1;
    (void)tol;
    if (!dev) {
        if (!blas)
            return -1;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, A, k, B, n, 0.0, C, n);
        if (iters_out)
            *iters_out = 1;
        return 0;
    }
    const int ns_override = (max_ref_iters >= 2) ? 0 : 4;
    int calls = 0;
    const int rc = ozaki_dgemm_core(dev, 0, 0, m, n, k, 1.0, A, k, B, n, 0.0, C, n, ns_override, &calls);
    if (rc != GDFT_GPU_OK) {
        if (blas) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, A, k, B, n, 0.0, C, n);
            if (iters_out)
                *iters_out = 1;
            return 0;
        }
        return -1;
    }
    if (iters_out)
        *iters_out = calls;
    return 0;
}
