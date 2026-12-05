/* Browser WASM session driver for Gaussian/gdft with valid-point pause/resume and live callbacks. */
#include "g16.h"
#include "gdft/gdft_gpu.h"
#include "gjf.h"
#include <math.h>

#include <pthread.h>

static pthread_mutex_t g_wgpu_blas_mtx = PTHREAD_MUTEX_INITIALIZER;
static gdft_gpu_dev *g_wgpu_blas_dev = NULL;
static pthread_t g_wgpu_owner_tid;
static gdft_gpu_buf *g_wbuf[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static float *g_host_a_hi = NULL, *g_host_a_lo = NULL;
static float *g_host_b_hi = NULL, *g_host_b_lo = NULL;
static float *g_host_c_hi = NULL, *g_host_c_lo = NULL;
static size_t g_cap_a = 0, g_cap_b = 0, g_cap_c = 0;

static void gdft_webgpu_set_active_dev(gdft_gpu_dev *dev) {
    pthread_mutex_lock(&g_wgpu_blas_mtx);
    if (g_wgpu_blas_dev) {
        for (int i = 0; i < 6; i++) {
            if (g_wbuf[i]) {
                gdft_gpu_free(g_wgpu_blas_dev, g_wbuf[i]);
                g_wbuf[i] = NULL;
            }
        }
    }
    g_wgpu_blas_dev = dev;
    if (dev) g_wgpu_owner_tid = pthread_self();
    if (!dev) {
        free(g_host_a_hi); g_host_a_hi = NULL;
        free(g_host_a_lo); g_host_a_lo = NULL;
        free(g_host_b_hi); g_host_b_hi = NULL;
        free(g_host_b_lo); g_host_b_lo = NULL;
        free(g_host_c_hi); g_host_c_hi = NULL;
        free(g_host_c_lo); g_host_c_lo = NULL;
        g_cap_a = g_cap_b = g_cap_c = 0;
    }
    pthread_mutex_unlock(&g_wgpu_blas_mtx);
}

static int ensure_host_pair(float **hi, float **lo, size_t *cap, size_t need) {
    if (*cap >= need) return 1;
    float *nh = (float *)realloc(*hi, need * sizeof(float));
    if (!nh) return 0;
    *hi = nh;
    float *nl = (float *)realloc(*lo, need * sizeof(float));
    if (!nl) return 0;
    *lo = nl;
    *cap = need;
    return 1;
}

static int ensure_wbuf(gdft_gpu_dev *dev, int idx, size_t bytes) {
    if (g_wbuf[idx] && gdft_gpu_buf_bytes(g_wbuf[idx]) >= bytes) return 1;
    if (g_wbuf[idx]) {
        gdft_gpu_free(dev, g_wbuf[idx]);
        g_wbuf[idx] = NULL;
    }
    return gdft_gpu_alloc(dev, bytes, &g_wbuf[idx]) == GDFT_GPU_OK;
}

int gdft_webgpu_dgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (!g_wgpu_blas_dev || !pthread_equal(pthread_self(), g_wgpu_owner_tid) || m < 48 || n < 48 || k < 48)
        return 0;
    if (2.0 * (double)m * (double)n * (double)k < 1.5e6)
        return 0;
    size_t na = (size_t)m * (size_t)k;
    size_t nb = (size_t)k * (size_t)n;
    size_t nc = (size_t)m * (size_t)n;
    gdft_gpu_info info;
    if (gdft_gpu_get_info(g_wgpu_blas_dev, &info) != GDFT_GPU_OK)
        return 0;
    size_t max_bytes = (size_t)info.max_buffer_bytes;
    if (na * sizeof(float) > max_bytes || nb * sizeof(float) > max_bytes || nc * sizeof(float) > max_bytes)
        return 0;

    pthread_mutex_lock(&g_wgpu_blas_mtx);
    gdft_gpu_dev *dev = g_wgpu_blas_dev;
    if (!dev || !ensure_host_pair(&g_host_a_hi, &g_host_a_lo, &g_cap_a, na) ||
        !ensure_host_pair(&g_host_b_hi, &g_host_b_lo, &g_cap_b, nb) ||
        !ensure_host_pair(&g_host_c_hi, &g_host_c_lo, &g_cap_c, nc)) {
        pthread_mutex_unlock(&g_wgpu_blas_mtx);
        return 0;
    }
    if (!ta) {
        for (int64_t i = 0; i < m; i++) {
            const double *src = a + i * lda;
            float *dh = g_host_a_hi + i * k, *dl = g_host_a_lo + i * k;
            for (int64_t p = 0; p < k; p++) {
                double v = src[p]; float h = (float)v;
                dh[p] = h; dl[p] = (float)(v - (double)h);
            }
        }
    } else {
        for (int64_t i = 0; i < m; i++) {
            float *dh = g_host_a_hi + i * k, *dl = g_host_a_lo + i * k;
            for (int64_t p = 0; p < k; p++) {
                double v = a[p * lda + i]; float h = (float)v;
                dh[p] = h; dl[p] = (float)(v - (double)h);
            }
        }
    }
    if (!tb) {
        for (int64_t p = 0; p < k; p++) {
            const double *src = b + p * ldb;
            float *dh = g_host_b_hi + p * n, *dl = g_host_b_lo + p * n;
            for (int64_t j = 0; j < n; j++) {
                double v = src[j]; float h = (float)v;
                dh[j] = h; dl[j] = (float)(v - (double)h);
            }
        }
    } else {
        for (int64_t p = 0; p < k; p++) {
            float *dh = g_host_b_hi + p * n, *dl = g_host_b_lo + p * n;
            for (int64_t j = 0; j < n; j++) {
                double v = b[j * ldb + p]; float h = (float)v;
                dh[j] = h; dl[j] = (float)(v - (double)h);
            }
        }
    }
    int ok = ensure_wbuf(dev, 0, na * 4) && ensure_wbuf(dev, 1, na * 4) &&
             ensure_wbuf(dev, 2, nb * 4) && ensure_wbuf(dev, 3, nb * 4) &&
             ensure_wbuf(dev, 4, nc * 4) && ensure_wbuf(dev, 5, nc * 4);
    if (ok) {
        ok = (gdft_gpu_upload(dev, g_wbuf[0], g_host_a_hi, na * 4) == GDFT_GPU_OK &&
              gdft_gpu_upload(dev, g_wbuf[1], g_host_a_lo, na * 4) == GDFT_GPU_OK &&
              gdft_gpu_upload(dev, g_wbuf[2], g_host_b_hi, nb * 4) == GDFT_GPU_OK &&
              gdft_gpu_upload(dev, g_wbuf[3], g_host_b_lo, nb * 4) == GDFT_GPU_OK &&
              gdft_gpu_sgemm(dev, 0, 0, m, n, k, 1.0f, g_wbuf[0], k, g_wbuf[2], n, 0.0f, g_wbuf[4], n) == GDFT_GPU_OK &&
              gdft_gpu_sgemm(dev, 0, 0, m, n, k, 1.0f, g_wbuf[0], k, g_wbuf[3], n, 0.0f, g_wbuf[5], n) == GDFT_GPU_OK &&
              gdft_gpu_sgemm(dev, 0, 0, m, n, k, 1.0f, g_wbuf[1], k, g_wbuf[2], n, 1.0f, g_wbuf[5], n) == GDFT_GPU_OK &&
              gdft_gpu_download(dev, g_host_c_hi, g_wbuf[4], nc * 4) == GDFT_GPU_OK &&
              gdft_gpu_download(dev, g_host_c_lo, g_wbuf[5], nc * 4) == GDFT_GPU_OK);
    }
    if (ok) {
        for (int64_t i = 0; i < m; i++) {
            double *dst = c + i * ldc;
            const float *ch = g_host_c_hi + i * n, *cl = g_host_c_lo + i * n;
            if (beta == 0.0) {
                for (int64_t j = 0; j < n; j++) dst[j] = alpha * ((double)ch[j] + (double)cl[j]);
            } else {
                for (int64_t j = 0; j < n; j++) dst[j] = beta * dst[j] + alpha * ((double)ch[j] + (double)cl[j]);
            }
        }
    }
    pthread_mutex_unlock(&g_wgpu_blas_mtx);
    return ok ? 1 : 0;
}
#include <emscripten.h>
#include <emscripten/heap.h>
#include <emscripten/threading.h>
#include <malloc.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* stage is an int code: a C string pointer would arrive as BigInt under MEMORY64, which this Emscripten glue cannot decode */
EM_JS(void, rw_on_stage_js, (int stage, int step, int work), {
    if (Module.onProgress)
        Module.onProgress({ stage : stage ? "freq" : "step", step, work });
});

typedef struct {
    char *text;
    const char *cur;
    gjf_job job;
    int has_job;
    int nsteps;
    int opt_substep;
    int want_freq;
    int pending_freq;
    char last_chk[G16_PATH];
} rw_session;

EM_JS(void, rw_on_device_js, (int is_gpu, uintptr_t name_ptr), {
    if (Module.onDevice) {
        let name = "";
        if (name_ptr) {
            const p = Number(name_ptr);
            let e = p;
            while (HEAPU8[e] !== 0) e++;
            name = new TextDecoder().decode(HEAPU8.slice(p, e));
        }
        Module.onDevice({ device: is_gpu ? "gpu" : "cpu", name });
    }
});

static rw_session *g_sess = NULL;
static int g_device_mode = 1; /* 0 = auto, 1 = cpu, 2 = gpu */
static gdft_gpu_dev *g_gpu_dev = NULL;

static void release_gpu(void) {
#ifdef GDFT_GPU_WEBGPU
    gdft_webgpu_set_active_dev(NULL);
#endif
    if (g_gpu_dev) {
        gdft_gpu_shutdown(g_gpu_dev);
        g_gpu_dev = NULL;
    }
}

EMSCRIPTEN_KEEPALIVE
void rw_g16_set_device(int mode) {
    if (mode < 0 || mode > 2)
        mode = 1;
    g_device_mode = mode;
}

/* The largest allocation refused since the step began: the only trace of why a calculation ran out of memory. */
static size_t g_refused = 0;

/* High-water mark of the wasm heap in bytes, sampled after every step; reported on stderr so the log parsers never see it. */
static size_t g_heapmax = 0, g_livemax = 0;
static void sample_heap(void) {
    const size_t h = emscripten_get_heap_size();
    if (h > g_heapmax)
        g_heapmax = h;
    const size_t u = (size_t)mallinfo().uordblks;
    if (u > g_livemax)
        g_livemax = u;
}
static void report_heap(void) {
    const size_t refused = __atomic_load_n(&g_refused, __ATOMIC_RELAXED);
    if (refused)
        fprintf(stderr, "HeapMax: %.1f MB liveMax: %.1f MB refused: %.1f MB\n", (double)g_heapmax / 1048576.0,
            (double)g_livemax / 1048576.0, (double)refused / 1048576.0);
    else
        fprintf(stderr, "HeapMax: %.1f MB liveMax: %.1f MB\n", (double)g_heapmax / 1048576.0,
            (double)g_livemax / 1048576.0);
    fflush(stderr);
}

void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
void *__real_aligned_alloc(size_t, size_t);

static void *noted(void *p, size_t n) {
    if (!p) {
        size_t cur = __atomic_load_n(&g_refused, __ATOMIC_RELAXED);
        while (n > cur && !__atomic_compare_exchange_n(&g_refused, &cur, n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            ;
    }
    return p;
}
void *__wrap_malloc(size_t n) { return noted(__real_malloc(n), n); }
void *__wrap_calloc(size_t k, size_t n) {
    const size_t bytes = (k && n > SIZE_MAX / k) ? SIZE_MAX : k * n;
    return noted(__real_calloc(k, n), bytes);
}
void *__wrap_realloc(void *p, size_t n) { return noted(__real_realloc(p, n), n); }
void *__wrap_aligned_alloc(size_t a, size_t n) { return noted(__real_aligned_alloc(a, n), n); }

int __real_posix_memalign(void **, size_t, size_t);
int __wrap_posix_memalign(void **p, size_t a, size_t n) {
    const int st = __real_posix_memalign(p, a, n);
    if (st)
        noted(NULL, n);
    return st;
}

static int failed(void) {
    sample_heap();
    report_heap();
    if (__atomic_load_n(&g_refused, __ATOMIC_RELAXED))
        fprintf(stderr, "Out of memory. This job is too large for the browser.\n");
    else
        fprintf(stderr, "Gaussian stopped with an error. See the end of the output.\n");
    fflush(stderr);
    return -1;
}

static void write_fchk(const char *chk_path, const char *fchk_path) {
    if (access(chk_path, F_OK) != 0)
        return;
    gdft_ckpt ck = { 0 };
    if (!gdft_ckpt_load(&ck, chk_path)) {
        gdft_fchk_save(&ck, fchk_path);
        gdft_ckpt_free(&ck);
    }
}

EMSCRIPTEN_KEEPALIVE
int rw_g16_start(const char *gjf_text) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);
    if (g_sess) {
        free(g_sess->text);
        free(g_sess);
        g_sess = NULL;
    }
    if (!gjf_text || !*gjf_text)
        return -1;
    char *text = strdup(gjf_text);
    if (!text)
        return -1;

    g_sess = calloc(1, sizeof(*g_sess));
    if (!g_sess) {
        free(text);
        return -1;
    }
    g_heapmax = 0;
    g_livemax = 0;
    sample_heap();
    g_sess->text = text;
    g_sess->cur = text;
    int nthreads = emscripten_num_logical_cores();
    if (nthreads < 1)
        nthreads = 1;
    omp_set_num_threads(nthreads);
    snprintf(g_sess->last_chk, sizeof(g_sess->last_chk), "/tmp_run.chk");
    remove("/tmp_run.chk");
    remove("/out.fchk");
    g16_print_banner(stdout, "g16", "-", "-", "/tmp");
    release_gpu();
    int using_gpu = 0;
    char dev_name[128] = "WebAssembly CPU";
#ifdef GDFT_GPU_WEBGPU
    if (g_device_mode == 0 || g_device_mode == 2) {
        int rc = gdft_gpu_init(GDFT_GPU_BACKEND_WEBGPU, 0, &g_gpu_dev);
        if (rc == GDFT_GPU_OK && g_gpu_dev) {
            gdft_gpu_info info;
            memset(&info, 0, sizeof(info));
            gdft_gpu_get_info(g_gpu_dev, &info);
            snprintf(dev_name, sizeof(dev_name), "%s", info.name[0] ? info.name : "WebGPU");
            gdft_webgpu_set_active_dev(g_gpu_dev);
            using_gpu = 1;
        }
    }
#endif
    if (using_gpu) {
        fprintf(stdout, " Compute device: GPU (WebGPU: %s, %d CPU threads)\n", dev_name, nthreads);
    } else if (g_device_mode == 2) {
        fprintf(stdout, " Compute device: CPU (WebAssembly, %d threads; WebGPU unavailable, fell back to CPU)\n", nthreads);
    } else {
        fprintf(stdout, " Compute device: CPU (WebAssembly, %d threads)\n", nthreads);
    }
    rw_on_device_js(using_gpu, (uintptr_t)dev_name);
    fflush(stdout);
    return 0;
}

/* Returns: 0 = finished all steps, 2 = completed valid step (pausable/resumable), -1 = error */
EMSCRIPTEN_KEEPALIVE
int rw_g16_step(const char *fchk_path) {
    if (!g_sess)
        return -1;
    __atomic_store_n(&g_refused, 0, __ATOMIC_RELAXED);
    char err[512] = "";
    const char *out_fchk = fchk_path ? fchk_path : "/out.fchk";

    if (g_sess->pending_freq) {
        g_sess->pending_freq = 0;
        g16_freq_step(&g_sess->job);
        fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", ++g_sess->nsteps);
        rw_on_stage_js(1, g_sess->nsteps, (int)g_sess->job.work);
        int paused = 0;
        const int st = g16_run_step(stdout, &g_sess->job, g_sess->last_chk, "g16", omp_get_max_threads(), 1, &paused);
        sample_heap();
        g16_print_end(stdout, st != 0, "g16");
        fflush(stdout);
        write_fchk(g_sess->last_chk, out_fchk);
        if (st)
            return failed();
        g_sess->has_job = 0;
        return 2; /* check if another Link1 step follows */
    }

    if (!g_sess->has_job) {
        const int got = gjf_next(&g_sess->cur, &g_sess->job, err, sizeof(err));
        if (got == 0) {
            sample_heap();
            report_heap();
            return g_sess->nsteps > 0 ? 0 : -1;
        }
        if (got < 0) {
            fprintf(stderr, "%s\n", err);
            return -1;
        }
        g_sess->has_job = 1;
        g_sess->opt_substep = 0;
        g_sess->want_freq = 0;
        g_sess->nsteps++;
        if (g_sess->job.chk[0])
            snprintf(g_sess->last_chk, sizeof(g_sess->last_chk), "%s", g_sess->job.chk);
        if (g_sess->nsteps > 1)
            fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", g_sess->nsteps);
        rw_on_stage_js(0, g_sess->nsteps, (int)g_sess->job.work);
    }

    const int is_first_sub = (g_sess->opt_substep == 0);
    if (!is_first_sub && g_sess->job.work == GJF_OPT) {
        g_sess->job.opt_restart = 1;
        g_sess->job.guess_read = 1;
        g_sess->job.geom = GJF_GEOM_CHECK;
        snprintf(g_sess->job.oldchk, sizeof(g_sess->job.oldchk), "%s", g_sess->last_chk);
    }
    const int then_freq = is_first_sub && g_sess->job.freq && g_sess->job.work == GJF_OPT;
    int paused = 0;
    const int st = g16_run_step(stdout, &g_sess->job, g_sess->last_chk, "g16", omp_get_max_threads(), is_first_sub, &paused);
    sample_heap();
    write_fchk(g_sess->last_chk, out_fchk);
    if (st) {
        g16_print_end(stdout, 1, "g16");
        fflush(stdout);
        return failed();
    }
    if (then_freq)
        g_sess->want_freq = 1;
    if (paused) {
        g_sess->opt_substep++;
        return 2;
    }
    g16_print_end(stdout, 0, "g16");
    fflush(stdout);
    if (g_sess->want_freq) {
        g_sess->want_freq = 0;
        g_sess->pending_freq = 1;
        return 2;
    }
    g_sess->has_job = 0;
    return 2;
}

EMSCRIPTEN_KEEPALIVE
void rw_g16_free(void) {
    release_gpu();
    if (!g_sess)
        return;
    free(g_sess->text);
    free(g_sess);
    g_sess = NULL;
}

static void fill_det_f(float *a, int64_t n, uint32_t seed) {
    uint32_t s = seed;
    for (int64_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        a[i] = ((float)(s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 1.5f;
    }
}

EMSCRIPTEN_KEEPALIVE
int rw_g16_gpu_selftest(void) {
    gdft_gpu_dev *dev = NULL;
    int rc = gdft_gpu_init(GDFT_GPU_BACKEND_WEBGPU, 0, &dev);
    if (rc != GDFT_GPU_OK || !dev) {
        fprintf(stderr, "WebGPU selftest: init failed (rc=%d)\n", rc);
        return -1;
    }
    gdft_gpu_info info;
    gdft_gpu_get_info(dev, &info);
    fprintf(stdout, "WebGPU selftest device: %s (maxBuf=%.1f MB)\n", info.name,
        (double)info.max_buffer_bytes / 1048576.0);

    int fail = 0;
    /* 1. SGEMM aligned 128x128x128 (vec4 fast path) + unaligned 73x67x59 (tiled tail) */
    const int64_t cases[2][3] = { { 128, 128, 128 }, { 73, 67, 59 } };
    for (int ci = 0; ci < 2; ci++) {
        int64_t m = cases[ci][0], n = cases[ci][1], k = cases[ci][2];
        float *a = (float *)malloc((size_t)(m * k) * sizeof(float));
        float *b = (float *)malloc((size_t)(k * n) * sizeof(float));
        float *c = (float *)calloc((size_t)(m * n), sizeof(float));
        float *ref = (float *)calloc((size_t)(m * n), sizeof(float));
        fill_det_f(a, m * k, 101u + (uint32_t)ci);
        fill_det_f(b, k * n, 202u + (uint32_t)ci);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++) {
                double s = 0.0;
                for (int64_t p = 0; p < k; p++)
                    s += (double)a[i * k + p] * (double)b[p * n + j];
                ref[i * n + j] = (float)(1.25 * s);
            }
        gdft_gpu_buf *ba = NULL, *bb = NULL, *bc = NULL;
        gdft_gpu_alloc(dev, (size_t)(m * k) * sizeof(float), &ba);
        gdft_gpu_alloc(dev, (size_t)(k * n) * sizeof(float), &bb);
        gdft_gpu_alloc(dev, (size_t)(m * n) * sizeof(float), &bc);
        gdft_gpu_upload(dev, ba, a, (size_t)(m * k) * sizeof(float));
        gdft_gpu_upload(dev, bb, b, (size_t)(k * n) * sizeof(float));
        gdft_gpu_sgemm(dev, 0, 0, m, n, k, 1.25f, ba, k, bb, n, 0.0f, bc, n);
        gdft_gpu_download(dev, c, bc, (size_t)(m * n) * sizeof(float));
        float mx = 0.0f;
        for (int64_t i = 0; i < m * n; i++) {
            float d = fabsf(c[i] - ref[i]);
            if (d > mx) mx = d;
        }
        fprintf(stdout, "  SGEMM %lldx%lldx%lld max_err=%.3e\n", (long long)m, (long long)n, (long long)k, (double)mx);
        if (mx > 1e-3f) fail++;
        gdft_gpu_free(dev, ba); gdft_gpu_free(dev, bb); gdft_gpu_free(dev, bc);
        free(a); free(b); free(c); free(ref);
    }

    /* 2. Vector math + reduce_dot */
    const int64_t vn = 4096;
    float *vx = (float *)malloc((size_t)vn * sizeof(float));
    float *vy = (float *)malloc((size_t)vn * sizeof(float));
    fill_det_f(vx, vn, 303u);
    fill_det_f(vy, vn, 404u);
    double ref_dot = 0.0;
    for (int64_t i = 0; i < vn; i++) ref_dot += (double)vx[i] * (double)vy[i];
    gdft_gpu_buf *bx = NULL, *by = NULL;
    gdft_gpu_alloc(dev, (size_t)vn * sizeof(float), &bx);
    gdft_gpu_alloc(dev, (size_t)vn * sizeof(float), &by);
    gdft_gpu_upload(dev, bx, vx, (size_t)vn * sizeof(float));
    gdft_gpu_upload(dev, by, vy, (size_t)vn * sizeof(float));
    float gpu_dot = 0.0f;
    gdft_gpu_reduce_dot(dev, vn, bx, by, &gpu_dot);
    double dot_err = fabs((double)gpu_dot - ref_dot);
    fprintf(stdout, "  REDUCE_DOT err=%.3e\n", dot_err);
    if (dot_err > 1e-2) fail++;
    gdft_gpu_free(dev, bx); gdft_gpu_free(dev, by);
    free(vx); free(vy);

    /* 3. Chemistry: DF-J, DF-K, MP2-E2 vs CPU fallback */
    gdft_gpu_dev *cpu_dev = NULL;
    gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &cpu_dev);
    const int64_t n = 18, naux = 48, nocc = 6, nvirt = 12;
    float *bfull = (float *)malloc((size_t)(naux * n * n) * sizeof(float));
    float *dens = (float *)malloc((size_t)(n * n) * sizeof(float));
    float *cocc = (float *)malloc((size_t)(n * nocc) * sizeof(float));
    float *bov = (float *)malloc((size_t)(naux * nocc * nvirt) * sizeof(float));
    float *eo = (float *)malloc((size_t)nocc * sizeof(float));
    float *ev = (float *)malloc((size_t)nvirt * sizeof(float));
    fill_det_f(bfull, naux * n * n, 505u);
    fill_det_f(dens, n * n, 606u);
    fill_det_f(cocc, n * nocc, 707u);
    fill_det_f(bov, naux * nocc * nvirt, 808u);
    for (int64_t i = 0; i < nocc; i++) eo[i] = -0.8f - 0.1f * (float)i;
    for (int64_t a = 0; a < nvirt; a++) ev[a] = 0.3f + 0.1f * (float)a;
    /* symmetrize bfull and dens */
    for (int64_t p = 0; p < naux; p++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                float v = 0.5f * (bfull[p * n * n + i * n + j] + bfull[p * n * n + j * n + i]);
                bfull[p * n * n + i * n + j] = bfull[p * n * n + j * n + i] = v;
            }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            float v = 0.5f * (dens[i * n + j] + dens[j * n + i]);
            dens[i * n + j] = dens[j * n + i] = v;
        }
    float *jg = (float *)calloc((size_t)(n * n), sizeof(float));
    float *jc = (float *)calloc((size_t)(n * n), sizeof(float));
    float *kg = (float *)calloc((size_t)(n * n), sizeof(float));
    float *kc = (float *)calloc((size_t)(n * n), sizeof(float));
    gdft_gpu_buf *g_bf = NULL, *g_d = NULL, *g_co = NULL, *g_j = NULL, *g_k = NULL, *g_bov = NULL, *g_eo = NULL, *g_ev = NULL;
    gdft_gpu_buf *c_bf = NULL, *c_d = NULL, *c_co = NULL, *c_j = NULL, *c_k = NULL, *c_bov = NULL, *c_eo = NULL, *c_ev = NULL;
    gdft_gpu_alloc(dev, (size_t)(naux * n * n) * 4, &g_bf); gdft_gpu_upload(dev, g_bf, bfull, (size_t)(naux * n * n) * 4);
    gdft_gpu_alloc(dev, (size_t)(n * n) * 4, &g_d); gdft_gpu_upload(dev, g_d, dens, (size_t)(n * n) * 4);
    gdft_gpu_alloc(dev, (size_t)(n * nocc) * 4, &g_co); gdft_gpu_upload(dev, g_co, cocc, (size_t)(n * nocc) * 4);
    gdft_gpu_alloc(dev, (size_t)(n * n) * 4, &g_j); gdft_gpu_alloc(dev, (size_t)(n * n) * 4, &g_k);
    gdft_gpu_alloc(dev, (size_t)(naux * nocc * nvirt) * 4, &g_bov); gdft_gpu_upload(dev, g_bov, bov, (size_t)(naux * nocc * nvirt) * 4);
    gdft_gpu_alloc(dev, (size_t)nocc * 4, &g_eo); gdft_gpu_upload(dev, g_eo, eo, (size_t)nocc * 4);
    gdft_gpu_alloc(dev, (size_t)nvirt * 4, &g_ev); gdft_gpu_upload(dev, g_ev, ev, (size_t)nvirt * 4);

    gdft_gpu_alloc(cpu_dev, (size_t)(naux * n * n) * 4, &c_bf); gdft_gpu_upload(cpu_dev, c_bf, bfull, (size_t)(naux * n * n) * 4);
    gdft_gpu_alloc(cpu_dev, (size_t)(n * n) * 4, &c_d); gdft_gpu_upload(cpu_dev, c_d, dens, (size_t)(n * n) * 4);
    gdft_gpu_alloc(cpu_dev, (size_t)(n * nocc) * 4, &c_co); gdft_gpu_upload(cpu_dev, c_co, cocc, (size_t)(n * nocc) * 4);
    gdft_gpu_alloc(cpu_dev, (size_t)(n * n) * 4, &c_j); gdft_gpu_alloc(cpu_dev, (size_t)(n * n) * 4, &c_k);
    gdft_gpu_alloc(cpu_dev, (size_t)(naux * nocc * nvirt) * 4, &c_bov); gdft_gpu_upload(cpu_dev, c_bov, bov, (size_t)(naux * nocc * nvirt) * 4);
    gdft_gpu_alloc(cpu_dev, (size_t)nocc * 4, &c_eo); gdft_gpu_upload(cpu_dev, c_eo, eo, (size_t)nocc * 4);
    gdft_gpu_alloc(cpu_dev, (size_t)nvirt * 4, &c_ev); gdft_gpu_upload(cpu_dev, c_ev, ev, (size_t)nvirt * 4);

    gdft_gpu_df_j_f(dev, naux, n, g_bf, g_d, g_j, NULL);
    gdft_gpu_df_j_f(cpu_dev, naux, n, c_bf, c_d, c_j, NULL);
    gdft_gpu_df_k_f(dev, naux, n, nocc, g_bf, g_co, g_k, NULL);
    gdft_gpu_df_k_f(cpu_dev, naux, n, nocc, c_bf, c_co, c_k, NULL);
    gdft_gpu_download(dev, jg, g_j, (size_t)(n * n) * 4);
    gdft_gpu_download(cpu_dev, jc, c_j, (size_t)(n * n) * 4);
    gdft_gpu_download(dev, kg, g_k, (size_t)(n * n) * 4);
    gdft_gpu_download(cpu_dev, kc, c_k, (size_t)(n * n) * 4);

    double gos = 0, gss = 0, cos_ = 0, css = 0;
    gdft_gpu_mp2_e2_f(dev, naux, nocc, nvirt, g_bov, g_eo, g_ev, NULL, &gos, &gss);
    gdft_gpu_mp2_e2_f(cpu_dev, naux, nocc, nvirt, c_bov, c_eo, c_ev, NULL, &cos_, &css);

    float jerr = 0.0f, kerr = 0.0f;
    for (int64_t i = 0; i < n * n; i++) {
        float dj = fabsf(jg[i] - jc[i]); if (dj > jerr) jerr = dj;
        float dk = fabsf(kg[i] - kc[i]); if (dk > kerr) kerr = dk;
    }
    double mp2_err = fabs(gos - cos_) + fabs(gss - css);
    fprintf(stdout, "  DF-J err=%.3e  DF-K err=%.3e  MP2-E2 err=%.3e\n", (double)jerr, (double)kerr, mp2_err);
    if (jerr > 1e-3f || kerr > 1e-3f || mp2_err > 1e-3) fail++;

    gdft_gpu_free(dev, g_bf); gdft_gpu_free(dev, g_d); gdft_gpu_free(dev, g_co);
    gdft_gpu_free(dev, g_j); gdft_gpu_free(dev, g_k); gdft_gpu_free(dev, g_bov);
    gdft_gpu_free(dev, g_eo); gdft_gpu_free(dev, g_ev);
    gdft_gpu_free(cpu_dev, c_bf); gdft_gpu_free(cpu_dev, c_d); gdft_gpu_free(cpu_dev, c_co);
    gdft_gpu_free(cpu_dev, c_j); gdft_gpu_free(cpu_dev, c_k); gdft_gpu_free(cpu_dev, c_bov);
    gdft_gpu_free(cpu_dev, c_eo); gdft_gpu_free(cpu_dev, c_ev);
    free(bfull); free(dens); free(cocc); free(bov); free(eo); free(ev);
    free(jg); free(jc); free(kg); free(kc);
    /* 4. Benzene-scale (n=66, naux=264, nocc=21, nvirt=45) GPU vs WASM-CPU timing & accuracy */
    {
        const int64_t bn = 66, baux = 264, bocc = 21, bvirt = 45;
        const int64_t sm = 512, sn = 512, sk = 512;
        float *sa = (float *)malloc((size_t)(sm * sk) * 4);
        float *sb = (float *)malloc((size_t)(sk * sn) * 4);
        float *sc_g = (float *)calloc((size_t)(sm * sn), 4);
        float *sc_c = (float *)calloc((size_t)(sm * sn), 4);
        fill_det_f(sa, sm * sk, 901u);
        fill_det_f(sb, sk * sn, 902u);
        gdft_gpu_buf *ga = NULL, *gb = NULL, *gc = NULL, *ca = NULL, *cb = NULL, *cc = NULL;
        gdft_gpu_alloc(dev, (size_t)(sm * sk) * 4, &ga); gdft_gpu_upload(dev, ga, sa, (size_t)(sm * sk) * 4);
        gdft_gpu_alloc(dev, (size_t)(sk * sn) * 4, &gb); gdft_gpu_upload(dev, gb, sb, (size_t)(sk * sn) * 4);
        gdft_gpu_alloc(dev, (size_t)(sm * sn) * 4, &gc);
        gdft_gpu_alloc(cpu_dev, (size_t)(sm * sk) * 4, &ca); gdft_gpu_upload(cpu_dev, ca, sa, (size_t)(sm * sk) * 4);
        gdft_gpu_alloc(cpu_dev, (size_t)(sk * sn) * 4, &cb); gdft_gpu_upload(cpu_dev, cb, sb, (size_t)(sk * sn) * 4);
        gdft_gpu_alloc(cpu_dev, (size_t)(sm * sn) * 4, &cc);
        /* warmup */
        gdft_gpu_sgemm(dev, 0, 0, sm, sn, sk, 1.0f, ga, sk, gb, sn, 0.0f, gc, sn);
        gdft_gpu_sync(dev);
        double tg0 = emscripten_get_now();
        for (int it = 0; it < 5; it++)
            gdft_gpu_sgemm(dev, 0, 0, sm, sn, sk, 1.0f, ga, sk, gb, sn, 0.0f, gc, sn);
        gdft_gpu_sync(dev);
        double tg_ms = (emscripten_get_now() - tg0) / 5.0;
        gdft_gpu_download(dev, sc_g, gc, (size_t)(sm * sn) * 4);
        double tc0 = emscripten_get_now();
        gdft_gpu_sgemm(cpu_dev, 0, 0, sm, sn, sk, 1.0f, ca, sk, cb, sn, 0.0f, cc, sn);
        double tc_ms = emscripten_get_now() - tc0;
        gdft_gpu_download(cpu_dev, sc_c, cc, (size_t)(sm * sn) * 4);
        float smx = 0.0f;
        for (int64_t i = 0; i < sm * sn; i++) { float d = fabsf(sc_g[i] - sc_c[i]); if (d > smx) smx = d; }
        double gflops_g = (2.0 * sm * sn * sk) / (tg_ms * 1e6);
        double gflops_c = (2.0 * sm * sn * sk) / (tc_ms * 1e6);
        fprintf(stdout, "  BENCH SGEMM 512^3: GPU=%.2f ms (%.1f GFLOP/s) vs CPU=%.2f ms (%.1f GFLOP/s) speedup=%.2fx max_err=%.3e\n",
            tg_ms, gflops_g, tc_ms, gflops_c, tc_ms / tg_ms, (double)smx);
        if (smx > 1e-3f) fail++;
        gdft_gpu_free(dev, ga); gdft_gpu_free(dev, gb); gdft_gpu_free(dev, gc);
        gdft_gpu_free(cpu_dev, ca); gdft_gpu_free(cpu_dev, cb); gdft_gpu_free(cpu_dev, cc);
        free(sa); free(sb); free(sc_g); free(sc_c);

        /* Benzene-scale MP2-E2 (naux=264, nocc=21, nvirt=45) */
        size_t bov_n = (size_t)(baux * bocc * bvirt);
        float *bbov = (float *)malloc(bov_n * 4);
        float *beo = (float *)malloc((size_t)bocc * 4);
        float *bev = (float *)malloc((size_t)bvirt * 4);
        fill_det_f(bbov, (int64_t)bov_n, 903u);
        for (int64_t i = 0; i < bocc; i++) beo[i] = -0.9f - 0.05f * (float)i;
        for (int64_t a = 0; a < bvirt; a++) bev[a] = 0.2f + 0.04f * (float)a;
        gdft_gpu_buf *gbov = NULL, *geo = NULL, *gev = NULL, *cbov = NULL, *ceo = NULL, *cev = NULL;
        gdft_gpu_alloc(dev, bov_n * 4, &gbov); gdft_gpu_upload(dev, gbov, bbov, bov_n * 4);
        gdft_gpu_alloc(dev, (size_t)bocc * 4, &geo); gdft_gpu_upload(dev, geo, beo, (size_t)bocc * 4);
        gdft_gpu_alloc(dev, (size_t)bvirt * 4, &gev); gdft_gpu_upload(dev, gev, bev, (size_t)bvirt * 4);
        gdft_gpu_alloc(cpu_dev, bov_n * 4, &cbov); gdft_gpu_upload(cpu_dev, cbov, bbov, bov_n * 4);
        gdft_gpu_alloc(cpu_dev, (size_t)bocc * 4, &ceo); gdft_gpu_upload(cpu_dev, ceo, beo, (size_t)bocc * 4);
        gdft_gpu_alloc(cpu_dev, (size_t)bvirt * 4, &cev); gdft_gpu_upload(cpu_dev, cev, bev, (size_t)bvirt * 4);
        double bgos = 0, bgss = 0, bcos = 0, bcss = 0;
        double mg0 = emscripten_get_now();
        gdft_gpu_mp2_e2_f(dev, baux, bocc, bvirt, gbov, geo, gev, NULL, &bgos, &bgss);
        double mg_ms = emscripten_get_now() - mg0;
        double mc0 = emscripten_get_now();
        gdft_gpu_mp2_e2_f(cpu_dev, baux, bocc, bvirt, cbov, ceo, cev, NULL, &bcos, &bcss);
        double mc_ms = emscripten_get_now() - mc0;
        double merr = fabs(bgos - bcos) + fabs(bgss - bcss);
        fprintf(stdout, "  BENCH Benzene-scale MP2-E2 (naux=%lld,o=%lld,v=%lld): GPU=%.2f ms vs CPU=%.2f ms speedup=%.2fx err=%.3e\n",
            (long long)baux, (long long)bocc, (long long)bvirt, mg_ms, mc_ms, mc_ms / mg_ms, merr);
        (void)bn;
        gdft_gpu_free(dev, gbov); gdft_gpu_free(dev, geo); gdft_gpu_free(dev, gev);
        gdft_gpu_free(cpu_dev, cbov); gdft_gpu_free(cpu_dev, ceo); gdft_gpu_free(cpu_dev, cev);
        free(bbov); free(beo); free(bev);
    }
    gdft_gpu_shutdown(cpu_dev);
    gdft_gpu_shutdown(dev);
    fflush(stdout);
    return fail;
}
