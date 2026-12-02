/* Browser WASM session driver for Gaussian/gdft with valid-point pause/resume and live callbacks. */
#include "g16.h"
#include "gjf.h"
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

static rw_session *g_sess = NULL;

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
    if (!g_sess)
        return;
    free(g_sess->text);
    free(g_sess);
    g_sess = NULL;
}
