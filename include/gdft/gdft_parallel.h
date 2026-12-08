/**
 * @file gdft_parallel.h
 * @brief Thread-parallel work dispatch using OpenMP or a persistent pthread worker pool.
 *
 * Keeps worker stacks and thread-local gdft_scratch buffers alive across calls.
 */
#pragma once
#include "gdft_trc.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#elif !defined(__wasm__) || defined(__EMSCRIPTEN_PTHREADS__)
#include <pthread.h>
#include <unistd.h>
#endif

/**
 * @brief Worker callback invoked by parallel_run().
 * @param context Caller-provided shared context pointer.
 * @param thread  Zero-based worker thread index.
 */
typedef void (*wrk_fn)(void *ctx, int thread);

/* Cache-line size covering both 64-byte x86_64 and 128-byte Apple Silicon lines. */
#define GDFT_CACHELINE 128
#define GDFT_PAD_DBL 16
#define GDFT_PAD_I32 32

#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
/* Return the calling worker thread index (0..nthreads-1), or 0 outside a parallel region. */
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

/* Round element count `n` up to a 64-byte cache-line multiple of `double` elements. */
static inline int64_t gdft_pad_dbl(int64_t n) { return (n + (GDFT_PAD_DBL - 1)) & ~(int64_t)(GDFT_PAD_DBL - 1); }
/* Round element count `n` up to a 64-byte cache-line multiple of `int32_t` elements. */
static inline int64_t gdft_pad_i32(int64_t n) { return (n + (GDFT_PAD_I32 - 1)) & ~(int64_t)(GDFT_PAD_I32 - 1); }

#ifdef __APPLE__
/* Restrict Apple Accelerate BLAS to single-threaded execution inside parallel regions; returns previous thread mode. */
int gdft_apple_blas_single_thr(void);
#endif

/* Restrict the active CPU BLAS backend to single-threaded execution inside a parallel region; returns previous thread count. */
static inline int gdft_blas_single_thr(void) {
#ifdef __EMSCRIPTEN__
    /* runtime.c BLAS checks !omp_in_parallel() and is automatically single-threaded inside OpenMP regions. */
    return 1;
#endif
#ifdef __APPLE__
    if (gdft_apple_blas_single_thr())
        return 1;
#endif
    const char *v = getenv("VECLIB_MAXIMUM_THREADS");
    if (v && strcmp(v, "1") == 0)
        return 1;
    const char *o = getenv("OPENBLAS_NUM_THREADS");
    if (o && strcmp(o, "1") == 0)
        return 1;
    const char *m = getenv("MKL_NUM_THREADS");
    if (m && strcmp(m, "1") == 0)
        return 1;
    return 0;
}

/**
 * @def FOR_EACH(index, counter, count)
 * @brief Dynamic atomic work-stealing loop shared by OpenMP and pthread backends.
 * @param index   Loop variable name (declared as int64_t).
 * @param counter Shared atomic int64_t counter initialized to 0.
 * @param count   Total number of work items.
 */
#define FOR_EACH(idx, counter, count) \
    for (int64_t idx; (idx = __atomic_fetch_add(&(counter), 1, __ATOMIC_RELAXED)) < (count);)

/**
 * @def FOR_EACH_STRIPED(index, count, thread, nthreads)
 * @brief Deterministic static cyclic loop over @p count items for bit-reproducible reductions.
 * @param index    Loop variable name (declared as int64_t).
 * @param count    Total number of work items.
 * @param thread   Current worker thread index.
 * @param nthreads Total number of worker threads.
 */
#define FOR_EACH_STRIPED(idx, count, thread, nthreads) \
    for (int64_t idx = (thread); (idx) < (count); (idx) += (nthreads))

#ifdef _OPENMP
/**
 * @brief Execute @p worker in parallel across @p nthreads threads.
 *
 * If OpenMP caps the team size below @p nthreads, remaining stripe indices are
 * executed sequentially on the calling thread so no striped work is dropped.
 *
 * @param nthreads Requested number of threads.
 * @param worker   Worker function to invoke per thread.
 * @param context  Opaque context pointer forwarded to @p worker.
 */
/* Dispatch `wrk(tid, nthreads, ctx)` across `nthreads` worker threads using the active threading backend. */
static inline void parallel_run(int nthreads, wrk_fn wrk, void *ctx) {
    if (nthreads < 1)
        nthreads = 1;
    int started = nthreads;
    const char *cat = gdft_trc_cat ? gdft_trc_cat : "runtime";
    const char *name = gdft_trc_on() && nthreads > 1 ? gdft_trc_work(gdft_trc_name ? gdft_trc_name : __func__) : 0;
    (void)cat, (void)name;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN(gdft_wk, cat, omp_get_num_threads() > 1 ? name : 0);
        if (omp_get_thread_num() == 0)
            started = omp_get_num_threads();
        wrk(ctx, omp_get_thread_num());
    }
    for (int thr = started; thr < nthreads; thr++)
        wrk(ctx, thr);
}
#elif defined(__wasm__) && !defined(__EMSCRIPTEN_PTHREADS__)
/* Dispatch `wrk(tid, nthreads, ctx)` across `nthreads` worker threads using the active threading backend. */
static inline void parallel_run(int nthreads, wrk_fn wrk, void *ctx) {
    const int req = nthreads > 1 ? nthreads : 1;
    const char *cat = gdft_trc_cat ? gdft_trc_cat : "runtime";
    const char *name = gdft_trc_on() && req > 1 ? gdft_trc_work(gdft_trc_name ? gdft_trc_name : __func__) : 0;
    (void)cat, (void)name;
    for (int thr = 0; thr < req; thr++) {
        GDFT_SPAN(sp, cat, name);
        wrk(ctx, thr);
    }
}
#else
/** @brief Maximum number of threads supported by the persistent pthread pool. */
enum { GDFT_MAXPOOL = 256 };

/** @brief Persistent pthread worker-pool synchronization state. */
typedef struct {
    pthread_mutex_t busy; /**< Serializes top-level parallel_run() invocations. */
    pthread_mutex_t lock; /**< Protects generation counter, worker pointer, and active count. */
    pthread_cond_t start; /**< Condition variable signaling new work to idle workers. */
    pthread_cond_t done; /**< Condition variable signaling completion to the caller thread. */
    wrk_fn wrk; /**< Active worker callback for the current generation. */
    void *ctx; /**< Active context pointer for the current generation. */
    const char *cat; /**< Trace category of the span that launched the generation. */
    const char *name; /**< Trace name of its worker spans, null when not recording. */
    uint64_t generation; /**< Monotonic dispatch counter incremented per parallel_run(). */
    int wanted; /**< Number of threads participating in the current generation. */
    int running; /**< Number of worker threads still executing the current generation. */
    int started; /**< Number of persistent background threads spawned so far. */
    pid_t owner; /**< PID that created the pool, used to detect fork(). */
} gdft_pool_state;

/** @brief Shared persistent pthread pool merged weakly across translation units. */
__attribute__((weak, visibility("hidden"))) gdft_pool_state gdft_pool = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER
};

/**
 * @brief Entry point for persistent pthread pool worker threads.
 * @param argument Worker thread index cast to void *.
 * @return Always returns NULL (never exits normally).
 */
static void *gdft_serve(void *arg) {
    const int thr = (int)(intptr_t)arg;
    gdft_pool_state *pool = &gdft_pool;
    uint64_t seen = 0;
    pthread_mutex_lock(&pool->lock);
    for (;;) {
        while (pool->generation == seen)
            pthread_cond_wait(&pool->start, &pool->lock);
        seen = pool->generation;
        if (thr >= pool->wanted)
            continue;
        const wrk_fn wrk = pool->wrk;
        void *ctx = pool->ctx;
        const char *cat = pool->cat, *name = pool->name;
        (void)cat, (void)name;
        pthread_mutex_unlock(&pool->lock);
        { /* the span ends before the caller can see this worker as done */
            GDFT_SPAN(sp, cat, name);
            wrk(ctx, thr);
        }
        pthread_mutex_lock(&pool->lock);
        if (--pool->running == 0)
            pthread_cond_signal(&pool->done);
    }
    return 0;
}

/**
 * @brief Execute @p worker in parallel across @p nthreads threads.
 *
 * A nested or concurrent call falls back to running @p worker sequentially on the calling thread.
 *
 * @param nthreads Requested number of threads.
 * @param worker   Worker function to invoke per thread.
 * @param context  Opaque context pointer forwarded to @p worker.
 */
/* Dispatch `wrk(tid, nthreads, ctx)` across `nthreads` worker threads using the active threading backend. */
static inline void parallel_run(int nthreads, wrk_fn wrk, void *ctx) {
    gdft_pool_state *pool = &gdft_pool;
    if (pool->owner && pool->owner != getpid()) { /* a forked child has none of the threads */
        *pool = (gdft_pool_state) { PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
            PTHREAD_COND_INITIALIZER };
    }
    const int req = nthreads > 1 ? nthreads : 1;
    if (nthreads > GDFT_MAXPOOL)
        nthreads = GDFT_MAXPOOL;
    if (nthreads <= 1 || pthread_mutex_trylock(&pool->busy)) {
        /* Serial, nested, or rejected: this thread takes every stripe index itself, in order. */
        for (int thr = 0; thr < req; thr++)
            wrk(ctx, thr);
        return;
    }
    pool->owner = getpid();
    pthread_mutex_lock(&pool->lock);
    if (pool->started < nthreads - 1) {
        pthread_attr_t attrs;
        pthread_attr_init(&attrs);
        pthread_attr_setstacksize(&attrs, (size_t)16 << 20);
        pthread_attr_setdetachstate(&attrs, PTHREAD_CREATE_DETACHED);
        while (pool->started < nthreads - 1) {
            pthread_t handle;
            if (pthread_create(&handle, &attrs, gdft_serve, (void *)(intptr_t)(pool->started + 1)))
                break;
            pool->started++;
        }
        pthread_attr_destroy(&attrs);
    }
    pool->wrk = wrk;
    pool->ctx = ctx;
    const char *cat = gdft_trc_cat ? gdft_trc_cat : "runtime";
    const char *name = gdft_trc_on() && pool->started > 0 ? gdft_trc_work(gdft_trc_name ? gdft_trc_name : __func__) : 0;
    (void)cat, (void)name;
    pool->cat = cat, pool->name = name;
    pool->wanted = nthreads <= pool->started + 1 ? nthreads : pool->started + 1;
    pool->running = pool->wanted - 1;
    pool->generation++;
    pthread_cond_broadcast(&pool->start);
    pthread_mutex_unlock(&pool->lock);
    {
        GDFT_SPAN(sp, cat, name);
        wrk(ctx, 0);
    }
    pthread_mutex_lock(&pool->lock);
    while (pool->running)
        pthread_cond_wait(&pool->done, &pool->lock);
    const int used = pool->wanted;
    pthread_mutex_unlock(&pool->lock);
    pthread_mutex_unlock(&pool->busy);
    /* A pool smaller than requested leaves stripes unvisited; run them here so no work is dropped. */
    for (int thr = used; thr < req; thr++)
        wrk(ctx, thr);
}
#endif
