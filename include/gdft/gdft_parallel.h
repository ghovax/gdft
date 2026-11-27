/**
 * @file gdft_parallel.h
 * @brief Thread-parallel work dispatch using OpenMP or a persistent pthread worker pool.
 *
 * Keeps worker stacks and thread-local gdft_scratch buffers alive across calls.
 */
#pragma once
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

/**
 * @brief Worker callback invoked by parallel_run().
 * @param context Caller-provided shared context pointer.
 * @param thread  Zero-based worker thread index.
 */
typedef void (*worker_fn)(void *context, int thread);

/**
 * @def FOR_EACH(index, counter, count)
 * @brief Dynamic atomic work-stealing loop shared by OpenMP and pthread backends.
 * @param index   Loop variable name (declared as int64_t).
 * @param counter Shared atomic int64_t counter initialized to 0.
 * @param count   Total number of work items.
 */
#define FOR_EACH(index, counter, count) \
    for (int64_t index; (index = __atomic_fetch_add(&(counter), 1, __ATOMIC_RELAXED)) < (count);)

/**
 * @def FOR_EACH_STRIPED(index, count, thread, nthreads)
 * @brief Deterministic static cyclic loop over @p count items for bit-reproducible reductions.
 * @param index    Loop variable name (declared as int64_t).
 * @param count    Total number of work items.
 * @param thread   Current worker thread index.
 * @param nthreads Total number of worker threads.
 */
#define FOR_EACH_STRIPED(index, count, thread, nthreads) \
    for (int64_t index = (thread); (index) < (count); (index) += (nthreads))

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
static inline void parallel_run(int nthreads, worker_fn worker, void *context) {
    if (nthreads < 1) nthreads = 1;
    int started = nthreads;
#pragma omp parallel num_threads(nthreads)
    {
#pragma omp single
        started = omp_get_num_threads();
        worker(context, omp_get_thread_num());
    }
    for (int thr = started; thr < nthreads; thr++) worker(context, thr);
}
#else
/** @brief Maximum number of threads supported by the persistent pthread pool. */
enum { GDFT_POOL_LIMIT = 256 };

/** @brief Persistent pthread worker-pool synchronization state. */
typedef struct {
    pthread_mutex_t busy;  /**< Serializes top-level parallel_run() invocations. */
    pthread_mutex_t lock;  /**< Protects generation counter, worker pointer, and active count. */
    pthread_cond_t start;  /**< Condition variable signaling new work to idle workers. */
    pthread_cond_t done;   /**< Condition variable signaling completion to the caller thread. */
    worker_fn worker;      /**< Active worker callback for the current generation. */
    void *context;         /**< Active context pointer for the current generation. */
    uint64_t generation;   /**< Monotonic dispatch counter incremented per parallel_run(). */
    int wanted;            /**< Number of threads participating in the current generation. */
    int running;           /**< Number of worker threads still executing the current generation. */
    int started;           /**< Number of persistent background threads spawned so far. */
    pid_t owner;           /**< PID that created the pool, used to detect fork(). */
} gdft_pool_state;

/** @brief Shared persistent pthread pool merged weakly across translation units. */
__attribute__((weak, visibility("hidden"))) gdft_pool_state gdft_pool = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};

/**
 * @brief Entry point for persistent pthread pool worker threads.
 * @param argument Worker thread index cast to void *.
 * @return Always returns NULL (never exits normally).
 */
static void *gdft_serve(void *argument) {
    const int thr = (int)(intptr_t)argument;
    gdft_pool_state *pool = &gdft_pool;
    uint64_t seen = 0;
    pthread_mutex_lock(&pool->lock);
    for (;;) {
        while (pool->generation == seen) pthread_cond_wait(&pool->start, &pool->lock);
        seen = pool->generation;
        if (thr >= pool->wanted) continue;
        const worker_fn worker = pool->worker;
        void *context = pool->context;
        pthread_mutex_unlock(&pool->lock);
        worker(context, thr);
        pthread_mutex_lock(&pool->lock);
        if (--pool->running == 0) pthread_cond_signal(&pool->done);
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
static inline void parallel_run(int nthreads, worker_fn worker, void *context) {
    gdft_pool_state *pool = &gdft_pool;
    if (pool->owner && pool->owner != getpid()) { /* a forked child has none of the threads */
        *pool = (gdft_pool_state){PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
                                  PTHREAD_COND_INITIALIZER};
    }
    const int req = nthreads > 1 ? nthreads : 1;
    if (nthreads > GDFT_POOL_LIMIT) nthreads = GDFT_POOL_LIMIT;
    if (nthreads <= 1 || pthread_mutex_trylock(&pool->busy)) {
        /* Serial, nested, or rejected: this thread takes every stripe index itself, in order. */
        for (int thr = 0; thr < req; thr++) worker(context, thr);
        return;
    }
    pool->owner = getpid();
    pthread_mutex_lock(&pool->lock);
    if (pool->started < nthreads - 1) {
        pthread_attr_t attributes;
        pthread_attr_init(&attributes);
        pthread_attr_setstacksize(&attributes, (size_t)16 << 20);
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        while (pool->started < nthreads - 1) {
            pthread_t handle;
            if (pthread_create(&handle, &attributes, gdft_serve, (void *)(intptr_t)(pool->started + 1))) break;
            pool->started++;
        }
        pthread_attr_destroy(&attributes);
    }
    pool->worker = worker;
    pool->context = context;
    pool->wanted = nthreads <= pool->started + 1 ? nthreads : pool->started + 1;
    pool->running = pool->wanted - 1;
    pool->generation++;
    pthread_cond_broadcast(&pool->start);
    pthread_mutex_unlock(&pool->lock);
    worker(context, 0);
    pthread_mutex_lock(&pool->lock);
    while (pool->running) pthread_cond_wait(&pool->done, &pool->lock);
    const int used = pool->wanted;
    pthread_mutex_unlock(&pool->lock);
    pthread_mutex_unlock(&pool->busy);
    /* A pool smaller than requested leaves stripes unvisited; run them here so no work is dropped. */
    for (int thr = used; thr < req; thr++) worker(context, thr);
}
#endif
