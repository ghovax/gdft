/* A worker-per-thread region with dynamic scheduling: OpenMP when the compiler has it, otherwise a persistent pthread
 * pool, so worker threads keep their stacks and gdft_scratch buffers from one call to the next. */
#pragma once
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

typedef void (*worker_fn)(void *context, int thread);

/* Dynamic scheduling shared by both back ends: counter is a shared int64_t starting at zero. Items are handed out in
 * completion order, so a worker sees a different set from run to run. */
#define FOR_EACH(index, counter, count) \
    for (int64_t index; (index = __atomic_fetch_add(&(counter), 1, __ATOMIC_RELAXED)) < (count);)

/* Static cyclic partition: worker `thread` of `nthreads` takes items thread, thread + nthreads, and so on. Each worker's
 * set of items is fixed by the thread count alone, so a running sum it keeps repeats bit for bit between runs. Use this
 * instead of FOR_EACH wherever the worker accumulates into a per-thread buffer that is later reduced, and FOR_EACH
 * wherever item costs vary enough that the imbalance would cost more than the reproducibility is worth. */
#define FOR_EACH_STRIPED(index, count, thread, nthreads) \
    for (int64_t index = (thread); (index) < (count); (index) += (nthreads))

#ifdef _OPENMP
static inline void parallel_run(int nthreads, worker_fn worker, void *context) {
    if (nthreads < 1) nthreads = 1;
    int started = nthreads;
#pragma omp parallel num_threads(nthreads)
    {
#pragma omp single
        started = omp_get_num_threads();
        worker(context, omp_get_thread_num());
    }
    /* A runtime that refuses one of the requested threads must still visit every stripe, so the missing indices run
     * here in order rather than being dropped. */
    for (int thr = started; thr < nthreads; thr++) worker(context, thr);
}
#else
enum { GDFT_POOL_LIMIT = 256 };

typedef struct {
    pthread_mutex_t busy, lock; /* busy is held by the dispatching thread */
    pthread_cond_t start, done;
    worker_fn worker;
    void *context;
    uint64_t generation;
    int wanted, running, started;
    pid_t owner;
} gdft_pool_state;

/* One pool per library: the weak definitions of all translation units merge. */
__attribute__((weak, visibility("hidden"))) gdft_pool_state gdft_pool = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};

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

/* Runs worker(context, t) for t < nthreads; a nested or concurrent call runs worker(context, 0) alone, which covers
 * all of the work of a FOR_EACH loop. */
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
