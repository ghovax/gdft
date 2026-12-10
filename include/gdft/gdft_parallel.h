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
#elif !defined(_WIN32) && (!defined(__wasm__) || defined(__EMSCRIPTEN_PTHREADS__))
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
/**
 * @brief Query whether Apple Accelerate BLAS is restricted to single-threaded execution.
 * @return Non-zero if Apple BLAS is single-threaded, 0 otherwise.
 */
int gdft_apple_blas_single_thr(void);
#endif

/**
 * @brief Query cached CPU BLAS single-threaded policy initialized once at library startup.
 * @return Non-zero if the active CPU BLAS backend runs single-threaded, 0 otherwise.
 */
int gdft_blas_single_thr_cached(void);

/**
 * @brief Return whether the active CPU BLAS backend is single-threaded inside parallel regions.
 * @return Non-zero if single-threaded, 0 otherwise.
 */
static inline int gdft_blas_single_thr(void) {
#ifdef __EMSCRIPTEN__
    /* runtime.c BLAS checks !omp_in_parallel() and is automatically single-threaded inside OpenMP regions. */
    return 1;
#else
    return gdft_blas_single_thr_cached();
#endif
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
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .busy = PTHREAD_MUTEX_INITIALIZER,
    .start = PTHREAD_COND_INITIALIZER,
    .done = PTHREAD_COND_INITIALIZER,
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
        *pool = (gdft_pool_state) {
            .lock = PTHREAD_MUTEX_INITIALIZER,
            .busy = PTHREAD_MUTEX_INITIALIZER,
            .start = PTHREAD_COND_INITIALIZER,
            .done = PTHREAD_COND_INITIALIZER,
        };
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

#ifdef GDFT_USE_MPI
#include <mpi.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Distributed communicator handle for MPI or deterministic in-process rank simulation.
 *
 * When compiled with @c GDFT_USE_MPI, wraps an @c MPI_Comm. Otherwise (or inside
 * gdft_comm_sim_run()), wraps either a serial single-rank handle or an in-process
 * multi-rank pthread team that performs strictly rank-ordered reductions.
 */
typedef struct gdft_comm {
    int rank;   /**< Zero-based rank index within this communicator. */
    int size;   /**< Total number of participating ranks (>= 1). */
    int is_mpi; /**< Non-zero when backed by a real MPI communicator. */
    void *impl; /**< Opaque backend pointer (MPI_Comm* or simulator team state). */
} gdft_comm_t;

/** @brief Callback executed concurrently on every simulated rank by gdft_comm_sim_run(). */
typedef int (*gdft_comm_task_fn)(const gdft_comm_t *comm, void *ctx);

/** @brief Return the default world communicator (MPI_COMM_WORLD under GDFT_USE_MPI, else 1-rank serial). */
gdft_comm_t gdft_comm_world(void);

/** @brief Return the zero-based rank index of @p comm (0 if NULL). */
int gdft_comm_rank(const gdft_comm_t *comm);

/** @brief Return the total rank count of @p comm (1 if NULL). */
int gdft_comm_size(const gdft_comm_t *comm);

/** @brief Synchronize all ranks in @p comm; returns 0 on success. */
int gdft_comm_barrier(const gdft_comm_t *comm);

/**
 * @brief Deterministic element-wise double-precision sum across all ranks in @p comm.
 *
 * Supports distinct @p sendbuf / @p recvbuf as well as in-place (@p sendbuf == @p recvbuf).
 * Simulated ranks accumulate in strict rank order (0..size-1) for bit-reproducible sums.
 *
 * @param comm    Communicator handle (NULL acts as 1-rank serial copy).
 * @param sendbuf Input buffer of @p count doubles on this rank.
 * @param recvbuf Output buffer of @p count doubles receiving the global sum on all ranks.
 * @param count   Number of double elements.
 * @return 0 on success, -1 on invalid arguments or collective error.
 */
int gdft_comm_allreduce_sum(const gdft_comm_t *comm, const double *sendbuf, double *recvbuf, int64_t count);

/**
 * @brief Broadcast @p count doubles from @p root to every rank in @p comm.
 * @param comm  Communicator handle (NULL acts as 1-rank no-op).
 * @param buf   Buffer of @p count doubles (input on @p root, output on all other ranks).
 * @param count Number of double elements.
 * @param root  Source rank index in [0, size).
 * @return 0 on success, -1 on invalid arguments or collective error.
 */
int gdft_comm_bcast(const gdft_comm_t *comm, double *buf, int64_t count, int root);

/**
 * @brief Partition a contiguous index range [0, @p total) evenly across ranks in @p comm.
 *
 * First (total % size) ranks receive ceil(total / size) items; remaining ranks receive
 * floor(total / size) items, guaranteeing a disjoint exact cover of [0, total).
 *
 * @param comm      Communicator handle (NULL gives [0, total)).
 * @param total     Total number of work items (>= 0).
 * @param start_out Receives inclusive start index for this rank.
 * @param end_out   Receives exclusive end index for this rank.
 */
void gdft_comm_partition_range(const gdft_comm_t *comm, int64_t total, int64_t *start_out, int64_t *end_out);

/**
 * @brief Execute @p fn concurrently across @p n_ranks deterministic in-process simulated ranks.
 *
 * Each simulated rank receives a distinct @c gdft_comm_t with rank in [0, n_ranks) sharing
 * a pthread sense-reversing barrier and rank-ordered collective staging buffer.
 *
 * @param n_ranks Number of simulated ranks (1..GDFT_MAXPOOL).
 * @param fn      Rank entry callback.
 * @param ctx     Caller-provided shared context pointer.
 * @return 0 if all ranks return 0, non-zero otherwise.
 */
int gdft_comm_sim_run(int n_ranks, gdft_comm_task_fn fn, void *ctx);

/**
 * @brief Execute a distributed XC-grid, DF-K, or MP2 sharded contraction across @p n_ranks simulated ranks.
 *
 * Mode 0: XC-grid weighted Fock contraction V_{mu,nu} = sum_g w_g phi_{g,mu} phi_{g,nu}.
 * Mode 1: DF-K exchange contraction K_{mu,nu} = sum_P sum_k B_{P,mu,k} B_{P,nu,k}.
 * Mode 2: MP2 correlation energy E_mp2 = sum_{i,j,a,b} (ia|jb)(2(ia|jb)-(ib|ja)) / (e_i + e_j - e_a - e_b).
 *
 * @param n_ranks Number of simulated ranks (>= 1).
 * @param mode    Kernel mode (0 = XC grid, 1 = DF-K, 2 = MP2).
 * @param dim_a   Primary work dimension (ngrid for mode 0, naux for mode 1, nocc for mode 2).
 * @param dim_b   Secondary dimension (nao for mode 0/1, nvir for mode 2).
 * @param in_a    First input tensor on rank 0 (broadcast to all ranks).
 * @param in_b    Second input tensor on rank 0 (weights for mode 0, orbital energies for mode 2, NULL for mode 1).
 * @param out_buf Output buffer (dim_b*dim_b for mode 0/1, 1 double for mode 2).
 * @return 0 on success, -1 on invalid arguments.
 */
int gdft_comm_sharded_kernel(int n_ranks, int mode, int64_t dim_a, int64_t dim_b,
    const double *in_a, const double *in_b, double *out_buf);

/**
 * @brief 2D process grid communicator topology for ScaLAPACK-style block-cyclic and SUMMA kernels.
 */
typedef struct gdft_comm_grid2d {
    int prow;             /**< Number of process rows in the 2D grid (>= 1). */
    int pcol;             /**< Number of process columns in the 2D grid (>= 1). */
    int my_row;           /**< Zero-based process row coordinate of this rank in [0, prow). */
    int my_col;           /**< Zero-based process column coordinate of this rank in [0, pcol). */
    gdft_comm_t world;    /**< Underlying world communicator covering prow * pcol ranks. */
    gdft_comm_t row_comm; /**< Row sub-communicator spanning all ranks sharing my_row. */
    gdft_comm_t col_comm; /**< Column sub-communicator spanning all ranks sharing my_col. */
} gdft_comm_grid2d_t;

/**
 * @brief Distributed 3-index density-fitting slab descriptor for B^P_{row, col}.
 *
 * Partitions the auxiliary index P across process rows and the secondary index across
 * process columns so each rank stores only O(1 / (prow * pcol)) of the 3-index tensor.
 */
typedef struct gdft_df_slab {
    int64_t p_start;   /**< Inclusive auxiliary index start owned by this process row. */
    int64_t p_count;   /**< Number of auxiliary functions owned by this process row. */
    int64_t naux_glob; /**< Global auxiliary basis dimension. */
    int64_t row_start; /**< Inclusive primary row index start owned by this process row. */
    int64_t row_count; /**< Number of primary rows owned by this process row. */
    int64_t col_start; /**< Inclusive secondary column index start owned by this process column. */
    int64_t col_count; /**< Number of secondary columns owned by this process column. */
} gdft_df_slab_t;

/** @brief Callback executed concurrently on every rank of a simulated 2D process grid. */
typedef int (*gdft_comm_grid2d_task_fn)(const gdft_comm_grid2d_t *grid, void *ctx);

/**
 * @brief Initialize a @p prow x @p pcol 2D process grid over @p world.
 *
 * Splits @p world into row and column sub-communicators when backed by MPI; for 1x1
 * serial communicators binds row and column communicators directly to @p world.
 *
 * @param world World communicator with size == prow * pcol (NULL acts as 1x1 serial).
 * @param prow  Number of process rows (>= 1).
 * @param pcol  Number of process columns (>= 1).
 * @param grid  Output 2D process grid handle.
 * @return 0 on success, -1 on invalid grid dimensions or communicator split error.
 */
int gdft_comm_grid2d_init(const gdft_comm_t *world, int prow, int pcol, gdft_comm_grid2d_t *grid);

/**
 * @brief Release any MPI sub-communicators owned by @p grid.
 * @param grid 2D process grid handle to finalize (NULL is a no-op).
 */
void gdft_comm_grid2d_free(gdft_comm_grid2d_t *grid);

/**
 * @brief Compute 2D block-cyclic tile ownership for global element (@p row_idx, @p col_idx).
 *
 * Uses ScaLAPACK cyclic block mapping:
 * owner_row = (row_idx / block_r) % prow, owner_col = (col_idx / block_c) % pcol.
 *
 * @param grid          Initialized 2D process grid.
 * @param row_idx       Global row index (>= 0).
 * @param col_idx       Global column index (>= 0).
 * @param block_r       Row block size (>= 1).
 * @param block_c       Column block size (>= 1).
 * @param owner_row_out Optional output for owning process row coordinate.
 * @param owner_col_out Optional output for owning process column coordinate.
 * @return Owning linear rank (owner_row * pcol + owner_col), or -1 on invalid arguments.
 */
int gdft_comm_owner2d(const gdft_comm_grid2d_t *grid, int64_t row_idx, int64_t col_idx,
    int64_t block_r, int64_t block_c, int *owner_row_out, int *owner_col_out);

/**
 * @brief Compute the local 3-index auxiliary-slab partition of B^P_{nrow, ncol} on @p grid.
 *
 * Auxiliary index P in [0, naux) and primary index [0, nrow) are partitioned across process
 * rows (col_comm), and secondary index [0, ncol) is partitioned across process columns (row_comm).
 *
 * @param grid     Initialized 2D process grid.
 * @param naux     Global auxiliary dimension (>= 0).
 * @param nrow     Global primary dimension (>= 0).
 * @param ncol     Global secondary dimension (>= 0).
 * @param slab_out Output local slab descriptor.
 * @return 0 on success, -1 on invalid arguments.
 */
int gdft_comm_df_slab(const gdft_comm_grid2d_t *grid, int64_t naux, int64_t nrow, int64_t ncol,
    gdft_df_slab_t *slab_out);

/**
 * @brief Execute @p fn concurrently across a simulated @p prow x @p pcol 2D process grid.
 *
 * Allocates deterministic rank-ordered row, column, and world pthread teams with zero
 * full-tensor replication across ranks.
 *
 * @param prow Number of process rows (>= 1).
 * @param pcol Number of process columns (>= 1, prow * pcol <= 64).
 * @param fn   Rank entry callback receiving its local @c gdft_comm_grid2d_t.
 * @param ctx  Caller-provided shared context pointer.
 * @return 0 if every rank returns 0, non-zero otherwise.
 */
int gdft_comm_grid2d_sim_run(int prow, int pcol, gdft_comm_grid2d_task_fn fn, void *ctx);

/**
 * @brief Execute a 2D block-cyclic SUMMA or distributed 3-index DF-K / DF-MP2 contraction.
 *
 * Mode 0: SUMMA 2D distributed dgemm C(dim_a, dim_c) = A(dim_a, dim_b) * B(dim_b, dim_c).
 * Mode 1: Distributed 3-index auxiliary-slab DF-K K_{mu,nu} = sum_{P,k} B^P_{mu,k} B^P_{nu,k}
 *         where dim_a = naux, dim_b = nao, dim_c = nocc.
 * Mode 2: Distributed 3-index auxiliary-slab DF-MP2 energy from B^P_{i,a} (naux x nocc x nvir)
 *         and orbital energies eps (nocc + nvir) where dim_a = naux, dim_b = nocc, dim_c = nvir.
 *
 * Every rank holds only its O(1 / (prow * pcol)) local slab with zero full-tensor broadcast.
 *
 * @param prow    Process grid rows (>= 1).
 * @param pcol    Process grid columns (>= 1).
 * @param mode    Kernel mode (0 = SUMMA dgemm, 1 = DF-K slab, 2 = DF-MP2 slab).
 * @param dim_a   First tensor dimension (M for mode 0, naux for mode 1/2).
 * @param dim_b   Second tensor dimension (K for mode 0, nao for mode 1, nocc for mode 2).
 * @param dim_c   Third tensor dimension (N for mode 0, nocc for mode 1, nvir for mode 2).
 * @param in_a    First input tensor (A for mode 0, B^P for mode 1/2).
 * @param in_b    Second input tensor (B for mode 0, NULL for mode 1, eps for mode 2).
 * @param out_buf Output buffer (dim_a*dim_c for mode 0, dim_b*dim_b for mode 1, 1 double for mode 2).
 * @return 0 on success, -1 on invalid arguments.
 */
int gdft_comm_grid2d_kernel(int prow, int pcol, int mode, int64_t dim_a, int64_t dim_b, int64_t dim_c,
    const double *in_a, const double *in_b, double *out_buf);

#ifdef __cplusplus
}
#endif
