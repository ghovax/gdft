/* Distributed MPI communicator abstraction and deterministic multi-rank in-process simulator. */
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stddef.h>

#if !defined(_WIN32) && (!defined(__wasm__) || defined(__EMSCRIPTEN_PTHREADS__))
#include <pthread.h>
#define GDFT_COMM_HAVE_PTHREAD 1
#else
#define GDFT_COMM_HAVE_PTHREAD 0
#endif

enum { _COMM_MAX_SIM_RANKS = 64 };

typedef struct {
    int n_ranks;
    int arrived;
    int epoch;
    int err;
    int64_t stage_cap;
    double *stage; /* (n_ranks * stage_cap) rank-ordered staging buffer */
    double *accum; /* (stage_cap) deterministic reduced result */
#if GDFT_COMM_HAVE_PTHREAD
    pthread_mutex_t mu;
    pthread_cond_t cv;
#endif
} comm_sim_team;

typedef struct {
    comm_sim_team *team;
    gdft_comm_t comm;
    gdft_comm_task_fn fn;
    void *ctx;
    int rc;
} comm_sim_arg;

#ifdef GDFT_USE_MPI
static const MPI_Comm _gdft_world_mpi = MPI_COMM_WORLD;
#endif

gdft_comm_t gdft_comm_world(void) {
    gdft_comm_t c = { 0, 1, 0, NULL };
#ifdef GDFT_USE_MPI
    int init = 0;
    if (MPI_Initialized(&init) == MPI_SUCCESS && init) {
        MPI_Comm_rank(_gdft_world_mpi, &c.rank);
        MPI_Comm_size(_gdft_world_mpi, &c.size);
        c.is_mpi = 1;
        c.impl = (void *)&_gdft_world_mpi;
    }
#endif
    return c;
}

int gdft_comm_rank(const gdft_comm_t *comm) {
    return (comm && comm->rank >= 0) ? comm->rank : 0;
}

int gdft_comm_size(const gdft_comm_t *comm) {
    return (comm && comm->size > 0) ? comm->size : 1;
}

static int sim_barrier_locked(comm_sim_team *t) {
#if GDFT_COMM_HAVE_PTHREAD
    const int ep = t->epoch;
    t->arrived++;
    if (t->arrived == t->n_ranks) {
        t->arrived = 0;
        t->epoch++;
        pthread_cond_broadcast(&t->cv);
        return 1;
    }
    while (t->epoch == ep)
        pthread_cond_wait(&t->cv, &t->mu);
    return 0;
#else
    (void)t;
    return 1;
#endif
}

static int sim_ensure_stage(comm_sim_team *t, int64_t count) {
    if (count <= t->stage_cap)
        return 0;
    double *ns = (double *)realloc(t->stage, (size_t)t->n_ranks * (size_t)count * sizeof(double));
    if (!ns)
        return -1;
    t->stage = ns;
    double *na = (double *)realloc(t->accum, (size_t)count * sizeof(double));
    if (!na)
        return -1;
    t->accum = na;
    t->stage_cap = count;
    return 0;
}

int gdft_comm_barrier(const gdft_comm_t *comm) {
    if (!comm || comm->size <= 1)
        return 0;
#ifdef GDFT_USE_MPI
    if (comm->is_mpi && comm->impl)
        return MPI_Barrier(*(const MPI_Comm *)comm->impl) == MPI_SUCCESS ? 0 : -1;
#endif
#if GDFT_COMM_HAVE_PTHREAD
    comm_sim_team *t = (comm_sim_team *)comm->impl;
    if (!t)
        return -1;
    pthread_mutex_lock(&t->mu);
    sim_barrier_locked(t);
    pthread_mutex_unlock(&t->mu);
    return 0;
#else
    return 0;
#endif
}

int gdft_comm_allreduce_sum(const gdft_comm_t *comm, const double *sendbuf, double *recvbuf, int64_t count) {
    GDFT_SPAN_STAGE(_sp_ar, "mpi", "allreduce_sum");
    if (count < 0 || (count > 0 && (!sendbuf || !recvbuf)))
        return -1;
    if (count == 0)
        return 0;
    if (!comm || comm->size <= 1) {
        if (sendbuf != recvbuf)
            memcpy(recvbuf, sendbuf, (size_t)count * sizeof(double));
        return 0;
    }
#ifdef GDFT_USE_MPI
    if (comm->is_mpi && comm->impl) {
        const void *sbuf = (sendbuf == recvbuf) ? MPI_IN_PLACE : (const void *)sendbuf;
        return MPI_Allreduce(sbuf, recvbuf, (int)count, MPI_DOUBLE, MPI_SUM, *(const MPI_Comm *)comm->impl)
                == MPI_SUCCESS
            ? 0
            : -1;
    }
#endif
#if GDFT_COMM_HAVE_PTHREAD
    comm_sim_team *t = (comm_sim_team *)comm->impl;
    if (!t || comm->rank < 0 || comm->rank >= t->n_ranks)
        return -1;
    pthread_mutex_lock(&t->mu);
    if (sim_ensure_stage(t, count) != 0)
        t->err = -1;
    const int is_last = sim_barrier_locked(t);
    int rc = t->err;
    if (rc == 0)
        memcpy(t->stage + (size_t)comm->rank * (size_t)count, sendbuf, (size_t)count * sizeof(double));
    (void)is_last;
    if (sim_barrier_locked(t) && rc == 0) {
        for (int64_t k = 0; k < count; k++) {
            double acc = 0.0;
            for (int r = 0; r < t->n_ranks; r++)
                acc += t->stage[(size_t)r * (size_t)count + (size_t)k];
            t->accum[k] = acc;
        }
    }
    sim_barrier_locked(t);
    rc = t->err;
    if (rc == 0)
        memcpy(recvbuf, t->accum, (size_t)count * sizeof(double));
    sim_barrier_locked(t);
    pthread_mutex_unlock(&t->mu);
    return rc;
#else
    if (sendbuf != recvbuf)
        memcpy(recvbuf, sendbuf, (size_t)count * sizeof(double));
    return 0;
#endif
}

int gdft_comm_bcast(const gdft_comm_t *comm, double *buf, int64_t count, int root) {
    GDFT_SPAN_STAGE(_sp_bc, "mpi", "bcast");
    if (count < 0 || (count > 0 && !buf))
        return -1;
    const int sz = gdft_comm_size(comm);
    if (root < 0 || root >= sz)
        return -1;
    if (count == 0 || sz <= 1)
        return 0;
#ifdef GDFT_USE_MPI
    if (comm->is_mpi && comm->impl)
        return MPI_Bcast(buf, (int)count, MPI_DOUBLE, root, *(const MPI_Comm *)comm->impl) == MPI_SUCCESS ? 0 : -1;
#endif
#if GDFT_COMM_HAVE_PTHREAD
    comm_sim_team *t = (comm_sim_team *)comm->impl;
    if (!t || comm->rank < 0 || comm->rank >= t->n_ranks)
        return -1;
    pthread_mutex_lock(&t->mu);
    if (sim_ensure_stage(t, count) != 0)
        t->err = -1;
    sim_barrier_locked(t);
    const int rc = t->err;
    if (rc == 0 && comm->rank == root)
        memcpy(t->accum, buf, (size_t)count * sizeof(double));
    sim_barrier_locked(t);
    if (rc == 0 && comm->rank != root)
        memcpy(buf, t->accum, (size_t)count * sizeof(double));
    sim_barrier_locked(t);
    pthread_mutex_unlock(&t->mu);
    return rc;
#else
    return 0;
#endif
}

void gdft_comm_partition_range(const gdft_comm_t *comm, int64_t total, int64_t *start_out, int64_t *end_out) {
    if (!start_out || !end_out)
        return;
    if (total <= 0) {
        *start_out = 0, *end_out = 0;
        return;
    }
    const int rk = gdft_comm_rank(comm);
    const int sz = gdft_comm_size(comm);
    const int64_t base = total / (int64_t)sz;
    const int64_t rem = total % (int64_t)sz;
    const int64_t start = (int64_t)rk * base + (rk < rem ? (int64_t)rk : rem);
    const int64_t len = base + (rk < rem ? 1 : 0);
    *start_out = start;
    *end_out = start + len;
}

#if GDFT_COMM_HAVE_PTHREAD
static void *sim_rank_entry(void *varg) {
    comm_sim_arg *a = (comm_sim_arg *)varg;
    a->rc = a->fn(&a->comm, a->ctx);
    return NULL;
}
#endif

int gdft_comm_sim_run(int n_ranks, gdft_comm_task_fn fn, void *ctx) {
    GDFT_SPAN_STAGE(_sp_sim, "mpi", "sim_run");
    if (!fn || n_ranks < 1 || n_ranks > _COMM_MAX_SIM_RANKS)
        return -1;
    if (n_ranks == 1) {
        gdft_comm_t c = { 0, 1, 0, NULL };
        return fn(&c, ctx);
    }
#if !GDFT_COMM_HAVE_PTHREAD
    return -1;
#else
    comm_sim_team team = { 0 };
    team.n_ranks = n_ranks;
    pthread_mutex_init(&team.mu, NULL);
    pthread_cond_init(&team.cv, NULL);
    comm_sim_arg args[_COMM_MAX_SIM_RANKS];
    pthread_t tids[_COMM_MAX_SIM_RANKS];
    int spawned = 0;
    for (int r = 0; r < n_ranks; r++) {
        args[r].team = &team;
        args[r].comm = (gdft_comm_t) { r, n_ranks, 0, (void *)&team };
        args[r].fn = fn;
        args[r].ctx = ctx;
        args[r].rc = -1;
    }
    for (int r = 1; r < n_ranks; r++) {
        if (pthread_create(&tids[r], NULL, sim_rank_entry, &args[r]) != 0) {
            team.err = -1;
            break;
        }
        spawned++;
    }
    if (spawned == n_ranks - 1)
        args[0].rc = fn(&args[0].comm, ctx);
    for (int r = 1; r <= spawned; r++)
        pthread_join(tids[r], NULL);
    free(team.stage);
    free(team.accum);
    pthread_cond_destroy(&team.cv);
    pthread_mutex_destroy(&team.mu);
    if (spawned != n_ranks - 1 || team.err != 0)
        return -1;
    for (int r = 0; r < n_ranks; r++)
        if (args[r].rc != 0)
            return args[r].rc;
    return 0;
#endif
}

typedef enum {
    COMM_SHARDED_XC_FOCK = 0,
    COMM_SHARDED_DFK = 1,
    COMM_SHARDED_MP2 = 2,
} comm_sharded_mode;

typedef struct {
    comm_sharded_mode mode;
    int64_t dim_a;
    int64_t dim_b;
    const double *in_a;
    const double *in_b;
    double *out_buf;
} sharded_ctx;

static int sharded_worker(const gdft_comm_t *comm, void *vctx) {
    const sharded_ctx *c = (const sharded_ctx *)vctx;
    const int rk = gdft_comm_rank(comm);
    const gdft_mark mk = gdft_arena_mark();
    int rc = 0;
    if (c->mode == COMM_SHARDED_XC_FOCK) {
        /* Mode 0: XC-grid Fock contraction V_{mu,nu} = sum_g w_g phi_{g,mu} phi_{g,nu}. */
        const int64_t ng = c->dim_a, nao = c->dim_b, nn = nao * nao;
        double *phi = gdft_take((size_t)(ng * nao) * sizeof(double));
        double *wts = gdft_take((size_t)ng * sizeof(double));
        double *loc = gdft_take_zeros((size_t)nn * sizeof(double));
        double *glob = gdft_take_zeros((size_t)nn * sizeof(double));
        if (!phi || !wts || !loc || !glob)
            return gdft_arena_free(mk), -1;
        if (rk == 0) {
            memcpy(phi, c->in_a, (size_t)(ng * nao) * sizeof(double));
            memcpy(wts, c->in_b, (size_t)ng * sizeof(double));
        }
        rc = gdft_comm_bcast(comm, phi, ng * nao, 0) || gdft_comm_bcast(comm, wts, ng, 0);
        int64_t g0 = 0, g1 = 0;
        gdft_comm_partition_range(comm, ng, &g0, &g1);
        for (int64_t g = g0; !rc && g < g1; g++) {
            const double wg = wts[g];
            const double *pg = phi + g * nao;
            for (int64_t mu = 0; mu < nao; mu++) {
                const double wpm = wg * pg[mu];
                double *row = loc + mu * nao;
                for (int64_t nu = 0; nu < nao; nu++)
                    row[nu] += wpm * pg[nu];
            }
        }
        if (!rc)
            rc = gdft_comm_allreduce_sum(comm, loc, glob, nn);
        if (!rc && rk == 0)
            memcpy(c->out_buf, glob, (size_t)nn * sizeof(double));
    } else if (c->mode == COMM_SHARDED_DFK) {
        /* Mode 1: DF-K exchange contraction K_{mu,nu} = sum_P sum_k B_{P,mu,k} B_{P,nu,k}. */
        const int64_t naux = c->dim_a, nao = c->dim_b, nn = nao * nao;
        double *bten = gdft_take((size_t)(naux * nn) * sizeof(double));
        double *loc = gdft_take_zeros((size_t)nn * sizeof(double));
        double *glob = gdft_take_zeros((size_t)nn * sizeof(double));
        if (!bten || !loc || !glob)
            return gdft_arena_free(mk), -1;
        if (rk == 0)
            memcpy(bten, c->in_a, (size_t)(naux * nn) * sizeof(double));
        rc = gdft_comm_bcast(comm, bten, naux * nn, 0);
        int64_t p0 = 0, p1 = 0;
        gdft_comm_partition_range(comm, naux, &p0, &p1);
        for (int64_t p = p0; !rc && p < p1; p++) {
            const double *bp = bten + p * nn;
            for (int64_t mu = 0; mu < nao; mu++) {
                const double *rmu = bp + mu * nao;
                for (int64_t nu = 0; nu < nao; nu++) {
                    const double *rnu = bp + nu * nao;
                    double s = 0.0;
                    for (int64_t k = 0; k < nao; k++)
                        s += rmu[k] * rnu[k];
                    loc[mu * nao + nu] += s;
                }
            }
        }
        if (!rc)
            rc = gdft_comm_allreduce_sum(comm, loc, glob, nn);
        if (!rc && rk == 0)
            memcpy(c->out_buf, glob, (size_t)nn * sizeof(double));
    } else if (c->mode == COMM_SHARDED_MP2) {
        /* Mode 2: MP2 correlation energy sharded over occupied pairs (i, j). */
        const int64_t o = c->dim_a, v = c->dim_b, ov = o * v;
        double *eri = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *eps = gdft_take((size_t)(o + v) * sizeof(double));
        if (!eri || !eps)
            return gdft_arena_free(mk), -1;
        if (rk == 0) {
            memcpy(eri, c->in_a, (size_t)(ov * ov) * sizeof(double));
            memcpy(eps, c->in_b, (size_t)(o + v) * sizeof(double));
        }
        rc = gdft_comm_bcast(comm, eri, ov * ov, 0) || gdft_comm_bcast(comm, eps, o + v, 0);
        int64_t p0 = 0, p1 = 0;
        gdft_comm_partition_range(comm, o * o, &p0, &p1);
        double e_loc = 0.0, e_glob = 0.0;
        for (int64_t ij = p0; !rc && ij < p1; ij++) {
            const int64_t i = ij / o, j = ij % o;
            const double eij = eps[i] + eps[j];
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps[o + a];
                for (int64_t b = 0; b < v; b++) {
                    const double ia_jb = eri[(i * v + a) * ov + (j * v + b)];
                    const double ib_ja = eri[(i * v + b) * ov + (j * v + a)];
                    const double den = eija - eps[o + b];
                    if (fabs(den) > 1e-14)
                        e_loc += ia_jb * (2.0 * ia_jb - ib_ja) / den;
                }
            }
        }
        if (!rc)
            rc = gdft_comm_allreduce_sum(comm, &e_loc, &e_glob, 1);
        if (!rc && rk == 0)
            c->out_buf[0] = e_glob;
    } else {
        rc = -1;
    }
    gdft_arena_free(mk);
    return rc;
}

int gdft_comm_sharded_kernel(int n_ranks, int mode, int64_t dim_a, int64_t dim_b,
    const double *in_a, const double *in_b, double *out_buf) {
    GDFT_SPAN_STAGE(_sp_sh, "mpi", "sharded_kernel");
    if (n_ranks < 1 || dim_a <= 0 || dim_b <= 0 || !in_a || !out_buf)
        return -1;
    if (mode < COMM_SHARDED_XC_FOCK || mode > COMM_SHARDED_MP2)
        return -1;
    if ((mode == COMM_SHARDED_XC_FOCK || mode == COMM_SHARDED_MP2) && !in_b)
        return -1;
    sharded_ctx ctx = { .mode = (comm_sharded_mode)mode, .dim_a = dim_a, .dim_b = dim_b, .in_a = in_a, .in_b = in_b, .out_buf = out_buf };
    return gdft_comm_sim_run(n_ranks, sharded_worker, &ctx);
}

static void comm_sim_team_init(comm_sim_team *t, int n_ranks) {
    memset(t, 0, sizeof(*t));
    t->n_ranks = n_ranks;
#if GDFT_COMM_HAVE_PTHREAD
    pthread_mutex_init(&t->mu, NULL);
    pthread_cond_init(&t->cv, NULL);
#endif
}

static void comm_sim_team_destroy(comm_sim_team *t) {
    free(t->stage);
    free(t->accum);
    t->stage = NULL;
    t->accum = NULL;
#if GDFT_COMM_HAVE_PTHREAD
    pthread_mutex_destroy(&t->mu);
    pthread_cond_destroy(&t->cv);
#endif
}

int gdft_comm_grid2d_init(const gdft_comm_t *world, int prow, int pcol, gdft_comm_grid2d_t *grid) {
    if (!grid || prow < 1 || pcol < 1)
        return -1;
    gdft_comm_t w = world ? *world : gdft_comm_world();
    if (w.size != prow * pcol || w.rank < 0 || w.rank >= w.size)
        return -1;
    memset(grid, 0, sizeof(*grid));
    grid->prow = prow;
    grid->pcol = pcol;
    grid->my_row = w.rank / pcol;
    grid->my_col = w.rank % pcol;
    grid->world = w;
    if (w.is_mpi) {
#ifdef GDFT_USE_MPI
        MPI_Comm *rc = (MPI_Comm *)malloc(sizeof(MPI_Comm));
        MPI_Comm *cc = (MPI_Comm *)malloc(sizeof(MPI_Comm));
        if (!rc || !cc) {
            free(rc), free(cc);
            return -1;
        }
        const MPI_Comm mw = *(const MPI_Comm *)w.impl;
        if (MPI_Comm_split(mw, grid->my_row, grid->my_col, rc) != MPI_SUCCESS
            || MPI_Comm_split(mw, grid->my_col, grid->my_row, cc) != MPI_SUCCESS) {
            free(rc), free(cc);
            return -1;
        }
        grid->row_comm = (gdft_comm_t){ grid->my_col, pcol, 1, rc };
        grid->col_comm = (gdft_comm_t){ grid->my_row, prow, 1, cc };
        return 0;
#else
        return -1;
#endif
    }
    if (w.size == 1) {
        grid->row_comm = w;
        grid->col_comm = w;
        return 0;
    }
    return -1;
}

void gdft_comm_grid2d_free(gdft_comm_grid2d_t *grid) {
    if (!grid)
        return;
#ifdef GDFT_USE_MPI
    if (grid->world.is_mpi) {
        if (grid->row_comm.impl) {
            MPI_Comm_free((MPI_Comm *)grid->row_comm.impl);
            free(grid->row_comm.impl);
        }
        if (grid->col_comm.impl) {
            MPI_Comm_free((MPI_Comm *)grid->col_comm.impl);
            free(grid->col_comm.impl);
        }
    }
#endif
    memset(grid, 0, sizeof(*grid));
}

int gdft_comm_owner2d(const gdft_comm_grid2d_t *grid, int64_t row_idx, int64_t col_idx,
    int64_t block_r, int64_t block_c, int *owner_row_out, int *owner_col_out) {
    if (!grid || grid->prow < 1 || grid->pcol < 1 || row_idx < 0 || col_idx < 0 || block_r < 1 || block_c < 1)
        return -1;
    const int r = (int)((row_idx / block_r) % grid->prow);
    const int c = (int)((col_idx / block_c) % grid->pcol);
    if (owner_row_out)
        *owner_row_out = r;
    if (owner_col_out)
        *owner_col_out = c;
    return r * grid->pcol + c;
}

int gdft_comm_df_slab(const gdft_comm_grid2d_t *grid, int64_t naux, int64_t nrow, int64_t ncol,
    gdft_df_slab_t *slab_out) {
    if (!grid || !slab_out || naux < 0 || nrow < 0 || ncol < 0 || grid->prow < 1 || grid->pcol < 1)
        return -1;
    int64_t p0 = 0, p1 = 0, r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    gdft_comm_partition_range(&grid->col_comm, naux, &p0, &p1);
    gdft_comm_partition_range(&grid->col_comm, nrow, &r0, &r1);
    gdft_comm_partition_range(&grid->row_comm, ncol, &c0, &c1);
    slab_out->p_start = p0;
    slab_out->p_count = p1 - p0;
    slab_out->naux_glob = naux;
    slab_out->row_start = r0;
    slab_out->row_count = r1 - r0;
    slab_out->col_start = c0;
    slab_out->col_count = c1 - c0;
    return 0;
}

typedef struct {
    gdft_comm_grid2d_t grid;
    gdft_comm_grid2d_task_fn fn;
    void *ctx;
    int rc;
} comm_grid2d_arg;

static void *sim_grid2d_entry(void *varg) {
    comm_grid2d_arg *a = (comm_grid2d_arg *)varg;
    a->rc = a->fn(&a->grid, a->ctx);
    return NULL;
}

int gdft_comm_grid2d_sim_run(int prow, int pcol, gdft_comm_grid2d_task_fn fn, void *ctx) {
    GDFT_SPAN_STAGE(_sp_g2d, "mpi", "grid2d_sim_run");
    const int n_ranks = prow * pcol;
    if (!fn || prow < 1 || pcol < 1 || n_ranks > _COMM_MAX_SIM_RANKS)
        return -1;
    if (n_ranks == 1) {
        gdft_comm_grid2d_t g;
        gdft_comm_t w = { 0, 1, 0, NULL };
        if (gdft_comm_grid2d_init(&w, 1, 1, &g) != 0)
            return -1;
        return fn(&g, ctx);
    }
#if !GDFT_COMM_HAVE_PTHREAD
    return -1;
#else
    comm_sim_team world_t, row_t[_COMM_MAX_SIM_RANKS], col_t[_COMM_MAX_SIM_RANKS];
    comm_sim_team_init(&world_t, n_ranks);
    for (int r = 0; r < prow; r++)
        comm_sim_team_init(&row_t[r], pcol);
    for (int c = 0; c < pcol; c++)
        comm_sim_team_init(&col_t[c], prow);

    comm_grid2d_arg args[_COMM_MAX_SIM_RANKS];
    pthread_t th[_COMM_MAX_SIM_RANKS];
    int spawned = 0;
    for (int rk = 0; rk < n_ranks; rk++) {
        const int r = rk / pcol, c = rk % pcol;
        args[rk].grid = (gdft_comm_grid2d_t){
            .prow = prow,
            .pcol = pcol,
            .my_row = r,
            .my_col = c,
            .world = { rk, n_ranks, 0, &world_t },
            .row_comm = { c, pcol, 0, &row_t[r] },
            .col_comm = { r, prow, 0, &col_t[c] },
        };
        args[rk].fn = fn;
        args[rk].ctx = ctx;
        args[rk].rc = 0;
    }
    for (int rk = 1; rk < n_ranks; rk++) {
        if (pthread_create(&th[rk], NULL, sim_grid2d_entry, &args[rk]) != 0) {
            world_t.err = -1;
            break;
        }
        spawned++;
    }
    if (spawned == n_ranks - 1)
        sim_grid2d_entry(&args[0]);
    for (int rk = 1; rk <= spawned; rk++)
        pthread_join(th[rk], NULL);

    int rc = (spawned == n_ranks - 1) ? 0 : -1;
    for (int rk = 0; rk < n_ranks; rk++)
        if (args[rk].rc != 0)
            rc = args[rk].rc;
    comm_sim_team_destroy(&world_t);
    for (int r = 0; r < prow; r++)
        comm_sim_team_destroy(&row_t[r]);
    for (int c = 0; c < pcol; c++)
        comm_sim_team_destroy(&col_t[c]);
    return rc;
#endif
}

typedef enum {
    COMM_GRID2D_SUMMA_DGEMM = 0,
    COMM_GRID2D_DFK_SLAB = 1,
    COMM_GRID2D_DFMP2_SLAB = 2,
} comm_grid2d_mode;

typedef struct {
    comm_grid2d_mode mode;
    int64_t dim_a;
    int64_t dim_b;
    int64_t dim_c;
    const double *in_a;
    const double *in_b;
    double *out_buf;
} grid2d_kernel_ctx;

static void comm_rank_range(int rk, int sz, int64_t total, int64_t *s_out, int64_t *e_out) {
    const int64_t q = total / sz, rem = total % sz;
    const int64_t s = (int64_t)rk * q + ((int64_t)rk < rem ? (int64_t)rk : rem);
    *s_out = s;
    *e_out = s + q + ((int64_t)rk < rem ? 1 : 0);
}

static int grid2d_summa_dgemm(const gdft_comm_grid2d_t *g, const grid2d_kernel_ctx *c) {
    GDFT_SPAN_STAGE(_sp_summa, "mpi", "summa_dgemm");
    const gdft_mark mk = gdft_arena_mark();
    const int64_t m = c->dim_a, k_tot = c->dim_b, n = c->dim_c;
    int64_t r0 = 0, r1 = 0, c0 = 0, c1 = 0, ka0 = 0, ka1 = 0, kb0 = 0, kb1 = 0;
    gdft_comm_partition_range(&g->col_comm, m, &r0, &r1);
    gdft_comm_partition_range(&g->row_comm, n, &c0, &c1);
    gdft_comm_partition_range(&g->row_comm, k_tot, &ka0, &ka1);
    gdft_comm_partition_range(&g->col_comm, k_tot, &kb0, &kb1);
    const int64_t ml = r1 - r0, nl = c1 - c0, kal = ka1 - ka0, kbl = kb1 - kb0;
    const int64_t k_max_c = (k_tot + g->pcol - 1) / g->pcol;
    const int64_t k_max_r = (k_tot + g->prow - 1) / g->prow;
    double *a_loc = gdft_take((size_t)(ml * (kal > 0 ? kal : 1) + 1) * sizeof(double));
    double *b_loc = gdft_take((size_t)((kbl > 0 ? kbl : 1) * nl + 1) * sizeof(double));
    double *c_loc = gdft_take_zeros((size_t)(ml * nl + 1) * sizeof(double));
    double *a_pan = gdft_take((size_t)(ml * (k_max_c > 0 ? k_max_c : 1) + 1) * sizeof(double));
    double *b_pan = gdft_take((size_t)((k_max_r > 0 ? k_max_r : 1) * nl + 1) * sizeof(double));
    if (!a_loc || !b_loc || !c_loc || !a_pan || !b_pan)
        return gdft_arena_free(mk), -1;
    for (int64_t i = 0; i < ml; i++)
        for (int64_t k = 0; k < kal; k++)
            a_loc[i * kal + k] = c->in_a[(r0 + i) * k_tot + (ka0 + k)];
    for (int64_t k = 0; k < kbl; k++)
        for (int64_t j = 0; j < nl; j++)
            b_loc[k * nl + j] = c->in_b[(kb0 + k) * n + (c0 + j)];

    int rc = 0;
    /* SUMMA panel broadcasts along row_comm and col_comm; zero full-matrix replication. */
    for (int pr = 0; !rc && pr < g->prow; pr++) {
        int64_t br0 = 0, br1 = 0;
        comm_rank_range(pr, g->prow, k_tot, &br0, &br1);
        const int64_t bk = br1 - br0;
        if (bk <= 0)
            continue;
        if (g->my_row == pr)
            memcpy(b_pan, b_loc, (size_t)(bk * nl) * sizeof(double));
        rc = gdft_comm_bcast(&g->col_comm, b_pan, bk * nl, pr);
        for (int pc = 0; !rc && pc < g->pcol; pc++) {
            int64_t ac0 = 0, ac1 = 0;
            comm_rank_range(pc, g->pcol, k_tot, &ac0, &ac1);
            const int64_t o0 = ac0 > br0 ? ac0 : br0;
            const int64_t o1 = ac1 < br1 ? ac1 : br1;
            const int64_t ok = o1 - o0;
            if (ok <= 0)
                continue;
            if (g->my_col == pc) {
                for (int64_t i = 0; i < ml; i++)
                    memcpy(a_pan + i * ok, a_loc + i * kal + (o0 - ac0), (size_t)ok * sizeof(double));
            }
            rc = gdft_comm_bcast(&g->row_comm, a_pan, ml * ok, pc);
            if (!rc) {
                const double *bp = b_pan + (o0 - br0) * nl;
                for (int64_t i = 0; i < ml; i++) {
                    const double *ar = a_pan + i * ok;
                    double *cr = c_loc + i * nl;
                    for (int64_t k = 0; k < ok; k++) {
                        const double av = ar[k];
                        const double *br = bp + k * nl;
                        for (int64_t j = 0; j < nl; j++)
                            cr[j] += av * br[j];
                    }
                }
            }
        }
    }
    if (!rc) {
        for (int64_t i = 0; i < ml; i++)
            memcpy(c->out_buf + (r0 + i) * n + c0, c_loc + i * nl, (size_t)nl * sizeof(double));
    }
    gdft_arena_free(mk);
    return rc;
}

static int grid2d_dfk_slab(const gdft_comm_grid2d_t *g, const grid2d_kernel_ctx *c) {
    GDFT_SPAN_STAGE(_sp_dfk, "mpi", "dfk_slab2d");
    const gdft_mark mk = gdft_arena_mark();
    const int64_t naux = c->dim_a, nao = c->dim_b, nocc = c->dim_c, nn = nao * nao;
    gdft_df_slab_t sl;
    if (gdft_comm_df_slab(g, naux, nao, nocc, &sl) != 0)
        return gdft_arena_free(mk), -1;
    const int64_t pl = sl.p_count, kl = sl.col_count;
    double *b_loc = gdft_take((size_t)(pl * nao * (kl > 0 ? kl : 1) + 1) * sizeof(double));
    double *k_loc = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_row = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_glob = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!b_loc || !k_loc || !k_row || !k_glob)
        return gdft_arena_free(mk), -1;
    for (int64_t p = 0; p < pl; p++) {
        const double *src_p = c->in_a + (sl.p_start + p) * (nao * nocc);
        double *dst_p = b_loc + p * (nao * kl);
        for (int64_t mu = 0; mu < nao; mu++)
            for (int64_t k = 0; k < kl; k++)
                dst_p[mu * kl + k] = src_p[mu * nocc + (sl.col_start + k)];
    }
    for (int64_t p = 0; p < pl; p++) {
        const double *bp = b_loc + p * (nao * kl);
        for (int64_t mu = 0; mu < nao; mu++) {
            const double *rmu = bp + mu * kl;
            for (int64_t nu = mu; nu < nao; nu++) {
                const double *rnu = bp + nu * kl;
                double s = 0.0;
                for (int64_t k = 0; k < kl; k++)
                    s += rmu[k] * rnu[k];
                k_loc[mu * nao + nu] += s;
            }
        }
    }
    for (int64_t mu = 0; mu < nao; mu++)
        for (int64_t nu = mu + 1; nu < nao; nu++)
            k_loc[nu * nao + mu] = k_loc[mu * nao + nu];
    int rc = gdft_comm_allreduce_sum(&g->row_comm, k_loc, k_row, nn);
    if (!rc)
        rc = gdft_comm_allreduce_sum(&g->col_comm, k_row, k_glob, nn);
    if (!rc && g->world.rank == 0)
        memcpy(c->out_buf, k_glob, (size_t)nn * sizeof(double));
    gdft_arena_free(mk);
    return rc;
}

static int grid2d_dfmp2_slab(const gdft_comm_grid2d_t *g, const grid2d_kernel_ctx *c) {
    GDFT_SPAN_STAGE(_sp_mp2, "mpi", "dfmp2_slab2d");
    const gdft_mark mk = gdft_arena_mark();
    const int64_t naux = c->dim_a, o = c->dim_b, v = c->dim_c, vv = v * v;
    gdft_df_slab_t sl;
    if (gdft_comm_df_slab(g, naux, v, o, &sl) != 0)
        return gdft_arena_free(mk), -1;
    const int64_t pl = sl.p_count, il = sl.col_count;
    const int64_t max_il = (o + g->pcol - 1) / g->pcol;
    double *b_loc = gdft_take((size_t)(pl * (il > 0 ? il : 1) * v + 1) * sizeof(double));
    double *b_pan = gdft_take((size_t)(pl * (max_il > 0 ? max_il : 1) * v + 1) * sizeof(double));
    double *i_part = gdft_take((size_t)(vv + 1) * sizeof(double));
    double *i_full = gdft_take((size_t)(vv + 1) * sizeof(double));
    if (!b_loc || !b_pan || !i_part || !i_full)
        return gdft_arena_free(mk), -1;
    for (int64_t p = 0; p < pl; p++) {
        const double *src_p = c->in_a + (sl.p_start + p) * (o * v);
        double *dst_p = b_loc + p * (il * v);
        for (int64_t ii = 0; ii < il; ii++)
            memcpy(dst_p + ii * v, src_p + (sl.col_start + ii) * v, (size_t)v * sizeof(double));
    }
    double e_loc = 0.0;
    int rc = 0;
    for (int cb = 0; !rc && cb < g->pcol; cb++) {
        int64_t j0 = 0, j1 = 0;
        comm_rank_range(cb, g->pcol, o, &j0, &j1);
        const int64_t jl = j1 - j0;
        if (jl <= 0)
            continue;
        if (g->my_col == cb && pl > 0)
            memcpy(b_pan, b_loc, (size_t)(pl * jl * v) * sizeof(double));
        if (pl > 0)
            rc = gdft_comm_bcast(&g->row_comm, b_pan, pl * jl * v, cb);
        for (int64_t ii = 0; !rc && ii < il; ii++) {
            const int64_t gi = sl.col_start + ii;
            for (int64_t jj = 0; !rc && jj < jl; jj++) {
                const int64_t gj = j0 + jj;
                memset(i_part, 0, (size_t)vv * sizeof(double));
                for (int64_t p = 0; p < pl; p++) {
                    const double *bi = b_loc + (p * il + ii) * v;
                    const double *bj = b_pan + (p * jl + jj) * v;
                    for (int64_t a = 0; a < v; a++) {
                        const double bia = bi[a];
                        double *row = i_part + a * v;
                        for (int64_t b = 0; b < v; b++)
                            row[b] += bia * bj[b];
                    }
                }
                rc = gdft_comm_allreduce_sum(&g->col_comm, i_part, i_full, vv);
                if (!rc && g->my_row == 0) {
                    const double eij = c->in_b[gi] + c->in_b[gj];
                    for (int64_t a = 0; a < v; a++) {
                        const double eija = eij - c->in_b[o + a];
                        for (int64_t b = 0; b < v; b++) {
                            const double ia_jb = i_full[a * v + b];
                            const double ib_ja = i_full[b * v + a];
                            const double den = eija - c->in_b[o + b];
                            if (fabs(den) > 1e-14)
                                e_loc += ia_jb * (2.0 * ia_jb - ib_ja) / den;
                        }
                    }
                }
            }
        }
    }
    double e_glob = 0.0;
    if (!rc)
        rc = gdft_comm_allreduce_sum(&g->world, &e_loc, &e_glob, 1);
    if (!rc && g->world.rank == 0)
        c->out_buf[0] = e_glob;
    gdft_arena_free(mk);
    return rc;
}

static int grid2d_kernel_worker(const gdft_comm_grid2d_t *g, void *vctx) {
    const grid2d_kernel_ctx *c = (const grid2d_kernel_ctx *)vctx;
    if (c->mode == COMM_GRID2D_SUMMA_DGEMM)
        return grid2d_summa_dgemm(g, c);
    if (c->mode == COMM_GRID2D_DFK_SLAB)
        return grid2d_dfk_slab(g, c);
    if (c->mode == COMM_GRID2D_DFMP2_SLAB)
        return grid2d_dfmp2_slab(g, c);
    return -1;
}

int gdft_comm_grid2d_kernel(int prow, int pcol, int mode, int64_t dim_a, int64_t dim_b, int64_t dim_c,
    const double *in_a, const double *in_b, double *out_buf) {
    GDFT_SPAN_STAGE(_sp_g2k, "mpi", "grid2d_kernel");
    if (prow < 1 || pcol < 1 || dim_a <= 0 || dim_b <= 0 || dim_c <= 0 || !in_a || !out_buf)
        return -1;
    if (mode < COMM_GRID2D_SUMMA_DGEMM || mode > COMM_GRID2D_DFMP2_SLAB)
        return -1;
    if ((mode == COMM_GRID2D_SUMMA_DGEMM || mode == COMM_GRID2D_DFMP2_SLAB) && !in_b)
        return -1;
    grid2d_kernel_ctx ctx = { .mode = (comm_grid2d_mode)mode, .dim_a = dim_a, .dim_b = dim_b, .dim_c = dim_c,
        .in_a = in_a, .in_b = in_b, .out_buf = out_buf };
    return gdft_comm_grid2d_sim_run(prow, pcol, grid2d_kernel_worker, &ctx);
}
