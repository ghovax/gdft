/* Distributed MPI communicator abstraction and deterministic multi-rank in-process simulator. */
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stddef.h>

#if !defined(__wasm__) || defined(__EMSCRIPTEN_PTHREADS__)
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
static MPI_Comm _gdft_world_mpi = MPI_COMM_WORLD;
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

typedef struct {
    int mode;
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
    if (c->mode == 0) {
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
    } else if (c->mode == 1) {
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
    } else if (c->mode == 2) {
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
    if ((mode == 0 || mode == 2) && !in_b)
        return -1;
    if (mode < 0 || mode > 2)
        return -1;
    sharded_ctx ctx = { .mode = mode, .dim_a = dim_a, .dim_b = dim_b, .in_a = in_a, .in_b = in_b, .out_buf = out_buf };
    return gdft_comm_sim_run(n_ranks, sharded_worker, &ctx);
}
