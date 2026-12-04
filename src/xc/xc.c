#include "../../include/gdft/gdft_becke.h"
#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft_drv.h"
#include "gdft/gdft_align.h"
#include "gdft_align.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_contract.h"
#include "gdft_hint.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include <math.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

/* Types, limits, and small helpers shared by every unit of the library.
 *
 * One thread owns one spatially compact grid block at a time: it screens shells, evaluates the basis, contracts
 * densities, evaluates the functional, and accumulates its results privately. BLAS runs single-threaded inside each
 * worker. libxc and CBLAS (ILP64) entry points are passed in as function pointers.
 */

#define INTERNAL __attribute__((visibility("hidden")))
#define MAX_ORDER 8 /* derivative order + 1 */
#define MAX_POWER 24 /* highest momentum + derivative order + 1 */
#define CHUNK 256 /* upper bound on points per block */
#define SIMD _Pragma("omp simd")

enum { LDA = 0,
    GGA = 1,
    MGGA = 2 }; /* quadrature level */

/* Block layout shared by every pass: grid blocks, their points, and an optional basis-value cache. */

static inline int64_t comp_cnt(int order) { return (order + 1) * (order + 2) * (order + 3) / 6; }

/* Shell screening, basis evaluation on a block of points, and the per-worker block evaluator. */

typedef struct {
    float *phi, *mono;
    int64_t *fns, *shs, *geom; /* geometric: functions of the screened shells */
} eval_t;

INTERNAL int64_t scr_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int64_t *fns, int64_t *shs,
    int64_t *nshell);
INTERNAL void eval_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int order, float *restrict phi,
    int64_t cs, int64_t fs, const int64_t *shs, int64_t nact_sh,
    float *restrict monos);
INTERNAL int eval_scr(eval_t *e, const gdft_xcbas *b, int order);
INTERNAL void blk_pts(const gdft_xcgrid *g, int64_t blk, float *xyz, int64_t *np);
INTERNAL const float *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, int64_t *na,
    int64_t *np);

/* Densities of one block. */

typedef struct {
    float *dsub, *x, *csub, *psi;
} dens_t;

typedef struct {
    float rho[CHUNK], grad[3][CHUNK], tau[CHUNK];
} vals_t __attribute__((aligned(64)));

INTERNAL void xc_gather(const float *d, int64_t n, const int64_t *fns, int64_t na, float *out);
INTERNAL void blk_dens(const gdft_blas *blas, const eval_t *e, dens_t *s, const float *phi, int64_t n, int64_t na,
    int64_t np, int level, const float *d, const float *occ, int64_t no, vals_t *v);
INTERNAL int dens_scr(dens_t *s, int64_t n);

/* Functional component table, its kernels, and pointwise evaluation. */

typedef struct {
    float lda_ex, wigner, fermi, gamma, beta_over_gamma, curv, two_four_thirds;
} const_t;

typedef struct {
    float exc[CHUNK], vr[2 * CHUNK], vs[3 * CHUNK], vt[2 * CHUNK];
} deriv_t;

INTERNAL const_t consts(void);
INTERNAL void slater(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho,
    float *restrict exc, float *restrict vr);
INTERNAL void pw92(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho,
    float *restrict exc, float *restrict vr);
INTERNAL void pbe_x(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho,
    const float *sigma, float *restrict exc, float *restrict vr, float *restrict vs);
INTERNAL void pbe_c(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho,
    const float *sigma, float *restrict exc, float *restrict vr, float *restrict vs);
INTERNAL void b3lyp(const const_t *k, int64_t np, float wt, const float *rho, const float *sigma,
    float *restrict exc, float *restrict vr, float *restrict vs);
INTERNAL void blk_xcfun(const gdft_xcfun *xc, const const_t *k, int64_t nspin, int level, int64_t np,
    const vals_t *v, deriv_t *d);

/* Weighted pointwise potentials of one block. */

/* Weighted potential of one block: v0 = w dF/drho, vg = w dF/dgrad, vt = w dF/dtau. */
typedef struct {
    float v0[CHUNK], vg[3][CHUNK], vt[CHUNK];
} wtd_t __attribute__((aligned(64)));

INTERNAL void blk_wts(int64_t nspin, int64_t spin, int level, int64_t np, const float *w, const deriv_t *d,
    const vals_t *v, wtd_t *out);
INTERNAL void field_wts(const float *fields, int64_t npt, int64_t h0, int level, int64_t np, const float *w,
    wtd_t *out);

/* Arguments shared by the grid passes and the BLAS thread discipline around them. */

/* Arguments of every grid pass. */
typedef struct {
    const gdft_xcbas *basis;
    const gdft_xcgrid *grid;
    const gdft_xcfun *xc;
    const gdft_blas *blas;
    const_t k;
    int64_t nmat;
    int level;
    const float *dens, *fields;
    const float *const *occ;
    const int64_t *nocc;
    float *out, *parts;
    float *sums; /* (nthreads, 8) */
    int64_t stride;
    int64_t next;
    /* Worker count of this pass: the stripe width of the accumulating block loops, so each worker's subset of blocks,
     * and therefore its single-precision partial sums, repeat bit for bit between runs. */
    int thrs;
    int failed;
} pass_t;

INTERNAL void run_pass(pass_t *job, int nthreads, wrk_fn wrk);

/* Small dense helpers for the nuclear Hessian. */

/* out[i, f, p] = sum_k values[k, f, p] weights[i, k, p] over the leading ncomp components. */
void gdft_xc_combine(const float *restrict vals, int64_t ncomp, int64_t nf, int64_t np, const float *restrict wts, int64_t nitem,
    float *restrict out) {
    GDFT_SPAN_FN("xc");
    for (int64_t i = 0; i < nitem; i++)
        for (int64_t f = 0; f < nf; f++) {
            float *restrict tgt = out + (i * nf + f) * np;
            for (int64_t k = 0; k < ncomp; k++) {
                const float *restrict v = vals + (k * nf + f) * np;
                const float *restrict w = wts + (i * ncomp + k) * np;
                if (k == 0) {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] = v[p] * w[p];
                } else {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] += v[p] * w[p];
                }
            }
        }
}

/* target[ix_(indices, indices)] += block for every matrix of a stack. */
void gdft_xc_sadd(float *tgt, int64_t n, const int64_t *restrict idx, int64_t m, const float *blk,
    int64_t count) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    for (int64_t c = 0; c < count; c++)
        for (int64_t i = 0; i < m; i++) {
            float *row = tgt + (c * n + idx[i]) * n;
            const float *src = blk + (c * m + i) * m;
            for (int64_t j = 0; j < m; j++)
                row[idx[j]] += src[j];
        }
}

/* Densities, gradients, and kinetic-energy densities, per block and on the whole grid. */

/* The screened functions of a block come in runs of consecutive indices, so that gathers and scatters are contiguous
 * copies and additions instead of indexed accesses. */
static inline int64_t run_end(const int64_t *fns, int64_t na, int64_t r0) {
    int64_t r1 = r0 + 1;
    while (r1 < na && fns[r1] == fns[r1 - 1] + 1)
        r1++;
    return r1;
}

/* out[j] = row[fns[j]] */
static inline void gather_cols(const int64_t *restrict fns, int64_t na, const float *restrict row, float *restrict out) {
    for (int64_t r0 = 0, r1; r0 < na; r0 = r1) {
        r1 = run_end(fns, na, r0);
        const float *restrict src = row + fns[r0];
        float *restrict dst = out + r0;
        SIMD for (int64_t k = 0; k < r1 - r0; k++) dst[k] = src[k];
    }
}

/* row[fns[j]] += src[j] */
static inline void add_cols(const int64_t *restrict fns, int64_t na, const float *restrict src, float *restrict row) {
    for (int64_t r0 = 0, r1; r0 < na; r0 = r1) {
        r1 = run_end(fns, na, r0);
        float *restrict dst = row + fns[r0];
        const float *restrict add = src + r0;
        SIMD for (int64_t k = 0; k < r1 - r0; k++) dst[k] += add[k];
    }
}

/* out[i] = occ[fns[i]] for rows of no occupied coefficients */
static inline void occ_rows(const int64_t *fns, int64_t na, int64_t no, const float *occ, float *out) {
    for (int64_t i = 0; i < na; i++) {
        const float *restrict src = occ + fns[i] * no;
        float *restrict dst = out + i * no;
        SIMD for (int64_t k = 0; k < no; k++) dst[k] = src[k];
    }
}

static void scatter_square(const int64_t *restrict fns, int64_t na, int64_t n, const float *blk, float *tgt) {
    for (int64_t i = 0; i < na; i++)
        add_cols(fns, na, blk + i * na, tgt + fns[i] * n);
}

void xc_gather(const float *d, int64_t n, const int64_t *restrict fns, int64_t na, float *out) {
    for (int64_t i = 0; i < na; i++)
        gather_cols(fns, na, d + fns[i] * n, out + i * na);
}

/* rho, gradient, and tau of one symmetric density from basis values, in orbital space when that is cheaper. */
void blk_dens(const gdft_blas *restrict blas, const eval_t *restrict e, dens_t *restrict s, const float *phi, int64_t n, int64_t na,
    int64_t np, int level, const float *d, const float *occ, int64_t no, vals_t *restrict v) {
    const int ncomp = level ? 4 : 1;
    memset(v->rho, 0, sizeof(float) * (size_t)np);
    memset(v->tau, 0, sizeof(float) * (size_t)np);
    for (int a = 0; a < 3; a++)
        memset(v->grad[a], 0, sizeof(float) * (size_t)np);
    if (occ && no > 0 && (level == GGA ? 8 : 2) * no < na) {
        const float *cmat = na == n ? occ : s->csub;
        if (na != n)
            occ_rows(e->fns, na, no, occ, s->csub);
        for (int c = 0; c < ncomp; c++)
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0f, cmat, no, phi + c * na * np, np, 0.0f,
                s->psi + c * no * np, np);
        for (int64_t i = 0; i < no; i++) {
            const float *restrict psi = s->psi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) v->rho[p] += psi[p] * psi[p];
            for (int a = 0; a < ncomp - 1; a++) {
                const float *restrict g = s->psi + ((a + 1) * no + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) v->grad[a][p] += 2.0f * psi[p] * g[p];
                if (level == MGGA)
                    SIMD for (int64_t p = 0; p < np; p++) v->tau[p] += 0.5f * g[p] * g[p];
            }
        }
        return;
    }
    const float *dmat = na == n ? d : s->dsub;
    if (na != n)
        xc_gather(d, n, e->fns, na, s->dsub);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, dmat, na, phi, np, 0.0f, s->x, np);
    for (int64_t i = 0; i < na; i++) {
        const float *restrict xr = s->x + i * np;
        const float *restrict value = phi + i * np;
        if (level) {
            const float *restrict gx = phi + (na + i) * np;
            const float *restrict gy = gx + na * np;
            const float *restrict gz = gy + na * np;
            SIMD for (int64_t p = 0; p < np; p++) {
                const float xrp = xr[p], two_xrp = 2.0f * xrp;
                v->rho[p] += value[p] * xrp;
                v->grad[0][p] += gx[p] * two_xrp;
                v->grad[1][p] += gy[p] * two_xrp;
                v->grad[2][p] += gz[p] * two_xrp;
            }
        } else {
            SIMD for (int64_t p = 0; p < np; p++) v->rho[p] += value[p] * xr[p];
        }
    }
    if (level != MGGA)
        return;
    for (int b = 1; b <= 3; b++) {
        const float *deriv = phi + b * na * np;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, dmat, na, deriv, np, 0.0f, s->x, np);
        for (int64_t i = 0; i < na; i++) {
            const float *restrict xr = s->x + i * np;
            const float *restrict g = deriv + i * np;
            SIMD for (int64_t p = 0; p < np; p++) v->tau[p] += 0.5f * g[p] * xr[p];
        }
    }
}

int dens_scr(dens_t *s, int64_t n) {
    s->dsub = fscr(8, n * n);
    s->csub = fscr(9, n * n);
    s->x = fscr(10, n * CHUNK);
    s->psi = fscr(11, 4 * n * CHUNK);
    return s->dsub && s->csub && s->x && s->psi;
}

static void dens_wrk(void *ctx, int thr) {
    (void)thr;
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 1 : 0;
    eval_t e;
    dens_t s;
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n)) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        vals_t v;
        for (int64_t m = 0; m < job->nmat; m++) {
            blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + m * n * n, NULL, 0, &v);
            float *out = job->out + m * 5 * npt;
            memcpy(out + h0, v.rho, (size_t)np * sizeof(float));
            for (int a = 0; a < 3; a++)
                memcpy(out + (a + 1) * npt + h0, v.grad[a], (size_t)np * sizeof(float));
            memcpy(out + 4 * npt + h0, v.tau, (size_t)np * sizeof(float));
        }
    }
}

/* Densities, gradients, and kinetic-energy densities of symmetric matrices: output (nmat, 5, npoint). */
int gdft_xc_dens(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nmat, int level,
    const float *dens, int nthreads, float *output) {
    GDFT_SPAN_FN("xc");
    memset(output, 0, (size_t)(nmat * 5 * grid->blks[grid->nblk]) * sizeof(float));
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .level = level, .dens = dens, .out = output };
    run_pass(&job, nthreads, dens_wrk);
    return job.failed;
}

/* Basis values on arbitrary points, and projections of their derivatives without storing them. */

typedef struct {
    const gdft_xcbas *b;
    const float *pts; /* (3, npoint) */
    int64_t npt, wid, nact_sh, nact;
    const int64_t *shs;
    int ord;
    float *out;
    /* projections */
    const int64_t *axes; /* (ncomp, 2) or pair splits (ncomp, 3, 2) */
    int64_t nspin;
    const float *grad, *hess, *wts, *axis_tgts;
    float *parts;
    int64_t next;
    int thrs; /* stripe width of the accumulating projection loop */
    int failed;
} direct_job_t;

static void direct_pts(const direct_job_t *job, int64_t batch, float *xyz, int64_t *restrict h0, int64_t *restrict np) {
    *h0 = batch * job->wid;
    *np = job->npt - *h0 < job->wid ? job->npt - *h0 : job->wid;
    for (int a = 0; a < 3; a++)
        memcpy(xyz + a * CHUNK, job->pts + a * job->npt + *h0, (size_t)*np * sizeof(float));
}

static void eval_wrk(void *ctx, int thr) {
    (void)thr;
    direct_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    float *monos = fscr(0, b->nmono_tot * CHUNK);
    if (!monos) {
        job->failed = 1;
        return;
    }
    const int64_t nbatch = (job->npt + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        direct_pts(job, batch, xyz, &h0, &np);
        eval_blk(b, xyz, np, job->ord, job->out + h0, job->nact * job->npt, job->npt, job->shs,
            job->nact_sh, monos);
    }
}

/* out: (ncomp, nactive, npoint); points: (3, npoint). */
int gdft_xc_bas_eval(const gdft_xcbas *restrict b, const float *pts, int64_t npt, int64_t width, int order,
    const int64_t *restrict shs, int64_t nact_sh, int64_t nact, int nthreads, float *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("npt", npt);
    direct_job_t job = { .b = b, .pts = pts, .npt = npt, .wid = width < CHUNK ? width : CHUNK, .nact_sh = nact_sh, .nact = nact, .shs = shs, .ord = order, .out = out };
    parallel_run(nthreads, eval_wrk, &job);
    return job.failed;
}

/* Rows of one atom's shells are evaluated into a private buffer and contracted at once. */
static void proj_wrk_gen(direct_job_t *job, int thr, int h1) {
    const gdft_xcbas *b = job->b;
    const int order = job->ord;
    const int64_t ncomp = comp_cnt(order), nrow = h1 ? 6 : 3, na = job->nact, npt = job->npt;
    int64_t most = 0;
    for (int64_t k = 0; k < job->nact_sh;) {
        int64_t end = k, count = 0, atom = b->atoms[job->shs[k]];
        while (end < job->nact_sh && b->atoms[job->shs[end]] == atom)
            count += b->nfn[job->shs[end++]];
        if (count > most)
            most = count;
        k = end;
    }
    float *rows = job->parts + (size_t)thr * gdft_rows((size_t)(nrow * na));
    float *phi = fscr(1, ncomp * most * CHUNK);
    float *monos = fscr(0, b->nmono_tot * CHUNK);
    if (!phi || !monos) {
        job->failed = 1;
        return;
    }
    const int has_axis = job->axis_tgts != NULL;
    const int64_t nbatch = (npt + job->wid - 1) / job->wid;
    FOR_EACH_STRIPED(batch, nbatch, thr, job->thrs) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        direct_pts(job, batch, xyz, &h0, &np);
        int64_t base = 0;
        for (int64_t k = 0; k < job->nact_sh;) {
            int64_t end = k, count = 0, atom = b->atoms[job->shs[k]];
            while (end < job->nact_sh && b->atoms[job->shs[end]] == atom)
                count += b->nfn[job->shs[end++]];
            eval_blk(b, xyz, np, order, phi, count * CHUNK, CHUNK, job->shs + k, end - k, monos);
            for (int64_t local = 0; local < count; local++) {
                const int64_t f = base + local;
                for (int64_t spin = 0; spin < job->nspin; spin++) {
                    const float *a = job->grad + (spin * na + f) * npt + h0;
                    const float *h = job->hess ? job->hess + (spin * na + f) * npt + h0 : NULL;
                    for (int64_t comp = h1 ? 4 : 1; comp < ncomp; comp++) {
                        const float *restrict v = phi + (comp * count + local) * CHUNK;
                        if (h1) {
                            for (int row = 0; row < 3; row++) {
                                const int64_t pair = job->axes[(comp * 3 + row) * 2];
                                if (pair < 0)
                                    break;
                                const int64_t axis = job->axes[(comp * 3 + row) * 2 + 1];
                                if (axis < 0) {
                                    rows[pair * na + f] += fdot(v, a, np);
                                } else {
                                    GDFT_ASSUME(h);
                                    const float *restrict w = job->wts + (spin * 3 + axis) * npt + h0;
                                    float tot = 0.0f;
#pragma omp simd reduction(+ : tot)
                                    for (int64_t p = 0; p < np; p++)
                                        tot += v[p] * h[p] * w[p];
                                    rows[pair * na + f] += tot;
                                }
                            }
                            continue;
                        }
                        const int64_t axis = job->axes[2 * comp], other = job->axes[2 * comp + 1];
                        if (other < 0) {
                            rows[axis * na + f] += fdot(v, a, np);
                            continue;
                        }
                        const float *restrict wo = job->wts + (spin * 3 + other) * npt + h0;
                        const float *restrict wa = job->wts + (spin * 3 + axis) * npt + h0;
                        float along = 0.0f, across = 0.0f;
#pragma omp simd reduction(+ : along, across)
                        for (int64_t p = 0; p < np; p++) {
                            const float tgt = v[p] * h[p];
                            along += tgt * wo[p];
                            across += tgt * wa[p];
                        }
                        if (has_axis) {
                            along += fdot(v, job->axis_tgts + ((spin * 3 + other) * na + f) * npt + h0, np);
                            across += fdot(v, job->axis_tgts + ((spin * 3 + axis) * na + f) * npt + h0, np);
                        }
                        rows[axis * na + f] += along;
                        if (other != axis)
                            rows[other * na + f] += across;
                    }
                }
            }
            base += count;
            k = end;
        }
    }
}

static void proj1_wrk(void *ctx, int thr) { proj_wrk_gen(ctx, thr, 0); }
static void proj2_wrk(void *ctx, int thr) { proj_wrk_gen(ctx, thr, 1); }

/* second = 0: rows (3, nactive) of first (and, order 2, second) derivative sums;
 * second = 1: rows (6, nactive) of second (and, order 3, third) derivative sums. */
int gdft_xc_bas_proj(const gdft_xcbas *restrict b, const float *pts, int64_t npt, int64_t width, int order, int h1,
    const int64_t *restrict shs, int64_t nact_sh, int64_t nact, const int64_t *restrict axes,
    int64_t nspin, const float *grad, const float *hess, const float *wts,
    const float *axis_tgts, int nthreads, float *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("npt", npt);
    const int64_t count = (h1 ? 6 : 3) * nact;
    const size_t stride = gdft_rows((size_t)count);
    float *parts = fscr(2, (int64_t)((size_t)nthreads * stride));
    if (!parts)
        return 1;
    memset(parts, 0, (size_t)nthreads * stride * sizeof(float));
    direct_job_t job = { .b = b, .pts = pts, .npt = npt, .wid = width < CHUNK ? width : CHUNK, .nact_sh = nact_sh, .nact = nact, .shs = shs, .ord = order, .axes = axes, .nspin = nspin, .grad = grad, .hess = hess, .wts = wts, .axis_tgts = axis_tgts, .parts = parts, .thrs = nthreads };
    parallel_run(nthreads, h1 ? proj2_wrk : proj1_wrk, &job);
    memset(out, 0, (size_t)count * sizeof(float));
    for (int t = 0; t < nthreads; t++) {
        const float *restrict pt = parts + (size_t)t * stride;
#pragma omp simd
        for (int64_t i = 0; i < count; i++)
            out[i] += pt[i];
    }
    return job.failed;
}

/* Sum of weighted functional components (own kernels, libxc, custom callbacks) over points. */

/* libxc is a third-party library whose interface is fixed at double, exactly like libcint's: these typedefs describe
 * its ABI, and the buffers handed to it are the only wide ones in the engine. */
typedef void (*lda_fn)(const void *, size_t, const double *, double *, double *);
typedef void (*gga_fn)(const void *, size_t, const double *, const double *, double *, double *, double *);
typedef void (*mgga_fn)(const void *, size_t, const double *, const double *, const double *, const double *, double *,
    double *, double *, double *, double *);
typedef void (*lda_fxc_fn)(const void *, size_t, const double *, double *);
typedef void (*gga_vxc_fn)(const void *, size_t, const double *, const double *, double *, double *);
typedef void (*gga_fxc_fn)(const void *, size_t, const double *, const double *, double *, double *, double *);
typedef void (*custom_fn)(int64_t, int64_t, const float *, const float *, const float *, float *, float *,
    float *, float *);

/* Sum the functional components on np <= CHUNK points; point-major (np, nspin or nsigma) arrays as libxc uses. */
static void eval_xcfun(const gdft_xcfun *xc, const const_t *k, int64_t nspin, int64_t np,
    const float *rho, const float *sigma, const float *tau, float *restrict exc,
    float *restrict vr, float *restrict vs, float *restrict vt) {
    const int64_t nsigma = nspin == 1 ? 1 : 3;
    /* libxc reads and writes doubles, so its inputs are widened once per call and its outputs narrowed into the
     * single-precision accumulators below. These are the only wide buffers in the engine. */
    double wide_rho[2 * CHUNK], wide_sigma[3 * CHUNK], wide_tau[2 * CHUNK];
    double wide_e[CHUNK], wide_r[2 * CHUNK], wide_s[3 * CHUNK], wide_t[2 * CHUNK];
    double wlapl[2 * CHUNK], wvlapl[2 * CHUNK];
    memset(exc, 0, sizeof(float) * (size_t)np);
    memset(vr, 0, sizeof(float) * (size_t)(np * nspin));
    memset(vs, 0, sizeof(float) * (size_t)(np * nsigma));
    memset(vt, 0, sizeof(float) * (size_t)(np * nspin));
    int widened = 0;
    for (int64_t c = 0; c < xc->cnt; c++) {
        const float w = xc->wt[c];
        switch (xc->kind[c]) {
        case GDFT_XC_SLATER:
            slater(k, nspin, np, w, rho, exc, vr);
            continue;
        case GDFT_XC_PW92:
            pw92(k, nspin, np, w, rho, exc, vr);
            continue;
        case GDFT_XC_PBE_X:
            pbe_x(k, nspin, np, w, rho, sigma, exc, vr, vs);
            continue;
        case GDFT_XC_PBE_C:
            pbe_c(k, nspin, np, w, rho, sigma, exc, vr, vs);
            continue;
        case GDFT_XC_CUSTOM:
            ((custom_fn)xc->fn[c])(np, nspin, rho, sigma, tau, exc, vr, vs, vt);
            continue;
        case GDFT_XC_B3LYP:
            if (nspin == 1) {
                b3lyp(k, np, w, rho, sigma, exc, vr, vs);
                continue;
            }
            /* spin-resolved input goes to the libxc entry carried by the same component */
            /* fall through */
        default:
            if (!widened) {
                GDFT_ANALYZER_ZERO(wide_rho, sizeof(wide_rho));
                for (int64_t i = 0; i < np * nspin; i++)
                    wide_rho[i] = rho[i];
                for (int64_t i = 0; i < np * nsigma; i++)
                    wide_sigma[i] = sigma ? sigma[i] : 0.0;
                for (int64_t i = 0; tau && i < np * nspin; i++)
                    wide_tau[i] = tau[i];
                widened = 1;
            }
            break;
        }
        switch (xc->kind[c]) {
        case GDFT_XC_LDA:
            ((lda_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_e, wide_r);
            break;
        case GDFT_XC_GGA:
        case GDFT_XC_B3LYP:
            ((gga_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_sigma, wide_e, wide_r, wide_s);
            for (int64_t i = 0; i < np * nsigma; i++)
                vs[i] += w * (float)wide_s[i];
            break;
        default:
            for (int64_t i = 0; i < np * nspin; i++) {
                wlapl[i] = 0.0;
                wvlapl[i] = 0.0;
            }
            ((mgga_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_sigma, wlapl, wide_tau,
                wide_e, wide_r, wide_s, wvlapl, wide_t);
            for (int64_t i = 0; i < np * nsigma; i++)
                vs[i] += w * (float)wide_s[i];
            for (int64_t i = 0; i < np * nspin; i++)
                vt[i] += w * (float)wide_t[i];
        }
        for (int64_t i = 0; i < np; i++)
            exc[i] += w * (float)wide_e[i];
        for (int64_t i = 0; i < np * nspin; i++)
            vr[i] += w * (float)wide_r[i];
    }
}

typedef struct {
    const gdft_xcfun *xc;
    const_t k;
    int64_t nspin, np;
    const float *rho, *sigma, *tau;
    float *exc, *vr, *vs, *vt;
    int64_t next;
} func_job_t;

static void xcfun_wrk(void *ctx, int thr) {
    (void)thr;
    func_job_t *job = ctx;
    const int64_t nspin = job->nspin, nsigma = nspin == 1 ? 1 : 3;
    FOR_EACH(chunk, job->next, (job->np + CHUNK - 1) / CHUNK) {
        const int64_t h0 = chunk * CHUNK, np = job->np - h0 < CHUNK ? job->np - h0 : CHUNK;
        eval_xcfun(job->xc, &job->k, nspin, np, job->rho + h0 * nspin, job->sigma + h0 * nsigma,
            job->tau + h0 * nspin, job->exc + h0, job->vr + h0 * nspin,
            job->vs + h0 * nsigma, job->vt + h0 * nspin);
    }
}

/* Functional values on a whole grid, point-major. */
void gdft_xc_eval(const gdft_xcfun *restrict xc, int64_t nspin, int64_t np, const float *rho, const float *sigma,
    const float *tau, float *exc, float *vr, float *vs, float *vt, int nthreads) {
    GDFT_SPAN_FN("xc");
    func_job_t job = { xc, consts(), nspin, np, rho, sigma, tau, exc, vr, vs, vt, 0 };
    parallel_run(np > 4 * CHUNK ? nthreads : 1, xcfun_wrk, &job);
}

/* Spin-resolved first and second derivatives of one libxc component on np points, in libxc's polarized layout:
 * rho (np, 2) and sigma (np, 3) in, and the potential (np, 2), gradient derivative (np, 3), density second
 * derivative (np, 3), density-gradient derivative (np, 6), and gradient second derivative (np, 6) out. The caller
 * zeroes what a level does not fill. The wide array below is the only double staging, forced by libxc's ABI. */
int gdft_xc_kernel(const void *restrict handle, int gga, int64_t np, const float *rho, const float *sigma,
    const void *restrict vxc_fn, const void *restrict fxc_fn, float *vpot, float *grad_deriv,
    float *d2rho, float *drho_dsig,
    float *d2sig) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    double *wide = gdft_scr(2, pts * 29 * sizeof(double));
    if (!wide)
        return 1;
    double *wide_rho = wide, *wide_sigma = wide_rho + 2 * pts;
    double *wide_vpot = wide_sigma + 3 * pts, *wide_grad = wide_vpot + 2 * pts;
    double *wsec = wide_grad + 3 * pts, *wide_cross = wsec + 3 * pts;
    double *wgsec = wide_cross + 6 * pts;
    for (size_t i = 0; i < 2 * pts; i++)
        wide_rho[i] = rho[i];
    for (size_t i = 0; i < 3 * pts; i++)
        wide_sigma[i] = sigma ? sigma[i] : 0.0;
    if (gga) {
        ((gga_vxc_fn)vxc_fn)(handle, pts, wide_rho, wide_sigma, wide_vpot, wide_grad);
        ((gga_fxc_fn)fxc_fn)(handle, pts, wide_rho, wide_sigma, wsec, wide_cross, wgsec);
        for (size_t i = 0; i < 3 * pts; i++)
            grad_deriv[i] = (float)wide_grad[i];
        for (size_t i = 0; i < 6 * pts; i++)
            drho_dsig[i] = (float)wide_cross[i];
        for (size_t i = 0; i < 6 * pts; i++)
            d2sig[i] = (float)wgsec[i];
    } else {
        if (vxc_fn)
            ((lda_fxc_fn)vxc_fn)(handle, pts, wide_rho, wide_vpot);
        else
            memset(wide_vpot, 0, 2 * pts * sizeof(double));
        ((lda_fxc_fn)fxc_fn)(handle, pts, wide_rho, wsec);
    }
    for (size_t i = 0; i < 2 * pts; i++)
        vpot[i] = (float)wide_vpot[i];
    for (size_t i = 0; i < 3 * pts; i++)
        d2rho[i] = (float)wsec[i];
    /* A second derivative of an LDA or GGA grows like a power of the inverse density, so on the far points of a grid
     * (total density near 1e-30) it overflows single precision and the pointwise map becomes infinite or NaN. Those
     * points carry no weight in any quadrature, and the potential pass skips blocks below this same floor, so the
     * derivatives there are zeroed rather than left to poison sums whose weights are zero. */
    for (size_t p = 0; p < pts; p++)
        if (rho[2 * p] + rho[2 * p + 1] < 1.0e-12f) {
            vpot[2 * p] = vpot[2 * p + 1] = 0.0f;
            for (int c = 0; c < 3; c++)
                d2rho[3 * p + c] = grad_deriv[3 * p + c] = 0.0f;
            for (int c = 0; c < 6; c++) {
                drho_dsig[6 * p + c] = 0.0f;
                d2sig[6 * p + c] = 0.0f;
            }
        }
    return 0;
}

typedef void (*lda_kxc_fn)(const void *, size_t, const double *, double *);
typedef void (*gga_kxc_fn)(const void *, size_t, const double *, const double *, double *, double *, double *, double *);

/* kxc contracted with one change of (rho, sigma), in libxc's polarized layout; the double staging is libxc's ABI */
int gdft_xc_kxc_dir(const void *restrict handle, int gga, int64_t np, const float *rho, const float *sigma, const float *drho,
    const float *dsig, const void *restrict kxc_fn, float *d_rr, float *d_rs, float *d_ss) {
    GDFT_SPAN_FN("xc");
    static const int R3[3][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 } };
    static const int SYM[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
    static const int TRI[6][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 }, { 3, 6, 7 }, { 4, 7, 8 }, { 5, 8, 9 } };
    const size_t pts = (size_t)np;
    double *wide = gdft_scr(2, pts * 40 * sizeof(double));
    if (!wide)
        return 1;
    double *w_rho = wide, *w_sig = w_rho + 2 * pts, *rrr = w_sig + 3 * pts;
    double *rrs = rrr + 4 * pts, *rss = rrs + 9 * pts, *sss = rss + 12 * pts;
    memset(rrr, 0, 35 * pts * sizeof(double));
    for (size_t i = 0; i < 2 * pts; i++)
        w_rho[i] = rho[i];
    for (size_t i = 0; i < 3 * pts; i++)
        w_sig[i] = sigma ? sigma[i] : 0.0;
    if (gga)
        ((gga_kxc_fn)kxc_fn)(handle, pts, w_rho, w_sig, rrr, rrs, rss, sss);
    else
        ((lda_kxc_fn)kxc_fn)(handle, pts, w_rho, rrr);
    for (size_t p = 0; p < pts; p++) {
        const int keep = rho[2 * p] + rho[2 * p + 1] >= 1.0e-12f;
        const double a = drho[2 * p], b = drho[2 * p + 1];
        const double g[3] = { gga ? dsig[3 * p] : 0.0, gga ? dsig[3 * p + 1] : 0.0, gga ? dsig[3 * p + 2] : 0.0 };
        for (int u = 0; u < 3; u++) {
            double v = rrr[4 * p + R3[u][0]] * a + rrr[4 * p + R3[u][1]] * b;
            for (int s = 0; s < 3; s++)
                v += rrs[9 * p + 3 * u + s] * g[s];
            d_rr[3 * p + u] = keep ? (float)v : 0.0f;
        }
        for (int r = 0; r < 2; r++)
            for (int s = 0; s < 3; s++) {
                double v = rrs[9 * p + 3 * r + s] * a + rrs[9 * p + 3 * (r + 1) + s] * b;
                for (int t = 0; t < 3; t++)
                    v += rss[12 * p + 6 * r + SYM[s][t]] * g[t];
                d_rs[6 * p + 3 * r + s] = keep ? (float)v : 0.0f;
            }
        for (int s = 0; s < 3; s++)
            for (int t = s; t < 3; t++) {
                const int q = SYM[s][t];
                double v = rss[12 * p + q] * a + rss[12 * p + 6 + q] * b;
                for (int u = 0; u < 3; u++)
                    v += sss[10 * p + TRI[q][u]] * g[u];
                d_ss[6 * p + q] = keep ? (float)v : 0.0f;
            }
    }
    return 0;
}

/* Directional derivative of fxc along (drho, dsig) via double-precision central FD of libxc fxc (libxc ABI exception). */
int gdft_xc_kxc_dir_fd(const void *restrict handle, int gga, int64_t np, const float *rho, const float *sigma, const float *drho,
    const float *dsig, const void *restrict fxc_fn, float *d_rr, float *d_rs, float *d_ss) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    /* Buffers: rp(2), rm(2), sp(3), sm(3), h(1), rr_p(3), rr_m(3), rs_p(6), rs_m(6), ss_p(6), ss_m(6) = 41 doubles/pt */
    double *wide = gdft_scr(2, pts * 41 * sizeof(double));
    if (!wide)
        return 1;
    double *rp = wide, *rm = rp + 2 * pts, *sp = rm + 2 * pts, *sm = sp + 3 * pts, *hv = sm + 3 * pts;
    double *rr_p = hv + pts, *rr_m = rr_p + 3 * pts;
    double *rs_p = rr_m + 3 * pts, *rs_m = rs_p + 6 * pts;
    double *ss_p = rs_m + 6 * pts, *ss_m = ss_p + 6 * pts;
    static const double _FD_REL = 1.0e-5, _FD_FLR = 1.0e-12;
    for (size_t p = 0; p < pts; p++) {
        const double ra = (double)rho[2 * p], rb = (double)rho[2 * p + 1];
        if (ra + rb < _FD_FLR) {
            hv[p] = 0.0;
            rp[2 * p] = rm[2 * p] = 0.0;
            rp[2 * p + 1] = rm[2 * p + 1] = 0.0;
            for (int q = 0; q < 3; q++)
                sp[3 * p + q] = sm[3 * p + q] = 0.0;
            continue;
        }
        double dra = (double)drho[2 * p], drb = (double)drho[2 * p + 1];
        double scl = 1.0;
        const double a_ra = fabs(dra) / (ra > _FD_FLR ? ra : _FD_FLR);
        const double a_rb = fabs(drb) / (rb > _FD_FLR ? rb : _FD_FLR);
        if (a_ra > scl)
            scl = a_ra;
        if (a_rb > scl)
            scl = a_rb;
        double s0[3] = { 0.0, 0.0, 0.0 }, ds0[3] = { 0.0, 0.0, 0.0 };
        if (gga && sigma && dsig) {
            for (int q = 0; q < 3; q++) {
                s0[q] = (double)sigma[3 * p + q];
                ds0[q] = (double)dsig[3 * p + q];
                const double ref = fabs(s0[q]) > _FD_FLR ? fabs(s0[q]) : _FD_FLR;
                const double as = fabs(ds0[q]) / ref;
                if (as > scl)
                    scl = as;
            }
        }
        double h = _FD_REL / scl;
        if (ra > 0.0 && h * fabs(dra) > 0.25 * ra)
            h = 0.25 * ra / fabs(dra);
        if (rb > 0.0 && h * fabs(drb) > 0.25 * rb)
            h = 0.25 * rb / fabs(drb);
        if (ra <= 0.0)
            dra = 0.0;
        if (rb <= 0.0)
            drb = 0.0;
        if (gga) {
            if (s0[0] > 0.0 && h * fabs(ds0[0]) > 0.25 * s0[0])
                h = 0.25 * s0[0] / fabs(ds0[0]);
            if (s0[2] > 0.0 && h * fabs(ds0[2]) > 0.25 * s0[2])
                h = 0.25 * s0[2] / fabs(ds0[2]);
            if (s0[0] <= 0.0)
                ds0[0] = 0.0;
            if (s0[2] <= 0.0)
                ds0[2] = 0.0;
        }
        hv[p] = h;
        rp[2 * p] = ra + h * dra;
        rm[2 * p] = ra - h * dra;
        rp[2 * p + 1] = rb + h * drb;
        rm[2 * p + 1] = rb - h * drb;
        for (int q = 0; q < 3; q++) {
            sp[3 * p + q] = s0[q] + h * ds0[q];
            sm[3 * p + q] = s0[q] - h * ds0[q];
        }
    }
    memset(rr_p, 0, 30 * pts * sizeof(double));
    if (gga) {
        ((gga_fxc_fn)fxc_fn)(handle, pts, rp, sp, rr_p, rs_p, ss_p);
        ((gga_fxc_fn)fxc_fn)(handle, pts, rm, sm, rr_m, rs_m, ss_m);
    } else {
        ((lda_fxc_fn)fxc_fn)(handle, pts, rp, rr_p);
        ((lda_fxc_fn)fxc_fn)(handle, pts, rm, rr_m);
    }
    for (size_t p = 0; p < pts; p++) {
        const double inv2h = hv[p] > 0.0 ? 0.5 / hv[p] : 0.0;
        for (int u = 0; u < 3; u++)
            d_rr[3 * p + u] = (float)((rr_p[3 * p + u] - rr_m[3 * p + u]) * inv2h);
        if (gga) {
            for (int u = 0; u < 6; u++) {
                d_rs[6 * p + u] = (float)((rs_p[6 * p + u] - rs_m[6 * p + u]) * inv2h);
                d_ss[6 * p + u] = (float)((ss_p[6 * p + u] - ss_m[6 * p + u]) * inv2h);
            }
        }
    }
    return 0;
}

typedef void (*mgga_vxc_fn)(const void *, size_t, const double *, const double *, const double *, const double *,
    double *, double *, double *, double *);
typedef void (*mgga_fxc_fn)(const void *, size_t, const double *, const double *, const double *, const double *,
    double *, double *, double *, double *, double *, double *, double *, double *, double *, double *);

int gdft_xc_mgga_kernel(const void *restrict handle, int64_t np, const float *rho, const float *sigma, const float *tau,
    const void *restrict vxc_fn, const void *restrict fxc_fn, float *vpot, float *grad_deriv, float *vtau, float *d2rho,
    float *drho_dsig, float *d2rhotau, float *d2sig, float *d2sigtau, float *d2tau2) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    double *wide = gdft_scr(2, pts * 44 * sizeof(double));
    if (!wide)
        return 1;
    double *w_rho = wide, *w_sig = w_rho + 2 * pts, *w_tau = w_sig + 3 * pts;
    double *w_vr = w_tau + 2 * pts, *w_vs = w_vr + 2 * pts, *w_vt = w_vs + 3 * pts;
    double *w_rr = w_vt + 2 * pts, *w_rs = w_rr + 3 * pts, *w_rt = w_rs + 6 * pts;
    double *w_ss = w_rt + 4 * pts, *w_st = w_ss + 6 * pts, *w_tt = w_st + 6 * pts;
    for (size_t i = 0; i < 2 * pts; i++)
        w_rho[i] = rho[i], w_tau[i] = tau ? tau[i] : 0.0;
    for (size_t i = 0; i < 3 * pts; i++)
        w_sig[i] = sigma ? sigma[i] : 0.0;
    ((mgga_vxc_fn)vxc_fn)(handle, pts, w_rho, w_sig, NULL, w_tau, w_vr, w_vs, NULL, w_vt);
    ((mgga_fxc_fn)fxc_fn)(handle, pts, w_rho, w_sig, NULL, w_tau, w_rr, w_rs, NULL, w_rt, w_ss, NULL, w_st, NULL, NULL, w_tt);
    for (size_t i = 0; i < 2 * pts; i++)
        vpot[i] = (float)w_vr[i], vtau[i] = (float)w_vt[i];
    for (size_t i = 0; i < 3 * pts; i++)
        grad_deriv[i] = (float)w_vs[i], d2rho[i] = (float)w_rr[i], d2tau2[i] = (float)w_tt[i];
    for (size_t i = 0; i < 4 * pts; i++)
        d2rhotau[i] = (float)w_rt[i];
    for (size_t i = 0; i < 6 * pts; i++)
        drho_dsig[i] = (float)w_rs[i], d2sig[i] = (float)w_ss[i], d2sigtau[i] = (float)w_st[i];
    for (size_t p = 0; p < pts; p++)
        if (rho[2 * p] + rho[2 * p + 1] < 1.0e-12f) {
            vpot[2 * p] = vpot[2 * p + 1] = vtau[2 * p] = vtau[2 * p + 1] = 0.0f;
            for (int c = 0; c < 3; c++)
                d2rho[3 * p + c] = grad_deriv[3 * p + c] = d2tau2[3 * p + c] = 0.0f;
            for (int c = 0; c < 4; c++)
                d2rhotau[4 * p + c] = 0.0f;
            for (int c = 0; c < 6; c++)
                drho_dsig[6 * p + c] = d2sig[6 * p + c] = d2sigtau[6 * p + c] = 0.0f;
        }
    return 0;
}

void blk_xcfun(const gdft_xcfun *restrict xc, const const_t *k, int64_t nspin, int level, int64_t np,
    const vals_t *restrict v, deriv_t *restrict d) {
    float rho[2 * CHUNK], sigma[3 * CHUNK], tau[2 * CHUNK];
    for (int64_t s = 0; s < nspin; s++)
        for (int64_t p = 0; p < np; p++) {
            rho[p * nspin + s] = v[s].rho[p];
            tau[p * nspin + s] = v[s].tau[p];
        }
    if (level) {
        const int64_t nsigma = nspin == 1 ? 1 : 3;
        for (int64_t pair = 0; pair < nsigma; pair++) {
            const vals_t *left = &v[pair == 2], *right = &v[nspin == 2 && pair > 0];
            SIMD for (int64_t p = 0; p < np; p++)
                sigma[nsigma * p + pair]
                = left->grad[0][p] * right->grad[0][p] + left->grad[1][p] * right->grad[1][p] + left->grad[2][p] * right->grad[2][p];
        }
    } else {
        memset(sigma, 0, sizeof(sigma));
    }
    eval_xcfun(xc, k, nspin, np, rho, sigma, tau, d->exc, d->vr, d->vs, d->vt);
}

/* Nuclear-derivative rows of grid integrals without grid-weight derivatives. */

/* Second-derivative components follow value and x, y, z as xx, xy, xz, yy, yz, zz. */
static const int GRAD_PAIR[3][3] = { { 4, 5, 6 }, { 5, 7, 8 }, { 6, 8, 9 } };

/* r_{mu a} += sum_p d_a phi_mu (D z)_mu + sum_b d_a d_b phi_mu (vg_b (D phi)_mu + vt/2 (D d_b phi)_mu).
 * s->dsub holds the block of D; z, t, h: (na, np); u: (3, na, np). */
static void grad_blk(const gdft_blas *restrict blas, const eval_t *restrict e, const dens_t *restrict s, const float *phi, int64_t na,
    int64_t np, int level, const wtd_t *restrict w, float *z, float *t, float *h, float *u,
    float *rows) {
    for (int64_t i = 0; i < na; i++) {
        float *restrict zr = z + i * np;
        const float *restrict v = phi + i * np;
        SIMD for (int64_t p = 0; p < np; p++) zr[p] = w->v0[p] * v[p];
        if (level)
            for (int a = 0; a < 3; a++) {
                const float *restrict g = phi + ((a + 1) * na + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) zr[p] += w->vg[a][p] * g[p];
            }
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->dsub, na, z, np, 0.0f, t, np);
    for (int64_t i = 0; i < na; i++) {
        float *out = rows + 3 * e->fns[i];
        for (int a = 0; a < 3; a++)
            out[a] += fdot(phi + ((a + 1) * na + i) * np, t + i * np, np);
    }
    if (!level)
        return;
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->dsub, na, phi, np, 0.0f, h, np);
    if (level == MGGA)
        for (int b = 0; b < 3; b++)
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->dsub, na, phi + (b + 1) * na * np, np, 0.0f,
                u + b * na * np, np);
    for (int64_t i = 0; i < na; i++) {
        float *out = rows + 3 * e->fns[i];
        const float *restrict hr = h + i * np;
        float wtd[3][CHUNK] __attribute__((aligned(64)));
        for (int b = 0; b < 3; b++) {
            SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] = w->vg[b][p] * hr[p];
            if (level == MGGA) {
                const float *restrict ur = u + (b * na + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] += 0.5f * w->vt[p] * ur[p];
            }
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                out[a] += fdot(phi + (GRAD_PAIR[a][b] * na + i) * np, wtd[b], np);
    }
}

/* With a functional (job->xc): rows of its energy at the nmat spin densities. Otherwise rows of nmat terms, each a
 * density and the fields it is projected with. */
static void grad_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 2 : 1;
    float *mine = job->parts + (size_t)thr * job->stride;
    eval_t e;
    dens_t s;
    float *z = fscr(0, 6 * n * CHUNK);
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n) || !z) {
        job->failed = 1;
        return;
    }
    float *t = z + n * CHUNK, *h = z + 2 * n * CHUNK, *u = z + 3 * n * CHUNK;
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        const float *w = grid->wts + h0;
        vals_t v[2];
        deriv_t d;
        if (job->xc) {
            for (int64_t spin = 0; spin < job->nmat; spin++)
                blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2,
                    job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0,
                    &v[spin]);
            blk_xcfun(job->xc, &job->k, job->nmat, level, np, v, &d);
        }
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t wtd;
            if (job->xc)
                blk_wts(job->nmat, m, level, np, w, &d, v, &wtd);
            else
                field_wts(job->fields + m * 5 * npt, npt, h0, level, np, w, &wtd);
            xc_gather(job->dens + m * n2, n, e.fns, na, s.dsub);
            grad_blk(job->blas, &e, &s, phi, na, np, level, &wtd, z, t, h, u, mine);
        }
    }
}

static int run_grad(pass_t *restrict job, int nthreads, float *rows) {
    const int64_t count = job->basis->nao * 3;
    job->parts = fscr(1, nthreads * count);
    job->stride = count;
    if (!job->parts)
        return 1;
    memset(job->parts, 0, (size_t)(nthreads * count) * sizeof(float));
    run_pass(job, nthreads, grad_wrk);
    freduce(rows, job->parts, count, nthreads);
    return job->failed;
}

/* Nuclear-gradient rows (n, 3) of the XC energy without grid-weight derivatives. */
int gdft_xc_grad(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin,
    int level, const float *dens, const float *const *occ_ptrs, const int64_t *restrict nocc, int nthreads,
    float *rows) {
    GDFT_SPAN_FN("xc");
    pass_t job = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .level = level, .dens = dens, .occ = occ_ptrs, .nocc = nocc };
    return run_grad(&job, nthreads, rows);
}

/* The same projection of nterm pairs of densities (nterm, n, n) and fields (nterm, 5, npoint). */
int gdft_xc_gfld(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nterm, int level,
    const float *dens, const float *fields, int nthreads, float *rows) {
    GDFT_SPAN_FN("xc");
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nterm, .level = level, .dens = dens, .fields = fields };
    return run_grad(&job, nthreads, rows);
}

/* Block access to the grid: screening every block, selecting its significant functions, and filling the basis-value
 * cache. A block carries the functions whose value or gradient exceeds the value cutoff somewhere on it; every pass
 * works on that list, whether it reads the values from the cache or evaluates them. */

int eval_scr(eval_t *restrict e, const gdft_xcbas *restrict b, int order) {
    e->phi = fscr(4, comp_cnt(order) * b->nao * CHUNK);
    e->mono = fscr(5, b->nmono_tot * CHUNK);
    e->fns = (int64_t *)iscr(6, b->nao);
    e->shs = (int64_t *)iscr(7, b->nshell);
    e->geom = (int64_t *)iscr(12, b->nao);
    return e->phi && e->mono && e->fns && e->shs && e->geom;
}

void blk_pts(const gdft_xcgrid *restrict g, int64_t blk, float *xyz, int64_t *restrict np) {
    const int64_t h0 = g->blks[blk];
    *np = g->blks[blk + 1] - h0;
    for (int64_t p = 0; p < *np; p++)
        for (int a = 0; a < 3; a++)
            xyz[a * CHUNK + p] = g->pts[3 * (h0 + p) + a];
}

/* Move the kept rows of every component of phi (ncomp, from, np) to the front: (ncomp, to, np), kept a subsequence of
 * the evaluated list, so destinations never pass sources. */
static void pack_idx(float *phi, int ncomp, const int64_t *restrict eval, int64_t from, const int64_t *restrict kept, int64_t to,
    int64_t np) {
    if (from == to)
        return;
    for (int c = 0; c < ncomp; c++)
        for (int64_t j = 0, i = 0; j < to; j++, i++) {
            while (eval[i] != kept[j])
                i++;
            memmove(phi + (c * to + j) * np, phi + (c * from + i) * np, (size_t)np * sizeof(float));
        }
}

/* Evaluate one block into out (ncomp, kept, np), going through the wider geometric list when it differs. */
static void eval_kept(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, eval_t *restrict e, int64_t blk, int order, float *out) {
    float xyz[3 * CHUNK] __attribute__((aligned(64)));
    int64_t np, nshell = 0;
    blk_pts(g, blk, xyz, &np);
    const int64_t kept = g->act[blk];
    const int64_t geom = scr_blk(b, xyz, np, e->geom, e->shs, &nshell);
    float *tgt = geom == kept ? out : e->phi;
    eval_blk(b, xyz, np, order, tgt, geom * np, np, e->shs, nshell, e->mono);
    if (geom == kept)
        return;
    const int ncomp = (int)comp_cnt(order);
    pack_idx(tgt, ncomp, e->geom, geom, e->fns, kept, np);
    if (out != tgt)
        memcpy(out, tgt, (size_t)(ncomp * kept * np) * sizeof(float));
}

/* Basis values of one block with derivatives up to order (component stride na * np) and its function list in
 * e->functions, from the cache when it holds them. */
const float *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, int64_t *na,
    int64_t *np) {
    *np = g->blks[blk + 1] - g->blks[blk];
    *na = g->act[blk];
    if (*na == 0)
        return NULL;
    memcpy(e->fns, g->fns + g->starts[blk], (size_t)*na * sizeof(int64_t));
    if (g->cache && order <= g->cache_ord && g->offs[blk] >= 0)
        return g->cache + g->offs[blk];
    eval_kept(b, g, e, blk, order, e->phi);
    return e->phi;
}

typedef struct {
    const gdft_xcbas *b;
    const gdft_xcgrid *g;
    int64_t *act, *fns;
    float cut;
    int64_t next;
    int failed;
} grid_job_t;

static void scr_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    eval_t e;
    if (!eval_scr(&e, b, 0)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, job->g->nblk) {
        float xyz[3 * CHUNK];
        int64_t np;
        blk_pts(job->g, blk, xyz, &np);
        job->act[blk] = scr_blk(b, xyz, np, e.fns, e.shs, NULL);
    }
}

/* Geometric screening: the function count of the shells reaching every block. */
int gdft_xc_scr(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, int64_t *restrict act) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g, .act = act };
    parallel_run(nthreads, scr_wrk, &job);
    return job.failed;
}

static void select_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    const int order = g->cache_ord > 0 ? 1 : 0;
    const int ncomp = (int)comp_cnt(order);
    eval_t e;
    if (!eval_scr(&e, b, order)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, g->nblk) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t np, nshell = 0, kept = 0;
        blk_pts(g, blk, xyz, &np);
        const int64_t na = scr_blk(b, xyz, np, e.geom, e.shs, &nshell);
        if (na)
            eval_blk(b, xyz, np, order, e.phi, na * np, np, e.shs, nshell, e.mono);
        int64_t *list = job->fns + g->starts[blk];
        for (int64_t i = 0; i < na; i++) {
            float max = 0.0f;
            for (int c = 0; c < ncomp; c++) {
                const float *restrict v = e.phi + (c * na + i) * np;
#pragma omp simd reduction(max : max)
                for (int64_t p = 0; p < np; p++)
                    max = fmaxf(max, fabsf(v[p]));
            }
            if (max > job->cut)
                list[kept++] = e.geom[i];
        }
        job->act[blk] = kept;
    }
}

/* Keep, per block, the functions whose value or gradient exceeds cutoff somewhere: functions (sum of geometric counts,
 * each block's list at g->starts[block]) and their counts in active. */
int gdft_xc_select(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, float cut, int64_t *restrict fns, int64_t *restrict act) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g, .act = act, .fns = fns, .cut = cut };
    parallel_run(nthreads, select_wrk, &job);
    return job.failed;
}

static void fill_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    eval_t e;
    if (!eval_scr(&e, b, (int)g->cache_ord)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, g->nblk) {
        if (g->offs[blk] < 0 || !g->act[blk])
            continue;
        memcpy(e.fns, g->fns + g->starts[blk], (size_t)g->act[blk] * sizeof(int64_t));
        eval_kept(b, g, &e, blk, (int)g->cache_ord, g->cache + g->offs[blk]);
    }
}

int gdft_xc_cache(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g };
    parallel_run(nthreads, fill_wrk, &job);
    return job.failed;
}

/* Vectorized Slater, Perdew-Wang 92, and PBE energies and first derivatives. */

#define PI 3.14159265358979323846f
#define FLOOR 1.0e-15f

static const float KERNEL_THIRD = 1.0f / 3.0f, F32X4_KTHIRD = 4.0f / 3.0f;

const_t consts(void) {
    const_t c;
    c.lda_ex = -0.738558769f; /* -3/4 (3 / pi)^(1/3) */
    c.wigner = 0.62035048f; /* (3 / 4 pi)^(1/3) */
    c.fermi = 3.09366775f; /* (3 pi^2)^(1/3) */
    c.gamma = 0.0310906917f; /* (1 - ln 2) / pi^2 */
    c.beta_over_gamma = 2.14612627f;
    c.curv = 1.70992088f; /* 4 / (9 (2^(1/3) - 1)) */
    c.two_four_thirds = 0.519842088f; /* 2^(4/3) - 2 */
    return c;
}

#define KAPPA 0.804f
#define BETA_X 0.2195149727645171f
#define BETA_C 0.06672455060314922f

__attribute__((always_inline)) static inline void pw92_branch(float r, float amp, float alpha, float c1, float c2, float c3, float c4,
    float *energy, float *deriv) {
    const float h = sqrtf(r), th = r * h, r2 = r * r;
    const float poly = 2.0f * amp * (c1 * h + c2 * r + c3 * th + c4 * r2);
    const float dpoly = 2.0f * amp * (0.5f * c1 / h + c2 + 1.5f * c3 * h + 2.0f * c4 * r);
    /* The argument is a unit plus a small term, so adding the unit first would lose the term's leading digits. */
    const float logarithm = gdft_log1p_f(1.0f / poly);
    *energy = -2.0f * amp * (1.0f + alpha * r) * logarithm;
    *deriv = -2.0f * amp * alpha * logarithm + 2.0f * amp * (1.0f + alpha * r) * dpoly / (poly * (poly + 1.0f));
}

/* lda_c_pw keeps the published amplitudes and curvature; gga_c_pbe uses libxc's pw_mod digits. */
#define PW92P_PARA 0.031091f, 0.21370f, 7.5957f, 3.5876f, 1.6382f, 0.49294f
#define PW92P_FERRO 0.015545f, 0.20548f, 14.1189f, 6.1977f, 3.3662f, 0.62517f
#define PW92P_STIFF 0.016887f, 0.11125f, 10.357f, 3.6231f, 0.88026f, 0.49671f
#define PW92_CURV 1.709921f
#define PW92_PARA 0.0310907f, 0.21370f, 7.5957f, 3.5876f, 1.6382f, 0.49294f
#define PW92_FERRO 0.01554535f, 0.20548f, 14.1189f, 6.1977f, 3.3662f, 0.62517f
#define PW92_STIFF 0.0168869f, 0.11125f, 10.357f, 3.6231f, 0.88026f, 0.49671f

__attribute__((always_inline)) static inline void pw92_spin(const const_t *k, int mod, float r, float z, float *energy, float *dr,
    float *dz) {
    float e0, d0, e1, d1, a, da;
    if (mod) {
        pw92_branch(r, PW92_PARA, &e0, &d0);
        pw92_branch(r, PW92_FERRO, &e1, &d1);
        pw92_branch(r, PW92_STIFF, &a, &da);
    } else {
        pw92_branch(r, PW92P_PARA, &e0, &d0);
        pw92_branch(r, PW92P_FERRO, &e1, &d1);
        pw92_branch(r, PW92P_STIFF, &a, &da);
    }
    const float curv = mod ? k->curv : PW92_CURV;
    const float stiff = -a, dstiffness = -da;
    const float plus = 1.0f + z, minus = 1.0f - z, cp = gdft_cbrt_f(plus), cm = gdft_cbrt_f(minus);
    const float f = (plus * cp + minus * cm - 2.0f) / k->two_four_thirds;
    const float df = F32X4_KTHIRD * (cp - cm) / k->two_four_thirds;
    const float z3 = z * z * z, z4 = z3 * z, diff = e1 - e0;
    *energy = e0 + stiff * f * (1.0f - z4) / curv + diff * f * z4;
    *dr = d0 + dstiffness * f * (1.0f - z4) / curv + (d1 - d0) * f * z4;
    *dz = stiff * (df * (1.0f - z4) - 4.0f * f * z3) / curv + diff * (df * z4 + 4.0f * f * z3);
}

/* The sigma derivative is a ratio whose denominator, the gradient invariant, goes subnormal on the far tail of a grid
 * while the numerator stays small enough that the ratio itself is ordinary. Under -ffast-math a division may become a
 * reciprocal multiplication, and the reciprocal of a subnormal gradient overflows to infinity, which then poisons the
 * whole matrix; flooring the denominator keeps the ratio finite. Points this far out carry quadrature weights many
 * orders of magnitude below the sum they feed, so the flooring cannot move any integral. */
#define GRAD_FLR 1.0e-30f

/* Sigma times the inverse square of the density scale: the reduced gradient at the heart of PBE. On the far tail of a
 * grid (density near 1e-15) that scale underflows before the gradient does, so the reciprocal alone reaches infinity in
 * single precision and the products of it become not-a-number. The enhancement is saturated far below this cap, and the
 * cap keeps every ratio that follows finite; a zero gradient stays exactly zero. */
#define RED_MAX 1.0e30f

__attribute__((always_inline)) static inline float red_grad(float product) {
    return product < RED_MAX ? product : RED_MAX;
}

/* exp(x) - 1 by its series near zero, where the subtraction loses the leading digits: the correlation variable below
 * is a difference of an exponential and one, and its clamp used to send every derivative that follows to infinity.
 * Both forms are evaluated and one selected, so the point loop stays vectorizable. */
__attribute__((always_inline)) static inline float pbe_expm1(float x) {
    const int ok = x > -0.5f && x < 0.5f;
    const float y = ok ? x : 0.0f;
    const float ser = y * (1.0f + y * (0.5f + y * (1.0f / 6.0f + y * (1.0f / 24.0f + y * (1.0f / 120.0f + y * (1.0f / 720.0f + y * (1.0f / 5040.0f)))))));
    const float ex = gdft_exp_f(x) - 1.0f;
    return ok ? ser : ex;
}

/* Enhancement and its two derivatives of the PBE correlation term.
 *
 * The published form is R = P (1 + u) / (1 + u + u^2) with u = P / Q, P = (beta/gamma) t^2 and Q = expm1(-eps_c/gamma).
 * Both P and Q are unbounded in different regimes, and forming u, u^2 and u^4 in single precision overflows to infinity
 * on a compiler that keeps the association, which is what gcc did on a cluster node while clang folded it away.
 * Multiplying numerator and denominator by Q^2 gives R = P Q (P + Q) / (P^2 + P Q + Q^2), which is bounded for any
 * density and any gradient once P and Q are scaled by the larger of the two: with d = p^2 + p q + q^2 and the larger
 * of p and q equal to one, every product stays below four. slope is dR/dt^2 at fixed Q, energy is dR/deps_c. */
typedef struct {
    float val, slp, e;
} enh_t;

__attribute__((always_inline)) static inline enh_t pbe_corr(const const_t *k, float P, float Q,
    float gamma) {
    const int on = P > 0.0f && Q > 0.0f;
    const float p = on ? P : 1.0f, q = on ? Q : 1.0f;
    const int gt = p > q;
    const float hi = gt ? p : q, lo = gt ? q : p;
    const float t = lo / hi, d = 1.0f + t * (1.0f + t), rd = 1.0f / (d * d);
    const float c3 = t * t * t * (2.0f + t), c1 = 1.0f + 2.0f * t;
    enh_t out;
    out.val = on ? lo * ((1.0f + t) / d) : 0.0f;
    out.slp = on ? k->beta_over_gamma * (gt ? c3 : c1) * rd : 0.0f;
    out.e = on ? -(1.0f + q) / gamma * (gt ? c1 : c3) * rd : 0.0f;
    return out;
}

void slater(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho, float *restrict exc,
    float *restrict vr) {
    /* The coefficient is loaded once: a member access inside the loop body keeps the vectorizer from proving the
     * loop is a pure pointwise map. */
    const float coeff = k->lda_ex;
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float e = on ? coeff * gdft_cbrt_f(on ? rho[p] : 1.0f) : 0.0f;
            exc[p] += wt * e;
            vr[p] += wt * F32X4_KTHIRD * e;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR, ona = a >= FLOOR, onb = b >= FLOOR;
        const float ea = on && ona ? coeff * gdft_cbrt_f(ona ? 2.0f * a : 1.0f) : 0.0f;
        const float eb = on && onb ? coeff * gdft_cbrt_f(onb ? 2.0f * b : 1.0f) : 0.0f;
        exc[p] += on ? wt * (a * ea + b * eb) / (on ? total : 1.0f) : 0.0f;
        vr[2 * p] += wt * F32X4_KTHIRD * ea;
        vr[2 * p + 1] += wt * F32X4_KTHIRD * eb;
    }
}

void pw92(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho, float *restrict exc,
    float *restrict vr) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? wt : 0.0f, rad = k->wigner / gdft_cbrt_f(on ? rho[p] : 1.0f);
            float e, d;
            pw92_branch(rad, PW92P_PARA, &e, &d);
            exc[p] += w * e;
            vr[p] += w * (e - KERNEL_THIRD * rad * d);
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const float w = on ? wt : 0.0f, safe = on ? total : 1.0f;
        float z = (a - b) / safe;
        z = z > 0.999999999999f ? 0.999999999999f : (z < -0.999999999999f ? -0.999999999999f : z);
        const float rad = k->wigner / gdft_cbrt_f(safe);
        float e, dr, dz;
        pw92_spin(k, 0, rad, z, &e, &dr, &dz);
        const float com = e - KERNEL_THIRD * rad * dr;
        exc[p] += w * e;
        vr[2 * p] += w * (com + (1.0f - z) * dz);
        vr[2 * p + 1] += w * (com - (1.0f + z) * dz);
    }
}

/* Exchange of one spin from its density and gradient invariant: energy per electron, potential, sigma derivative. */
__attribute__((always_inline)) static inline void pbe_x_spin(const const_t *k, float dens, float sigma, float *e, float *vr, float *vs) {
    const int on = dens >= FLOOR;
    const float doubled = on ? 2.0f * dens : 1.0f, c = gdft_cbrt_f(doubled);
    const float denom = 2.0f * k->fermi * c * doubled, inv = 1.0f / (denom * denom);
    const float s2 = sigma > 0.0f ? red_grad(4.0f * sigma * inv) : 0.0f;
    const float d = KAPPA + BETA_X * s2, r = 1.0f / d;
    const float f = 1.0f + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
    const float local = k->lda_ex * c, energy = local * f;
    *e = on ? energy : 0.0f;
    *vr = on ? F32X4_KTHIRD * energy - (8.0f / 3.0f) * local * dfs : 0.0f;
    *vs = on && sigma > 0.0f ? dens * local * dfs / (sigma > GRAD_FLR ? sigma : GRAD_FLR) : 0.0f;
}

void pbe_x(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho, const float *sigma,
    float *restrict exc, float *restrict vr, float *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? wt : 0.0f, dens = on ? rho[p] : 1.0f, c = gdft_cbrt_f(dens);
            const float denom = 2.0f * k->fermi * c * dens, inv = 1.0f / (denom * denom);
            const float s2 = sigma[p] > 0.0f ? red_grad(sigma[p] * inv) : 0.0f;
            const float d = KAPPA + BETA_X * s2, r = 1.0f / d;
            /* The derivative products are formed against s2 and divided by sigma at the end, so neither df nor the
             * reciprocal scale has to be finite on its own. */
            const float f = 1.0f + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
            const float local = k->lda_ex * c, energy = local * f;
            exc[p] += w * energy;
            vr[p] += w * (F32X4_KTHIRD * energy - (8.0f / 3.0f) * local * dfs);
            vs[p] += sigma[p] > 0.0f ? w * dens * local * dfs / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0f;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const float w = on ? wt : 0.0f;
        float ea, pa, sa, eb, pb, sb;
        pbe_x_spin(k, a, sigma[3 * p], &ea, &pa, &sa);
        pbe_x_spin(k, b, sigma[3 * p + 2], &eb, &pb, &sb);
        exc[p] += w * (a * ea + b * eb) / (on ? total : 1.0f);
        vr[2 * p] += w * pa;
        vr[2 * p + 1] += w * pb;
        vs[3 * p] += w * sa;
        vs[3 * p + 2] += w * sb;
    }
}

void pbe_c(const const_t *k, int64_t nspin, int64_t np, float wt, const float *rho, const float *sigma,
    float *restrict exc, float *restrict vr, float *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? wt : 0.0f, dens = on ? rho[p] : 1.0f, c = gdft_cbrt_f(dens);
            const float rad = k->wigner / c;
            float local, dlocal;
            pw92_branch(rad, PW92_PARA, &local, &dlocal);
            const float scr = sqrtf(4.0f * k->fermi * c / PI);
            const float denom = 2.0f * scr * dens, inv = 1.0f / (denom * denom);
            const float t2 = sigma[p] > 0.0f ? red_grad(sigma[p] * inv) : 0.0f;
            const enh_t enh = pbe_corr(k, k->beta_over_gamma * t2,
                pbe_expm1(-local / k->gamma), k->gamma);
            const float scl = 1.0f / (1.0f + enh.val);
            const float h = k->gamma * gdft_log1p_f(enh.val);
            const float dh_dt = k->gamma * enh.slp * scl;
            const float dh_dr = k->gamma * enh.e * scl * dlocal, energy = local + h;
            exc[p] += w * energy;
            vr[p] += w * (energy - KERNEL_THIRD * rad * (dlocal + dh_dr) - (7.0f / 3.0f) * t2 * dh_dt);
            vs[p] += sigma[p] > 0.0f ? w * dens * dh_dt * t2 / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0f;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float alpha = rho[2 * p], beta = rho[2 * p + 1], sum = alpha + beta;
        const int on = sum >= FLOOR;
        const float w = on ? wt : 0.0f, tot = on ? sum : 1.0f;
        const float grad = sigma[3 * p] + 2.0f * sigma[3 * p + 1] + sigma[3 * p + 2];
        float z = (alpha - beta) / tot;
        z = z > 0.999999999999f ? 0.999999999999f : (z < -0.999999999999f ? -0.999999999999f : z);
        const float c = gdft_cbrt_f(tot), rad = k->wigner / c;
        float local, dlocal, dz_local;
        pw92_spin(k, 1, rad, z, &local, &dlocal, &dz_local);
        const float cp = gdft_cbrt_f(1.0f + z), cm = gdft_cbrt_f(1.0f - z);
        const float phi = 0.5f * (cp * cp + cm * cm), dphi = KERNEL_THIRD * (1.0f / cp - 1.0f / cm);
        const float phi3 = phi * phi * phi;
        const float scr = sqrtf(4.0f * k->fermi * c / PI);
        const float denom = 2.0f * phi * scr * tot, inv = 1.0f / (denom * denom);
        const float t2 = grad > 0.0f ? red_grad(grad * inv) : 0.0f, gp = k->gamma * phi3;
        const enh_t enh = pbe_corr(k, k->beta_over_gamma * t2, pbe_expm1(-local / gp), gp);
        const float scl = 1.0f / (1.0f + enh.val);
        const float h = gp * gdft_log1p_f(enh.val);
        const float dh_dt = gp * enh.slp * scl;
        const float dh_de = gp * enh.e * scl;
        const float dh_dr = dh_de * dlocal;
        /* phi enters through gp in the exponential only, and that dependence cancels against gp: dR/dphi =
         * -3 eps_c dR/deps_c / phi, so the phi derivative needs no further narrowing. */
        const float dh_dphi = 3.0f * h / phi - 3.0f * local * dh_de / phi - 2.0f * t2 * dh_dt / phi;
        const float dh_dz = dh_de * dz_local + dh_dphi * dphi;
        const float energy = local + h;
        const float com = energy - KERNEL_THIRD * rad * (dlocal + dh_dr) - (7.0f / 3.0f) * t2 * dh_dt;
        const float dz = dz_local + dh_dz,
                    s = grad > 0.0f ? w * tot * dh_dt * t2 / (grad > GRAD_FLR ? grad : GRAD_FLR) : 0.0f;
        exc[p] += w * energy;
        vr[2 * p] += w * (com + (1.0f - z) * dz);
        vr[2 * p + 1] += w * (com - (1.0f + z) * dz);
        vs[3 * p] += s;
        vs[3 * p + 1] += 2.0f * s;
        vs[3 * p + 2] += s;
    }
}

/* B3LYP (libxc 402) for a closed shell: 0.08 Slater + 0.72 Becke 88 + 0.19 VWN (RPA fit) + 0.81 Lee-Yang-Parr.
 * Each part is reduced to the restricted density, so no spin resolution is formed. */
#define B88_BETA 0.0042f
#define B88_LDA 0.9305257364f /* 3/2 (3 / 4 pi)^(1/3) */
#define B88_CAP 1.0e15f /* reduced gradient of the far tail, where x^2 would overflow */
#define VWN_A 0.0310907f
#define VWN_B 13.0720f
#define VWN_C 42.7198f
#define VWN_X0 (-0.409286f)
#define VWN_QQ 0.002016f /* 4 c - b^2, formed from the decimals: single precision loses it to cancellation */
#define LYP_A 0.04918f
#define LYP_B 0.132f
#define LYP_C 0.2533f
#define LYP_D 0.349f
#define LYP_CF 2.871234000f /* 3/10 (3 pi^2)^(2/3) */

void b3lyp(const const_t *k, int64_t np, float wt, const float *rho, const float *sigma, float *restrict exc,
    float *restrict vr, float *restrict vs) {
    const float lda = k->lda_ex, wigner = k->wigner;
    const float xx0 = VWN_X0 * VWN_X0 + VWN_B * VWN_X0 + VWN_C, mx = VWN_B * VWN_X0 / xx0;
    const float bx = VWN_B + 2.0f * VWN_X0;
    SIMD for (int64_t p = 0; p < np; p++) {
        const int on = rho[p] >= FLOOR;
        const float w = on ? wt : 0.0f, n = on ? rho[p] : 1.0f, sg = sigma[p] > 0.0f ? sigma[p] : 0.0f;
        const float c = gdft_cbrt_f(n);

        const float es = lda * c;

        const float cs = 0.7937005260f * c, inv43 = 1.0f / (0.5f * n * cs);
        const float xr = 0.5f * sqrtf(sg) * inv43, x = xr < B88_CAP ? xr : B88_CAP, x2 = x * x;
        const float sq = sqrtf(1.0f + x2), ash = gdft_log1p_f(x + x2 / (1.0f + sq));
        const float bxa = 6.0f * B88_BETA * x * ash, rd = 1.0f / (1.0f + bxa);
        const float fx = -B88_LDA - B88_BETA * x2 * rd;
        const float fpx = -B88_BETA * (2.0f + bxa - 6.0f * B88_BETA * x2 / sq) * rd * rd; /* F'(x) / x */
        const float eb = cs * fx, vb = F32X4_KTHIRD * cs * (fx - x2 * fpx), sb = 0.25f * fpx * inv43;

        const float rs = wigner / c, y = sqrtf(rs), qy = y * y + VWN_B * y + VWN_C, ty = 2.0f * y + VWN_B;
        const float at = 1.0f - VWN_QQ / (3.0f * ty * ty);
        const float yx = y - VWN_X0;
        const float l0 = -gdft_log1p_f((VWN_B * y + VWN_C) / (y * y));
        const float l1 = gdft_log1p_f((VWN_X0 * VWN_X0 - VWN_C - bx * y) / qy);
        const float ev = VWN_A * (l0 + 2.0f * VWN_B / ty * at - mx * (l1 + 2.0f * bx / ty * at));
        const float pl = 4.0f / (ty * ty + VWN_QQ);
        const float dev = VWN_A * ((VWN_B * y + 2.0f * VWN_C) / (y * qy) - VWN_B * pl - mx * ((bx * y + 2.0f * VWN_C + VWN_B * VWN_X0) / (yx * qy) - bx * pl));
        const float vv = ev - y * dev * (1.0f / 6.0f);

        const float r = 1.0f / c, q0 = 1.0f / (1.0f + LYP_D * r);
        const int ok = LYP_C * r < 87.0f; /* beyond, the exponential factor is zero and r^8 overflows */
        const float rn = ok ? r : 1.0f, q = 1.0f / (1.0f + LYP_D * rn);
        const float g = ok ? gdft_exp_f(-LYP_C * rn) * q : 0.0f;
        const float dl = LYP_C * rn + LYP_D * rn * q;
        const float r2 = rn * rn, r4 = r2 * r2, s = ok ? sg * r4 * r4 : 0.0f;
        const float pd = (3.0f + 7.0f * dl) * (1.0f / 72.0f), wl = LYP_CF - s * pd;
        const float el = -LYP_A * q0 - LYP_A * LYP_B * g * wl;
        const float vl = -LYP_A * (q0 + LYP_D * r * q0 * q0 * KERNEL_THIRD) - LYP_A * LYP_B * g * (wl * (1.0f + dl * KERNEL_THIRD) + s * (1.0f / 216.0f) * (24.0f + 56.0f * dl + 7.0f * rn * (LYP_C + LYP_D * q * q)));
        const float sl = LYP_A * LYP_B * g * r4 * rn * pd;

        exc[p] += w * (0.08f * es + 0.72f * eb + 0.19f * ev + 0.81f * el);
        vr[p] += w * (0.08f * F32X4_KTHIRD * es + 0.72f * vb + 0.19f * vv + 0.81f * vl);
        vs[p] += w * (0.72f * sb + 0.81f * sl);
    }
}

/* Second nuclear derivatives of the XC energy and nuclear derivatives of the XC potential on a fixed grid.
 *
 * With d phi_mu / d R_Aa = -[mu in A] d_a phi_mu, one pass over the blocks forms: the same-function term from second
 * and third basis derivatives, the pair term sum_{mu in A, nu in B} D_mu,nu M^ab_mu,nu, the basis-derivative part of the
 * potential derivative, and the density changes of all 3N nuclear coordinates, which the pointwise second-derivative
 * map turns into the response Hessian and the 3N potential responses. */

typedef struct {
    pass_t pass;
    int64_t natom, nspin;
    const int64_t *atoms; /* (nfunction,) */
    const float *h0, *map; /* (nspin, nc, npoint), (npoint, d, d) */
    int64_t vpots, basis, pair, diag, resp, size; /* offsets into a part, and its size */
    /* Double-precision per-thread accumulators for O(natm^2) XC Hessian terms (avoids float32 cancellation). */
    double *h_parts;
    size_t h_stride, h_resp, h_diag;
} nuc_job_t;

/* Second derivative pair index of (a, b), and the third derivative component of a pair and an axis. */
static const int NUC_PAIR[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
static const int NUC_THIRD[6][3] = { { 10, 11, 12 }, { 11, 13, 14 }, { 12, 14, 15 }, { 13, 16, 17 }, { 14, 17, 18 }, { 15, 18, 19 } };

typedef struct {
    float *loc, *c, *t, *dt, *curv, *u, *dc, *prod, *z, *rho, *change, *vpot, *resp_blk;
} nuc_scr_t;

/* components of two spin channels at gradient level, the largest kernel map */
enum { MAP_DIM = 10 };

/* out[mu, p] = sum_{k < nk} w[k][p] phi[k][mu][p] */
static void wtd_sum(int nk, int64_t na, int64_t np, const float *const *w, const float *const *phi, float *restrict out) {
    for (int64_t i = 0; i < na; i++) {
        float *restrict r = out + i * np;
        for (int k = 0; k < nk; k++) {
            const float *restrict a = w[k], *restrict b = phi[k] + i * np;
            if (k == 0)
                SIMD for (int64_t p = 0; p < np; p++) r[p] = a[p] * b[p];
            else
                SIMD for (int64_t p = 0; p < np; p++) r[p] += a[p] * b[p];
        }
    }
}
/* All terms of one density channel on one block; its density changes go to s->rho (3 natom, nc, CHUNK). */
static void spin_terms(const nuc_job_t *restrict job, const eval_t *restrict e, nuc_scr_t *restrict s, int64_t spin, const float *phi,
    int64_t na, int64_t np, const float *wts, const float *h0, float *mine, double *h_loc) {
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0, mgga = level == 2;
    const int64_t n = job->pass.basis->nao, natom = job->natom, area = na * np;
    const int64_t npt = job->pass.grid->blks[job->pass.grid->nblk];
    const int64_t *fns = e->fns, *atoms = job->atoms;
    float wv[CHUNK] __attribute__((aligned(64))), wg[3][CHUNK] __attribute__((aligned(64)));
    memset(wg, 0, sizeof(wg));
    SIMD for (int64_t p = 0; p < np; p++) wv[p] = wts[p] * h0[p];
    for (int a = 0; gga && a < 3; a++)
        SIMD for (int64_t p = 0; p < np; p++) wg[a][p] = wts[p] * h0[(a + 1) * npt + p];
    xc_gather(job->pass.dens + spin * n * n, n, fns, na, s->loc);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, phi, np, 0.0f, s->c, np);
    const float *val_wts[4] = { wv, wg[0], wg[1], wg[2] };
    const float *val_rows[4] = { phi, phi + area, phi + 2 * area, phi + 3 * area };
    wtd_sum(gga ? 4 : 1, na, np, val_wts, val_rows, s->t);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, s->t, np, 0.0f, s->dt, np);
    if (mgga)
        for (int k = 0; k < 3; k++)
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, phi + (1 + k) * area, np, 0.0f,
                s->dc + (3 + k) * area, np);
    for (int a = 0; a < 3; a++) {
        const float *deriv = phi + (a + 1) * area;
        float *curv = s->curv + a * area;
        if (gga) {
            const float *w[3] = { wg[0], wg[1], wg[2] };
            const float *rows[3] = { phi + (4 + NUC_PAIR[a][0]) * area, phi + (4 + NUC_PAIR[a][1]) * area,
                phi + (4 + NUC_PAIR[a][2]) * area };
            wtd_sum(3, na, np, w, rows, curv);
        } else {
            memset(curv, 0, (size_t)area * sizeof(float));
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, deriv, np, s->t, np, 0.0f, s->prod, na);
        if (gga)
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, curv, np, phi, np, 1.0f, s->prod, na);
        if (mgga) {
            float wt_t[CHUNK] __attribute__((aligned(64)));
            SIMD for (int64_t p = 0; p < np; p++) wt_t[p] = 0.5f * wts[p] * h0[4 * npt + p];
            for (int k = 0; k < 3; k++) {
                const float *d2 = phi + (4 + NUC_PAIR[a][k]) * area;
                const float *dk = phi + (1 + k) * area;
                for (int64_t i = 0; i < na; i++) {
                    float *restrict r = s->z + i * np;
                    const float *restrict d = d2 + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) r[p] = wt_t[p] * d[p];
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->z, np, dk, np, 1.0f, s->prod, na);
            }
        }
        scatter_square(fns, na, n, s->prod, mine + job->basis + (spin * 3 + a) * n * n);
        float *u = s->u + a * area;
        for (int64_t i = 0; i < na; i++) {
            float *restrict r = u + i * np;
            const float *restrict d = deriv + i * np, *restrict k = curv + i * np;
            SIMD for (int64_t p = 0; p < np; p++) r[p] = wv[p] * d[p] + k[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, deriv, np, 0.0f,
            s->dc + a * area, np);
    }
    /* same-function second derivatives (double accumulation avoids nuclear cancellation) */
    double *diag_d = h_loc + job->h_diag;
    for (int pair = 0; pair < 6; pair++)
        for (int64_t i = 0; i < na; i++) {
            const float *restrict p2 = phi + (4 + pair) * area + i * np;
            const float *restrict dt = s->dt + i * np;
            double sum = 0.0;
            for (int64_t p = 0; p < np; p++)
                sum += (double)p2[p] * (double)dt[p];
            const float *restrict c = s->c + i * np;
            for (int k = 0; gga && k < 3; k++) {
                const float *restrict h2 = phi + NUC_THIRD[pair][k] * area + i * np, *restrict w = wg[k];
                double tot = 0.0;
                for (int64_t p = 0; p < np; p++)
                    tot += (double)h2[p] * (double)w[p] * (double)c[p];
                sum += tot;
            }
            if (mgga) {
                for (int k = 0; k < 3; k++) {
                    const float *restrict h2 = phi + NUC_THIRD[pair][k] * area + i * np;
                    const float *restrict dk_i = s->dc + (3 + k) * area + i * np;
                    double tot = 0.0;
                    for (int64_t p = 0; p < np; p++)
                        tot += (double)h2[p] * (0.5 * (double)wts[p] * (double)h0[4 * npt + p]) * (double)dk_i[p];
                    sum += tot;
                }
            }
            diag_d[fns[i] * 6 + pair] += sum;
        }
    /* pair term: M^ab = d_a phi u_b^T + K_a d_b phi^T, and P[A, B, a, b] = P[B, A, b, a] */
    double *pair_d = h_loc;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, phi + (a + 1) * area, np, s->u + b * area, np,
                0.0f, s->prod, na);
            if (gga)
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->curv + a * area, np,
                    phi + (b + 1) * area, np, 1.0f, s->prod, na);
            if (mgga) {
                float wt_t[CHUNK] __attribute__((aligned(64)));
                SIMD for (int64_t p = 0; p < np; p++) wt_t[p] = 0.5f * wts[p] * h0[4 * npt + p];
                for (int k = 0; k < 3; k++) {
                    const float *da = phi + (4 + NUC_PAIR[a][k]) * area;
                    const float *db = phi + (4 + NUC_PAIR[b][k]) * area;
                    for (int64_t i = 0; i < na; i++) {
                        float *restrict r = s->z + i * np;
                        const float *restrict d = da + i * np;
                        SIMD for (int64_t p = 0; p < np; p++) r[p] = wt_t[p] * d[p];
                    }
                    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->z, np, db, np, 1.0f, s->prod, na);
                }
            }
            for (int64_t i = 0; i < na; i++) {
                const float *restrict m = s->prod + i * na, *restrict d = s->loc + i * na;
                const int64_t atom = atoms[fns[i]];
                /* one dot product per run of functions on one atom */
                for (int64_t j = 0, end; j < na; j = end) {
                    const int64_t other = atoms[fns[j]];
                    for (end = j + 1; end < na && atoms[fns[end]] == other; end++) {
                    }
                    double dot = 0.0;
                    for (int64_t k = j; k < end; k++)
                        dot += (double)d[k] * (double)m[k];
                    const double term = 2.0 * dot;
                    pair_d[((atom * natom + other) * 3 + a) * 3 + b] += term;
                    if (a != b)
                        pair_d[((other * natom + atom) * 3 + b) * 3 + a] += term;
                }
            }
        }
    /* density changes of every nuclear coordinate */
    const int nc = mgga ? 5 : (gga ? 4 : 1);
    float *rho = s->rho + spin * 3 * natom * nc * CHUNK;
    memset(rho, 0, (size_t)(3 * natom * nc * CHUNK) * sizeof(float));
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < na; i++) {
            float *restrict out = rho + (atoms[fns[i]] * 3 + a) * nc * CHUNK;
            const float *restrict d = phi + (a + 1) * area + i * np, *restrict c = s->c + i * np;
            SIMD for (int64_t p = 0; p < np; p++) out[p] -= 2.0f * d[p] * c[p];
            for (int b = 0; gga && b < 3; b++) {
                float *restrict grad = out + (b + 1) * CHUNK;
                const float *restrict h1 = phi + (4 + NUC_PAIR[a][b]) * area + i * np;
                const float *restrict ctr = s->dc + b * area + i * np;
                SIMD for (int64_t p = 0; p < np; p++)
                    grad[p]
                    -= 2.0f * (h1[p] * c[p] + d[p] * ctr[p]);
            }
            if (mgga) {
                float *restrict dtau = out + 4 * CHUNK;
                for (int k = 0; k < 3; k++) {
                    const float *restrict h1 = phi + (4 + NUC_PAIR[a][k]) * area + i * np;
                    const float *restrict dk_i = s->dc + (3 + k) * area + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) dtau[p] -= h1[p] * dk_i[p];
                }
            }
        }
}

void gdft_xc_map(int64_t dim, int64_t np, const float *restrict map, int64_t mstride, const float *const *in,
    float *const *out) {
    for (int64_t u = 0; u < dim; u++) {
        float *restrict y = out[u];
        memset(y, 0, (size_t)np * sizeof(float));
        for (int64_t v = 0; v < dim; v++) {
            const float *restrict x = in[v], *restrict slab = map + (u * dim + v) * mstride;
            SIMD for (int64_t p = 0; p < np; p++) y[p] += slab[p] * x[p];
        }
    }
}

/* The potential responses of one block: apply the pointwise map to the density changes, add the response Hessian, and
 * accumulate M_x (the potential derivative is M_x + M_x^T) for every coordinate with a change on this block. */
static void respond(const nuc_job_t *restrict job, const eval_t *restrict e, nuc_scr_t *restrict s, const float *phi, int64_t na,
    int64_t np, const float *map, int64_t mstride, const float *wts, float *mine, double *h_loc) {
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, nc = level == 2 ? 5 : (level ? 4 : 1);
    const int64_t n = job->pass.basis->nao, nspin = job->nspin, count = 3 * job->natom, area = na * np;
    const int64_t dim = nspin * nc, stride = nc * CHUNK;
    const float scl = nspin == 1 ? 0.5f : 1.0f;
    for (int64_t x = 0; x < count; x++) {
        const float *in[MAP_DIM];
        float *out[MAP_DIM];
        for (int64_t u = 0; u < dim; u++) {
            const int64_t at = ((u / nc) * count + x) * stride + (u % nc) * CHUNK;
            in[u] = s->rho + at, out[u] = s->vpot + at;
        }
        gdft_xc_map(dim, np, map, mstride, in, out);
        for (int64_t u = 0; u < dim; u++) {
            float *restrict y = out[u];
            SIMD for (int64_t p = 0; p < np; p++) y[p] *= scl * wts[p];
        }
    }
    double *resp_d = h_loc + job->h_resp;
    for (int64_t spin = 0; spin < nspin; spin++) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, count, count, stride, 1.0f, s->vpot + spin * count * stride, stride,
            s->rho + spin * count * stride, stride, 0.0f, s->resp_blk, count);
        for (int64_t e_i = 0; e_i < count * count; e_i++)
            resp_d[e_i] += (double)s->resp_blk[e_i];
    }
    for (int64_t spin = 0; spin < nspin; spin++)
        for (int64_t x = 0; x < count; x++) {
            const float *vpot = s->vpot + (spin * count + x) * stride;
            float half[CHUNK] __attribute__((aligned(64)));
            int nonzero = 0;
            for (int k = 0; k < nc; k++)
                for (int64_t p = 0; p < np; p++)
                    nonzero |= vpot[k * CHUNK + p] != 0.0f;
            if (!nonzero)
                continue;
            SIMD for (int64_t p = 0; p < np; p++) half[p] = 0.5f * vpot[p];
            const float *w[4] = { half, vpot + CHUNK, vpot + 2 * CHUNK, vpot + 3 * CHUNK };
            const float *rows[4] = { phi, phi + area, phi + 2 * area, phi + 3 * area };
            wtd_sum(nc < 4 ? nc : 4, na, np, w, rows, s->z);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->z, np, phi, np, 0.0f, s->prod, na);
            if (level == 2) {
                const float *vt = vpot + 4 * CHUNK;
                for (int k = 0; k < 3; k++) {
                    const float *dk = phi + (1 + k) * area;
                    for (int64_t i = 0; i < na; i++) {
                        float *restrict r = s->z + i * np;
                        const float *restrict d = dk + i * np;
                        SIMD for (int64_t p = 0; p < np; p++) r[p] = 0.25f * vt[p] * d[p];
                    }
                    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->z, np, dk, np, 1.0f, s->prod, na);
                }
            }
            scatter_square(e->fns, na, n, s->prod, mine + job->vpots + (spin * count + x) * n * n);
        }
}

static void nuc_wrk(void *ctx, int thr) {
    nuc_job_t *job = ctx;
    const gdft_xcgrid *grid = job->pass.grid;
    const int gga = job->pass.level, order = gga ? 3 : 2, nc = gga == 2 ? 5 : (gga ? 4 : 1);
    const int64_t n = job->pass.basis->nao, nspin = job->nspin, count = 3 * job->natom;
    const int64_t npt = grid->blks[grid->nblk];
    float *mine = job->pass.parts + (size_t)thr * job->pass.stride;
    double *h_loc = job->h_parts + (size_t)thr * job->h_stride;
    eval_t e;
    nuc_scr_t s;
    float *base = fscr(0, 2 * n * n + 16 * n * CHUNK + 2 * nspin * count * nc * CHUNK + count * count);
    if (!eval_scr(&e, job->pass.basis, order) || !base) {
        job->pass.failed = 1;
        return;
    }
    s.loc = base, s.prod = s.loc + n * n, s.c = s.prod + n * n, s.t = s.c + n * CHUNK;
    s.dt = s.t + n * CHUNK, s.curv = s.dt + n * CHUNK, s.u = s.curv + 3 * n * CHUNK;
    s.dc = s.u + 3 * n * CHUNK, s.z = s.dc + 6 * n * CHUNK;
    s.rho = s.z + n * CHUNK, s.vpot = s.rho + nspin * count * nc * CHUNK;
    s.resp_blk = s.vpot + nspin * count * nc * CHUNK;
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->pass.thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->pass.basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        const float *wts = grid->wts + h0;
        for (int64_t spin = 0; spin < nspin; spin++)
            spin_terms(job, &e, &s, spin, phi, na, np, wts, job->h0 + spin * nc * npt + h0, mine, h_loc);
        respond(job, &e, &s, phi, na, np, job->map + h0, npt, wts, mine, h_loc);
    }
}

/* Assemble the Hessian (natom, natom, 3, 3) and the potential derivatives (nspin, 3 natom, n, n) from the sums. */
static void finish(const nuc_job_t *restrict job, const float *tot, int nthreads, float *hess, float *vpot) {
    const int64_t n = job->pass.basis->nao, natom = job->natom, nspin = job->nspin, count = 3 * natom;
    const gdft_mark fmark = gdft_arena_mark();
    /* Double-precision reduction of pair + resp + 2*diag before casting cancelled O(1) Hessian to float. */
    double *h_acc = gdft_take_zeros((size_t)(9 * natom * natom) * sizeof(double));
    const int nth = job->pass.thrs > 0 ? job->pass.thrs : 1;
    for (int t = 0; t < nth; t++) {
        const double *h_loc = job->h_parts + (size_t)t * job->h_stride;
        const double *pair_d = h_loc, *resp_d = h_loc + job->h_resp, *diag_d = h_loc + job->h_diag;
        for (int64_t A = 0; A < natom; A++)
            for (int64_t B = 0; B < natom; B++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        h_acc[((A * natom + B) * 3 + a) * 3 + b] += pair_d[((A * natom + B) * 3 + a) * 3 + b]
                            + resp_d[(3 * A + a) * count + 3 * B + b];
        for (int64_t mu = 0; mu < n; mu++) {
            const int64_t A = job->atoms[mu];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    h_acc[((A * natom + A) * 3 + a) * 3 + b] += 2.0 * diag_d[mu * 6 + NUC_PAIR[a][b]];
        }
    }
    for (int64_t e = 0; e < 9 * natom * natom; e++)
        hess[e] = (float)h_acc[e];
    gdft_arena_free(fmark);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("xc");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t spin = 0; spin < nspin; spin++)
            for (int64_t x = 0; x < count; x++) {
                const float *m = tot + job->vpots + (spin * count + x) * n * n;
                const float *basis = tot + job->basis + (spin * 3 + x % 3) * n * n;
                float *out = vpot + (spin * count + x) * n * n;
                const int64_t atom = x / 3;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++) {
                        float value = m[i * n + j] + m[j * n + i];
                        if (job->atoms[i] == atom)
                            value -= basis[i * n + j];
                        if (job->atoms[j] == atom)
                            value -= basis[j * n + i];
                        out[i * n + j] = value;
                    }
            }
    }
}

/* Floats of one worker's private sums, which bounds the worker count a memory budget allows. */
int64_t gdft_xc_nsz(int64_t n, int64_t natom, int64_t nspin) {
    return nspin * 3 * natom * n * n + nspin * 3 * n * n + 9 * natom * natom + 6 * n + 9 * natom * natom;
}

/* first: (nspin, nc, npoint) dF/drho and dF/dgrad per spin; map: (nspin * nc, nspin * nc, npoint) second-derivative
 * map of density changes (closed shell: alpha changes to alpha potentials). hessian: (natom, natom, 3, 3);
 * potentials: (nspin, 3 natom, n, n). */
int gdft_xc_nuc(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nspin, int gga, int64_t natom,
    const int64_t *restrict atoms, const float *dens, const float *h0, const float *map, int nthreads,
    float *hess, float *vpot) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("natom", natom);
    const int64_t n = basis->nao, size = gdft_xc_nsz(n, natom, nspin);
    nuc_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga, .dens = dens },
        .natom = natom,
        .nspin = nspin,
        .atoms = atoms,
        .h0 = h0,
        .map = map };
    job.vpots = 0;
    job.basis = nspin * 3 * natom * n * n;
    job.pair = job.basis + nspin * 3 * n * n;
    job.diag = job.pair + 9 * natom * natom;
    job.resp = job.diag + 6 * n;
    float *parts = fscr(1, nthreads * size);
    float *tot = fscr(2, size);
    if (!parts || !tot)
        return 1;
    const size_t h_resp = (size_t)(9 * natom * natom);
    const size_t h_diag = h_resp + (size_t)(9 * natom * natom);
    const size_t h_stride = ((h_diag + (size_t)(6 * n)) + 7u) & ~(size_t)7u;
    const gdft_mark hmark = gdft_arena_mark();
    double *h_parts = gdft_take_zeros((size_t)(nthreads > 0 ? nthreads : 1) * h_stride * sizeof(double));
    if (!h_parts) {
        gdft_arena_free(hmark);
        return 1;
    }
    memset(parts, 0, (size_t)(nthreads * size) * sizeof(float));
    job.pass.parts = parts;
    job.pass.stride = size;
    job.h_parts = h_parts;
    job.h_stride = h_stride;
    job.h_resp = h_resp;
    job.h_diag = h_diag;
    run_pass(&job.pass, nthreads, nuc_wrk);
    if (job.pass.failed) {
        gdft_arena_free(hmark);
        return 1;
    }
    freduce(tot, parts, size, nthreads);
    finish(&job, tot, nthreads, hess, vpot);
    gdft_arena_free(hmark);
    return 0;
}

/* Run one grid pass with single-threaded BLAS inside each worker. */

void run_pass(pass_t *job, int nthreads, wrk_fn wrk) {
    const gdft_blas *blas = job->blas;
    job->thrs = nthreads;
    int threads = 0;
    if (blas->get_threads) {
        threads = blas->get_threads();
        blas->set_threads(1);
    }
    parallel_run(nthreads, wrk, job);
    if (blas->get_threads)
        blas->set_threads(threads);
}

/* XC potential matrices: from a functional at given densities, or from pointwise fields. */

/* Add M of one block to target (n, n); the potential is M + M^T. z, vsub: (na, np) and (na, na) scratch. */
static void vpot_blk(const gdft_blas *restrict blas, const eval_t *restrict e, const float *phi, int64_t n, int64_t na, int64_t np,
    int level, const wtd_t *restrict w, float *z, float *vsub, float *tgt) {
    for (int64_t i = 0; i < na; i++) {
        float *restrict zr = z + i * np;
        const float *restrict v = phi + i * np;
        if (level) {
            const float *restrict gx = phi + (na + i) * np;
            const float *restrict gy = gx + na * np;
            const float *restrict gz = gy + na * np;
            const float *restrict w0 = w->v0, *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
            SIMD for (int64_t p = 0; p < np; p++)
                zr[p]
                = 0.5f * w0[p] * v[p] + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
        } else {
            SIMD for (int64_t p = 0; p < np; p++) zr[p] = 0.5f * w->v0[p] * v[p];
        }
    }
    float *out = na == n ? tgt : vsub;
    const float beta0 = na == n ? 1.0f : 0.0f;
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, phi, np, z, np, beta0, out, na);
    if (level == MGGA)
        for (int b = 1; b <= 3; b++) {
            const float *deriv = phi + b * na * np;
            for (int64_t i = 0; i < na; i++) {
                float *restrict zr = z + i * np;
                const float *restrict g = deriv + i * np;
                SIMD for (int64_t p = 0; p < np; p++) zr[p] = 0.25f * w->vt[p] * g[p];
            }
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, deriv, np, z, np, 1.0f, out, na);
        }
    if (na != n)
        scatter_square(e->fns, na, n, vsub, tgt);
}

/* Pairwise float32 accumulation of block values: part[k] holds the sum of 2^k blocks while bit k of count is set, so the
 * rounding grows with the logarithm of the block count; a running sum over a molecular grid drifts by up to 1e-3. */
typedef struct {
    float part[40];
    uint64_t count;
} pair_sum;

static inline void pair_add(pair_sum *s, float val) {
    int k = 0;
    for (; s->count >> k & 1u; k++)
        val += s->part[k];
    s->part[k] = val, s->count++;
}

static inline float pair_total(const pair_sum *s) {
    float val = 0.0f;
    for (int k = 0; k < 40; k++)
        if (s->count >> k & 1u)
            val += s->part[k];
    return val;
}

static void vpot_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, nspin = job->nmat;
    const int level = job->level, order = level ? 1 : 0;
    GDFT_ASSUME(nspin >= 1 && nspin <= 2);
    float *mine = job->parts + (size_t)thr * job->stride;
    pair_sum energy = { .count = 0 }, electrons = { .count = 0 };
    eval_t e;
    dens_t s;
    float *z = fscr(0, n * CHUNK);
    float *vsub = fscr(1, n2);
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n) || !z || !vsub) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const float *w = grid->wts + grid->blks[blk];
        vals_t v[2];
        for (int64_t spin = 0; spin < nspin; spin++)
            blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2,
                job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0, &v[spin]);
        float max = 0.0f;
        const float *restrict r0 = v[0].rho;
        const float *restrict r1 = nspin == 2 ? v[1].rho : NULL;
#pragma omp simd reduction(max : max)
        for (int64_t p = 0; p < np; p++) {
            const float t = r0[p] + (r1 ? r1[p] : 0.0f);
            max = fmaxf(max, t);
        }
        if (max < 1e-12f)
            continue;
        deriv_t d;
        blk_xcfun(job->xc, &job->k, nspin, level, np, v, &d);
        float blk_e = 0.0f, blk_n = 0.0f;
        for (int64_t p = 0; p < np; p++) {
            const float t = v[0].rho[p] + (nspin == 2 ? v[1].rho[p] : 0.0f);
            blk_e += w[p] * t * d.exc[p];
            blk_n += w[p] * t;
        }
        pair_add(&energy, blk_e), pair_add(&electrons, blk_n);
        for (int64_t spin = 0; spin < nspin; spin++) {
            wtd_t wtd;
            blk_wts(nspin, spin, level, np, w, &d, v, &wtd);
            vpot_blk(job->blas, &e, phi, n, na, np, level, &wtd, z, vsub, mine + spin * n2);
        }
    }
    job->sums[8 * thr] = pair_total(&energy);
    job->sums[8 * thr + 1] = pair_total(&electrons);
}

/* Becke weight-derivative cross Hessian (dw_x * de_xc_y + sym) and skeleton Fock (dw_x * v_xc * phi_mu * phi_nu). */
int gdft_xc_wt_hess(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nspin, int level,
    int64_t natom, const int64_t *restrict atoms, const float *atom_xyz, const int64_t *restrict own, const float *rad_wts,
    const float *inv_dist, const float *adj, const float *dens, const float *pot, int nthreads,
    double *hess, float *vpot) {
    GDFT_SPAN_FN("xc");
    if (natom <= 1 || grid->nblk <= 0)
        return 0;
    const int64_t n = basis->nao, nn = n * n, nx = 3 * natom;
    const int64_t npt = grid->blks[grid->nblk];
    const int nc = level == 2 ? 5 : (level ? 4 : 1);
    const int order = level ? 2 : 1;
    const int par_thr = (blas->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads && par_thr > 1)
        blas->set_threads(1);
    int failed = 0;
    const int nth = par_thr > 1 ? par_thr : 1;
    const size_t h_stride = ((size_t)(nx * nx) + 7u) & ~(size_t)7u;
    const size_t v_stride = ((size_t)(nspin * nx * nn) + 15u) & ~(size_t)15u;
    const gdft_mark wmark = gdft_arena_mark();
    double *h_parts = gdft_take((size_t)nth * h_stride * sizeof(double));
    float *v_parts = gdft_take((size_t)nth * v_stride * sizeof(float));
    int started = 1;
#pragma omp parallel num_threads(nth) reduction(| : failed)
    {
        GDFT_SPAN_WORK("xc");
        const int tid = gdft_tid();
#ifdef _OPENMP
        if (tid == 0)
            started = omp_get_num_threads();
#endif
        double *h_loc = h_parts + (size_t)tid * h_stride;
        float *v_loc = v_parts + (size_t)tid * v_stride;
        memset(h_loc, 0, h_stride * sizeof(double));
        memset(v_loc, 0, v_stride * sizeof(float));
        const gdft_mark am = gdft_arena_mark();
        eval_t e;
        if (!eval_scr(&e, basis, order)) {
            failed = 1;
        } else {
            float *dw = gdft_take((size_t)(nx * CHUNK) * sizeof(float));
            float *de_xc = gdft_take((size_t)(nx * CHUNK) * sizeof(float));
            float *h_blk = gdft_take((size_t)(nx * nx) * sizeof(float));
            float *psub = gdft_take((size_t)(n * n) * sizeof(float));
            float *a0 = gdft_take((size_t)(n * CHUNK) * sizeof(float));
            float *ak = level ? gdft_take((size_t)(3 * n * CHUNK) * sizeof(float)) : NULL;
            float *z = gdft_take((size_t)(n * CHUNK) * sizeof(float));
            float *prod = gdft_take((size_t)(n * n) * sizeof(float));
#pragma omp for schedule(dynamic, 1)
            for (int64_t blk = 0; blk < grid->nblk; blk++) {
                int64_t na, np;
                const float *phi = blk_bas(basis, grid, &e, blk, order, &na, &np);
                if (!phi || na <= 0 || np <= 0)
                    continue;
                const int64_t h0 = grid->blks[blk], area = na * np;
                gdft_becke_pts_d1(grid->pts + 3 * h0, own + h0, rad_wts + h0, np, atom_xyz, natom, inv_dist, adj, 3, dw);
                memset(de_xc, 0, (size_t)(nx * np) * sizeof(float));
                for (int64_t sp = 0; sp < nspin; sp++) {
                    const float *ds = dens + sp * nn;
                    const float *ps = pot + sp * nc * npt + h0;
                    for (int64_t i = 0; i < na; i++)
                        gather_cols(e.fns, na, ds + e.fns[i] * n, psub + i * na);
                    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, psub, na, phi, np, 0.0f, a0, np);
                    if (level) {
                        for (int k = 0; k < 3; k++)
                            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, psub, na, phi + (1 + k) * area, np, 0.0f, ak + k * area, np);
                    }
                    /* Term 2: de_xc[y, p] = sum_s (v_rho * drho_y + v_grad . d(grad rho)_y + v_tau * dtau_y) */
                    for (int64_t mu = 0; mu < na; mu++) {
                        const int64_t B = atoms[e.fns[mu]];
                        const float *a0m = a0 + mu * np;
                        for (int beta = 0; beta < 3; beta++) {
                            const int64_t y = 3 * B + beta;
                            float *restrict dey = de_xc + y * np;
                            const float *restrict dphib = phi + (1 + beta) * area + mu * np;
                            const float *restrict vr = ps;
                            SIMD for (int64_t p = 0; p < np; p++)
                                dey[p]
                                -= 2.0f * vr[p] * dphib[p] * a0m[p];
                            if (level) {
                                for (int k = 0; k < 3; k++) {
                                    const float *restrict vk = ps + (1 + k) * npt;
                                    const float *restrict d2 = phi + (4 + NUC_PAIR[beta][k]) * area + mu * np;
                                    const float *restrict akm = ak + k * area + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        dey[p]
                                        -= 2.0f * vk[p] * (d2[p] * a0m[p] + dphib[p] * akm[p]);
                                }
                            }
                            if (level == 2) {
                                const float *restrict vt = ps + 4 * npt;
                                for (int k = 0; k < 3; k++) {
                                    const float *restrict d2 = phi + (4 + NUC_PAIR[beta][k]) * area + mu * np;
                                    const float *restrict akm = ak + k * area + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        dey[p]
                                        -= vt[p] * d2[p] * akm[p];
                                }
                            }
                        }
                    }
                    /* Term 3: skeleton Fock vx[sp, x] += sum_p dw[x, p] * v_xc[sp, p] * phi_mu * phi_nu */
                    for (int64_t x = 0; x < nx; x++) {
                        const float *restrict dwx = dw + x * np;
                        int nz = 0;
                        for (int64_t p = 0; p < np; p++)
                            nz |= dwx[p] != 0.0f;
                        if (!nz)
                            continue;
                        const float *restrict vr = ps;
                        for (int64_t mu = 0; mu < na; mu++) {
                            float *restrict zm = z + mu * np;
                            const float *restrict pm = phi + mu * np;
                            SIMD for (int64_t p = 0; p < np; p++)
                                zm[p]
                                = 0.5f * dwx[p] * vr[p] * pm[p];
                        }
                        if (level) {
                            for (int k = 0; k < 3; k++) {
                                const float *restrict vk = ps + (1 + k) * npt;
                                const float *phik = phi + (1 + k) * area;
                                for (int64_t mu = 0; mu < na; mu++) {
                                    float *restrict zm = z + mu * np;
                                    const float *restrict pkm = phik + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        zm[p]
                                        += dwx[p] * vk[p] * pkm[p];
                                }
                            }
                        }
                        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, z, np, phi, np, 0.0f, prod, na);
                        if (level == 2) {
                            const float *restrict vt = ps + 4 * npt;
                            for (int k = 0; k < 3; k++) {
                                const float *phik = phi + (1 + k) * area;
                                for (int64_t mu = 0; mu < na; mu++) {
                                    float *restrict zm = z + mu * np;
                                    const float *restrict pkm = phik + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        zm[p]
                                        = 0.25f * dwx[p] * vt[p] * pkm[p];
                                }
                                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, z, np, phik, np, 1.0f, prod, na);
                            }
                        }
                        float *dst = v_loc + (sp * nx + x) * nn;
                        for (int64_t i = 0; i < na; i++) {
                            const int64_t gi = e.fns[i];
                            for (int64_t j = 0; j < na; j++) {
                                const int64_t gj = e.fns[j];
                                const float val = prod[i * na + j];
                                dst[gi * n + gj] += val;
                                dst[gj * n + gi] += val;
                            }
                        }
                    }
                }
                /* H_blk = dw (nx, np) @ de_xc^T (np, nx) */
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, np, 1.0f, dw, np, de_xc, np, 0.0f, h_blk, nx);
                for (int64_t x = 0; x < nx; x++)
                    for (int64_t y = 0; y < nx; y++)
                        h_loc[x * nx + y] += (double)h_blk[x * nx + y] + (double)h_blk[y * nx + x];
            }
        }
        gdft_arena_free(am);
    }
    if (!failed) {
        for (int t = 0; t < started; t++) {
            const double *h_loc = h_parts + (size_t)t * h_stride;
            const float *v_loc = v_parts + (size_t)t * v_stride;
            for (int64_t A = 0; A < natom; A++)
                for (int64_t B = 0; B < natom; B++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            hess[((A * natom + B) * 3 + a) * 3 + b] += h_loc[(3 * A + a) * nx + (3 * B + b)];
            for (int64_t e_i = 0; e_i < nspin * nx * nn; e_i++)
                vpot[e_i] += v_loc[e_i];
        }
    }
    gdft_arena_free(wmark);
    if (blas->set_threads && saved > 0 && par_thr > 1)
        blas->set_threads(saved);
    return failed;
}

/* Evaluate the XC potential on a grid
 * density: (nspin, n, n); occupied[s]: (n, nocc[s]) or NULL. potential: (nspin, n, n); totals: {energy, electrons}. */
int gdft_xc_vpot(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin,
    int level, const float *dens, const float *const *occ_ptrs, const int64_t *restrict nocc,
    int nthreads, float *vpot, float *tot) {
    GDFT_SPAN_FN("xc");
    const int64_t n = basis->nao, n2 = n * n;
    float *parts = fscr(2, nthreads * nspin * n2);
    float sums[8 * nthreads];
    memset(sums, 0, sizeof(sums));
    pass_t job = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .level = level, .dens = dens, .occ = occ_ptrs, .nocc = nocc, .parts = parts, .sums = sums, .stride = nspin * n2, .failed = !parts };
    if (!job.failed)
        memset(parts, 0, (size_t)(nthreads * nspin * n2) * sizeof(float));
    if (!job.failed)
        run_pass(&job, nthreads, vpot_wrk);
    if (!job.failed) {
        freduce(vpot, parts, nspin * n2, nthreads);
        for (int64_t spin = 0; spin < nspin; spin++)
            gdft_symz(n, vpot + spin * n2, 1.0f, 1.0f, 0, vpot + spin * n2, nthreads);
        tot[0] = tot[1] = 0.0f;
        for (int t = 0; t < nthreads; t++) {
            tot[0] += sums[8 * t];
            tot[1] += sums[8 * t + 1];
        }
    }
    return job.failed;
}

static void integ_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 1 : 0;
    float *mine = job->parts + (size_t)thr * job->stride;
    eval_t e;
    float *z = fscr(0, n * CHUNK);
    float *vsub = fscr(1, n2);
    if (!eval_scr(&e, job->basis, order) || !z || !vsub) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t wtd;
            field_wts(job->fields + m * 5 * npt, npt, h0, level, np, grid->wts + h0, &wtd);
            vpot_blk(job->blas, &e, phi, n, na, np, level, &wtd, z, vsub, mine + m * n2);
        }
    }
}

/* Matrices sum_p w_p [v0 phi phi + vg . grad(phi phi) + vt/2 grad phi . grad phi] of fields (nmat, 5, npoint). */
int gdft_xc_integrate(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nmat, int level,
    const float *fields, int nthreads, float *out) {
    GDFT_SPAN_FN("xc");
    const int64_t n = basis->nao, n2 = n * n;
    float *parts = fscr(2, nthreads * nmat * n2);
    if (!parts)
        return 1;
    memset(parts, 0, (size_t)(nthreads * nmat * n2) * sizeof(float));
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .level = level, .fields = fields, .parts = parts, .stride = nmat * n2 };
    run_pass(&job, nthreads, integ_wrk);
    freduce(out, parts, nmat * n2, nthreads);
    for (int64_t m = 0; m < nmat; m++)
        gdft_symz(n, out + m * n2, 1.0f, 1.0f, 0, out + m * n2, nthreads);
    return job.failed;
}

/* Linear response of the XC potential in the occupied-orbital by atomic-orbital space.
 *
 * Per grid block the occupied orbitals psi (and their gradients) are formed once. A batch of trial vectors then needs
 * only the values of the trial orbitals a_i = sum_mu L_i,mu phi_mu on the block: the gradient of the density change is
 * sum_i grad psi_i a_i + sum_mu grad phi_mu M_mu with M = L^T psi, and the potential projection is
 * q0 phi^T + psi Z^T with q0_i = 2 s0 psi_i + s . grad psi_i and Z_mu = s . grad phi_mu. Each trial vector therefore
 * costs four matrix products of size (occupied, active, points) instead of the eight of a component-wise transform. */

typedef struct {
    const int64_t *no;
    int64_t cnt, nchan, most, bat;
    const float *const *occ, *const *left;
    const float *kernel;
    int64_t off[3];
} resp_t;

typedef struct {
    pass_t pass;
    resp_t r;
} resp_job_t;

/* d[k][p] += sum_i a_i[p] psi[k][i][p] over the ncomp components of the occupied orbitals (component stride o rows). */
static void occ_dens(int ncomp, int64_t o, int64_t np, const float *restrict a, const float *restrict psi, float *restrict d) {
    for (int k = 0; k < ncomp; k++) {
        float *restrict out = d + (int64_t)k * CHUNK;
        const float *p = psi + (int64_t)k * o * CHUNK;
        int64_t i = 0;
        for (; i + 4 <= o; i += 4) {
            const float *restrict a0 = a + i * CHUNK, *restrict a1 = a0 + CHUNK, *restrict a2 = a1 + CHUNK;
            const float *restrict a3 = a2 + CHUNK;
            const float *restrict p0 = p + i * CHUNK, *restrict p1 = p0 + CHUNK, *restrict p2 = p1 + CHUNK;
            const float *restrict p3 = p2 + CHUNK;
            SIMD for (int64_t x = 0; x < np; x++)
                out[x]
                += a0[x] * p0[x] + a1[x] * p1[x] + a2[x] * p2[x] + a3[x] * p3[x];
        }
        for (; i < o; i++) {
            const float *restrict a0 = a + i * CHUNK, *restrict p0 = p + i * CHUNK;
            SIMD for (int64_t x = 0; x < np; x++) out[x] += a0[x] * p0[x];
        }
    }
}

/* q_i = 2 s0 psi_i + sum_k s_k d_k psi_i; s holds ncomp rows of CHUNK points. */
static void occ_wts(int ncomp, int64_t o, int64_t np, const float *restrict s, const float *restrict psi, float *restrict q) {
    for (int64_t i = 0; i < o; i++) {
        float *restrict out = q + i * CHUNK;
        const float *restrict p0 = psi + i * CHUNK;
        if (ncomp == 1) {
            SIMD for (int64_t p = 0; p < np; p++) out[p] = 2.0f * s[p] * p0[p];
            continue;
        }
        const float *restrict sx = s + CHUNK, *restrict sy = s + 2 * CHUNK, *restrict sz = s + 3 * CHUNK;
        const float *restrict px = psi + (o + i) * CHUNK, *restrict py = psi + (2 * o + i) * CHUNK;
        const float *restrict pz = psi + (3 * o + i) * CHUNK;
        SIMD for (int64_t p = 0; p < np; p++)
            out[p]
            = 2.0f * s[p] * p0[p] + sx[p] * px[p] + sy[p] * py[p] + sz[p] * pz[p];
    }
}

/* q_i = s psi_i over CHUNK-strided rows of occupied orbitals */
static void occ_scl(int64_t o, int64_t np, const float *restrict s, const float *restrict psi, float *restrict q) {
    for (int64_t i = 0; i < o; i++) {
        float *restrict out = q + i * CHUNK;
        const float *restrict p0 = psi + i * CHUNK;
        SIMD for (int64_t p = 0; p < np; p++) out[p] = s[p] * p0[p];
    }
}

static void resp_wrk(void *ctx, int thr) {
    resp_job_t *job = ctx;
    const gdft_xcbas *b = job->pass.basis;
    const gdft_xcgrid *grid = job->pass.grid;
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0;
    const resp_t *r = &job->r;
    const int64_t nchan = r->nchan, count = r->cnt, most = r->most, batch = r->bat;
    const int64_t n = b->nao, nc = level == 2 ? 5 : (gga ? 4 : 1), nphi = gga ? 4 : 1, dim = nc * nchan, rows = batch * most;
    const int64_t stride = gdft_rows(n); /* padded basis-function width */
    const int64_t *no = r->no, *offs = r->off;
    float *mine = (float *)job->pass.parts + (size_t)thr * job->pass.stride;
    eval_t e;
    const int64_t alen = rows * CHUNK; /* one component of the transformed trials on the grid */
    const int64_t work = most * n + nchan * nphi * most * CHUNK + 2 * rows * stride + nphi * alen + 2 * nchan * nc * batch * CHUNK + CHUNK;
    float *base = fscr(0, work);
    if (!eval_scr(&e, b, gga) || !base) {
        job->pass.failed = 1;
        return;
    }
    float *csub = base, *psi = csub + most * n, *lsub = psi + nchan * nphi * most * CHUNK;
    float *rsub = lsub + rows * stride, *a = rsub + rows * stride;
    float *drho = a + nphi * alen, *vpot = drho + nchan * nc * batch * CHUNK;
    float *w = vpot + nchan * nc * batch * CHUNK;
    const int64_t npt = grid->blks[grid->nblk];
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->pass.thrs) {
        int64_t na, np;
        const float *phi = blk_bas(b, grid, &e, blk, gga, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        for (int64_t p = 0; p < np; p++)
            w[p] = grid->wts[h0 + p];
        for (int64_t c = 0; c < nchan; c++) {
            const int64_t o = no[c];
            if (o == 0)
                continue;
            occ_rows(e.fns, na, o, r->occ[c], csub);
            for (int64_t k = 0; k < nphi; k++)
                blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, np, na, 1.0f, csub, o, phi + k * na * np, np, 0.0f,
                    psi + (c * nphi * most + k * o) * CHUNK, CHUNK);
        }
        for (int64_t t0 = 0; t0 < count; t0 += batch) {
            const int64_t span = count - t0 < batch ? count - t0 : batch;
            memset(drho, 0, (size_t)(nchan * nc * span * CHUNK) * sizeof(float));
            for (int64_t c = 0; c < nchan; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0)
                    continue;
                const float *ps = psi + c * nphi * most * CHUNK;
                for (int64_t t = 0; t < mrows; t++)
                    gather_cols(e.fns, na, r->left[c] + (t0 * o + t) * n, lsub + t * stride);
                for (int64_t k = 0; k < nphi; k++)
                    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np, na, 1.0f, lsub, stride, phi + k * na * np, np,
                        0.0f, a + k * alen, CHUNK);
                /* d_k rho = sum_i (L phi)_i d_k psi_i + (L d_k phi)_i psi_i */
                for (int64_t t = 0; t < span; t++) {
                    float *d = drho + (c * span + t) * nc * CHUNK;
                    occ_dens((int)nphi, o, np, a + t * o * CHUNK, ps, d);
                    for (int64_t k = 1; k < nphi; k++)
                        occ_dens(1, o, np, a + k * alen + t * o * CHUNK, ps, d + k * CHUNK);
                    if (level == 2) {
                        for (int64_t k = 1; k < 4; k++)
                            occ_dens(1, o, np, a + k * alen + t * o * CHUNK, ps + k * o * CHUNK, d + 4 * CHUNK);
                        float *restrict dtau = d + 4 * CHUNK;
                        SIMD for (int64_t p = 0; p < np; p++) dtau[p] *= 0.5f;
                    }
                }
            }
            for (int64_t t = 0; t < span; t++) {
                const float *in[MAP_DIM];
                float *out[MAP_DIM];
                for (int64_t u = 0; u < dim; u++) {
                    const int64_t at = ((u / nc) * span + t) * nc * CHUNK + (u % nc) * CHUNK;
                    in[u] = drho + at, out[u] = vpot + at;
                }
                gdft_xc_map(dim, np, r->kernel + h0, npt, in, out);
                for (int64_t u = 0; u < dim; u++) {
                    float *restrict y = out[u];
                    const float half = u % nc == 0 ? 0.5f : 1.0f;
                    SIMD for (int64_t p = 0; p < np; p++) y[p] *= half * w[p];
                }
            }
            for (int64_t c = 0; c < nchan; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0)
                    continue;
                const float *ps = psi + c * nphi * most * CHUNK;
                for (int64_t t = 0; t < span; t++) {
                    const float *s = vpot + (c * span + t) * nc * CHUNK;
                    occ_wts((int)nphi, o, np, s, ps, a + t * o * CHUNK);
                    for (int64_t k = 1; k < nphi; k++)
                        occ_scl(o, np, s + k * CHUNK, ps, a + k * alen + t * o * CHUNK);
                    if (level == 2)
                        for (int64_t k = 1; k < 4; k++) {
                            const float *vt = s + 4 * CHUNK;
                            for (int64_t ii = 0; ii < o; ii++) {
                                float *restrict dst = a + k * alen + (t * o + ii) * CHUNK;
                                const float *restrict pk = ps + (k * o + ii) * CHUNK;
                                SIMD for (int64_t p = 0; p < np; p++) dst[p] += 0.5f * vt[p] * pk[p];
                            }
                        }
                }
                for (int64_t k = 0; k < nphi; k++)
                    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np, 1.0f, a + k * alen, CHUNK, phi + k * na * np,
                        np, k ? 1.0f : 0.0f, rsub, stride);
                for (int64_t x = 0; x < mrows; x++)
                    add_cols(e.fns, na, rsub + x * stride, mine + offs[c] + (t0 * o + x) * n);
            }
        }
    }
}

/* Linear response in the occupied-AO space.
 * For channel c: occupied[c] (n, no[c]), left[c] (count * no[c], n) holds b C_v^T, output[c] (count * no[c], n)
 * receives sum_p (2 s0 psi + s_a psi_a) phi + s_a psi phi_a (to be contracted with C_v by the caller).
 * kernel: (nc * nchannel, nc * nchannel, npoint), nc = 4 (GGA) or 1, at most two channels; maps (drho, dgrad) of all channels to the
 * (potential, vector) of all channels. Weights are applied here, the potential halved; batch is the number of trial
 * vectors streamed together. */
int gdft_xc_resp(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int gga, int64_t nchan,
    const float *const *occ_ptrs, const int64_t *restrict no, int64_t count, const float *const *left,
    const float *kernel, int nthreads, int64_t batch, float *const *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    const int64_t n = basis->nao;
    resp_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga },
        .r = { .no = no, .cnt = count, .nchan = nchan, .occ = occ_ptrs, .left = left, .kernel = kernel, .bat = batch > 0 && batch < count ? batch : count } };
    for (int64_t c = 0; c < nchan; c++) {
        job.r.off[c + 1] = job.r.off[c] + count * no[c] * n;
        if (no[c] > job.r.most)
            job.r.most = no[c];
    }
    const int64_t tot = job.r.off[nchan];
    job.pass.parts = fscr(1, nthreads * tot);
    job.pass.stride = tot;
    if (!job.pass.parts)
        return 1;
    memset(job.pass.parts, 0, (size_t)(nthreads * tot) * sizeof(float));
    run_pass(&job.pass, nthreads, resp_wrk);
    const float *part = (const float *)job.pass.parts;
    for (int64_t c = 0; c < nchan; c++) {
        const int64_t start = job.r.off[c], len = job.r.off[c + 1] - start;
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("xc");
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < len; i++) {
                float sum = 0.0f;
                for (int t = 0; t < nthreads; t++)
                    sum += part[t * tot + start + i];
                out[c][i] = sum;
            }
        }
    }
    return job.pass.failed;
}

/* AO-basis closed-shell linear response for symmetric transition densities sym (count, n, n). */
typedef struct {
    const float *sym, *kernel;
    int64_t cnt, bat;
    int ns;
} resp_ao_t;

typedef struct {
    pass_t pass;
    resp_ao_t r;
    int64_t next;
} resp_ao_job_t;

static void resp_ao_wrk(void *ctx, int thr) {
    resp_ao_job_t *job = ctx;
    const gdft_xcbas *b = job->pass.basis;
    const gdft_xcgrid *grid = job->pass.grid;
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0;
    const resp_ao_t *r = &job->r;
    const int ns = r->ns;
    const int64_t count = r->cnt, batch = r->bat, n = b->nao, nn = n * n, nc = level == 2 ? 5 : (gga ? 4 : 1);
    const int64_t stride = gdft_rows(n);
    float *mine = (float *)job->pass.parts + (size_t)thr * job->pass.stride;
    memset(mine, 0, (size_t)job->pass.stride * sizeof(float));
    eval_t e;
    const int64_t max_sub = b->nao;
    const int64_t alen = batch * max_sub * CHUNK;
    const int64_t flen = (int64_t)ns * nc * batch * CHUNK;
    const int64_t work = batch * stride * stride + 3 * alen + 2 * flen + CHUNK;
    float *base = fscr(0, work);
    if (!eval_scr(&e, b, gga) || !base) {
        job->pass.failed = 1;
        return;
    }
    float *psub = base;
    float *a = psub + batch * stride * stride;
    float *z = a + alen;
    float *drho = z + alen;
    float *vpot = drho + flen;
    float *w = vpot + flen, *ak = w + CHUNK;
    const int64_t npt = grid->blks[grid->nblk];
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const float *phi = blk_bas(b, grid, &e, blk, gga, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        for (int64_t p = 0; p < np; p++)
            w[p] = grid->wts[h0 + p];
        for (int64_t t0 = 0; t0 < count; t0 += batch) {
            const int64_t span = count - t0 < batch ? count - t0 : batch;
            const int64_t mrows = span * na;
            for (int sp = 0; sp < ns; sp++) {
                for (int64_t t = 0; t < span; t++) {
                    const float *st = r->sym + (sp * count + t0 + t) * nn;
                    float *dt = psub + t * na * na;
                    for (int64_t i = 0; i < na; i++)
                        gather_cols(e.fns, na, st + e.fns[i] * n, dt + i * na);
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np, na, 1.0f, psub, na, phi, np, 0.0f, a, np);
                for (int64_t t = 0; t < span; t++) {
                    float *restrict d0 = drho + (sp * span + t) * nc * CHUNK;
                    memset(d0, 0, (size_t)(nc * CHUNK) * sizeof(float));
                    const float *at = a + t * na * np;
                    for (int64_t mu = 0; mu < na; mu++) {
                        const float *restrict am = at + mu * np;
                        const float *restrict pm = phi + mu * np;
                        SIMD for (int64_t p = 0; p < np; p++) d0[p] += am[p] * pm[p];
                    }
                    if (gga) {
                        for (int64_t k = 1; k < 4; k++) {
                            float *restrict dk = d0 + k * CHUNK;
                            const float *phik = phi + k * na * np;
                            for (int64_t mu = 0; mu < na; mu++) {
                                const float *restrict am = at + mu * np;
                                const float *restrict pk = phik + mu * np;
                                SIMD for (int64_t p = 0; p < np; p++) dk[p] += 2.0f * am[p] * pk[p];
                            }
                        }
                    }
                    if (level == 2) {
                        float *restrict dtau = d0 + 4 * CHUNK;
                        for (int64_t k = 1; k < 4; k++) {
                            const float *phik = phi + k * na * np;
                            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, psub + t * na * na, na, phik, np, 0.0f, ak, np);
                            for (int64_t mu = 0; mu < na; mu++) {
                                const float *restrict akm = ak + mu * np, *restrict pk = phik + mu * np;
                                SIMD for (int64_t p = 0; p < np; p++) dtau[p] += 0.5f * akm[p] * pk[p];
                            }
                        }
                    }
                }
            }
            for (int64_t t = 0; t < span; t++) {
                const float *in[MAP_DIM];
                float *out[MAP_DIM];
                for (int sp = 0; sp < ns; sp++) {
                    for (int64_t u = 0; u < nc; u++) {
                        const int64_t at = (sp * span + t) * nc * CHUNK + u * CHUNK;
                        in[sp * nc + u] = drho + at, out[sp * nc + u] = vpot + at;
                    }
                }
                gdft_xc_map((int64_t)ns * nc, np, r->kernel + h0, npt, in, out);
                for (int sp = 0; sp < ns; sp++) {
                    for (int64_t u = 0; u < nc; u++) {
                        float *restrict y = out[sp * nc + u];
                        const float half = u == 0 ? 0.5f : 1.0f;
                        SIMD for (int64_t p = 0; p < np; p++) y[p] *= half * w[p];
                    }
                }
            }
            for (int sp = 0; sp < ns; sp++) {
                for (int64_t t = 0; t < span; t++) {
                    const float *restrict v0 = vpot + (sp * span + t) * nc * CHUNK;
                    float *zt = z + t * na * np;
                    for (int64_t mu = 0; mu < na; mu++) {
                        float *restrict zm = zt + mu * np;
                        const float *restrict pm = phi + mu * np;
                        SIMD for (int64_t p = 0; p < np; p++) zm[p] = v0[p] * pm[p];
                    }
                    if (gga) {
                        for (int64_t k = 1; k < 4; k++) {
                            const float *restrict vk = v0 + k * CHUNK;
                            const float *phik = phi + k * na * np;
                            for (int64_t mu = 0; mu < na; mu++) {
                                float *restrict zm = zt + mu * np;
                                const float *restrict pk = phik + mu * np;
                                SIMD for (int64_t p = 0; p < np; p++) zm[p] += vk[p] * pk[p];
                            }
                        }
                    }
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np, 1.0f, z, np, phi, np, 0.0f, psub, na);
                if (level == 2) {
                    for (int64_t k = 1; k < 4; k++) {
                        const float *phik = phi + k * na * np;
                        for (int64_t t = 0; t < span; t++) {
                            const float *restrict vt = vpot + (sp * span + t) * nc * CHUNK + 4 * CHUNK;
                            float *zt = z + t * na * np;
                            for (int64_t mu = 0; mu < na; mu++) {
                                float *restrict zm = zt + mu * np;
                                const float *restrict pk = phik + mu * np;
                                SIMD for (int64_t p = 0; p < np; p++) zm[p] = 0.25f * vt[p] * pk[p];
                            }
                        }
                        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np, 1.0f, z, np, phik, np, 1.0f, psub, na);
                    }
                }
                for (int64_t t = 0; t < span; t++)
                    scatter_square(e.fns, na, n, psub + t * na * na, mine + (sp * count + t0 + t) * nn);
            }
        }
    }
}

int gdft_xc_resp_ao(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int gga, int nspin,
    int64_t count, const double *sym, const float *kernel, int nthreads, int64_t batch, double *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    const int64_t n = basis->nao, nn = n * n, nmat = (int64_t)nspin * count, tot = nmat * nn;
    float *sym_f = fscr(2, tot);
    if (!sym_f)
        return 1;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t i = 0; i < tot; i++)
        sym_f[i] = (float)sym[i];
    resp_ao_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga },
        .r = { .sym = sym_f, .kernel = kernel, .cnt = count, .bat = batch > 0 && batch < count ? batch : count, .ns = nspin } };
    job.pass.parts = fscr(1, nthreads * tot);
    job.pass.stride = tot;
    if (!job.pass.parts)
        return 1;
    run_pass(&job.pass, nthreads, resp_ao_wrk);
    const float *part = (const float *)job.pass.parts;
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && tot >= 4096)
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < tot; i++) {
            float sum = 0.0f;
            for (int t = 0; t < nthreads; t++)
                sum += part[t * tot + i];
            sym_f[i] = sum;
        }
#pragma omp for schedule(static) nowait
        for (int64_t ci = 0; ci < nmat * n; ci++) {
            const int64_t c = ci / n, i = ci % n;
            const float *restrict s = sym_f + c * nn;
            const float *restrict si = s + i * n;
            double *restrict oi = out + c * nn + i * n;
#pragma omp simd
            for (int64_t j = 0; j < n; j++)
                oi[j] = (double)(si[j] + s[j * n + i]);
        }
    }
    return job.pass.failed;
}

/* Pointwise GGA response potentials and gradient vectors. */

typedef struct {
    const float *h0, *rr, *rs, *ss; /* (3, np), (3, np), (6, np), (6, np) */
    const float *ground; /* (2, 3, np) */
    const float *rho, *grad; /* (nin, count, np), (nin, count, 3, np) */
    float *vpot, *vec; /* (nin, count, np), (nin, count, 3, np) */
    int64_t cnt, np, nin;
    float sign;
    int64_t next;
} vec_job_t;

static void vecs_wrk(void *ctx, int thr) {
    (void)thr;
    vec_job_t *job = ctx;
    const int64_t np = job->np, count = job->cnt, nbatch = (np + CHUNK - 1) / CHUNK;
    const int rhf = job->nin == 1;
    const float sign = job->sign;
    const float *f = job->h0, *rr = job->rr, *rs = job->rs, *ss = job->ss;
    FOR_EACH(task, job->next, count * nbatch) {
        const int64_t item = task / nbatch, start = (task % nbatch) * CHUNK;
        const int64_t stop = np < start + CHUNK ? np : start + CHUNK;
        const float *ra = job->rho + item * np;
        const float *rb = rhf ? ra : job->rho + (count + item) * np;
        const float *da = job->grad + item * 3 * np;
        const float *db = rhf ? da : job->grad + (count + item) * 3 * np;
        const float *ga = job->ground, *gb = rhf ? job->ground : job->ground + 3 * np;
        const float scl = rhf ? sign : 1.0f;
        float *pa = job->vpot + item * np, *va = job->vec + item * 3 * np;
        float *pb = rhf ? NULL : job->vpot + (count + item) * np;
        float *vb = rhf ? NULL : job->vec + (count + item) * 3 * np;
        SIMD for (int64_t p = start; p < stop; p++) {
            const float drho_a = ra[p], drho_b = scl * rb[p];
            float aa = 0.0f, ab = 0.0f, ba = 0.0f, bb = 0.0f;
            for (int x = 0; x < 3; x++) {
                const float ga_x = ga[x * np + p], gb_x = gb[x * np + p];
                aa += ga_x * da[x * np + p];
                ab += ga_x * (scl * db[x * np + p]);
                ba += gb_x * da[x * np + p];
                bb += gb_x * (scl * db[x * np + p]);
            }
            const float saa = 2.0f * aa, sab = ab + ba, sbb = 2.0f * bb;
            pa[p] = rr[p] * drho_a + rr[np + p] * drho_b + rs[p] * saa + rs[np + p] * sab + rs[2 * np + p] * sbb;
            const float vaa = rs[p] * drho_a + rs[3 * np + p] * drho_b + ss[p] * saa + ss[np + p] * sab + ss[2 * np + p] * sbb;
            const float vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab + ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                va[x * np + p] = 2.0f * vaa * ga[x * np + p] + 2.0f * f[p] * da[x * np + p] + vab * gb[x * np + p] + f[np + p] * (scl * db[x * np + p]);
        }
        if (rhf)
            continue;
        SIMD for (int64_t p = start; p < stop; p++) {
            const float drho_a = ra[p], drho_b = rb[p];
            float aa = 0.0f, ab = 0.0f, ba = 0.0f, bb = 0.0f;
            for (int x = 0; x < 3; x++) {
                aa += ga[x * np + p] * da[x * np + p];
                ab += ga[x * np + p] * db[x * np + p];
                ba += gb[x * np + p] * da[x * np + p];
                bb += gb[x * np + p] * db[x * np + p];
            }
            const float saa = 2.0f * aa, sab = ab + ba, sbb = 2.0f * bb;
            pb[p] = rr[np + p] * drho_a + rr[2 * np + p] * drho_b + rs[3 * np + p] * saa + rs[4 * np + p] * sab + rs[5 * np + p] * sbb;
            const float vbb = rs[2 * np + p] * drho_a + rs[5 * np + p] * drho_b + ss[2 * np + p] * saa + ss[4 * np + p] * sab + ss[5 * np + p] * sbb;
            const float vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab + ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                vb[x * np + p] = 2.0f * vbb * gb[x * np + p] + 2.0f * f[2 * np + p] * db[x * np + p] + vab * ga[x * np + p] + f[np + p] * da[x * np + p];
        }
    }
}

/* GGA response potentials and gradient vectors. nin = 2: independent alpha and beta changes; nin = 1: closed shell
 * with beta = sign * alpha, alpha outputs only. */
void gdft_xc_rvec(const float *restrict h0, const float *restrict rr, const float *restrict rs, const float *restrict ss,
    const float *restrict ground, int64_t nin, int64_t count, int64_t np, float sign,
    const float *restrict rho, const float *restrict grad, int nthreads, float *restrict vpot,
    float *restrict vec) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    vec_job_t job = { h0, rr, rs, ss, ground, rho, grad, vpot, vec, count, np, nin, sign, 0 };
    parallel_run(count * np > 4 * CHUNK ? nthreads : 1, vecs_wrk, &job);
}

/* Shell screening and evaluation of contracted spherical Gaussians and their derivatives. */

/* Shells whose bounding-sphere distance passes the exponent cutoff; returns the active function count. */
int64_t scr_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int64_t *fns, int64_t *shs,
    int64_t *nshell) {
    float ctr[3] = { 0, 0, 0 }, rad = 0.0f;
    for (int64_t p = 0; p < np; p++)
        for (int a = 0; a < 3; a++)
            ctr[a] += xyz[a * CHUNK + p];
    for (int a = 0; a < 3; a++)
        ctr[a] /= (float)np;
    for (int64_t p = 0; p < np; p++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            float d = xyz[a * CHUNK + p] - ctr[a];
            r2 += d * d;
        }
        if (r2 > rad)
            rad = r2;
    }
    rad = sqrtf(rad);
    int64_t nact_sh = 0, nact = 0;
    for (int64_t s = 0; s < b->nshell; s++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            float d = b->ctrs[3 * s + a] - ctr[a];
            r2 += d * d;
        }
        float gap = sqrtf(r2) - rad;
        if (gap < 0)
            gap = 0;
        if (b->min_exp[s] * gap * gap <= b->exp_cut) {
            shs[nact_sh++] = s;
            for (int64_t f = 0; f < b->nfn[s]; f++)
                fns[nact++] = b->fn0[s] + f;
        }
    }
    if (nshell)
        *nshell = nact_sh;
    return nact;
}

/* Evaluate screened shells into phi[component * cs + function * fs + point], np <= CHUNK points.
 * monomials: (nmonomial, CHUNK) scratch. */
void eval_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int order, float *restrict phi, int64_t cs,
    int64_t fs, const int64_t *shs, int64_t nact_sh, float *restrict monos) {
    float rel[3][CHUNK] __attribute__((aligned(64)));
    float r2[CHUNK] __attribute__((aligned(64)));
    float powers[3][MAX_POWER][CHUNK] __attribute__((aligned(64)));
    int64_t col = 0;
    for (int64_t grp = 0; grp < nact_sh;) {
        int64_t atom = b->atoms[shs[grp]], end = grp + 1, highest = b->lmom[shs[grp]];
        while (end < nact_sh && b->atoms[shs[end]] == atom) {
            if (b->lmom[shs[end]] > highest)
                highest = b->lmom[shs[end]];
            end++;
        }
        for (int a = 0; a < 3; a++) {
            const float c = b->ctrs[3 * shs[grp] + a];
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = xyz[a * CHUNK + p] - c;
        }
        SIMD for (int64_t p = 0; p < np; p++)
            r2[p]
            = rel[0][p] * rel[0][p] + rel[1][p] * rel[1][p] + rel[2][p] * rel[2][p];
        /* Past 1000 bohr every radial factor is zero; zeroing the offsets there keeps each monomial finite, so the
         * term loops below need no zero-times-infinity guard. */
        for (int a = 0; a < 3; a++)
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = r2[p] > 1.0e6f ? 0.0f : rel[a][p];
        float near = np > 0 ? r2[0] : 0.0f;
#pragma omp simd reduction(min : near)
        for (int64_t p = 1; p < np; p++)
            near = fminf(near, r2[p]);
        const int64_t top = highest + order;
        for (int a = 0; a < 3; a++) {
            SIMD for (int64_t p = 0; p < np; p++) powers[a][0][p] = 1.0f;
            for (int64_t n = 1; n <= top; n++)
                SIMD for (int64_t p = 0; p < np; p++) powers[a][n][p] = powers[a][n - 1][p] * rel[a][p];
        }
        /* monomials are sorted by degree: only those up to top exist in powers */
        const int64_t nmono = b->nmono[highest] < comp_cnt((int)top) ? b->nmono[highest] : comp_cnt((int)top);
        for (int64_t m = 0; m < nmono; m++) {
            const int64_t *pw = b->mpow + 3 * m;
            SIMD for (int64_t p = 0; p < np; p++)
                monos[m * CHUNK + p]
                = powers[0][pw[0]][p] * powers[1][pw[1]][p] * powers[2][pw[2]][p];
        }
        for (int64_t k = grp; k < end; k++) {
            const int64_t s = shs[k], l = b->lmom[s], cart = l == 2 && b->cartd;
            const int64_t nsph = cart ? 6 : 2 * l + 1;
            const int64_t nprim = b->nprim[s], row0 = b->row_offs[cart ? b->cartd : l];
            const int64_t nrows = (comp_cnt(order)) * nsph;
            const int64_t ncon = b->nctr[s];
            float radial[ncon][MAX_ORDER][CHUNK] __attribute__((aligned(64)));
            for (int64_t c = 0; c < ncon; c++)
                for (int q = 0; q <= order; q++)
                    memset(radial[c][q], 0, (size_t)np * sizeof(float));
            for (int64_t i = 0; i < nprim; i++) {
                const float alpha = b->expn[b->prim0[s] + i];
                if (alpha * near > b->exp_cut)
                    continue;
                float e[CHUNK] __attribute__((aligned(64)));
                SIMD for (int64_t p = 0; p < np; p++) {
                    const float arg = -alpha * r2[p];
                    e[p] = arg < -87.0f ? 0.0f : gdft_exp_f(arg);
                }
                for (int64_t c = 0; c < ncon; c++) {
                    float fac = b->coeffs[b->c0[s] + c * nprim + i];
                    for (int q = 0; q <= order; q++) {
                        SIMD for (int64_t p = 0; p < np; p++) radial[c][q][p] += fac * e[p];
                        fac *= -2.0f * alpha;
                    }
                }
            }
            for (int64_t c = 0; c < ncon; c++) {
                for (int64_t row = 0; row < nrows; row++) {
                    const int64_t comp = row / nsph, f = col + c * nsph + row % nsph;
                    float *restrict out = phi + comp * cs + f * fs;
                    const int64_t h0 = b->term0[row0 + row], last = b->term0[row0 + row + 1];
                    if (h0 == last) {
                        memset(out, 0, (size_t)np * sizeof(float));
                        continue;
                    }
                    for (int64_t t = h0; t < last; t++) {
                        const float w = b->term_c[t];
                        const float *restrict m = monos + b->term_mono[t] * CHUNK;
                        const float *restrict rr = radial[c][b->term_nr[t]];
                        if (t == h0) {
                            SIMD for (int64_t p = 0; p < np; p++) out[p] = w * m[p] * rr[p];
                        } else {
                            SIMD for (int64_t p = 0; p < np; p++) out[p] += w * m[p] * rr[p];
                        }
                    }
                }
            }
            col += ncon * nsph;
        }
        grp = end;
    }
}

/* Pair sum of the VV10 nonlocal correlation kernel. */

typedef struct {
    const float *x, *dens, *omega, *kappa; /* x: (3, n) */
    int64_t n;
    float *sums;
    int64_t next;
    int thrs; /* stripe width of the pair loop: rows are summed per worker and then reduced */
} pair_job_t;

static float pair_row(const pair_job_t *job, int64_t h0) {
    const int64_t n = job->n;
    const float *x = job->x;
    const float *dens = job->dens, *omega = job->omega, *kappa = job->kappa;
    const float origin[3] = { x[h0], x[n + h0], x[2 * n + h0] }, of = omega[h0], kf = kappa[h0];
    float partial = 0.0f;
#pragma omp simd reduction(+ : partial)
    for (int64_t h1 = h0 + 1; h1 < n; h1++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            const float d = origin[a] - x[a * n + h1];
            r2 += d * d;
        }
        const float a = of * r2 + kf, b = omega[h1] * r2 + kappa[h1];
        partial += dens[h1] * (-1.5f / (a * b * (a + b)));
    }
    return dens[h0] * (partial + 0.5f * dens[h0] * (-0.75f / (kf * kf * kf)));
}

static void pair_wrk(void *ctx, int thr) {
    pair_job_t *job = ctx;
    float tot = 0.0f;
    /* Rows i and n-1-i together keep the triangular work balanced. */
    FOR_EACH_STRIPED(idx, (job->n + 1) / 2, thr, job->thrs) {
        tot += pair_row(job, idx);
        if (job->n - 1 - idx != idx)
            tot += pair_row(job, job->n - 1 - idx);
    }
    job->sums[8 * thr] = tot;
}

/* 1/2 sum_ij (w rho)_i (w rho)_j Phi_ij of the VV10 kernel. */
float gdft_xc_vv10(const float *restrict x, const float *restrict dens, const float *restrict omega, const float *restrict kappa, int64_t n,
    int nthreads) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("n", n);
    float sums[8 * nthreads];
    memset(sums, 0, sizeof(sums));
    pair_job_t job = { x, dens, omega, kappa, n, sums, 0, nthreads };
    parallel_run(nthreads, pair_wrk, &job);
    float tot = 0.0f;
    for (int t = 0; t < nthreads; t++)
        tot += sums[8 * t];
    return tot;
}

/* Weighted potentials from functional derivatives or from caller-supplied fields. */

void blk_wts(int64_t nspin, int64_t spin, int level, int64_t np, const float *w, const deriv_t *restrict d,
    const vals_t *restrict v, wtd_t *restrict out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * d->vr[p * nspin + spin];
    SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * d->vt[p * nspin + spin];
    for (int a = 0; a < 3; a++) {
        if (!level) {
            memset(out->vg[a], 0, sizeof(float) * (size_t)np);
        } else if (nspin == 1) {
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * 2.0f * d->vs[p] * v[0].grad[a][p];
        } else {
            SIMD for (int64_t p = 0; p < np; p++)
                out->vg[a][p]
                = w[p] * (2.0f * d->vs[3 * p + 2 * spin] * v[spin].grad[a][p] + d->vs[3 * p + 1] * v[1 - spin].grad[a][p]);
        }
    }
}

/* Fields (5, npoint) = value, gradient, tau coefficients; multiplied by the quadrature weights. */
void field_wts(const float *fields, int64_t npt, int64_t h0, int level, int64_t np, const float *w,
    wtd_t *restrict out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * fields[h0 + p];
    for (int a = 0; a < 3; a++) {
        if (level)
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * fields[(a + 1) * npt + h0 + p];
        else
            memset(out->vg[a], 0, sizeof(float) * (size_t)np);
    }
    if (level == MGGA)
        SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * fields[4 * npt + h0 + p];
    else
        memset(out->vt, 0, sizeof(float) * (size_t)np);
}
