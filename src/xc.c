#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../include/gdft_drv.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include "gdft_align.h"

/* Types, limits, and small helpers shared by every unit of the library.
 *
 * One thread owns one spatially compact grid block at a time: it screens shells, evaluates the basis, contracts
 * densities, evaluates the functional, and accumulates its results privately. BLAS runs single-threaded inside each
 * worker. libxc and CBLAS (ILP64) entry points are passed in as function pointers.
 */


#define INTERNAL __attribute__((visibility("hidden")))
#define MAX_ORDER 8  /* derivative order + 1 */
#define MAX_POWER 24 /* highest momentum + derivative order + 1 */
#define CHUNK 256    /* upper bound on points per block */
#define SIMD _Pragma("omp simd")

enum { LDA = 0, GGA = 1, MGGA = 2 }; /* quadrature level */


/* Block layout shared by every pass: grid blocks, their points, and an optional basis-value cache. */

static inline int64_t comp_cnt(int order) { return (order + 1) * (order + 2) * (order + 3) / 6; }

/* Shell screening, basis evaluation on a block of points, and the per-worker block evaluator. */

typedef struct {
    float *phi, *mono;
    int64_t *fns, *shells, *geometric; /* geometric: functions of the screened shells */
} eval_t;

INTERNAL int64_t screen_block(const gdft_xcbas *b, const float *xyz, int64_t np, int64_t *functions, int64_t *shells,
                              int64_t *nshells);
INTERNAL void eval_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int order, float *restrict phi,
                             int64_t cs, int64_t fs, const int64_t *shells, int64_t nact_sh,
                             float *restrict monomials);
INTERNAL int eval_scr(eval_t *e, const gdft_xcbas *b, int order);
INTERNAL void blk_pts(const gdft_xcgrid *g, int64_t block, float *xyz, int64_t *np);
INTERNAL const float *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t block, int order, int64_t *na,
                                   int64_t *np);

/* Densities of one block. */

typedef struct {
    float *dsub, *x, *csub, *psi;
} dens_t;

typedef struct {
    float rho[CHUNK], grad[3][CHUNK], tau[CHUNK];
} vals_t __attribute__((aligned(64)));

INTERNAL void xc_gather(const float *d, int64_t n, const int64_t *functions, int64_t na, float *out);
INTERNAL void blk_dm(const gdft_blas *blas, const eval_t *e, dens_t *s, const float *phi, int64_t n, int64_t na,
                            int64_t np, int level, const float *d, const float *occupied, int64_t no, vals_t *v);
INTERNAL int dm_scr(dens_t *s, int64_t n);


/* Functional component table, its kernels, and pointwise evaluation. */

enum { XC_LDA = 1, XC_GGA, XC_MGGA, XC_SLATER, XC_PW92, XC_PBE_X, XC_PBE_C, XC_CUSTOM, XC_B3LYP };


typedef struct {
    float lda_ex, wigner, fermi, gamma, beta_over_gamma, curv, two_four_thirds;
} const_t;

typedef struct {
    float exc[CHUNK], vr[2 * CHUNK], vs[3 * CHUNK], vt[2 * CHUNK];
} deriv_t;

INTERNAL const_t consts(void);
INTERNAL void slater(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho,
                     float *restrict exc, float *restrict vr);
INTERNAL void pw92(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho,
                   float *restrict exc, float *restrict vr);
INTERNAL void pbe_x(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho,
                    const float *sigma, float *restrict exc, float *restrict vr, float *restrict vs);
INTERNAL void pbe_c(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho,
                    const float *sigma, float *restrict exc, float *restrict vr, float *restrict vs);
INTERNAL void b3lyp(const const_t *k, int64_t np, float weight, const float *rho, const float *sigma,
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
INTERNAL void field_wts(const float *fields, int64_t npoint, int64_t h0, int level, int64_t np, const float *w,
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
    int lvl;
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

INTERNAL void run_pass(pass_t *job, int nthreads, worker_fn worker);

/* Small dense helpers for the nuclear Hessian. */

/* out[i, f, p] = sum_k values[k, f, p] weights[i, k, p] over the leading ncomp components. */
void gdft_xc_combine(const float *vals, int64_t ncomp, int64_t nf, int64_t np, const float *weights, int64_t nitem,
                     float *out) {
    for (int64_t i = 0; i < nitem; i++)
        for (int64_t f = 0; f < nf; f++) {
            float *restrict tgt = out + (i * nf + f) * np;
            for (int64_t k = 0; k < ncomp; k++) {
                const float *restrict v = vals + (k * nf + f) * np;
                const float *restrict w = weights + (i * ncomp + k) * np;
                if (k == 0) {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] = v[p] * w[p];
                } else {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] += v[p] * w[p];
                }
            }
        }
}

/* target[ix_(indices, indices)] += block for every matrix of a stack. */
void gdft_xc_sadd(float *tgt, int64_t n, const int64_t *idx, int64_t m, const float *blk,
                         int64_t count) {
    for (int64_t c = 0; c < count; c++)
        for (int64_t i = 0; i < m; i++) {
            float *row = tgt + (c * n + idx[i]) * n;
            const float *src = blk + (c * m + i) * m;
            for (int64_t j = 0; j < m; j++) row[idx[j]] += src[j];
        }
}

/* Densities, gradients, and kinetic-energy densities, per block and on the whole grid. */

void xc_gather(const float *d, int64_t n, const int64_t *functions, int64_t na, float *out) {
    for (int64_t i = 0; i < na; i++) {
        const float *row = d + functions[i] * n;
        for (int64_t j = 0; j < na; j++) out[i * na + j] = row[functions[j]];
    }
}

/* rho, gradient, and tau of one symmetric density from basis values, in orbital space when that is cheaper. */
void blk_dm(const gdft_blas *blas, const eval_t *e, dens_t *s, const float *phi, int64_t n, int64_t na,
                          int64_t np, int level, const float *d, const float *occupied, int64_t no, vals_t *v) {
    const int ncomp = level ? 4 : 1;
    memset(v->rho, 0, sizeof(float) * (size_t)np);
    memset(v->tau, 0, sizeof(float) * (size_t)np);
    for (int a = 0; a < 3; a++) memset(v->grad[a], 0, sizeof(float) * (size_t)np);
    if (occupied && no > 0 && (level == GGA ? 4 : 1) * no < na) {
        const float *cmat = na == n ? occupied : s->csub;
        if (na != n)
            for (int64_t i = 0; i < na; i++)
                memcpy(s->csub + i * no, occupied + e->fns[i] * no, (size_t)no * sizeof(float));
        for (int c = 0; c < ncomp; c++)
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0f, cmat, no, phi + c * na * np, np, 0.0f,
                        s->psi + c * no * np, np);
        for (int64_t i = 0; i < no; i++) {
            const float *restrict psi = s->psi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) v->rho[p] += psi[p] * psi[p];
            for (int a = 0; a < ncomp - 1; a++) {
                const float *restrict g = s->psi + ((a + 1) * no + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) v->grad[a][p] += 2.0f * psi[p] * g[p];
                if (level == MGGA) SIMD for (int64_t p = 0; p < np; p++) v->tau[p] += 0.5f * g[p] * g[p];
            }
        }
        return;
    }
    const float *dmat = na == n ? d : s->dsub;
    if (na != n) xc_gather(d, n, e->fns, na, s->dsub);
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
    if (level != MGGA) return;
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

int dm_scr(dens_t *s, int64_t n) {
    s->dsub = fscr(8, n * n);
    s->csub = fscr(9, n * n);
    s->x = fscr(10, n * CHUNK);
    s->psi = fscr(11, 4 * n * CHUNK);
    return s->dsub && s->csub && s->x && s->psi;
}

static void dm_worker(void *context, int thr) {
    (void)thr;
    pass_t *job = context;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nfunction, npoint = grid->blks[grid->nblocks];
    const int level = job->lvl, order = level ? 1 : 0;
    eval_t e;
    dens_t s;
    if (!eval_scr(&e, job->basis, order) || !dm_scr(&s, n)) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, block, order, &na, &np);
        if (!phi) continue;
        const int64_t h0 = grid->blks[block];
        vals_t v;
        for (int64_t m = 0; m < job->nmat; m++) {
            blk_dm(job->blas, &e, &s, phi, n, na, np, level, job->dens + m * n * n, NULL, 0, &v);
            float *out = job->out + m * 5 * npoint;
            memcpy(out + h0, v.rho, (size_t)np * sizeof(float));
            for (int a = 0; a < 3; a++) memcpy(out + (a + 1) * npoint + h0, v.grad[a], (size_t)np * sizeof(float));
            memcpy(out + 4 * npoint + h0, v.tau, (size_t)np * sizeof(float));
        }
    }
}

/* Densities, gradients, and kinetic-energy densities of symmetric matrices: output (nmat, 5, npoint). */
int gdft_xc_dens(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_blas *blas, int64_t nmat, int level,
                      const float *density, int nthreads, float *output) {
    memset(output, 0, (size_t)(nmat * 5 * grid->blks[grid->nblocks]) * sizeof(float));
    pass_t job = {.basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .lvl = level, .dens = density,
                .out = output};
    run_pass(&job, nthreads, dm_worker);
    return job.failed;
}

/* Basis values on arbitrary points, and projections of their derivatives without storing them. */

typedef struct {
    const gdft_xcbas *b;
    const float *points; /* (3, npoint) */
    int64_t npoint, wid, nact_sh, nactive;
    const int64_t *shells;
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

static void direct_points(const direct_job_t *job, int64_t batch, float *xyz, int64_t *h0, int64_t *np) {
    *h0 = batch * job->wid;
    *np = job->npoint - *h0 < job->wid ? job->npoint - *h0 : job->wid;
    for (int a = 0; a < 3; a++) memcpy(xyz + a * CHUNK, job->points + a * job->npoint + *h0, (size_t)*np * sizeof(float));
}

static void eval_worker(void *context, int thr) {
    (void)thr;
    direct_job_t *job = context;
    const gdft_xcbas *b = job->b;
    float *monomials = fscr(0, b->nmonomial * CHUNK);
    if (!monomials) {
        job->failed = 1;
        return;
    }
    const int64_t nbatch = (job->npoint + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        direct_points(job, batch, xyz, &h0, &np);
        eval_blk(b, xyz, np, job->ord, job->out + h0, job->nactive * job->npoint, job->npoint, job->shells,
                       job->nact_sh, monomials);
    }
}

/* out: (ncomp, nactive, npoint); points: (3, npoint). */
int gdft_basis_eval(const gdft_xcbas *b, const float *points, int64_t npoint, int64_t width, int order,
                        const int64_t *shells, int64_t nact_sh, int64_t nactive, int nthreads, float *out) {
    direct_job_t job = {.b = b, .points = points, .npoint = npoint, .wid = width < CHUNK ? width : CHUNK,
                     .nact_sh = nact_sh, .nactive = nactive, .shells = shells, .ord = order, .out = out};
    parallel_run(nthreads, eval_worker, &job);
    return job.failed;
}

/* Rows of one atom's shells are evaluated into a private buffer and contracted at once. */
static void proj_worker_gen(direct_job_t *job, int thr, int h1) {
    const gdft_xcbas *b = job->b;
    const int order = job->ord;
    const int64_t ncomp = comp_cnt(order), nrow = h1 ? 6 : 3, na = job->nactive, npoint = job->npoint;
    int64_t most = 0;
    for (int64_t k = 0; k < job->nact_sh;) {
        int64_t end = k, count = 0, atom = b->atoms[job->shells[k]];
        while (end < job->nact_sh && b->atoms[job->shells[end]] == atom) count += b->nfn[job->shells[end++]];
        if (count > most) most = count;
        k = end;
    }
    float *rows = job->parts + (size_t)thr * nrow * na;
    float *phi = fscr(1, ncomp * most * CHUNK);
    float *monomials = fscr(0, b->nmonomial * CHUNK);
    if (!phi || !monomials) {
        job->failed = 1;
        return;
    }
    const int has_axis = job->axis_tgts != NULL;
    const int64_t nbatch = (npoint + job->wid - 1) / job->wid;
    FOR_EACH_STRIPED(batch, nbatch, thr, job->thrs) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        direct_points(job, batch, xyz, &h0, &np);
        int64_t base = 0;
        for (int64_t k = 0; k < job->nact_sh;) {
            int64_t end = k, count = 0, atom = b->atoms[job->shells[k]];
            while (end < job->nact_sh && b->atoms[job->shells[end]] == atom)
                count += b->nfn[job->shells[end++]];
            eval_blk(b, xyz, np, order, phi, count * CHUNK, CHUNK, job->shells + k, end - k, monomials);
            for (int64_t local = 0; local < count; local++) {
                const int64_t f = base + local;
                for (int64_t spin = 0; spin < job->nspin; spin++) {
                    const float *a = job->grad + (spin * na + f) * npoint + h0;
                    const float *h = job->hess ? job->hess + (spin * na + f) * npoint + h0 : NULL;
                    for (int64_t comp = h1 ? 4 : 1; comp < ncomp; comp++) {
                        const float *restrict v = phi + (comp * count + local) * CHUNK;
                        if (h1) {
                            for (int row = 0; row < 3; row++) {
                                const int64_t pair = job->axes[(comp * 3 + row) * 2];
                                if (pair < 0) break;
                                const int64_t axis = job->axes[(comp * 3 + row) * 2 + 1];
                                if (axis < 0) {
                                    rows[pair * na + f] += fdot(v, a, np);
                                } else {
                                    const float *restrict w = job->wts + (spin * 3 + axis) * npoint + h0;
                                    float tot = 0.0f;
#pragma omp simd reduction(+ : tot)
                                    for (int64_t p = 0; p < np; p++) tot += v[p] * h[p] * w[p];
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
                        const float *restrict wo = job->wts + (spin * 3 + other) * npoint + h0;
                        const float *restrict wa = job->wts + (spin * 3 + axis) * npoint + h0;
                        float along = 0.0f, across = 0.0f;
#pragma omp simd reduction(+ : along, across)
                        for (int64_t p = 0; p < np; p++) {
                            const float tgt = v[p] * h[p];
                            along += tgt * wo[p];
                            across += tgt * wa[p];
                        }
                        if (has_axis) {
                            along += fdot(v, job->axis_tgts + ((spin * 3 + other) * na + f) * npoint + h0, np);
                            across += fdot(v, job->axis_tgts + ((spin * 3 + axis) * na + f) * npoint + h0, np);
                        }
                        rows[axis * na + f] += along;
                        if (other != axis) rows[other * na + f] += across;
                    }
                }
            }
            base += count;
            k = end;
        }
    }
}

static void proj1_worker(void *context, int thr) { proj_worker_gen(context, thr, 0); }
static void proj2_worker(void *context, int thr) { proj_worker_gen(context, thr, 1); }

/* second = 0: rows (3, nactive) of first (and, order 2, second) derivative sums;
 * second = 1: rows (6, nactive) of second (and, order 3, third) derivative sums. */
int gdft_basis_proj(const gdft_xcbas *b, const float *points, int64_t npoint, int64_t width, int order, int h1,
                       const int64_t *shells, int64_t nact_sh, int64_t nactive, const int64_t *axes,
                       int64_t nspin, const float *gradient, const float *hessian, const float *weights,
                       const float *axis_targets, int nthreads, float *out) {
    const int64_t count = (h1 ? 6 : 3) * nactive;
    float *parts = fscr(2, nthreads * count);
    if (!parts) return 1;
    memset(parts, 0, (size_t)(nthreads * count) * sizeof(float));
    direct_job_t job = {.b = b, .points = points, .npoint = npoint, .wid = width < CHUNK ? width : CHUNK,
                     .nact_sh = nact_sh, .nactive = nactive, .shells = shells, .ord = order,
                     .axes = axes, .nspin = nspin, .grad = gradient, .hess = hessian, .wts = weights,
                     .axis_tgts = axis_targets, .parts = parts, .thrs = nthreads};
    parallel_run(nthreads, h1 ? proj2_worker : proj1_worker, &job);
    freduce(out, parts, count, nthreads);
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
        case XC_SLATER: slater(k, nspin, np, w, rho, exc, vr); continue;
        case XC_PW92: pw92(k, nspin, np, w, rho, exc, vr); continue;
        case XC_PBE_X: pbe_x(k, nspin, np, w, rho, sigma, exc, vr, vs); continue;
        case XC_PBE_C: pbe_c(k, nspin, np, w, rho, sigma, exc, vr, vs); continue;
        case XC_CUSTOM: ((custom_fn)xc->fn[c])(np, nspin, rho, sigma, tau, exc, vr, vs, vt); continue;
        case XC_B3LYP:
            if (nspin == 1) {
                b3lyp(k, np, w, rho, sigma, exc, vr, vs);
                continue;
            }
            /* spin-resolved input goes to the libxc entry carried by the same component */
            /* fall through */
        default:
            if (!widened) {
                for (int64_t i = 0; i < np * nspin; i++) wide_rho[i] = rho[i];
                for (int64_t i = 0; i < np * nsigma; i++) wide_sigma[i] = sigma ? sigma[i] : 0.0;
                for (int64_t i = 0; tau && i < np * nspin; i++) wide_tau[i] = tau[i];
                widened = 1;
            }
            break;
        }
        switch (xc->kind[c]) {
        case XC_LDA: ((lda_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_e, wide_r); break;
        case XC_GGA:
        case XC_B3LYP:
            ((gga_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_sigma, wide_e, wide_r, wide_s);
            for (int64_t i = 0; i < np * nsigma; i++) vs[i] += w * (float)wide_s[i];
            break;
        default:
            for (int64_t i = 0; i < np * nspin; i++) {
                wlapl[i] = 0.0;
                wvlapl[i] = 0.0;
            }
            ((mgga_fn)xc->fn[c])(xc->handle[c], (size_t)np, wide_rho, wide_sigma, wlapl, wide_tau,
                                       wide_e, wide_r, wide_s, wvlapl, wide_t);
            for (int64_t i = 0; i < np * nsigma; i++) vs[i] += w * (float)wide_s[i];
            for (int64_t i = 0; i < np * nspin; i++) vt[i] += w * (float)wide_t[i];
        }
        for (int64_t i = 0; i < np; i++) exc[i] += w * (float)wide_e[i];
        for (int64_t i = 0; i < np * nspin; i++) vr[i] += w * (float)wide_r[i];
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

static void xcfun_worker(void *context, int thr) {
    (void)thr;
    func_job_t *job = context;
    const int64_t nspin = job->nspin, nsigma = nspin == 1 ? 1 : 3;
    FOR_EACH(chunk, job->next, (job->np + CHUNK - 1) / CHUNK) {
        const int64_t h0 = chunk * CHUNK, np = job->np - h0 < CHUNK ? job->np - h0 : CHUNK;
        eval_xcfun(job->xc, &job->k, nspin, np, job->rho + h0 * nspin, job->sigma + h0 * nsigma,
                            job->tau + h0 * nspin, job->exc + h0, job->vr + h0 * nspin,
                            job->vs + h0 * nsigma, job->vt + h0 * nspin);
    }
}

/* Functional values on a whole grid, point-major. */
void gdft_xc_eval(const gdft_xcfun *xc, int64_t nspin, int64_t np, const float *rho, const float *sigma,
                      const float *tau, float *exc, float *vr, float *vs, float *vt, int nthreads) {
    func_job_t job = {xc, consts(), nspin, np, rho, sigma, tau, exc, vr, vs, vt, 0};
    parallel_run(np > 4 * CHUNK ? nthreads : 1, xcfun_worker, &job);
}

/* Spin-resolved first and second derivatives of one libxc component on np points, in libxc's polarized layout:
 * rho (np, 2) and sigma (np, 3) in, and the potential (np, 2), gradient derivative (np, 3), density second
 * derivative (np, 3), density-gradient derivative (np, 6), and gradient second derivative (np, 6) out. The caller
 * zeroes what a level does not fill. The wide array below is the only double staging, forced by libxc's ABI. */
int gdft_xc_kernel(const void *handle, int gga, int64_t np, const float *rho, const float *sigma,
                   const void *vxc_fn, const void *fxc_fn, float *potential, float *grad_deriv,
                   float *d2rho, float *drho_dsig,
                   float *d2sig) {
    const size_t points = (size_t)np;
    double *wide = gdft_scr(2, points * 29 * sizeof(double));
    if (!wide) return 1;
    double *wide_rho = wide, *wide_sigma = wide_rho + 2 * points;
    double *wide_vpot = wide_sigma + 3 * points, *wide_grad = wide_vpot + 2 * points;
    double *wsec = wide_grad + 3 * points, *wide_cross = wsec + 3 * points;
    double *wgsec = wide_cross + 6 * points;
    for (size_t i = 0; i < 2 * points; i++) wide_rho[i] = rho[i];
    for (size_t i = 0; i < 3 * points; i++) wide_sigma[i] = sigma ? sigma[i] : 0.0;
    if (gga) {
        ((gga_vxc_fn)vxc_fn)(handle, points, wide_rho, wide_sigma, wide_vpot, wide_grad);
        ((gga_fxc_fn)fxc_fn)(handle, points, wide_rho, wide_sigma, wsec, wide_cross, wgsec);
        for (size_t i = 0; i < 3 * points; i++) grad_deriv[i] = (float)wide_grad[i];
        for (size_t i = 0; i < 6 * points; i++) drho_dsig[i] = (float)wide_cross[i];
        for (size_t i = 0; i < 6 * points; i++) d2sig[i] = (float)wgsec[i];
    } else {
        ((lda_fxc_fn)fxc_fn)(handle, points, wide_rho, wsec);
    }
    for (size_t i = 0; i < 2 * points; i++) potential[i] = (float)wide_vpot[i];
    for (size_t i = 0; i < 3 * points; i++) d2rho[i] = (float)wsec[i];
    /* A second derivative of an LDA or GGA grows like a power of the inverse density, so on the far points of a grid
     * (total density near 1e-30) it overflows single precision and the pointwise map becomes infinite or NaN. Those
     * points carry no weight in any quadrature, and the potential pass skips blocks below this same floor, so the
     * derivatives there are zeroed rather than left to poison sums whose weights are zero. */
    for (size_t p = 0; p < points; p++)
        if (rho[2 * p] + rho[2 * p + 1] < 1.0e-12f) {
            potential[2 * p] = potential[2 * p + 1] = 0.0f;
            for (int c = 0; c < 3; c++)
                d2rho[3 * p + c] = grad_deriv[3 * p + c] = 0.0f;
            for (int c = 0; c < 6; c++) {
                drho_dsig[6 * p + c] = 0.0f;
                d2sig[6 * p + c] = 0.0f;
            }
        }
    return 0;
}

void blk_xcfun(const gdft_xcfun *xc, const const_t *k, int64_t nspin, int level, int64_t np,
                             const vals_t *v, deriv_t *d) {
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
                sigma[nsigma * p + pair] = left->grad[0][p] * right->grad[0][p] +
                                           left->grad[1][p] * right->grad[1][p] +
                                           left->grad[2][p] * right->grad[2][p];
        }
    } else {
        memset(sigma, 0, sizeof(sigma));
    }
    eval_xcfun(xc, k, nspin, np, rho, sigma, tau, d->exc, d->vr, d->vs, d->vt);
}

/* Nuclear-derivative rows of grid integrals without grid-weight derivatives. */

/* Second-derivative components follow value and x, y, z as xx, xy, xz, yy, yz, zz. */
static const int GRAD_PAIR[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};

/* r_{mu a} += sum_p d_a phi_mu (D z)_mu + sum_b d_a d_b phi_mu (vg_b (D phi)_mu + vt/2 (D d_b phi)_mu).
 * s->dsub holds the block of D; z, t, h: (na, np); u: (3, na, np). */
static void grad_blk(const gdft_blas *blas, const eval_t *e, const dens_t *s, const float *phi, int64_t na,
                           int64_t np, int level, const wtd_t *w, float *z, float *t, float *h, float *u,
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
        for (int a = 0; a < 3; a++) out[a] += fdot(phi + ((a + 1) * na + i) * np, t + i * np, np);
    }
    if (!level) return;
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->dsub, na, phi, np, 0.0f, h, np);
    if (level == MGGA)
        for (int b = 0; b < 3; b++)
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->dsub, na, phi + (b + 1) * na * np, np, 0.0f,
                        u + b * na * np, np);
    for (int64_t i = 0; i < na; i++) {
        float *out = rows + 3 * e->fns[i];
        const float *restrict hr = h + i * np;
        float weighted[3][CHUNK] __attribute__((aligned(64)));
        for (int b = 0; b < 3; b++) {
            SIMD for (int64_t p = 0; p < np; p++) weighted[b][p] = w->vg[b][p] * hr[p];
            if (level == MGGA) {
                const float *restrict ur = u + (b * na + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) weighted[b][p] += 0.5f * w->vt[p] * ur[p];
            }
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) out[a] += fdot(phi + (GRAD_PAIR[a][b] * na + i) * np, weighted[b], np);
    }
}

/* With a functional (job->xc): rows of its energy at the nmat spin densities. Otherwise rows of nmat terms, each a
 * density and the fields it is projected with. */
static void grad_worker(void *context, int thr) {
    pass_t *job = context;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nfunction, n2 = n * n, npoint = grid->blks[grid->nblocks];
    const int level = job->lvl, order = level ? 2 : 1;
    float *mine = job->parts + (size_t)thr * job->stride;
    eval_t e;
    dens_t s;
    float *z = fscr(0, 6 * n * CHUNK);
    if (!eval_scr(&e, job->basis, order) || !dm_scr(&s, n) || !z) {
        job->failed = 1;
        return;
    }
    float *t = z + n * CHUNK, *h = z + 2 * n * CHUNK, *u = z + 3 * n * CHUNK;
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, block, order, &na, &np);
        if (!phi) continue;
        const int64_t h0 = grid->blks[block];
        const float *w = grid->wts + h0;
        vals_t v[2];
        deriv_t d;
        if (job->xc) {
            for (int64_t spin = 0; spin < job->nmat; spin++)
                blk_dm(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2,
                              job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0,
                              &v[spin]);
            blk_xcfun(job->xc, &job->k, job->nmat, level, np, v, &d);
        }
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t weighted;
            if (job->xc)
                blk_wts(job->nmat, m, level, np, w, &d, v, &weighted);
            else
                field_wts(job->fields + m * 5 * npoint, npoint, h0, level, np, w, &weighted);
            xc_gather(job->dens + m * n2, n, e.fns, na, s.dsub);
            grad_blk(job->blas, &e, &s, phi, na, np, level, &weighted, z, t, h, u, mine);
        }
    }
}

static int run_grad(pass_t *job, int nthreads, float *rows) {
    const int64_t count = job->basis->nfunction * 3;
    job->parts = fscr(1, nthreads * count);
    job->stride = count;
    if (!job->parts) return 1;
    memset(job->parts, 0, (size_t)(nthreads * count) * sizeof(float));
    run_pass(job, nthreads, grad_worker);
    freduce(rows, job->parts, count, nthreads);
    return job->failed;
}

/* Nuclear-gradient rows (n, 3) of the XC energy without grid-weight derivatives. */
int gdft_xc_grad(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_xcfun *xc, const gdft_blas *blas, int64_t nspin,
                     int level, const float *density, const float *const *occupied, const int64_t *nocc, int nthreads,
                     float *rows) {
    pass_t job = {.basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .lvl = level,
                .dens = density, .occ = occupied, .nocc = nocc};
    return run_grad(&job, nthreads, rows);
}

/* The same projection of nterm pairs of densities (nterm, n, n) and fields (nterm, 5, npoint). */
int gdft_xc_gfld(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_blas *blas, int64_t nterm, int level,
                            const float *density, const float *fields, int nthreads, float *rows) {
    pass_t job = {.basis = basis, .grid = grid, .blas = blas, .nmat = nterm, .lvl = level, .dens = density,
                .fields = fields};
    return run_grad(&job, nthreads, rows);
}

/* Block access to the grid: screening every block, selecting its significant functions, and filling the basis-value
 * cache. A block carries the functions whose value or gradient exceeds the value cutoff somewhere on it; every pass
 * works on that list, whether it reads the values from the cache or evaluates them. */

int eval_scr(eval_t *e, const gdft_xcbas *b, int order) {
    e->phi = fscr(4, comp_cnt(order) * b->nfunction * CHUNK);
    e->mono = fscr(5, b->nmonomial * CHUNK);
    e->fns = (int64_t *)iscr(6, b->nfunction);
    e->shells = (int64_t *)iscr(7, b->nshell);
    e->geometric = (int64_t *)iscr(12, b->nfunction);
    return e->phi && e->mono && e->fns && e->shells && e->geometric;
}

void blk_pts(const gdft_xcgrid *g, int64_t blk, float *xyz, int64_t *np) {
    const int64_t h0 = g->blks[blk];
    *np = g->blks[blk + 1] - h0;
    for (int64_t p = 0; p < *np; p++)
        for (int a = 0; a < 3; a++) xyz[a * CHUNK + p] = g->points[3 * (h0 + p) + a];
}

/* Move the kept rows of every component of phi (ncomp, from, np) to the front: (ncomp, to, np), kept a subsequence of
 * the evaluated list, so destinations never pass sources. */
static void pack_idx(float *phi, int ncomp, const int64_t *eval, int64_t from, const int64_t *kept, int64_t to,
                         int64_t np) {
    if (from == to) return;
    for (int c = 0; c < ncomp; c++)
        for (int64_t j = 0, i = 0; j < to; j++, i++) {
            while (eval[i] != kept[j]) i++;
            memmove(phi + (c * to + j) * np, phi + (c * from + i) * np, (size_t)np * sizeof(float));
        }
}

/* Evaluate one block into out (ncomp, kept, np), going through the wider geometric list when it differs. */
static void eval_kept(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, float *out) {
    float xyz[3 * CHUNK] __attribute__((aligned(64)));
    int64_t np, nshells = 0;
    blk_pts(g, blk, xyz, &np);
    const int64_t kept = g->act[blk];
    const int64_t geometric = screen_block(b, xyz, np, e->geometric, e->shells, &nshells);
    float *tgt = geometric == kept ? out : e->phi;
    eval_blk(b, xyz, np, order, tgt, geometric * np, np, e->shells, nshells, e->mono);
    if (geometric == kept) return;
    const int ncomp = (int)comp_cnt(order);
    pack_idx(tgt, ncomp, e->geometric, geometric, e->fns, kept, np);
    if (out != tgt) memcpy(out, tgt, (size_t)(ncomp * kept * np) * sizeof(float));
}

/* Basis values of one block with derivatives up to order (component stride na * np) and its function list in
 * e->functions, from the cache when it holds them. */
const float *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, int64_t *na,
                         int64_t *np) {
    *np = g->blks[blk + 1] - g->blks[blk];
    *na = g->act[blk];
    if (*na == 0) return NULL;
    memcpy(e->fns, g->fns + g->starts[blk], (size_t)*na * sizeof(int64_t));
    if (g->cache && order <= g->cache_ord && g->offs[blk] >= 0) return g->cache + g->offs[blk];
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

static void scr_worker(void *context, int thr) {
    (void)thr;
    grid_job_t *job = context;
    const gdft_xcbas *b = job->b;
    eval_t e;
    if (!eval_scr(&e, b, 0)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(block, job->next, job->g->nblocks) {
        float xyz[3 * CHUNK];
        int64_t np;
        blk_pts(job->g, block, xyz, &np);
        job->act[block] = screen_block(b, xyz, np, e.fns, e.shells, NULL);
    }
}

/* Geometric screening: the function count of the shells reaching every block. */
int gdft_xc_scr(const gdft_xcbas *b, const gdft_xcgrid *g, int nthreads, int64_t *active) {
    grid_job_t job = {.b = b, .g = g, .act = active};
    parallel_run(nthreads, scr_worker, &job);
    return job.failed;
}

static void select_worker(void *context, int thr) {
    (void)thr;
    grid_job_t *job = context;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    const int order = g->cache_ord > 0 ? 1 : 0;
    const int ncomp = (int)comp_cnt(order);
    eval_t e;
    if (!eval_scr(&e, b, order)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(block, job->next, g->nblocks) {
        float xyz[3 * CHUNK] __attribute__((aligned(64)));
        int64_t np, nshells = 0, kept = 0;
        blk_pts(g, block, xyz, &np);
        const int64_t na = screen_block(b, xyz, np, e.geometric, e.shells, &nshells);
        if (na) eval_blk(b, xyz, np, order, e.phi, na * np, np, e.shells, nshells, e.mono);
        int64_t *list = job->fns + g->starts[block];
        for (int64_t i = 0; i < na; i++) {
            float max = 0.0f;
            for (int c = 0; c < ncomp; c++) {
                const float *restrict v = e.phi + (c * na + i) * np;
#pragma omp simd reduction(max : max)
                for (int64_t p = 0; p < np; p++) max = fabsf(v[p]) > max ? fabsf(v[p]) : max;
            }
            if (max > job->cut) list[kept++] = e.geometric[i];
        }
        job->act[block] = kept;
    }
}

/* Keep, per block, the functions whose value or gradient exceeds cutoff somewhere: functions (sum of geometric counts,
 * each block's list at g->starts[block]) and their counts in active. */
int gdft_xc_select(const gdft_xcbas *b, const gdft_xcgrid *g, int nthreads, float cutoff, int64_t *functions, int64_t *active) {
    grid_job_t job = {.b = b, .g = g, .act = active, .fns = functions, .cut = cutoff};
    parallel_run(nthreads, select_worker, &job);
    return job.failed;
}

static void fill_worker(void *context, int thr) {
    (void)thr;
    grid_job_t *job = context;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    eval_t e;
    if (!eval_scr(&e, b, (int)g->cache_ord)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(block, job->next, g->nblocks) {
        if (g->offs[block] < 0 || !g->act[block]) continue;
        memcpy(e.fns, g->fns + g->starts[block], (size_t)g->act[block] * sizeof(int64_t));
        eval_kept(b, g, &e, block, (int)g->cache_ord, g->cache + g->offs[block]);
    }
}

int gdft_xc_cache(const gdft_xcbas *b, const gdft_xcgrid *g, int nthreads) {
    grid_job_t job = {.b = b, .g = g};
    parallel_run(nthreads, fill_worker, &job);
    return job.failed;
}

/* Vectorized Slater, Perdew-Wang 92, and PBE energies and first derivatives. */

#define PI 3.14159265358979323846f
#define FLOOR 1.0e-15f

static const float KERN_THIRD = 1.0f / 3.0f, F32X4_KTHIRD = 4.0f / 3.0f;

const_t consts(void) {
    const_t c;
    c.lda_ex = -0.738558769f;          /* -3/4 (3 / pi)^(1/3) */
    c.wigner = 0.62035048f;          /* (3 / 4 pi)^(1/3) */
    c.fermi = 3.09366775f;            /* (3 pi^2)^(1/3) */
    c.gamma = 0.0310906917f;            /* (1 - ln 2) / pi^2 */
    c.beta_over_gamma = 2.14612627f;
    c.curv = 1.70992088f;              /* 4 / (9 (2^(1/3) - 1)) */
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
    *deriv = -2.0f * amp * alpha * logarithm +
                  2.0f * amp * (1.0f + alpha * r) * dpoly / (poly * (poly + 1.0f));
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
    const float curvature = mod ? k->curv : PW92_CURV;
    const float stiff = -a, dstiffness = -da;
    const float plus = 1.0f + z, minus = 1.0f - z, cp = gdft_cbrt_f(plus), cm = gdft_cbrt_f(minus);
    const float f = (plus * cp + minus * cm - 2.0f) / k->two_four_thirds;
    const float df = F32X4_KTHIRD * (cp - cm) / k->two_four_thirds;
    const float z3 = z * z * z, z4 = z3 * z, diff = e1 - e0;
    *energy = e0 + stiff * f * (1.0f - z4) / curvature + diff * f * z4;
    *dr = d0 + dstiffness * f * (1.0f - z4) / curvature + (d1 - d0) * f * z4;
    *dz = stiff * (df * (1.0f - z4) - 4.0f * f * z3) / curvature + diff * (df * z4 + 4.0f * f * z3);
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
#define REDUCED_MAX 1.0e30f

__attribute__((always_inline)) static inline float reduced_grad(float product) {
    return product < REDUCED_MAX ? product : REDUCED_MAX;
}

/* exp(x) - 1 by its series near zero, where the subtraction loses the leading digits: the correlation variable below
 * is a difference of an exponential and one, and its clamp used to send every derivative that follows to infinity.
 * Both forms are evaluated and one selected, so the point loop stays vectorizable. */
__attribute__((always_inline)) static inline float pbe_expm1(float x) {
    const int ok = x > -0.5f && x < 0.5f;
    const float y = ok ? x : 0.0f;
    const float ser = y * (1.0f + y * (0.5f + y * (1.0f / 6.0f + y * (1.0f / 24.0f + y * (1.0f / 120.0f +
            y * (1.0f / 720.0f + y * (1.0f / 5040.0f)))))));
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

void slater(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho, float *restrict exc,
                   float *restrict vr) {
    /* The coefficient is loaded once: a member access inside the loop body keeps the vectorizer from proving the
     * loop is a pure pointwise map. */
    const float coeff = k->lda_ex;
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float e = on ? coeff * gdft_cbrt_f(on ? rho[p] : 1.0f) : 0.0f;
            exc[p] += weight * e;
            vr[p] += weight * F32X4_KTHIRD * e;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR, ona = a >= FLOOR, onb = b >= FLOOR;
        const float ea = on && ona ? coeff * gdft_cbrt_f(ona ? 2.0f * a : 1.0f) : 0.0f;
        const float eb = on && onb ? coeff * gdft_cbrt_f(onb ? 2.0f * b : 1.0f) : 0.0f;
        exc[p] += on ? weight * (a * ea + b * eb) / (on ? total : 1.0f) : 0.0f;
        vr[2 * p] += weight * F32X4_KTHIRD * ea;
        vr[2 * p + 1] += weight * F32X4_KTHIRD * eb;
    }
}

void pw92(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho, float *restrict exc,
                 float *restrict vr) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? weight : 0.0f, rad = k->wigner / gdft_cbrt_f(on ? rho[p] : 1.0f);
            float e, d;
            pw92_branch(rad, PW92P_PARA, &e, &d);
            exc[p] += w * e;
            vr[p] += w * (e - KERN_THIRD * rad * d);
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const float w = on ? weight : 0.0f, safe = on ? total : 1.0f;
        float z = (a - b) / safe;
        z = z > 0.999999999999f ? 0.999999999999f : (z < -0.999999999999f ? -0.999999999999f : z);
        const float rad = k->wigner / gdft_cbrt_f(safe);
        float e, dr, dz;
        pw92_spin(k, 0, rad, z, &e, &dr, &dz);
        const float com = e - KERN_THIRD * rad * dr;
        exc[p] += w * e;
        vr[2 * p] += w * (com + (1.0f - z) * dz);
        vr[2 * p + 1] += w * (com - (1.0f + z) * dz);
    }
}

/* Exchange of one spin from its density and gradient invariant: energy per electron, potential, sigma derivative. */
__attribute__((always_inline)) static inline void pbe_x_spin(const const_t *k, float density, float sigma, float *e, float *vr, float *vs) {
    const int on = density >= FLOOR;
    const float doubled = on ? 2.0f * density : 1.0f, c = gdft_cbrt_f(doubled);
    const float denom = 2.0f * k->fermi * c * doubled, inverse = 1.0f / (denom * denom);
    const float s2 = sigma > 0.0f ? reduced_grad(4.0f * sigma * inverse) : 0.0f;
    const float d = KAPPA + BETA_X * s2, r = 1.0f / d;
    const float f = 1.0f + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
    const float local = k->lda_ex * c, energy = local * f;
    *e = on ? energy : 0.0f;
    *vr = on ? F32X4_KTHIRD * energy - (8.0f / 3.0f) * local * dfs : 0.0f;
    *vs = on && sigma > 0.0f ? density * local * dfs / (sigma > GRAD_FLR ? sigma : GRAD_FLR) : 0.0f;
}

void pbe_x(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho, const float *sigma,
                  float *restrict exc, float *restrict vr, float *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? weight : 0.0f, density = on ? rho[p] : 1.0f, c = gdft_cbrt_f(density);
            const float denom = 2.0f * k->fermi * c * density, inverse = 1.0f / (denom * denom);
            const float s2 = sigma[p] > 0.0f ? reduced_grad(sigma[p] * inverse) : 0.0f;
            const float d = KAPPA + BETA_X * s2, r = 1.0f / d;
            /* The derivative products are formed against s2 and divided by sigma at the end, so neither df nor the
             * reciprocal scale has to be finite on its own. */
            const float f = 1.0f + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
            const float local = k->lda_ex * c, energy = local * f;
            exc[p] += w * energy;
            vr[p] += w * (F32X4_KTHIRD * energy - (8.0f / 3.0f) * local * dfs);
            vs[p] += sigma[p] > 0.0f ? w * density * local * dfs / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0f;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const float w = on ? weight : 0.0f;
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

void pbe_c(const const_t *k, int64_t nspin, int64_t np, float weight, const float *rho, const float *sigma,
                  float *restrict exc, float *restrict vr, float *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const float w = on ? weight : 0.0f, density = on ? rho[p] : 1.0f, c = gdft_cbrt_f(density);
            const float rad = k->wigner / c;
            float local, dlocal;
            pw92_branch(rad, PW92_PARA, &local, &dlocal);
            const float scr = sqrtf(4.0f * k->fermi * c / PI);
            const float denom = 2.0f * scr * density, inverse = 1.0f / (denom * denom);
            const float t2 = sigma[p] > 0.0f ? reduced_grad(sigma[p] * inverse) : 0.0f;
            const enh_t enh = pbe_corr(k, k->beta_over_gamma * t2,
                                                            pbe_expm1(-local / k->gamma), k->gamma);
            const float scl = 1.0f / (1.0f + enh.val);
            const float h = k->gamma * gdft_log1p_f(enh.val);
            const float dh_dt = k->gamma * enh.slp * scl;
            const float dh_dr = k->gamma * enh.e * scl * dlocal, energy = local + h;
            exc[p] += w * energy;
            vr[p] += w * (energy - KERN_THIRD * rad * (dlocal + dh_dr) - (7.0f / 3.0f) * t2 * dh_dt);
            vs[p] += sigma[p] > 0.0f ? w * density * dh_dt * t2 / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0f;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const float alpha = rho[2 * p], beta = rho[2 * p + 1], sum = alpha + beta;
        const int on = sum >= FLOOR;
        const float w = on ? weight : 0.0f, tot = on ? sum : 1.0f;
        const float gradient = sigma[3 * p] + 2.0f * sigma[3 * p + 1] + sigma[3 * p + 2];
        float z = (alpha - beta) / tot;
        z = z > 0.999999999999f ? 0.999999999999f : (z < -0.999999999999f ? -0.999999999999f : z);
        const float c = gdft_cbrt_f(tot), rad = k->wigner / c;
        float local, dlocal, dz_local;
        pw92_spin(k, 1, rad, z, &local, &dlocal, &dz_local);
        const float cp = gdft_cbrt_f(1.0f + z), cm = gdft_cbrt_f(1.0f - z);
        const float phi = 0.5f * (cp * cp + cm * cm), dphi = KERN_THIRD * (1.0f / cp - 1.0f / cm);
        const float phi3 = phi * phi * phi;
        const float scr = sqrtf(4.0f * k->fermi * c / PI);
        const float denom = 2.0f * phi * scr * tot, inverse = 1.0f / (denom * denom);
        const float t2 = gradient > 0.0f ? reduced_grad(gradient * inverse) : 0.0f, gp = k->gamma * phi3;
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
        const float com = energy - KERN_THIRD * rad * (dlocal + dh_dr) - (7.0f / 3.0f) * t2 * dh_dt;
        const float dz = dz_local + dh_dz,
                    s = gradient > 0.0f ? w * tot * dh_dt * t2 / (gradient > GRAD_FLR ? gradient : GRAD_FLR) : 0.0f;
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

void b3lyp(const const_t *k, int64_t np, float weight, const float *rho, const float *sigma, float *restrict exc,
           float *restrict vr, float *restrict vs) {
    const float lda = k->lda_ex, wigner = k->wigner;
    const float xx0 = VWN_X0 * VWN_X0 + VWN_B * VWN_X0 + VWN_C, mx = VWN_B * VWN_X0 / xx0;
    const float bx = VWN_B + 2.0f * VWN_X0;
    SIMD for (int64_t p = 0; p < np; p++) {
        const int on = rho[p] >= FLOOR;
        const float w = on ? weight : 0.0f, n = on ? rho[p] : 1.0f, sg = sigma[p] > 0.0f ? sigma[p] : 0.0f;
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
        const float dev = VWN_A * ((VWN_B * y + 2.0f * VWN_C) / (y * qy) - VWN_B * pl -
                                    mx * ((bx * y + 2.0f * VWN_C + VWN_B * VWN_X0) / (yx * qy) - bx * pl));
        const float vv = ev - y * dev * (1.0f / 6.0f);

        const float r = 1.0f / c, q0 = 1.0f / (1.0f + LYP_D * r);
        const int ok = LYP_C * r < 87.0f; /* beyond, the exponential factor is zero and r^8 overflows */
        const float rn = ok ? r : 1.0f, q = 1.0f / (1.0f + LYP_D * rn);
        const float g = ok ? gdft_exp_f(-LYP_C * rn) * q : 0.0f;
        const float dl = LYP_C * rn + LYP_D * rn * q;
        const float r2 = rn * rn, r4 = r2 * r2, s = ok ? sg * r4 * r4 : 0.0f;
        const float pd = (3.0f + 7.0f * dl) * (1.0f / 72.0f), wl = LYP_CF - s * pd;
        const float el = -LYP_A * q0 - LYP_A * LYP_B * g * wl;
        const float vl = -LYP_A * (q0 + LYP_D * r * q0 * q0 * KERN_THIRD) -
                           LYP_A * LYP_B * g * (wl * (1.0f + dl * KERN_THIRD) +
                                                   s * (1.0f / 216.0f) * (24.0f + 56.0f * dl +
                                                                          7.0f * rn * (LYP_C + LYP_D * q * q)));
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
    const int64_t *atoms;           /* (nfunction,) */
    const float *h0, *map;       /* (nspin, nc, npoint), (npoint, d, d) */
    int64_t potentials, basis, pair, diag, resp, size; /* offsets into a part, and its size */
} nuc_job_t;

/* Second derivative pair index of (a, b), and the third derivative component of a pair and an axis. */
static const int NUC_PAIR[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
static const int NUC_THIRD[6][3] = {{10, 11, 12}, {11, 13, 14}, {12, 14, 15}, {13, 16, 17}, {14, 17, 18}, {15, 18, 19}};

typedef struct {
    float *loc, *c, *t, *dt, *curv, *u, *dc, *prod, *z, *rho, *change, *pot;
} nuc_scr_t;

static void scatter_square(const int64_t *functions, int64_t na, int64_t n, const float *blk, float *tgt) {
    for (int64_t i = 0; i < na; i++) {
        float *row = tgt + functions[i] * n;
        for (int64_t j = 0; j < na; j++) row[functions[j]] += blk[i * na + j];
    }
}

/* out[mu, p] = sum_{k < nk} w[k][p] phi[k][mu][p] */
static void weighted_sum(int nk, int64_t na, int64_t np, const float *const *w, const float *const *phi, float *out) {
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
static void spin_terms(const nuc_job_t *job, const eval_t *e, nuc_scr_t *s, int64_t spin, const float *phi,
                       int64_t na, int64_t np, const float *weights, const float *h0, float *mine) {
    const gdft_blas *blas = job->pass.blas;
    const int gga = job->pass.lvl;
    const int64_t n = job->pass.basis->nfunction, natom = job->natom, area = na * np;
    const int64_t npoint = job->pass.grid->blks[job->pass.grid->nblocks];
    const int64_t *functions = e->fns, *atoms = job->atoms;
    float wv[CHUNK] __attribute__((aligned(64))), wg[3][CHUNK] __attribute__((aligned(64)));
    memset(wg, 0, sizeof(wg));
    SIMD for (int64_t p = 0; p < np; p++) wv[p] = weights[p] * h0[p];
    for (int a = 0; gga && a < 3; a++)
        SIMD for (int64_t p = 0; p < np; p++) wg[a][p] = weights[p] * h0[(a + 1) * npoint + p];
    xc_gather(job->pass.dens + spin * n * n, n, functions, na, s->loc);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, phi, np, 0.0f, s->c, np);
    const float *val_wts[4] = {wv, wg[0], wg[1], wg[2]};
    const float *val_rows[4] = {phi, phi + area, phi + 2 * area, phi + 3 * area};
    weighted_sum(gga ? 4 : 1, na, np, val_wts, val_rows, s->t);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, s->t, np, 0.0f, s->dt, np);
    for (int a = 0; a < 3; a++) {
        const float *deriv = phi + (a + 1) * area;
        float *curvature = s->curv + a * area;
        if (gga) {
            const float *w[3] = {wg[0], wg[1], wg[2]};
            const float *rows[3] = {phi + (4 + NUC_PAIR[a][0]) * area, phi + (4 + NUC_PAIR[a][1]) * area,
                                    phi + (4 + NUC_PAIR[a][2]) * area};
            weighted_sum(3, na, np, w, rows, curvature);
        } else {
            memset(curvature, 0, (size_t)area * sizeof(float));
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, deriv, np, s->t, np, 0.0f, s->prod, na);
        if (gga)
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, curvature, np, phi, np, 1.0f, s->prod, na);
        scatter_square(functions, na, n, s->prod, mine + job->basis + (spin * 3 + a) * n * n);
        float *u = s->u + a * area;
        for (int64_t i = 0; i < na; i++) {
            float *restrict r = u + i * np;
            const float *restrict d = deriv + i * np, *restrict k = curvature + i * np;
            SIMD for (int64_t p = 0; p < np; p++) r[p] = wv[p] * d[p] + k[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0f, s->loc, na, deriv, np, 0.0f,
                    s->dc + a * area, np);
    }
    /* same-function second derivatives */
    float *diagonal = mine + job->diag;
    for (int pair = 0; pair < 6; pair++)
        for (int64_t i = 0; i < na; i++) {
            float sum = fdot(phi + (4 + pair) * area + i * np, s->dt + i * np, np);
            const float *restrict c = s->c + i * np;
            for (int k = 0; gga && k < 3; k++) {
                const float *restrict h2 = phi + NUC_THIRD[pair][k] * area + i * np, *restrict w = wg[k];
                float tot = 0.0f;
#pragma omp simd reduction(+ : tot)
                for (int64_t p = 0; p < np; p++) tot += h2[p] * w[p] * c[p];
                sum += tot;
            }
            diagonal[functions[i] * 6 + pair] += sum;
        }
    /* pair term: M^ab = d_a phi u_b^T + K_a d_b phi^T, and P[A, B, a, b] = P[B, A, b, a] */
    float *pair = mine + job->pair;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, phi + (a + 1) * area, np, s->u + b * area, np,
                        0.0f, s->prod, na);
            if (gga)
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->curv + a * area, np,
                            phi + (b + 1) * area, np, 1.0f, s->prod, na);
            for (int64_t i = 0; i < na; i++) {
                const float *restrict m = s->prod + i * na, *restrict d = s->loc + i * na;
                const int64_t atom = atoms[functions[i]];
                for (int64_t j = 0; j < na; j++) {
                    const int64_t other = atoms[functions[j]];
                    const float term = 2.0f * d[j] * m[j];
                    pair[((atom * natom + other) * 3 + a) * 3 + b] += term;
                    if (a != b) pair[((other * natom + atom) * 3 + b) * 3 + a] += term;
                }
            }
        }
    /* density changes of every nuclear coordinate */
    const int nc = gga ? 4 : 1;
    float *rho = s->rho + spin * 3 * natom * nc * CHUNK;
    memset(rho, 0, (size_t)(3 * natom * nc * CHUNK) * sizeof(float));
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < na; i++) {
            float *restrict out = rho + (atoms[functions[i]] * 3 + a) * nc * CHUNK;
            const float *restrict d = phi + (a + 1) * area + i * np, *restrict c = s->c + i * np;
            SIMD for (int64_t p = 0; p < np; p++) out[p] -= 2.0f * d[p] * c[p];
            for (int b = 0; gga && b < 3; b++) {
                float *restrict gradient = out + (b + 1) * CHUNK;
                const float *restrict h1 = phi + (4 + NUC_PAIR[a][b]) * area + i * np;
                const float *restrict ctr = s->dc + b * area + i * np;
                SIMD for (int64_t p = 0; p < np; p++)
                    gradient[p] -= 2.0f * (h1[p] * c[p] + d[p] * ctr[p]);
            }
        }
}

/* The potential responses of one block: apply the pointwise map to the density changes, add the response Hessian, and
 * accumulate M_x (the potential derivative is M_x + M_x^T) for every coordinate with a change on this block. */
static void respond(const nuc_job_t *job, const eval_t *e, nuc_scr_t *s, const float *phi, int64_t na,
                    int64_t np, const float *map, const float *weights, float *mine) {
    const gdft_blas *blas = job->pass.blas;
    const int nc = job->pass.lvl ? 4 : 1;
    const int64_t n = job->pass.basis->nfunction, nspin = job->nspin, count = 3 * job->natom, area = na * np;
    const int64_t dim = nspin * nc, stride = nc * CHUNK;
    const float scl = nspin == 1 ? 0.5f : 1.0f;
    for (int64_t x = 0; x < count; x++)
        for (int64_t u = 0; u < dim; u++) {
            float *restrict out = s->pot + ((u / nc) * count + x) * stride + (u % nc) * CHUNK;
            memset(out, 0, CHUNK * sizeof(float));
            for (int64_t v = 0; v < dim; v++) {
                const float *restrict in = s->rho + ((v / nc) * count + x) * stride + (v % nc) * CHUNK;
                const float *restrict slab = map + (u * dim + v) * CHUNK;
                SIMD for (int64_t p = 0; p < np; p++) out[p] += scl * slab[p] * in[p];
            }
            SIMD for (int64_t p = 0; p < np; p++) out[p] *= weights[p];
        }
    for (int64_t spin = 0; spin < nspin; spin++)
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, count, count, stride, 1.0f, s->pot + spin * count * stride, stride,
                    s->rho + spin * count * stride, stride, 1.0f, mine + job->resp, count);
    for (int64_t spin = 0; spin < nspin; spin++)
        for (int64_t x = 0; x < count; x++) {
            const float *pot = s->pot + (spin * count + x) * stride;
            float half[CHUNK] __attribute__((aligned(64)));
            int nonzero = 0;
            for (int k = 0; k < nc; k++)
                for (int64_t p = 0; p < np; p++) nonzero |= pot[k * CHUNK + p] != 0.0f;
            if (!nonzero) continue;
            SIMD for (int64_t p = 0; p < np; p++) half[p] = 0.5f * pot[p];
            const float *w[4] = {half, pot + CHUNK, pot + 2 * CHUNK, pot + 3 * CHUNK};
            const float *rows[4] = {phi, phi + area, phi + 2 * area, phi + 3 * area};
            weighted_sum(nc, na, np, w, rows, s->z);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0f, s->z, np, phi, np, 0.0f, s->prod, na);
            scatter_square(e->fns, na, n, s->prod, mine + job->potentials + (spin * count + x) * n * n);
        }
}

static void nuc_worker(void *context, int thr) {
    nuc_job_t *job = context;
    const gdft_xcgrid *grid = job->pass.grid;
    const int gga = job->pass.lvl, order = gga ? 3 : 2, nc = gga ? 4 : 1;
    const int64_t n = job->pass.basis->nfunction, nspin = job->nspin, count = 3 * job->natom, dim = nspin * nc;
    const int64_t npoint = grid->blks[grid->nblocks];
    float *mine = job->pass.parts + (size_t)thr * job->pass.stride;
    eval_t e;
    nuc_scr_t s;
    float *base = fscr(0, 2 * n * n + 13 * n * CHUNK + 2 * nspin * count * nc * CHUNK + dim * dim * CHUNK);
    if (!eval_scr(&e, job->pass.basis, order) || !base) {
        job->pass.failed = 1;
        return;
    }
    s.loc = base, s.prod = s.loc + n * n, s.c = s.prod + n * n, s.t = s.c + n * CHUNK;
    s.dt = s.t + n * CHUNK, s.curv = s.dt + n * CHUNK, s.u = s.curv + 3 * n * CHUNK;
    s.dc = s.u + 3 * n * CHUNK, s.z = s.dc + 3 * n * CHUNK;
    s.rho = s.z + n * CHUNK, s.pot = s.rho + nspin * count * nc * CHUNK;
    float *map = s.pot + nspin * count * nc * CHUNK;
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->pass.thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->pass.basis, grid, &e, block, order, &na, &np);
        if (!phi) continue;
        const int64_t h0 = grid->blks[block];
        const float *weights = grid->wts + h0;
        for (int64_t spin = 0; spin < nspin; spin++)
            spin_terms(job, &e, &s, spin, phi, na, np, weights, job->h0 + spin * nc * npoint + h0, mine);
        memset(map, 0, (size_t)(dim * dim * CHUNK) * sizeof(float));
        for (int64_t p = 0; p < np; p++)
            for (int64_t uv = 0; uv < dim * dim; uv++) map[uv * CHUNK + p] = job->map[(h0 + p) * dim * dim + uv];
        respond(job, &e, &s, phi, na, np, map, weights, mine);
    }
}

/* Assemble the Hessian (natom, natom, 3, 3) and the potential derivatives (nspin, 3 natom, n, n) from the sums. */
static void finish(const nuc_job_t *job, const float *tot, int nthreads, float *hessian, float *vpot) {
    const int64_t n = job->pass.basis->nfunction, natom = job->natom, nspin = job->nspin, count = 3 * natom;
    const float *response = tot + job->resp, *pair = tot + job->pair, *diagonal = tot + job->diag;
    for (int64_t A = 0; A < natom; A++)
        for (int64_t B = 0; B < natom; B++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    hessian[((A * natom + B) * 3 + a) * 3 + b] =
                        pair[((A * natom + B) * 3 + a) * 3 + b] + response[(3 * A + a) * count + 3 * B + b];
    for (int64_t mu = 0; mu < n; mu++) {
        const int64_t A = job->atoms[mu];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                hessian[((A * natom + A) * 3 + a) * 3 + b] += 2.0f * diagonal[mu * 6 + NUC_PAIR[a][b]];
    }
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t spin = 0; spin < nspin; spin++)
        for (int64_t x = 0; x < count; x++) {
            const float *m = tot + job->potentials + (spin * count + x) * n * n;
            const float *basis = tot + job->basis + (spin * 3 + x % 3) * n * n;
            float *out = vpot + (spin * count + x) * n * n;
            const int64_t atom = x / 3;
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    float value = m[i * n + j] + m[j * n + i];
                    if (job->atoms[i] == atom) value -= basis[i * n + j];
                    if (job->atoms[j] == atom) value -= basis[j * n + i];
                    out[i * n + j] = value;
                }
        }
}

/* Floats of one worker's private sums, which bounds the worker count a memory budget allows. */
int64_t gdft_xc_nsz(int64_t n, int64_t natom, int64_t nspin) {
    return nspin * 3 * natom * n * n + nspin * 3 * n * n + 9 * natom * natom + 6 * n + 9 * natom * natom;
}

/* first: (nspin, nc, npoint) dF/drho and dF/dgrad per spin; map: (npoint, nspin * nc, nspin * nc) second-derivative
 * map of density changes (closed shell: alpha changes to alpha potentials). hessian: (natom, natom, 3, 3);
 * potentials: (nspin, 3 natom, n, n). */
int gdft_xc_nuc(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_blas *blas, int64_t nspin, int gga, int64_t natom,
                    const int64_t *atoms, const float *density, const float *h0, const float *map, int nthreads,
                    float *hessian, float *vpot) {
    const int64_t n = basis->nfunction, size = gdft_xc_nsz(n, natom, nspin);
    nuc_job_t job = {.pass = {.basis = basis, .grid = grid, .blas = blas, .lvl = gga, .dens = density},
                      .natom = natom, .nspin = nspin, .atoms = atoms, .h0 = h0, .map = map};
    job.potentials = 0;
    job.basis = nspin * 3 * natom * n * n;
    job.pair = job.basis + nspin * 3 * n * n;
    job.diag = job.pair + 9 * natom * natom;
    job.resp = job.diag + 6 * n;
    float *parts = fscr(1, nthreads * size);
    float *tot = fscr(2, size);
    if (!parts || !tot) return 1;
    memset(parts, 0, (size_t)(nthreads * size) * sizeof(float));
    job.pass.parts = parts;
    job.pass.stride = size;
    run_pass(&job.pass, nthreads, nuc_worker);
    if (job.pass.failed) return 1;
    freduce(tot, parts, size, nthreads);
    finish(&job, tot, nthreads, hessian, vpot);
    return 0;
}

/* Run one grid pass with single-threaded BLAS inside each worker. */

void run_pass(pass_t *job, int nthreads, worker_fn worker) {
    const gdft_blas *blas = job->blas;
    job->thrs = nthreads;
    int threads = 0;
    if (blas->get_threads) {
        threads = blas->get_threads();
        blas->set_threads(1);
    }
    parallel_run(nthreads, worker, job);
    if (blas->get_threads) blas->set_threads(threads);
}

/* XC potential matrices: from a functional at given densities, or from pointwise fields. */

/* Add M of one block to target (n, n); the potential is M + M^T. z, vsub: (na, np) and (na, na) scratch. */
static void vpot_blk(const gdft_blas *blas, const eval_t *e, const float *phi, int64_t n, int64_t na, int64_t np,
                            int level, const wtd_t *w, float *z, float *vsub, float *tgt) {
    for (int64_t i = 0; i < na; i++) {
        float *restrict zr = z + i * np;
        const float *restrict v = phi + i * np;
        if (level) {
            const float *restrict gx = phi + (na + i) * np;
            const float *restrict gy = gx + na * np;
            const float *restrict gz = gy + na * np;
            const float *restrict w0 = w->v0, *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
            SIMD for (int64_t p = 0; p < np; p++)
                zr[p] = 0.5f * w0[p] * v[p] + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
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
    if (na == n) return;
    int64_t r0 = 0;
    while (r0 < na) {
        int64_t r1 = r0 + 1;
        while (r1 < na && e->fns[r1] == e->fns[r1 - 1] + 1) r1++;
        const int64_t fn0 = e->fns[r0], len = r1 - r0;
        for (int64_t i = 0; i < na; i++) {
            float *restrict dst = tgt + e->fns[i] * n + fn0;
            const float *restrict src = vsub + i * na + r0;
            SIMD for (int64_t k = 0; k < len; k++) dst[k] += src[k];
        }
        r0 = r1;
    }
}

static void sym_sum(float *out, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const float sum = out[i * n + j] + out[j * n + i];
            out[i * n + j] = sum;
            out[j * n + i] = sum;
        }
}

static void vpot_worker(void *context, int thr) {
    pass_t *job = context;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nfunction, n2 = n * n, nspin = job->nmat;
    const int level = job->lvl, order = level ? 1 : 0;
    float *mine = job->parts + (size_t)thr * job->stride;
    float energy = 0.0f, electrons = 0.0f;
    eval_t e;
    dens_t s;
    float *z = fscr(0, n * CHUNK);
    float *vsub = fscr(1, n2);
    if (!eval_scr(&e, job->basis, order) || !dm_scr(&s, n) || !z || !vsub) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, block, order, &na, &np);
        if (!phi) continue;
        const float *w = grid->wts + grid->blks[block];
        vals_t v[2];
        for (int64_t spin = 0; spin < nspin; spin++)
            blk_dm(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2,
                          job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0, &v[spin]);
        float max = 0.0f;
        for (int64_t p = 0; p < np; p++) {
            const float t = v[0].rho[p] + (nspin == 2 ? v[1].rho[p] : 0.0f);
            if (t > max) max = t;
        }
        if (max < 1e-12f) continue;
        deriv_t d;
        blk_xcfun(job->xc, &job->k, nspin, level, np, v, &d);
        for (int64_t p = 0; p < np; p++) {
            const float t = v[0].rho[p] + (nspin == 2 ? v[1].rho[p] : 0.0f);
            energy += w[p] * t * d.exc[p];
            electrons += w[p] * t;
        }
        for (int64_t spin = 0; spin < nspin; spin++) {
            wtd_t weighted;
            blk_wts(nspin, spin, level, np, w, &d, v, &weighted);
            vpot_blk(job->blas, &e, phi, n, na, np, level, &weighted, z, vsub, mine + spin * n2);
        }
    }
    job->sums[8 * thr] = energy;
    job->sums[8 * thr + 1] = electrons;
}

/* Restricted (nspin 1) or unrestricted (nspin 2) potential.
 * density: (nspin, n, n); occupied[s]: (n, nocc[s]) or NULL. potential: (nspin, n, n); totals: {energy, electrons}. */
int gdft_xc_vpot(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_xcfun *xc, const gdft_blas *blas, int64_t nspin,
                      int level, const float *density, const float *const *occupied, const int64_t *nocc,
                      int nthreads, float *potential, float *tot) {
    const int64_t n = basis->nfunction, n2 = n * n;
    float *parts = fscr(2, nthreads * nspin * n2);
    float sums[8 * nthreads];
    memset(sums, 0, sizeof(sums));
    pass_t job = {.basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .lvl = level,
                .dens = density, .occ = occupied, .nocc = nocc, .parts = parts, .sums = sums,
                .stride = nspin * n2, .failed = !parts};
    if (!job.failed) memset(parts, 0, (size_t)(nthreads * nspin * n2) * sizeof(float));
    if (!job.failed) run_pass(&job, nthreads, vpot_worker);
    if (!job.failed) {
        freduce(potential, parts, nspin * n2, nthreads);
        for (int64_t spin = 0; spin < nspin; spin++) sym_sum(potential + spin * n2, n);
        tot[0] = tot[1] = 0.0f;
        for (int t = 0; t < nthreads; t++) {
            tot[0] += sums[8 * t];
            tot[1] += sums[8 * t + 1];
        }
    }
    return job.failed;
}

static void integ_worker(void *context, int thr) {
    pass_t *job = context;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nfunction, n2 = n * n, npoint = grid->blks[grid->nblocks];
    const int level = job->lvl, order = level ? 1 : 0;
    float *mine = job->parts + (size_t)thr * job->stride;
    eval_t e;
    float *z = fscr(0, n * CHUNK);
    float *vsub = fscr(1, n2);
    if (!eval_scr(&e, job->basis, order) || !z || !vsub) {
        job->failed = 1;
        return;
    }
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->thrs) {
        int64_t na, np;
        const float *phi = blk_bas(job->basis, grid, &e, block, order, &na, &np);
        if (!phi) continue;
        const int64_t h0 = grid->blks[block];
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t weighted;
            field_wts(job->fields + m * 5 * npoint, npoint, h0, level, np, grid->wts + h0, &weighted);
            vpot_blk(job->blas, &e, phi, n, na, np, level, &weighted, z, vsub, mine + m * n2);
        }
    }
}

/* Matrices sum_p w_p [v0 phi phi + vg . grad(phi phi) + vt/2 grad phi . grad phi] of fields (nmat, 5, npoint). */
int gdft_xc_integrate(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_blas *blas, int64_t nmat, int level,
                      const float *fields, int nthreads, float *out) {
    const int64_t n = basis->nfunction, n2 = n * n;
    float *parts = fscr(2, nthreads * nmat * n2);
    if (!parts) return 1;
    memset(parts, 0, (size_t)(nthreads * nmat * n2) * sizeof(float));
    pass_t job = {.basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .lvl = level, .fields = fields,
                .parts = parts, .stride = nmat * n2};
    run_pass(&job, nthreads, integ_worker);
    freduce(out, parts, nmat * n2, nthreads);
    for (int64_t m = 0; m < nmat; m++) sym_sum(out + m * n2, n);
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
    int64_t cnt, nchannel, most, bat;
    const float *const *occ, *const *left;
    const float *kernel;
    int64_t off[3];
} resp_t;

typedef struct {
    pass_t pass;
    resp_t r;
} resp_job_t;

/* d[k][p] += sum_i a_i[p] psi[k][i][p] over the ncomp components of the occupied orbitals (component stride o rows). */
static void occ_dens(int ncomp, int64_t o, int64_t np, const float *a, const float *psi, float *d) {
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
                out[x] += a0[x] * p0[x] + a1[x] * p1[x] + a2[x] * p2[x] + a3[x] * p3[x];
        }
        for (; i < o; i++) {
            const float *restrict a0 = a + i * CHUNK, *restrict p0 = p + i * CHUNK;
            SIMD for (int64_t x = 0; x < np; x++) out[x] += a0[x] * p0[x];
        }
    }
}

/* d[k][p] += sum_mu d_k phi_mu[p] m_mu[p] for the three gradient components. */
static void bas_grad_dm(int64_t na, int64_t np, const float *phi, const float *m, float *d) {
    float *restrict dx = d + CHUNK, *restrict dy = d + 2 * CHUNK, *restrict dz = d + 3 * CHUNK;
    for (int64_t i = 0; i < na; i++) {
        const float *restrict r = m + i * np;
        const float *restrict x = phi + (na + i) * np, *restrict y = phi + (2 * na + i) * np;
        const float *restrict z = phi + (3 * na + i) * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            dx[p] += x[p] * r[p];
            dy[p] += y[p] * r[p];
            dz[p] += z[p] * r[p];
        }
    }
}

/* q_i = 2 s0 psi_i + sum_k s_k d_k psi_i; s holds ncomp rows of CHUNK points. */
static void occ_wts(int ncomp, int64_t o, int64_t np, const float *s, const float *psi, float *q) {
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
            out[p] = 2.0f * s[p] * p0[p] + sx[p] * px[p] + sy[p] * py[p] + sz[p] * pz[p];
    }
}

/* z_mu = sum_k s_k d_k phi_mu */
static void basis_wts(int64_t na, int64_t np, const float *s, const float *phi, float *z) {
    const float *restrict sx = s + CHUNK, *restrict sy = s + 2 * CHUNK, *restrict sz = s + 3 * CHUNK;
    for (int64_t i = 0; i < na; i++) {
        float *restrict out = z + i * np;
        const float *restrict x = phi + (na + i) * np, *restrict y = phi + (2 * na + i) * np;
        const float *restrict w = phi + (3 * na + i) * np;
        SIMD for (int64_t p = 0; p < np; p++) out[p] = sx[p] * x[p] + sy[p] * y[p] + sz[p] * w[p];
    }
}

static void resp_worker(void *context, int thr) {
    resp_job_t *job = context;
    const gdft_xcbas *b = job->pass.basis;
    const gdft_xcgrid *grid = job->pass.grid;
    const gdft_blas *blas = job->pass.blas;
    const int gga = job->pass.lvl;
    const resp_t *r = &job->r;
    const int64_t nchannel = r->nchannel, count = r->cnt, most = r->most, batch = r->bat;
    const int64_t n = b->nfunction, nc = gga ? 4 : 1, dim = nc * nchannel, rows = batch * most;
    const int64_t stride = gdft_rows(n); /* padded basis-function width */
    const int64_t *no = r->no, *offset = r->off;
    float *mine = (float *)job->pass.parts + (size_t)thr * job->pass.stride;
    eval_t e;
    const int64_t work = most * n + nchannel * nc * most * CHUNK + 2 * rows * stride + rows * CHUNK + n * CHUNK +
                         2 * nchannel * nc * batch * CHUNK + dim * dim * CHUNK + CHUNK;
    float *base = fscr(0, work);
    if (!eval_scr(&e, b, gga) || !base) {
        job->pass.failed = 1;
        return;
    }
    float *csub = base, *psi = csub + most * n, *lsub = psi + nchannel * nc * most * CHUNK;
    float *rsub = lsub + rows * stride, *a = rsub + rows * stride, *m = a + rows * CHUNK;
    float *drho = m + n * CHUNK, *pot = drho + nchannel * nc * batch * CHUNK;
    float *map = pot + nchannel * nc * batch * CHUNK, *w = map + dim * dim * CHUNK;
    FOR_EACH_STRIPED(block, grid->nblocks, thr, job->pass.thrs) {
        int64_t na, np;
        const float *phi = blk_bas(b, grid, &e, block, gga, &na, &np);
        if (!phi) continue;
        const int64_t h0 = grid->blks[block];
        for (int64_t p = 0; p < np; p++) w[p] = grid->wts[h0 + p];
        for (int64_t p = 0; p < np; p++) {
            const float *point = r->kernel + (h0 + p) * dim * dim;
            for (int64_t uv = 0; uv < dim * dim; uv++) map[uv * CHUNK + p] = point[uv];
        }
        for (int64_t c = 0; c < nchannel; c++) {
            const int64_t o = no[c];
            if (o == 0) continue;
            for (int64_t i = 0; i < na; i++)
                for (int64_t j = 0; j < o; j++) csub[i * o + j] = r->occ[c][e.fns[i] * o + j];
            for (int64_t k = 0; k < nc; k++)
                blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, np, na, 1.0f, csub, o, phi + k * na * np, np, 0.0f,
                            psi + (c * nc * most + k * o) * CHUNK, CHUNK);
        }
        for (int64_t t0 = 0; t0 < count; t0 += batch) {
            const int64_t span = count - t0 < batch ? count - t0 : batch;
            memset(drho, 0, (size_t)(nchannel * nc * span * CHUNK) * sizeof(float));
            for (int64_t c = 0; c < nchannel; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0) continue;
                const float *ps = psi + c * nc * most * CHUNK;
                for (int64_t t = 0; t < mrows; t++) {
                    const float *row = r->left[c] + (t0 * o + t) * n;
                    float *restrict out = lsub + t * stride;
                    for (int64_t j = 0; j < na; j++) out[j] = row[e.fns[j]];
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np, na, 1.0f, lsub, stride, phi, np, 0.0f, a, CHUNK);
                for (int64_t t = 0; t < span; t++) {
                    float *d = drho + (c * span + t) * nc * CHUNK;
                    occ_dens((int)nc, o, np, a + t * o * CHUNK, ps, d);
                    if (!gga) continue;
                    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, na, np, o, 1.0f, lsub + t * o * stride, stride, ps, CHUNK,
                                0.0f, m, np);
                    bas_grad_dm(na, np, phi, m, d);
                }
            }
            for (int64_t t = 0; t < span; t++)
                for (int64_t u = 0; u < dim; u++) {
                    float *restrict out = pot + ((u / nc) * span + t) * nc * CHUNK + (u % nc) * CHUNK;
                    memset(out, 0, (size_t)np * sizeof(float));
                    for (int64_t v = 0; v < dim; v++) {
                        const float *restrict in = drho + ((v / nc) * span + t) * nc * CHUNK + (v % nc) * CHUNK;
                        const float *restrict slab = map + (u * dim + v) * CHUNK;
                        SIMD for (int64_t p = 0; p < np; p++) out[p] += slab[p] * in[p];
                    }
                    const float half = u % nc == 0 ? 0.5f : 1.0f;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] *= half * w[p];
                }
            for (int64_t c = 0; c < nchannel; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0) continue;
                const float *ps = psi + c * nc * most * CHUNK;
                for (int64_t t = 0; t < span; t++)
                    occ_wts((int)nc, o, np, pot + (c * span + t) * nc * CHUNK, ps, a + t * o * CHUNK);
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np, 1.0f, a, CHUNK, phi, np, 0.0f, rsub, stride);
                if (gga)
                    for (int64_t t = 0; t < span; t++) {
                        basis_wts(na, np, pot + (c * span + t) * nc * CHUNK, phi, m);
                        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, o, na, np, 1.0f, ps, CHUNK, m, np, 1.0f,
                                    rsub + t * o * stride, stride);
                    }
                for (int64_t x = 0; x < mrows; x++) {
                    float *row = mine + offset[c] + (t0 * o + x) * n;
                    for (int64_t j = 0; j < na; j++) row[e.fns[j]] += rsub[x * stride + j];
                }
            }
        }
    }
}

/* Linear response in the occupied-AO space.
 * For channel c: occupied[c] (n, no[c]), left[c] (count * no[c], n) holds b C_v^T, output[c] (count * no[c], n)
 * receives sum_p (2 s0 psi + s_a psi_a) phi + s_a psi phi_a (to be contracted with C_v by the caller).
 * kernel: (npoint, nc * nchannel, nc * nchannel), nc = 4 (GGA) or 1; maps (drho, dgrad) of all channels to the
 * (potential, vector) of all channels. Weights are applied here, the potential halved; batch is the number of trial
 * vectors streamed together. */
int gdft_xc_resp(const gdft_xcbas *basis, const gdft_xcgrid *grid, const gdft_blas *blas, int gga, int64_t nchannel,
                     const float *const *occupied, const int64_t *no, int64_t count, const float *const *left,
                     const float *kernel, int nthreads, int64_t batch, float *const *out) {
    const int64_t n = basis->nfunction;
    resp_job_t job = {.pass = {.basis = basis, .grid = grid, .blas = blas, .lvl = gga},
                       .r = {.no = no, .cnt = count, .nchannel = nchannel, .occ = occupied, .left = left,
                             .kernel = kernel, .bat = batch > 0 && batch < count ? batch : count}};
    for (int64_t c = 0; c < nchannel; c++) {
        job.r.off[c + 1] = job.r.off[c] + count * no[c] * n;
        if (no[c] > job.r.most) job.r.most = no[c];
    }
    const int64_t tot = job.r.off[nchannel];
    job.pass.parts = fscr(1, nthreads * tot);
    job.pass.stride = tot;
    if (!job.pass.parts) return 1;
    memset(job.pass.parts, 0, (size_t)(nthreads * tot) * sizeof(float));
    run_pass(&job.pass, nthreads, resp_worker);
    const float *part = (const float *)job.pass.parts;
    for (int64_t c = 0; c < nchannel; c++) {
        const int64_t start = job.r.off[c], length = job.r.off[c + 1] - start;
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t i = 0; i < length; i++) {
            float sum = 0.0f;
            for (int t = 0; t < nthreads; t++) sum += part[t * tot + start + i];
            out[c][i] = sum;
        }
    }
    return job.pass.failed;
}

/* Pointwise GGA response potentials and gradient vectors. */

typedef struct {
    const float *h0, *rr, *rs, *ss; /* (3, np), (3, np), (6, np), (6, np) */
    const float *ground;               /* (2, 3, np) */
    const float *rho, *grad;       /* (nin, count, np), (nin, count, 3, np) */
    float *vpot, *vec;         /* (nin, count, np), (nin, count, 3, np) */
    int64_t cnt, np, nin;
    float sign;
    int64_t next;
} vec_job_t;

static void vecs_worker(void *context, int thr) {
    (void)thr;
    vec_job_t *job = context;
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
            const float vaa = rs[p] * drho_a + rs[3 * np + p] * drho_b + ss[p] * saa + ss[np + p] * sab +
                               ss[2 * np + p] * sbb;
            const float vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab +
                               ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                va[x * np + p] = 2.0f * vaa * ga[x * np + p] + 2.0f * f[p] * da[x * np + p] + vab * gb[x * np + p] +
                                 f[np + p] * (scl * db[x * np + p]);
        }
        if (rhf) continue;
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
            pb[p] = rr[np + p] * drho_a + rr[2 * np + p] * drho_b + rs[3 * np + p] * saa + rs[4 * np + p] * sab +
                    rs[5 * np + p] * sbb;
            const float vbb = rs[2 * np + p] * drho_a + rs[5 * np + p] * drho_b + ss[2 * np + p] * saa +
                               ss[4 * np + p] * sab + ss[5 * np + p] * sbb;
            const float vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab +
                               ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                vb[x * np + p] = 2.0f * vbb * gb[x * np + p] + 2.0f * f[2 * np + p] * db[x * np + p] +
                                 vab * ga[x * np + p] + f[np + p] * da[x * np + p];
        }
    }
}

/* GGA response potentials and gradient vectors. nin = 2: independent alpha and beta changes; nin = 1: closed shell
 * with beta = sign * alpha, alpha outputs only. */
void gdft_xc_rvec(const float *h0, const float *rr, const float *rs, const float *ss,
                              const float *ground, int64_t nin, int64_t count, int64_t np, float sign,
                              const float *rho, const float *gradient, int nthreads, float *potential,
                              float *vector) {
    vec_job_t job = {h0, rr, rs, ss, ground, rho, gradient, potential, vector, count, np, nin, sign, 0};
    parallel_run(count * np > 4 * CHUNK ? nthreads : 1, vecs_worker, &job);
}

/* Shell screening and evaluation of contracted spherical Gaussians and their derivatives. */

/* Shells whose bounding-sphere distance passes the exponent cutoff; returns the active function count. */
int64_t screen_block(const gdft_xcbas *b, const float *xyz, int64_t np, int64_t *functions, int64_t *shells,
                            int64_t *nshells) {
    float ctr[3] = {0, 0, 0}, radius = 0.0f;
    for (int64_t p = 0; p < np; p++)
        for (int a = 0; a < 3; a++) ctr[a] += xyz[a * CHUNK + p];
    for (int a = 0; a < 3; a++) ctr[a] /= (float)np;
    for (int64_t p = 0; p < np; p++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            float d = xyz[a * CHUNK + p] - ctr[a];
            r2 += d * d;
        }
        if (r2 > radius) radius = r2;
    }
    radius = sqrtf(radius);
    int64_t nact_sh = 0, nactive = 0;
    for (int64_t s = 0; s < b->nshell; s++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            float d = b->ctrs[3 * s + a] - ctr[a];
            r2 += d * d;
        }
        float gap = sqrtf(r2) - radius;
        if (gap < 0) gap = 0;
        if (b->min_exp[s] * gap * gap <= b->exp_cut) {
            shells[nact_sh++] = s;
            for (int64_t f = 0; f < b->nfn[s]; f++) functions[nactive++] = b->fn0[s] + f;
        }
    }
    if (nshells) *nshells = nact_sh;
    return nactive;
}

/* Evaluate screened shells into phi[component * cs + function * fs + point], np <= CHUNK points.
 * monomials: (nmonomial, CHUNK) scratch. */
void eval_blk(const gdft_xcbas *b, const float *xyz, int64_t np, int order, float *restrict phi, int64_t cs,
                           int64_t fs, const int64_t *shells, int64_t nact_sh, float *restrict monomials) {
    float rel[3][CHUNK] __attribute__((aligned(64)));
    float r2[CHUNK] __attribute__((aligned(64)));
    float powers[3][MAX_POWER][CHUNK] __attribute__((aligned(64)));
    int64_t col = 0;
    for (int64_t group = 0; group < nact_sh;) {
        int64_t atom = b->atoms[shells[group]], end = group + 1, highest = b->momenta[shells[group]];
        while (end < nact_sh && b->atoms[shells[end]] == atom) {
            if (b->momenta[shells[end]] > highest) highest = b->momenta[shells[end]];
            end++;
        }
        for (int a = 0; a < 3; a++) {
            const float c = b->ctrs[3 * shells[group] + a];
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = xyz[a * CHUNK + p] - c;
        }
        SIMD for (int64_t p = 0; p < np; p++)
            r2[p] = rel[0][p] * rel[0][p] + rel[1][p] * rel[1][p] + rel[2][p] * rel[2][p];
        /* Past 1000 bohr every radial factor is zero; zeroing the offsets there keeps each monomial finite, so the
         * term loops below need no zero-times-infinity guard. */
        for (int a = 0; a < 3; a++)
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = r2[p] > 1.0e6f ? 0.0f : rel[a][p];
        float nearest = r2[0];
        for (int64_t p = 1; p < np; p++)
            if (r2[p] < nearest) nearest = r2[p];
        const int64_t top = highest + order;
        for (int a = 0; a < 3; a++) {
            SIMD for (int64_t p = 0; p < np; p++) powers[a][0][p] = 1.0f;
            for (int64_t n = 1; n <= top; n++)
                SIMD for (int64_t p = 0; p < np; p++) powers[a][n][p] = powers[a][n - 1][p] * rel[a][p];
        }
        const int64_t nmono = b->nmono[highest];
        for (int64_t m = 0; m < nmono; m++) {
            const int64_t *pw = b->mpow + 3 * m;
            SIMD for (int64_t p = 0; p < np; p++)
                monomials[m * CHUNK + p] = powers[0][pw[0]][p] * powers[1][pw[1]][p] * powers[2][pw[2]][p];
        }
        for (int64_t k = group; k < end; k++) {
            const int64_t s = shells[k], l = b->momenta[s], nsph = 2 * l + 1;
            const int64_t nprim = b->nprim[s], row0 = b->row_offs[l];
            const int64_t nrows = (comp_cnt(order)) * nsph;
            const int64_t ncontraction = b->nctr[s];
            float radial[ncontraction][MAX_ORDER][CHUNK] __attribute__((aligned(64)));
            for (int64_t c = 0; c < ncontraction; c++)
                for (int q = 0; q <= order; q++) memset(radial[c][q], 0, (size_t)np * sizeof(float));
            for (int64_t i = 0; i < nprim; i++) {
                const float alpha = b->exps[b->prim0[s] + i];
                if (alpha * nearest > b->exp_cut) continue;
                float e[CHUNK] __attribute__((aligned(64)));
                SIMD for (int64_t p = 0; p < np; p++) {
                    const float arg = -alpha * r2[p];
                    e[p] = arg < -87.0f ? 0.0f : gdft_exp_f(arg);
                }
                for (int64_t c = 0; c < ncontraction; c++) {
                    float fac = b->coeffs[b->c0[s] + c * nprim + i];
                    for (int q = 0; q <= order; q++) {
                        SIMD for (int64_t p = 0; p < np; p++) radial[c][q][p] += fac * e[p];
                        fac *= -2.0f * alpha;
                    }
                }
            }
            for (int64_t c = 0; c < ncontraction; c++) {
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
                        const float *restrict m = monomials + b->term_mono[t] * CHUNK;
                        const float *restrict rr = radial[c][b->term_nr[t]];
                        if (t == h0) {
                            SIMD for (int64_t p = 0; p < np; p++) out[p] = w * m[p] * rr[p];
                        } else {
                            SIMD for (int64_t p = 0; p < np; p++) out[p] += w * m[p] * rr[p];
                        }
                    }
                }
            }
            col += ncontraction * nsph;
        }
        group = end;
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
    const float *density = job->dens, *omega = job->omega, *kappa = job->kappa;
    const float origin[3] = {x[h0], x[n + h0], x[2 * n + h0]}, of = omega[h0], kf = kappa[h0];
    float partial = 0.0f;
#pragma omp simd reduction(+ : partial)
    for (int64_t h1 = h0 + 1; h1 < n; h1++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            const float d = origin[a] - x[a * n + h1];
            r2 += d * d;
        }
        const float a = of * r2 + kf, b = omega[h1] * r2 + kappa[h1];
        partial += density[h1] * (-1.5f / (a * b * (a + b)));
    }
    return density[h0] * (partial + 0.5f * density[h0] * (-0.75f / (kf * kf * kf)));
}

static void pair_worker(void *context, int thr) {
    pair_job_t *job = context;
    float tot = 0.0f;
    /* Rows i and n-1-i together keep the triangular work balanced. */
    FOR_EACH_STRIPED(index, (job->n + 1) / 2, thr, job->thrs) {
        tot += pair_row(job, index);
        if (job->n - 1 - index != index) tot += pair_row(job, job->n - 1 - index);
    }
    job->sums[8 * thr] = tot;
}

/* 1/2 sum_ij (w rho)_i (w rho)_j Phi_ij of the VV10 kernel. */
float gdft_xc_vv10(const float *x, const float *density, const float *omega, const float *kappa, int64_t n,
                    int nthreads) {
    float sums[8 * nthreads];
    memset(sums, 0, sizeof(sums));
    pair_job_t job = {x, density, omega, kappa, n, sums, 0, nthreads};
    parallel_run(nthreads, pair_worker, &job);
    float tot = 0.0f;
    for (int t = 0; t < nthreads; t++) tot += sums[8 * t];
    return tot;
}

/* Weighted potentials from functional derivatives or from caller-supplied fields. */

void blk_wts(int64_t nspin, int64_t spin, int level, int64_t np, const float *w, const deriv_t *d,
                          const vals_t *v, wtd_t *out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * d->vr[p * nspin + spin];
    SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * d->vt[p * nspin + spin];
    for (int a = 0; a < 3; a++) {
        if (!level) {
            memset(out->vg[a], 0, sizeof(float) * (size_t)np);
        } else if (nspin == 1) {
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * 2.0f * d->vs[p] * v[0].grad[a][p];
        } else {
            SIMD for (int64_t p = 0; p < np; p++)
                out->vg[a][p] = w[p] * (2.0f * d->vs[3 * p + 2 * spin] * v[spin].grad[a][p] +
                                        d->vs[3 * p + 1] * v[1 - spin].grad[a][p]);
        }
    }
}

/* Fields (5, npoint) = value, gradient, tau coefficients; multiplied by the quadrature weights. */
void field_wts(const float *fields, int64_t npoint, int64_t h0, int level, int64_t np, const float *w,
                          wtd_t *out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * fields[h0 + p];
    for (int a = 0; a < 3; a++) {
        if (level)
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * fields[(a + 1) * npoint + h0 + p];
        else
            memset(out->vg[a], 0, sizeof(float) * (size_t)np);
    }
    if (level == MGGA)
        SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * fields[4 * npoint + h0 + p];
    else
        memset(out->vt, 0, sizeof(float) * (size_t)np);
}
