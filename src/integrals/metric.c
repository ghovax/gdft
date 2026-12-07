/* Coulomb-metric factorization of density fitting and the solves that use it. Built without value-unsafe math: the
 * finiteness checks below must survive and the factorization is the one place the fit relies on IEEE double. */
#include "gdft_hint.h"
#ifdef _OPENMP
#include "../../include/gdft/gdft_trc.h"
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft/gdft_la.h"


#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>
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

void gdft_unpack_ff(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_df(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_df_facs(const gdft_blas *blas, const double *stor, const double *rm12, int64_t naux, int64_t nfit,
    int64_t n, double *facs, int64_t nthreads);

static int finmet(const double *metric, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        if (!isfinite(metric[i * n + i]) || metric[i * n + i] <= 0.0)
            return 0;
    for (int64_t i = 0; i < n * n; i++)
        if (!isfinite(metric[i]))
            return 0;
    return 1;
}

/* metric (n, n) symmetric wide to inverse square root factor, contiguous in fac[n * kept]; returns the columns kept,
 * 0 on failure. This is the fallback of a metric the Cholesky factorization rejects. The factorization is
 * Jacobi-equilibrated: with d_i = V_ii^(-1/2) the matrix D V D has a spectrum of order one, the rejection threshold is
 * relative to its largest magnitude eigenvalue, and d_i is folded back into the factor. */
int64_t gdft_metric_ifac(const gdft_blas *blas, const double *metric, int64_t n, double tol, double *fac,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    (void)nthreads;
    if (n <= 0 || !finmet(metric, n))
        return 0;
    /* Private buffers from the arena: gdft_eigh takes and releases its own arena mark inside this call, so nothing
     * reachable from here can free them, and no scratch slot is shared with a callee. */
    const gdft_mark mark = gdft_arena_mark();
    double *work = gdft_take((size_t)(n * n) * sizeof(double));
    double *vals = gdft_take((size_t)n * sizeof(double));
    double *scl = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        scl[i] = 1.0 / sqrt(metric[i * n + i]);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            work[i * n + j] = scl[i] * metric[i * n + j] * scl[j];
    int64_t kept = 0;
    const int prev_thr = (blas->get_threads && nthreads > 1 && n >= 256) ? blas->get_threads() : 0;
    if (prev_thr > 0)
        blas->set_threads((int)nthreads);
    const int eig_rc = gdft_eigh(blas, n, work, vals);
    if (prev_thr > 0)
        blas->set_threads(prev_thr);
    if (!eig_rc) {
        double max = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double mag = fabs(vals[i]);
            if (mag > max)
                max = mag;
        }
        const double cut = tol * max;
        int64_t h0 = 0;
        while (h0 < n && !(vals[h0] > cut))
            h0++;
        kept = n - h0;
        for (int64_t i = 0; i < n; i++)
            for (int64_t c = 0; c < kept; c++)
                fac[i * kept + c] = (double)(scl[i] * work[(h0 + c) * n + i] / sqrt(vals[h0 + c]));
    }
    gdft_arena_free(mark);
    return kept;
}

static void *met_alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64))
        return NULL;
    return p;
}

static void *met_zalloc64(size_t bytes) {
    void *p = met_alloc64(bytes);
    if (p && bytes)
        memset(p, 0, bytes);
    return p;
}

void gdft_metfac_free(gdft_metfac *mf) {
    GDFT_SPAN_FN("ints");
    if (mf->h2_ulv) gdft_h2_ulv_free((gdft_h2_ulv *)mf->h2_ulv);
    if (mf->lowf != mf->low) free(mf->lowf); free(mf->low), free(mf->scl), free(mf->rm12);
    memset(mf, 0, sizeof(*mf));
}

/* Equilibrated Cholesky D V D = L L^T for ill-conditioned auxiliary metrics. Both Coulomb coefficients and three-index
 * transforms solve against L directly; a metric whose smallest pivot hits the threshold falls back to truncated
 * eigendecomposition. */
int64_t gdft_metfac_init(const gdft_blas *blas, const double *metric, int64_t naux, double tol, gdft_metfac *mf,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    *mf = (gdft_metfac) { .naux = naux };
    if (naux <= 0 || !finmet(metric, naux))
        return 0;
    const size_t n = (size_t)naux;
    double *low = met_alloc64(n * n * sizeof(double)), *scl = met_alloc64(n * sizeof(double));
    if (low && scl) {
        for (size_t i = 0; i < n; i++)
            scl[i] = 1.0 / sqrt(metric[i * n + i]);
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < naux; i++)
                for (int64_t j = 0; j < naux; j++)
                    low[i * naux + j] = scl[i] * metric[i * naux + j] * scl[j];
        }
        int bthr = (int)(naux / 96);
        if (bthr < 1)
            bthr = 1;
        if (bthr > nthreads)
            bthr = (int)nthreads;
        const int prev_thr = (blas->get_threads && bthr > 1 && naux >= 256) ? blas->get_threads() : 0;
        if (prev_thr > 0)
            blas->set_threads(bthr);
        int good = !gdft_chol(blas, naux, low);
        if (prev_thr > 0)
            blas->set_threads(prev_thr);
        for (size_t i = 0; good && i < n; i++)
            good = low[i * n + i] > sqrt(tol);
        if (good) {
            mf->low = low, mf->scl = scl, mf->lowf = low, mf->nfit = naux;
            return naux;
        }
    }
    free(low), free(scl);
    mf->rm12 = met_zalloc64(n * n * sizeof(double));
    if (mf->rm12)
        mf->nfit = gdft_metric_ifac(blas, metric, naux, tol, mf->rm12, nthreads);
    if (mf->nfit <= 0)
        gdft_metfac_free(mf);
    return mf->nfit;
}

typedef struct {
    const double *metric;
    const double *scl;
    int64_t naux;
} met_h2_ctx_t;

static double met_h2_kernel(int64_t i, int64_t j, const void *vctx) {
    const met_h2_ctx_t *c = (const met_h2_ctx_t *)vctx;
    return c->scl[i] * c->metric[i * c->naux + j] * c->scl[j];
}

int64_t gdft_metfac_init_h2(const double *metric, const double *aux_coords3, int64_t naux, double tol,
    gdft_metfac *mf, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    *mf = (gdft_metfac) { .naux = naux };
    if (naux <= 0 || !aux_coords3 || !finmet(metric, naux))
        return 0;
    double *scl = met_alloc64((size_t)naux * sizeof(double));
    if (!scl)
        return 0;
    for (int64_t i = 0; i < naux; i++)
        scl[i] = 1.0 / sqrt(metric[i * naux + i]);
    met_h2_ctx_t ctx = { metric, scl, naux };
    gdft_h2_ulv *H = NULL;
    const int nth = nthreads > 0 ? (int)nthreads : 1;
    const int64_t leaf_sz = (naux >= 128) ? 32 : 16;
    if (gdft_h2_ulv_build(naux, aux_coords3, met_h2_kernel, &ctx, leaf_sz, 0.8, 1e-10, &H, nth) != 0
        || gdft_h2_ulv_factor(H, tol > 0.0 ? tol : 1e-12, nth) != 0) {
        if (H)
            gdft_h2_ulv_free(H);
        free(scl);
        return 0;
    }
    mf->scl = scl;
    mf->h2_ulv = H;
    mf->nfit = naux;
    return naux;
}

static int met_h2_apply_invsqrt_cols(const gdft_metfac *mf, int64_t m, const double *in, double *out,
    int pre_scale, int post_scale, int64_t nthreads) {
    const int64_t n = mf->naux;
    const gdft_mark mk = gdft_arena_mark();
    double *x = gdft_take((size_t)n * sizeof(double));
    double *y = gdft_take((size_t)n * sizeof(double));
    if (!x || !y) {
        gdft_arena_free(mk);
        return 1;
    }
    const int nth = nthreads > 0 ? (int)nthreads : 1;
    for (int64_t c = 0; c < m; c++) {
        if (pre_scale) {
            for (int64_t p = 0; p < n; p++)
                x[p] = mf->scl[p] * in[p * m + c];
        } else {
            for (int64_t p = 0; p < n; p++)
                x[p] = in[p * m + c];
        }
        if (gdft_h2_ulv_apply_invsqrt((const gdft_h2_ulv *)mf->h2_ulv, 1, x, y, 1e-10, nth) != 0) {
            gdft_arena_free(mk);
            return 1;
        }
        if (post_scale) {
            for (int64_t p = 0; p < n; p++)
                out[p * m + c] = mf->scl[p] * y[p];
        } else {
            for (int64_t p = 0; p < n; p++)
                out[p * m + c] = y[p];
        }
    }
    gdft_arena_free(mk);
    return 0;
}

static void rowscl(const gdft_metfac *mf, double *x, int64_t cnt) {
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t p = 0; p < mf->naux; p++)
            x[m * mf->naux + p] *= mf->scl[p];
}

/* x (cnt, naux) <- x V^-1, Cholesky factors only: V^-1 = D L^-T L^-1 D */
void gdft_metfac_solve(const gdft_blas *blas, const gdft_metfac *mf, double *x, int64_t cnt) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    rowscl(mf, x, cnt);
    if (mf->h2_ulv) {
        const gdft_mark mk = gdft_arena_mark();
        double *y = gdft_take((size_t)(cnt * n) * sizeof(double));
        if (y && gdft_h2_ulv_apply_inv((const gdft_h2_ulv *)mf->h2_ulv, cnt, x, y, 1) == 0) {
            memcpy(x, y, (size_t)(cnt * n) * sizeof(double));
            rowscl(mf, x, cnt);
        }
        gdft_arena_free(mk);
        return;
    }
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, cnt, n, 1.0, mf->low, n, x, n);
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, n, 1.0, mf->low, n, x, n);
    rowscl(mf, x, cnt);
}

/* x (cnt, naux) <- R x of projections onto the orthonormal factors, R = D L^-T, Cholesky factors only. Float32 holds
 * here, unlike in gdft_metfac_solve: the result feeds gradient weights, not the SCF fixed point. */
void gdft_metfac_coeff(const gdft_blas *blas, const gdft_metfac *mf, double *x, int64_t cnt) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    if (mf->h2_ulv) {
        const gdft_mark mk = gdft_arena_mark();
        double *y = gdft_take((size_t)(cnt * n) * sizeof(double));
        if (y && gdft_h2_ulv_apply_invsqrt((const gdft_h2_ulv *)mf->h2_ulv, cnt, x, y, 1e-10, 1) == 0) {
            memcpy(x, y, (size_t)(cnt * n) * sizeof(double));
            rowscl(mf, x, cnt);
        }
        gdft_arena_free(mk);
        return;
    }
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, n, 1.0, mf->lowf, n, x, n);
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t p = 0; p < n; p++)
            x[m * n + p] *= (double)mf->scl[p];
}

enum { TRSM_NB = 64 }; /* right-hand sides of one threaded triangular solve (L2-resident, 8x lower RSS) */

static inline void put_raw(void *raw, int wide, int64_t at, double val) {
    if (wide)
        ((double *)raw)[at] = val;
    else
        ((double *)raw)[at] = (double)val;
}

/* Transform raw <- L^-1 D raw (naux, pairs) with threads owning column blocks, solved against the equilibrated factor. */
static int raw_trsm(const gdft_blas *blas, const gdft_metfac *mf, int64_t pairs, void *raw, int wide_in,
    int64_t nthreads) {
    const int64_t n = mf->naux;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? (int)nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *blk = gdft_scr(0, (size_t)(n * TRSM_NB) * sizeof(double));
        loc_fail = !blk;
#pragma omp for schedule(static)
        for (int64_t h0 = 0; h0 < pairs; h0 += TRSM_NB) {
            if (loc_fail)
                continue;
            const int64_t wid = pairs - h0 < TRSM_NB ? pairs - h0 : TRSM_NB;
            /* Skip AO pairs screened to zero by gdft_3c_pack: L^-1 * 0 = 0 identically. */
            const double *restrict scl = mf->scl;
            unsigned char col_nz[TRSM_NB];
            memset(col_nz, 0, (size_t)wid);
            for (int64_t p = 0; p < n; p++) {
                const int64_t at = p * pairs + h0;
                const double sp = scl[p];
                double *restrict bp = blk + p * wid;
                GDFT_SIMD_GCC(omp simd)
                for (int64_t e = 0; e < wid; e++) {
                    const double v = wide_in ? ((const double *)raw)[at + e] : (double)((const double *)raw)[at + e];
                    col_nz[e] |= (unsigned char)(v != 0.0);
                    bp[e] = sp * v;
                }
            }
            int nz_idx[TRSM_NB], n_nz = 0;
            for (int64_t e = 0; e < wid; e++)
                if (col_nz[e])
                    nz_idx[n_nz++] = (int)e;
            if (!n_nz)
                continue;
            if (n_nz == wid) {
                blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, wid, 1.0, mf->low, n, blk, wid);
                for (int64_t p = 0; p < n; p++) {
                    const double *restrict bp = blk + p * wid;
                    for (int64_t e = 0; e < wid; e++)
                        put_raw(raw, wide_in, p * pairs + h0 + e, bp[e]);
                }
            } else {
                for (int64_t p = 0; p < n; p++) {
                    const double *src = blk + p * wid;
                    double *dst = blk + p * n_nz;
                    for (int k = 0; k < n_nz; k++)
                        dst[k] = src[nz_idx[k]];
                }
                blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, n_nz, 1.0, mf->low, n, blk, n_nz);
                for (int64_t p = 0; p < n; p++) {
                    const double *bp = blk + p * n_nz;
                    for (int k = 0; k < n_nz; k++)
                        put_raw(raw, wide_in, p * pairs + h0 + nz_idx[k], bp[k]);
                }
            }
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* x (naux, m) <- R x = D L^-T x in place via double-precision dtrsm, Cholesky factors only */
void gdft_metfac_rx(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    if (mf->h2_ulv) {
        (void)met_h2_apply_invsqrt_cols(mf, m, x, x, 0, 1, nthreads);
        return;
    }
    if (!mf->low || m <= 0 || n <= 0)
        return;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const gdft_mark rxm = gdft_arena_mark();
    double *u_inv = (m >= 2 * n && n >= 64) ? gdft_take_zeros((size_t)(n * n) * sizeof(double)) : NULL;
    if (u_inv) {
        const int64_t cb = 64;
        for (int64_t p = 0; p < n; p++)
            u_inv[p * n + p] = 1.0;
#pragma omp parallel for num_threads(nthreads) schedule(guided) if (nthreads > 1 && n > cb)
        for (int64_t c0 = 0; c0 < n; c0 += cb) {
            const int64_t cw = n - c0 < cb ? n - c0 : cb;
            const int64_t rlim = c0 + cw;
            blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, rlim, cw, 1.0, mf->low, n, u_inv + c0, n);
            for (int64_t p = 0; p < rlim; p++) {
                const double sp = mf->scl[p];
                double *restrict up = u_inv + p * n + c0;
                GDFT_SIMD_GCC(omp simd)
                for (int64_t e = 0; e < cw; e++)
                    up[e] *= sp;
            }
        }
        const int64_t nrb = n >= 256 ? 8 : 4;
        const int64_t rb = (n + nrb - 1) / nrb;
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = gdft_scr(0, (size_t)(n * TRSM_NB) * sizeof(double));
            double *out = gdft_scr(1, (size_t)(n * TRSM_NB) * sizeof(double));
#pragma omp for schedule(static) nowait
            for (int64_t h0 = 0; h0 < m; h0 += TRSM_NB) {
                const int64_t wid = m - h0 < TRSM_NB ? m - h0 : TRSM_NB;
                if (!blk || !out) {
                    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0, mf->lowf, n, x + h0, m);
                    for (int64_t p = 0; p < n; p++) {
                        const double sp = (double)mf->scl[p];
                        double *restrict xp = x + p * m + h0;
                        GDFT_SIMD_GCC(omp simd)
                        for (int64_t e = 0; e < wid; e++)
                            xp[e] *= sp;
                    }
                    continue;
                }
                for (int64_t p = 0; p < n; p++) {
                    const double *restrict xp = x + p * m + h0;
                    double *restrict bp = blk + p * wid;
                    GDFT_SIMD_GCC(omp simd)
                    for (int64_t e = 0; e < wid; e++)
                        bp[e] = xp[e];
                }
                for (int64_t r0 = 0; r0 < n; r0 += rb) {
                    const int64_t nr = n - r0 < rb ? n - r0 : rb;
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nr, wid, n - r0, 1.0, u_inv + r0 * n + r0, n,
                        blk + r0 * wid, wid, 0.0, out + r0 * wid, wid);
                }
                for (int64_t p = 0; p < n; p++) {
                    double *restrict xp = x + p * m + h0;
                    const double *restrict op = out + p * wid;
                    GDFT_SIMD_GCC(omp simd)
                    for (int64_t e = 0; e < wid; e++)
                        xp[e] = op[e];
                }
            }
        }
    } else {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
            double *blk = gdft_scr(0, (size_t)(n * TRSM_NB) * sizeof(double));
#pragma omp for schedule(static) nowait
            for (int64_t h0 = 0; h0 < m; h0 += TRSM_NB) {
                const int64_t wid = m - h0 < TRSM_NB ? m - h0 : TRSM_NB;
                if (!blk) {
                    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0, mf->lowf, n, x + h0, m);
                    for (int64_t p = 0; p < n; p++) {
                        const double sp = (double)mf->scl[p];
                        double *restrict xp = x + p * m + h0;
                        GDFT_SIMD_GCC(omp simd)
                        for (int64_t e = 0; e < wid; e++)
                            xp[e] *= sp;
                    }
                    continue;
                }
                for (int64_t p = 0; p < n; p++) {
                    const double *restrict xp = x + p * m + h0;
                    double *restrict bp = blk + p * wid;
                    GDFT_SIMD_GCC(omp simd)
                    for (int64_t e = 0; e < wid; e++)
                        bp[e] = (double)xp[e];
                }
                blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0, mf->low, n, blk, wid);
                const double *restrict scl = mf->scl;
                for (int64_t p = 0; p < n; p++) {
                    const double sp = scl[p];
                    double *restrict xp = x + p * m + h0;
                    const double *restrict bp = blk + p * wid;
                    GDFT_SIMD_GCC(omp simd)
                    for (int64_t e = 0; e < wid; e++)
                        xp[e] = (double)(sp * bp[e]);
                }
            }
        }
    }
    gdft_arena_free(rxm);
    if (blas->set_threads)
        blas->set_threads(saved);
}

/* facs (nfit, n, n) = R^T raw of packed raw (naux, pairs); the Cholesky path overwrites raw on the way.
 * Returns 1 when its block scratch cannot be allocated. */
int gdft_metfac_facs(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    if (mf->h2_ulv) {
        if (met_h2_apply_invsqrt_cols(mf, n * (n + 1) / 2, raw, raw, 1, 0, nthreads))
            return 1;
        gdft_unpack_ff(raw, mf->nfit, n, facs, nthreads);
        return 0;
    }
    if (!mf->low) {
        gdft_df_facs(blas, raw, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
        return 0;
    }
    if (raw_trsm(blas, mf, n * (n + 1) / 2, raw, 0, nthreads))
        return 1;
    gdft_unpack_ff(raw, mf->nfit, n, facs, nthreads);
    return 0;
}

/* Apply x (naux, m) <- R^T x or x <- R x for the exchange fitting response, returning 1 when scratch allocation fails. */
static int rm12_apply(const gdft_blas *blas, const gdft_metfac *mf, int trans, int64_t m, const double *in,
    double *out) {
    const int64_t n = mf->naux, nfit = mf->nfit;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)(n * nfit) * sizeof(double));
    if (!r) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t e = 0; e < n * nfit; e++)
        r[e] = (double)mf->rm12[e];
    blas->dgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, NO_TRANS, trans ? nfit : n, m, trans ? n : nfit, 1.0, r, nfit,
        in, m, 0.0, out, m);
    gdft_arena_free(mark);
    return 0;
}

int gdft_metfac_rtx_d(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, double *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    if (mf->h2_ulv)
        return met_h2_apply_invsqrt_cols(mf, m, x, out, 1, 0, nthreads);
    if (!mf->low)
        return rm12_apply(blas, mf, 1, m, x, out);
    if (raw_trsm(blas, mf, m, x, 1, nthreads))
        return 1;
    memcpy(out, x, (size_t)(mf->naux * m) * sizeof(double));
    return 0;
}

int gdft_metfac_rx_d(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, double *out) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    if (mf->h2_ulv)
        return met_h2_apply_invsqrt_cols(mf, m, x, out, 0, 1, 1);
    if (!mf->low)
        return rm12_apply(blas, mf, 0, m, x, out);
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, m, 1.0, mf->low, n, x, m);
    for (int64_t p = 0; p < n; p++)
        for (int64_t e = 0; e < m; e++)
            out[p * m + e] = mf->scl[p] * x[p * m + e];
    return 0;
}

/* the same factors from raw integrals kept in double, which the solve needs: rounding them first is amplified by the
 * inverse of the ill-conditioned metric into the two-electron weights of correlated second derivatives. raw is narrowed
 * in place. */
int gdft_metfac_facs_d(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t pairs = n * (n + 1) / 2;
    if (mf->h2_ulv) {
        if (met_h2_apply_invsqrt_cols(mf, pairs, raw, raw, 1, 0, nthreads))
            return 1;
        gdft_unpack_df(raw, mf->nfit, n, facs, nthreads);
        return 0;
    }
    if (mf->low) {
        if (raw_trsm(blas, mf, pairs, raw, 1, nthreads))
            return 1;
        if (raw == facs) {
            /* In-place wave-backwards parallel unpack: dst(p) = [p*nn, (p+1)*nn) is strictly above
             * src(0..p1-1) whenever p0*nn >= p1*pairs, so each wave [p0, p1) unpacks in parallel with zero overlap. */
            const int64_t nn = n * n, nfit = mf->nfit;
            int64_t p1 = nfit;
            while (p1 > 2 && n >= 3) {
                int64_t p0 = (p1 * pairs + nn - 1) / nn;
                if (p0 < 2) p0 = 2;
                if (p0 >= p1) break;
                gdft_unpack_df(raw + p0 * pairs, p1 - p0, n, facs + p0 * nn, nthreads);
                p1 = p0;
            }
            if (p1 > 0) {
                const gdft_mark umk = gdft_arena_mark();
                double *head = gdft_take((size_t)(p1 * pairs) * sizeof(double));
                if (!head) { gdft_arena_free(umk); return 1; }
                memcpy(head, raw, (size_t)(p1 * pairs) * sizeof(double));
                gdft_unpack_df(head, p1, n, facs, nthreads);
                gdft_arena_free(umk);
            }
        } else {
            gdft_unpack_df(raw, mf->nfit, n, facs, nthreads);
        }
        return 0;
    }
    double *narrow = (double *)raw;
    for (int64_t e = 0; e < mf->naux * pairs; e++) {
        double val;
        memcpy(&val, (const char *)raw + (size_t)e * sizeof(double), sizeof(val));
        const double low = (double)val;
        memcpy((char *)narrow + (size_t)e * sizeof(double), &low, sizeof(low));
    }
    gdft_df_facs(blas, narrow, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
    return 0;
}

/* Two-step pivoted Cholesky decomposition (Folkestad, Kjonstad, Koch, JCP 150, 194112, 2019).
 * Step 1 selects pivots solely from updated diagonals; Step 2 builds orthogonal Cholesky vectors
 * in row-major layout chol(k, n) with guaranteed ||mat - chol^T chol||_max <= tau. */
int gdft_cd_twostep(const double *mat, int64_t n, double tau, int64_t max_piv, int64_t *piv, double *chol, int64_t *n_piv) {
    if (!mat || !piv || !chol || !n_piv || n <= 0 || max_piv <= 0 || !(tau > 0.0))
        return -1;
    const int64_t cap = max_piv < n ? max_piv : n;
    const gdft_mark mark = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    uint8_t *used = gdft_take_zeros((size_t)n * sizeof(uint8_t));
    if (!diag || !used) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        diag[i] = mat[i * n + i];
    int64_t k = 0;
    while (k < cap) {
        int64_t best = -1;
        double dmax = tau;
        for (int64_t i = 0; i < n; i++) {
            if (!used[i] && diag[i] > dmax) {
                dmax = diag[i];
                best = i;
            }
        }
        if (best < 0)
            break;
        used[best] = 1;
        piv[k] = best;
        const double inv_s = 1.0 / sqrt(dmax);
        double *restrict lk = chol + k * n;
        const double *restrict mrow = mat + best * n;
        for (int64_t j = 0; j < n; j++)
            lk[j] = mrow[j];
        for (int64_t p = 0; p < k; p++) {
            const double *restrict lp = chol + p * n;
            const double lpb = lp[best];
            for (int64_t j = 0; j < n; j++)
                lk[j] -= lpb * lp[j];
        }
        for (int64_t j = 0; j < n; j++) {
            lk[j] *= inv_s;
            diag[j] -= lk[j] * lk[j];
            if (diag[j] < 0.0)
                diag[j] = 0.0;
        }
        diag[best] = 0.0;
        k++;
    }
    *n_piv = k;
    gdft_arena_free(mark);
    return 0;
}

double gdft_df_res_diag(const double *facs, int64_t nfit, int64_t n, const double *eri_diag, double *res_diag, int64_t nthreads) {
    const int64_t nn = n * n;
    const int nth = nthreads > 1 ? (int)nthreads : 1;
    double max_res = 0.0;
#pragma omp parallel for num_threads(nth) schedule(static) reduction(max : max_res)
    for (int64_t idx = 0; idx < nn; idx++) {
        double fit = 0.0;
        for (int64_t p = 0; p < nfit; p++) {
            const double v = facs[p * nn + idx];
            fit += v * v;
        }
        const double r = eri_diag[idx] - fit;
        if (res_diag)
            res_diag[idx] = r;
        const double ar = fabs(r);
        if (ar > max_res)
            max_res = ar;
    }
    return max_res;
}

/* Attenuated short-range Coulomb metric M_PQ(omega) = (P|erfc(omega*r12)/r12|Q) factorization. */
int gdft_metfac_atten_init(const void *blas, int64_t nfit, double omega, const double *metric_sr,
    double tol, gdft_metfac *out) {
    GDFT_SPAN_FN("metric");
    (void)omega;
    if (!blas || !metric_sr || !out || nfit <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas;
    const double eps = tol > 0.0 ? tol : 1e-10;
    return (int)gdft_metfac_init(bl, metric_sr, nfit, eps, out, 1) < 0 ? -1 : 0;
}

/* Residual-driven 2-step Cholesky enrichment: identifies AO pairs where exact diagonal ERI minus
 * DF approximation exceeds tol, ready for gdft_cd_twostep auxiliary enrichment. */
int gdft_cd_enrich(const void *blas, int64_t n, int64_t nfit, const double *dfb, const double *diag_eri,
    double tol, int64_t *n_enriched_out, int64_t *piv_out) {
    GDFT_SPAN_FN("metric");
    (void)blas;
    if (!dfb || !diag_eri || !n_enriched_out || n <= 0 || nfit <= 0)
        return -1;
    const double eps = tol > 0.0 ? tol : 1e-6;
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *res = gdft_take((size_t)nn * sizeof(double));
    gdft_df_res_diag(dfb, nfit, n, diag_eri, res, 1);
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = i; j < n; j++) {
            if (res[i * n + j] > eps) {
                if (piv_out)
                    piv_out[cnt] = i * n + j;
                cnt++;
            }
        }
    }
    *n_enriched_out = cnt;
    gdft_arena_free(mark);
    return 0;
}

/* 2-step pivoted Cholesky residual enrichment driving DF/MR integral error below tol (< 1e-6 Ha). */
#include "../../include/gdft/gdft_hmat.h"

int gdft_cd_twostep_enrich(const gdft_blas *blas, int64_t n, int64_t nfit, const double *restrict dfb,
    const double *restrict eri_mat, double tol, int64_t max_add,
    double *restrict extra_b_out, int64_t *n_added_out, int nthreads) {
    GDFT_SPAN_FN("metric");
    (void)blas;
    if (!dfb || !eri_mat || !extra_b_out || !n_added_out || n <= 0 || nfit <= 0 || max_add <= 0)
        return -1;
    const double eps = tol > 0.0 ? tol : 1e-7;
    const int64_t nn = n * n;
    const int nth = nthreads > 1 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    double *diag = gdft_take((size_t)nn * sizeof(double));
    uint8_t *used = gdft_take_zeros((size_t)nn * sizeof(uint8_t));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nn >= 256 && nth > 1)
#endif
    for (int64_t idx = 0; idx < nn; idx++) {
        double fit = 0.0;
        for (int64_t p = 0; p < nfit; p++) {
            const double v = dfb[p * nn + idx];
            fit += v * v;
        }
        double d = eri_mat[idx * nn + idx] - fit;
        diag[idx] = d > 0.0 ? d : 0.0;
    }

    int64_t k = 0;
    while (k < max_add) {
        int64_t best = -1;
        double dmax = eps;
        for (int64_t idx = 0; idx < nn; idx++) {
            if (!used[idx] && diag[idx] > dmax) {
                dmax = diag[idx];
                best = idx;
            }
        }
        if (best < 0)
            break;
        used[best] = 1;
        const double inv_s = 1.0 / sqrt(dmax);
        double *restrict lk = extra_b_out + k * nn;
        const double *restrict erow = eri_mat + best * nn;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nn >= 256 && nth > 1)
#endif
        for (int64_t j = 0; j < nn; j++) {
            double val = erow[j];
            for (int64_t p = 0; p < nfit; p++)
                val -= dfb[p * nn + best] * dfb[p * nn + j];
            for (int64_t q = 0; q < k; q++)
                val -= extra_b_out[q * nn + best] * extra_b_out[q * nn + j];
            val *= inv_s;
            lk[j] = val;
            double dj = diag[j] - val * val;
            diag[j] = dj > 0.0 ? dj : 0.0;
        }
        diag[best] = 0.0;
        k++;
    }
    *n_added_out = k;
    gdft_arena_free(mark);
    return 0;
}
