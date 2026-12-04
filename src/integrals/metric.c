/* Coulomb-metric factorization of density fitting and the solves that use it. Built without value-unsafe math: the
 * finiteness checks below must survive and the factorization is the one place the fit relies on IEEE double. */
#include "gdft_hint.h"
#ifdef _OPENMP
#include "../../include/gdft/gdft_trc.h"
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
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

void gdft_unpack_ff(const float *packed, int64_t count, int64_t size, float *output, int64_t nthreads);
void gdft_unpack_df(const double *packed, int64_t count, int64_t size, float *output, int64_t nthreads);
void gdft_df_facs(const gdft_blas *blas, const float *stor, const float *rm12, int64_t naux, int64_t nfit,
    int64_t n, float *facs, int64_t nthreads);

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
int64_t gdft_metric_ifac(const gdft_blas *blas, const double *metric, int64_t n, double tol, float *fac,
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
                fac[i * kept + c] = (float)(scl[i] * work[(h0 + c) * n + i] / sqrt(vals[h0 + c]));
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
    free(mf->low), free(mf->scl), free(mf->lowf), free(mf->rm12);
    memset(mf, 0, sizeof(*mf));
}

/* Equilibrated Cholesky D V D = L L^T. L and D stay in double, an exception to the float32 rule: the metric is
 * ill-conditioned and both the Coulomb coefficients and the three-index transform are solved against L directly. The
 * copy of L narrowed for the gradient weights is well scaled (entries at most one). A metric whose smallest pivot is at the threshold falls
 * back to the truncated eigendecomposition. */
int64_t gdft_metfac_init(const gdft_blas *blas, const double *metric, int64_t naux, double tol, gdft_metfac *mf,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    *mf = (gdft_metfac) { .naux = naux };
    if (naux <= 0 || !finmet(metric, naux))
        return 0;
    const size_t n = (size_t)naux;
    double *low = met_alloc64(n * n * sizeof(double)), *scl = met_alloc64(n * sizeof(double));
    float *lowf = met_alloc64(n * n * sizeof(float));
    if (low && scl && lowf) {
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
#pragma omp parallel num_threads(nthreads)
            {
                GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
                for (int64_t i = 0; i < naux * naux; i++)
                    lowf[i] = (float)low[i];
            }
            mf->low = low, mf->scl = scl, mf->lowf = lowf, mf->nfit = naux;
            return naux;
        }
    }
    free(low), free(scl), free(lowf);
    mf->rm12 = met_zalloc64(n * n * sizeof(float));
    if (mf->rm12)
        mf->nfit = gdft_metric_ifac(blas, metric, naux, tol, mf->rm12, nthreads);
    if (mf->nfit <= 0)
        gdft_metfac_free(mf);
    return mf->nfit;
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
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, cnt, n, 1.0, mf->low, n, x, n);
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, n, 1.0, mf->low, n, x, n);
    rowscl(mf, x, cnt);
}

/* x (cnt, naux) <- R x of projections onto the orthonormal factors, R = D L^-T, Cholesky factors only. Float32 holds
 * here, unlike in gdft_metfac_solve: the result feeds gradient weights, not the SCF fixed point. */
void gdft_metfac_coeff(const gdft_blas *blas, const gdft_metfac *mf, float *x, int64_t cnt) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    blas->strsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, n, 1.0f, mf->lowf, n, x, n);
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t p = 0; p < n; p++)
            x[m * n + p] *= (float)mf->scl[p];
}

enum { TRSM_NB = 64 }; /* right-hand sides of one threaded triangular solve (L2-resident, 8x lower RSS) */

static inline void put_raw(void *raw, int wide, int64_t at, double val) {
    if (wide)
        ((double *)raw)[at] = val;
    else
        ((float *)raw)[at] = (float)val;
}

/* facs transform raw <- L^-1 D raw (naux, pairs), threads owning column blocks. The block is solved in double against
 * the double factor and narrowed back, an exception to the float32 rule: a float32 solve moved the energy of indigo
 * (1688 fitting functions) by 4.6e-4 Eh, the double solve of the same float32 integrals by 1.8e-5 Eh. */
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
                    const double v = wide_in ? ((const double *)raw)[at + e] : (double)((const float *)raw)[at + e];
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
void gdft_metfac_rx(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, float *x, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    if (!mf->low || m <= 0 || n <= 0)
        return;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *blk = gdft_scr(0, (size_t)(n * TRSM_NB) * sizeof(double));
#pragma omp for schedule(static) nowait
        for (int64_t h0 = 0; h0 < m; h0 += TRSM_NB) {
            const int64_t wid = m - h0 < TRSM_NB ? m - h0 : TRSM_NB;
            if (!blk) {
                blas->strsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0f, mf->lowf, n, x + h0, m);
                for (int64_t p = 0; p < n; p++) {
                    const float s = (float)mf->scl[p];
                    float *restrict xp = x + p * m + h0;
                    GDFT_SIMD_GCC(omp simd)
                    for (int64_t e = 0; e < wid; e++)
                        xp[e] *= s;
                }
                continue;
            }
            for (int64_t p = 0; p < n; p++) {
                const float *restrict xp = x + p * m + h0;
                double *restrict bp = blk + p * wid;
                GDFT_SIMD_GCC(omp simd)
                for (int64_t e = 0; e < wid; e++)
                    bp[e] = (double)xp[e];
            }
            blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0, mf->low, n, blk, wid);
            const double *restrict scl = mf->scl;
            for (int64_t p = 0; p < n; p++) {
                const double sp = scl[p];
                float *restrict xp = x + p * m + h0;
                const double *restrict bp = blk + p * wid;
                GDFT_SIMD_GCC(omp simd)
                for (int64_t e = 0; e < wid; e++)
                    xp[e] = (float)(sp * bp[e]);
            }
        }
    }
    if (blas->set_threads)
        blas->set_threads(saved);
}

/* facs (nfit, n, n) = R^T raw of packed raw (naux, pairs); the Cholesky path overwrites raw on the way.
 * Returns 1 when its block scratch cannot be allocated. */
int gdft_metfac_facs(const gdft_blas *blas, const gdft_metfac *mf, float *raw, int64_t n, float *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    if (!mf->low) {
        gdft_df_facs(blas, raw, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
        return 0;
    }
    if (raw_trsm(blas, mf, n * (n + 1) / 2, raw, 0, nthreads))
        return 1;
    gdft_unpack_ff(raw, mf->nfit, n, facs, nthreads);
    return 0;
}

/* x (naux, m) <- R^T x and x <- R x in double, an exception to the float32 rule: both feed the exchange fitting
 * response, whose differences along the near-null directions of the metric a float32 product loses entirely. The
 * eigendecomposition fallback widens R. Both return 1 when scratch cannot be allocated. */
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
int gdft_metfac_facs_d(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, float *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t pairs = n * (n + 1) / 2;
    if (mf->low) {
        if (raw_trsm(blas, mf, pairs, raw, 1, nthreads))
            return 1;
        gdft_unpack_df(raw, mf->nfit, n, facs, nthreads);
        return 0;
    }
    float *narrow = (float *)raw;
    for (int64_t e = 0; e < mf->naux * pairs; e++) {
        double val;
        memcpy(&val, (const char *)raw + (size_t)e * sizeof(double), sizeof(val));
        const float low = (float)val;
        memcpy((char *)narrow + (size_t)e * sizeof(float), &low, sizeof(low));
    }
    gdft_df_facs(blas, narrow, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
    return 0;
}
