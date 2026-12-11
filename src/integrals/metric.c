/* Coulomb-metric factorization of density fitting and the solves that use it. Built without value-unsafe math: the
 * finiteness checks below must survive and the factorization is the one place the fit relies on IEEE double. */
#include "gdft_hint.h"
#ifdef _OPENMP
#include "../../include/gdft/gdft_trc.h"
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include "gdft_blas.h"
#include "gdft/gdft_la.h"


#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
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
    const int prev_thr = (blas->get_threads && blas->set_threads && nthreads > 1) ? blas->get_threads() : 0;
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
        const int prev_thr = (blas->get_threads && blas->set_threads && nthreads > 1) ? blas->get_threads() : 0;
        if (prev_thr > 0)
            blas->set_threads((int)nthreads);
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

/* x (cnt, naux) <- R x of projections onto the orthonormal factors, R = D L^-T, Cholesky factors only. */
void gdft_metfac_coeff(const gdft_blas *blas, const gdft_metfac *mf, double *x, int64_t cnt) {
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, n, 1.0, mf->lowf, n, x, n);
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t p = 0; p < n; p++)
            x[m * n + p] *= mf->scl[p];
}

enum { TRSM_NB = 256 }; /* L2-resident right-hand sides per threaded triangular solve */

/* Transform raw <- L^-1 D raw (naux, pairs) in place against the equilibrated Cholesky factor.
 * On multithreaded BLAS without set_threads (Accelerate), scale rows in parallel and run one
 * direct BLAS-3 dtrsm in place to avoid OpenMP/GCD oversubscription and strip copies. */
static int raw_trsm(const gdft_blas *blas, const gdft_metfac *mf, int64_t pairs, double *raw, int64_t nthreads) {
    const int64_t n = mf->naux;
    if (n <= 0 || pairs <= 0)
        return 0;
    const double *restrict scl = mf->scl;
    if (!blas->set_threads && !gdft_blas_single_thr()) {
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t p = 0; p < n; p++) {
            const double sp = scl[p];
            double *restrict rp = raw + p * pairs;
            GDFT_SIMD_GCC(omp simd)
            for (int64_t e = 0; e < pairs; e++)
                rp[e] *= sp;
        }
        blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n, pairs, 1.0, mf->low, n, raw, pairs);
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? (int)nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * GDFT_PAD_I32) * sizeof(int));
    if (!fail_pad) {
        gdft_arena_free(fmark);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return 1;
    }
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *blk = gdft_scr(0, (size_t)(n * TRSM_NB) * sizeof(double));
        loc_fail = !blk;
#pragma omp for schedule(dynamic, 1)
        for (int64_t h0 = 0; h0 < pairs; h0 += TRSM_NB) {
            if (loc_fail)
                continue;
            const int64_t wid = pairs - h0 < TRSM_NB ? pairs - h0 : TRSM_NB;
            unsigned char col_nz[TRSM_NB];
            memset(col_nz, 0, (size_t)wid);
            int64_t p0 = n;
            for (int64_t p = 0; p < n; p++) {
                const double sp = scl[p];
                const double *restrict rp = raw + p * pairs + h0;
                double *restrict bp = blk + p * wid;
                unsigned char row_nz = 0;
                int64_t e = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
                const float64x2_t vsp = vdupq_n_f64(sp);
                const float64x2_t vz = vdupq_n_f64(0.0);
                uint64x2_t any_nz = vdupq_n_u64(0);
                for (; e + 2 <= wid; e += 2) {
                    const float64x2_t vv = vld1q_f64(rp + e);
                    vst1q_f64(bp + e, vmulq_f64(vsp, vv));
                    const uint64x2_t neq = veorq_u64(vceqq_f64(vv, vz), vdupq_n_u64(~(uint64_t)0));
                    any_nz = vorrq_u64(any_nz, neq);
                    if (vgetq_lane_u64(neq, 0)) col_nz[e] = 1;
                    if (vgetq_lane_u64(neq, 1)) col_nz[e + 1] = 1;
                }
                row_nz = (unsigned char)((vgetq_lane_u64(any_nz, 0) | vgetq_lane_u64(any_nz, 1)) != 0);
#elif defined(__AVX2__) && defined(__FMA__)
                const __m256d vsp = _mm256_set1_pd(sp);
                const __m256d vz = _mm256_setzero_pd();
                int rmask = 0;
                for (; e + 4 <= wid; e += 4) {
                    const __m256d vv = _mm256_loadu_pd(rp + e);
                    _mm256_storeu_pd(bp + e, _mm256_mul_pd(vsp, vv));
                    const int m = _mm256_movemask_pd(_mm256_cmp_pd(vv, vz, _CMP_NEQ_UQ));
                    rmask |= m;
                    if (m & 1) col_nz[e] = 1;
                    if (m & 2) col_nz[e + 1] = 1;
                    if (m & 4) col_nz[e + 2] = 1;
                    if (m & 8) col_nz[e + 3] = 1;
                }
                row_nz = (unsigned char)(rmask != 0);
#endif
                for (; e < wid; e++) {
                    const double v = rp[e];
                    const unsigned char nz = (unsigned char)(v != 0.0);
                    col_nz[e] |= nz;
                    row_nz |= nz;
                    bp[e] = sp * v;
                }
                if (row_nz && p0 == n)
                    p0 = p;
            }
            int nz_idx[TRSM_NB], n_nz = 0;
            for (int64_t e = 0; e < wid; e++)
                if (col_nz[e])
                    nz_idx[n_nz++] = (int)e;
            if (!n_nz || p0 >= n)
                continue;
            const int64_t nrows = n - p0;
            const double *Lsub = mf->low + p0 * n + p0;
            if (n_nz == wid) {
                double *bsub = blk + p0 * wid;
                blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nrows, wid, 1.0, Lsub, n, bsub, wid);
                for (int64_t p = p0; p < n; p++)
                    memcpy(raw + p * pairs + h0, blk + p * wid, (size_t)wid * sizeof(double));
            } else {
                for (int64_t p = p0; p < n; p++) {
                    const double *src = blk + p * wid;
                    double *dst = blk + (p - p0) * n_nz;
                    for (int k = 0; k < n_nz; k++)
                        dst[k] = src[nz_idx[k]];
                }
                blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nrows, n_nz, 1.0, Lsub, n, blk, n_nz);
                for (int64_t p = p0; p < n; p++) {
                    const double *bp = blk + (p - p0) * n_nz;
                    double *rp = raw + p * pairs + h0;
                    for (int k = 0; k < n_nz; k++)
                        rp[nz_idx[k]] = bp[k];
                }
            }
        }
        fail_pad[gdft_tid() * GDFT_PAD_I32] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * GDFT_PAD_I32];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* x (naux, m) <- R x = D L^-T x in place via double-precision dtrsm, Cholesky factors only */
void gdft_metfac_rx(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    const int64_t n = mf->naux;
    if (!mf->low || m <= 0 || n <= 0)
        return;
    if (!blas->set_threads && !gdft_blas_single_thr()) {
        blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, m, 1.0, mf->low, n, x, m);
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t p = 0; p < n; p++) {
            const double sp = mf->scl[p];
            double *restrict xp = x + p * m;
            GDFT_SIMD_GCC(omp simd)
            for (int64_t e = 0; e < m; e++)
                xp[e] *= sp;
        }
        return;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t h0 = 0; h0 < m; h0 += TRSM_NB) {
            const int64_t wid = m - h0 < TRSM_NB ? m - h0 : TRSM_NB;
            blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n, wid, 1.0, mf->low, n, x + h0, m);
            for (int64_t p = 0; p < n; p++) {
                const double sp = mf->scl[p];
                double *restrict xp = x + p * m + h0;
                GDFT_SIMD_GCC(omp simd)
                for (int64_t e = 0; e < wid; e++)
                    xp[e] *= sp;
            }
        }
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
}

int gdft_metfac_facs(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    if (!mf->low) {
        gdft_df_facs(blas, raw, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
        return 0;
    }
    if (raw_trsm(blas, mf, n * (n + 1) / 2, raw, nthreads))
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
    if (!mf->low)
        return rm12_apply(blas, mf, 1, m, x, out);
    if (raw_trsm(blas, mf, m, x, nthreads))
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
/* Unpack packed lower-triangle src(pairs) into full symmetric matrix full(n, n). */
static void unpack_sym_slice(const double *restrict src, double *restrict full, int64_t n) {
    enum { _UNP_TILE = 32 };
    int64_t off = 0;
    for (int64_t i = 0; i < n; i++) {
        memcpy(full + i * n, src + off, (size_t)(i + 1) * sizeof(double));
        off += i + 1;
    }
    for (int64_t i0 = 0; i0 < n; i0 += _UNP_TILE) {
        const int64_t i1 = i0 + _UNP_TILE < n ? i0 + _UNP_TILE : n;
        for (int64_t j0 = 0; j0 <= i0; j0 += _UNP_TILE) {
            const int64_t j1 = j0 + _UNP_TILE < n ? j0 + _UNP_TILE : n;
            for (int64_t i = i0; i < i1; i++) {
                const int64_t jlim = j1 < i ? j1 : i;
                const double *restrict row = full + i * n;
                for (int64_t j = j0; j < jlim; j++)
                    full[j * n + i] = row[j];
            }
        }
    }
}

int gdft_metfac_facs_d(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t pairs = n * (n + 1) / 2;
    if (mf->low) {
        if (raw_trsm(blas, mf, pairs, raw, nthreads))
            return 1;
        if (raw == facs) {
            /* In-place reverse-pass parallel unpack fused into a single OpenMP team:
             * dst(p) = [p*nn, (p+1)*nn) lies strictly above src(0..p1-1) whenever p0*nn >= p1*pairs. */
            const int64_t nn = n * n, nfit = mf->nfit;
            int64_t npass = 0, p1 = nfit;
            while (p1 > 2 && n >= 3) {
                int64_t p0 = (p1 * pairs + nn - 1) / nn;
                if (p0 < 2)
                    p0 = 2;
                if (p0 >= p1)
                    break;
                npass++;
                p1 = p0;
            }
            const gdft_mark umk = gdft_arena_mark();
            int64_t *pass_p0 = npass > 0 ? gdft_take((size_t)npass * sizeof(int64_t)) : NULL;
            int64_t *pass_p1 = npass > 0 ? gdft_take((size_t)npass * sizeof(int64_t)) : NULL;
            double *head = p1 > 0 ? gdft_take((size_t)(p1 * pairs) * sizeof(double)) : NULL;
            if ((npass > 0 && (!pass_p0 || !pass_p1)) || (p1 > 0 && !head)) {
                gdft_arena_free(umk);
                return 1;
            }
            int64_t cur = nfit;
            for (int64_t pi = 0; pi < npass; pi++) {
                int64_t p0 = (cur * pairs + nn - 1) / nn;
                if (p0 < 2)
                    p0 = 2;
                pass_p0[pi] = p0;
                pass_p1[pi] = cur;
                cur = p0;
            }
            if (p1 > 0)
                memcpy(head, raw, (size_t)(p1 * pairs) * sizeof(double));
            const int64_t nth = nthreads > 1 ? nthreads : 1;
            (void)nth;
#pragma omp parallel num_threads(nth)
            {
                GDFT_SPAN_WORK("ints");
                for (int64_t pi = 0; pi < npass; pi++) {
                    const int64_t pp0 = pass_p0[pi], pp1 = pass_p1[pi];
#pragma omp for schedule(static)
                    for (int64_t m = pp0; m < pp1; m++)
                        unpack_sym_slice(raw + m * pairs, facs + m * nn, n);
                }
                if (p1 > 0) {
#pragma omp for schedule(static) nowait
                    for (int64_t m = 0; m < p1; m++)
                        unpack_sym_slice(head + m * pairs, facs + m * nn, n);
                }
            }
            gdft_arena_free(umk);
        } else {
            gdft_unpack_df(raw, mf->nfit, n, facs, nthreads);
        }
        return 0;
    }
    gdft_df_facs(blas, raw, mf->rm12, mf->naux, mf->nfit, n, facs, nthreads);
    return 0;
}

void *gdft_big_alloc(size_t bytes);

int gdft_metfac_facs_pk(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t nsig,
    double **out_ptr, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nsig", nsig);
    *out_ptr = NULL;
    if (nsig <= 0 || mf->nfit <= 0) {
        *out_ptr = raw;
        return 0;
    }
    if (mf->low) {
        if (raw_trsm(blas, mf, nsig, raw, nthreads))
            return 1;
        *out_ptr = raw;
        return 0;
    }
    const int64_t naux = mf->naux, nfit = mf->nfit;
    double *out = gdft_big_alloc((size_t)(nfit * nsig) * sizeof(double));
    if (!out)
        return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads > 1 ? (int)nthreads : 1);
    enum { _PK_COLS = 256 };
    for (int64_t k0 = 0; k0 < nfit; k0 += _PK_COLS) {
        const int64_t kb = nfit - k0 < _PK_COLS ? nfit - k0 : _PK_COLS;
        int64_t last = naux;
        for (int zero = 1; last > 0; last--) {
            for (int64_t k = k0; k < k0 + kb; k++)
                if (mf->rm12[(last - 1) * nfit + k] != 0.0)
                    zero = 0;
            if (!zero)
                break;
        }
        if (last > 0)
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, kb, nsig, last, 1.0,
                mf->rm12 + k0, nfit, raw, nsig, 0.0, out + k0 * nsig, nsig);
        else
            memset(out + k0 * nsig, 0, (size_t)(kb * nsig) * sizeof(double));
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    *out_ptr = out;
    return 0;
}

/* Two-step pivoted Cholesky decomposition (Folkestad, Kjonstad, Koch, JCP 150, 194112, 2019).
 * First selects pivots solely from updated diagonals, then builds orthogonal Cholesky vectors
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
    (void)nth;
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
