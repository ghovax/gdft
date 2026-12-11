#include "../../include/gdft/gdft_parallel.h"
#include "../../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"

/* Declarations shared by the Coulomb and exchange contraction sources. */

void gdft_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output,
    int64_t nthreads);
void gdft_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output,
    int64_t nthreads);
void gdft_trans_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk,
    double *output, int64_t nthreads);
void gdft_3c_stream_proj(const gdft_blas *blas, const void *stream, const double *dens, int64_t cnt, double *proj, int64_t nthreads);
void gdft_3c_stream_acc(const gdft_blas *blas, const void *stream, const double *proj, int64_t cnt, double *coul, int64_t nthreads);
void gdft_trans_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk,
    double *output, int64_t nthreads);
void gdft_unpack_d(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_f(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_df(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_ff(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_ex_tensor(const double *eri, const double *dens, int64_t n, double *output, int64_t nthreads);

/* c = alpha op(a) op(b) + beta c, row-major */
static inline void mul(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc) {
    GDFT_SPAN_FN("ints");
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a, lda, b, ldb,
        beta, c, ldc);
}

/* c = op(a) op(b) + beta c, row-major, in the storage precision of the fitted factors. */
static inline void mul_f(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
    int64_t ldc) {
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a, lda, b,
        ldb, beta, c, ldc);
}
/* c += alpha a b^T */
static inline void mul_f_add(const gdft_blas *blas, int64_t m, int64_t n, int64_t k, double alpha, const double *a,
    int64_t lda, const double *b, int64_t ldb, double *c, int64_t ldc) {
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, n, k, alpha, a, lda, b, ldb, 1.0, c, ldc);
}

/* Coulomb and exchange of density stacks from the in-core four-center tensor (n, n, n, n). */

void gdft_conv_coul(const gdft_blas *restrict blas, const double *eri, const double *dens, int64_t cnt, int64_t n,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    (void)nthreads;
    mul(blas, 0, 0, cnt, n * n, n * n, dens, n * n, eri, n * n, 0.0, out, n * n);
}

void gdft_conv_k(const double *restrict eri, const double *restrict dens, int64_t cnt, int64_t n, double *restrict out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    for (int64_t c = 0; c < cnt; c++)
        gdft_ex_tensor(eri, dens + c * n * n, n, out + c * n * n, nthreads);
}

/* K(L R_c^T): left (n, k), right (count, n, k) */
void gdft_conv_tk(const gdft_blas *restrict blas, const double *eri, const double *left,
    const double *right, int64_t cnt, int64_t n, int64_t k, double *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    double *dens = scr(0, n * n);
    for (int64_t c = 0; c < cnt; c++) {
        mul(blas, 0, 1, n, n, k, left, k, right + c * n * k, k, 0.0, dens, n);
        gdft_ex_tensor(eri, dens, n, out + c * n * n, nthreads);
    }
}

/* Density-fitted Coulomb builds over stored float32 factors, full symmetric (naux, n, n) or packed lower triangles
 * (naux, pairs). Both layouts are streamed as lower triangles only. Threads own disjoint row ranges of the orbital-pair
 * triangle, so a block of fitting functions is read from memory once: every thread projects the block on its own pairs,
 * the partial projections are summed in thread order, and the same block, still in cache, is expanded into the rows the
 * thread owns. No per-thread copy of J exists and the result does not depend on scheduling. */
#ifdef _OPENMP
#endif

enum { COL_BLK = 1024 }; /* columns per worker of the metric back-transformation */
enum { OWN_BYTES = 1 << 20,
    ROWS_LEAST = 4,
    ROWS_MOST = 128 }; /* cache footprint of one block per thread */

/* Lower triangle in tril order with off-diagonal elements doubled, so packed dot products equal full ones. */
static void pack_dens(const double *restrict dens, int64_t cnt, int64_t n, double *restrict pack, int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
    (void)nthreads;
#pragma omp parallel num_threads(nthreads > 1 ? (int)nthreads : 1)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t m = 0; m < cnt; m++)
            for (int64_t i = 0; i < n; i++) {
                const double *restrict slice = dens + m * n * n;
                double *restrict out = pack + m * pairs + i * (i + 1) / 2;
                for (int64_t j = 0; j < i; j++)
                    out[j] = slice[i * n + j] + slice[j * n + i];
                out[i] = slice[i * n + i];
            }
    }
}

/* First orbital row of thread t when the triangle is split into shares of equal pair count. */
static void apply_imet(const gdft_blas *restrict blas, const double *r, int64_t naux, int64_t nfit, int64_t cnt,
    double *x) {
    double *half = scr(4, cnt * nfit);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, nfit, naux, 1.0, x, naux, r, nfit, 0.0, half, nfit);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, naux, nfit, 1.0, half, nfit, r, nfit, 0.0, x, naux);
}

/* Single-density unpacked Coulomb projection and symmetric lower-triangle J accumulation.
 * Processes 2 fitting vectors per strip so both slices stay L2-resident across projection and
 * accumulation on both ARM64 and Zen 3 while halving d2 and local-triangle traffic. */
static inline void dot4_simd(const double *restrict b0, const double *restrict b1,
    const double *restrict b2, const double *restrict b3, const double *restrict dv, int64_t len,
    double *restrict o0, double *restrict o1, double *restrict o2, double *restrict o3) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int64_t k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
    float64x2_t c2 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    for (; k + 4 <= len; k += 4) {
        const float64x2_t d0 = vld1q_f64(dv + k);
        const float64x2_t d1 = vld1q_f64(dv + k + 2);
        a0 = vfmaq_f64(a0, vld1q_f64(b0 + k), d0);
        c0 = vfmaq_f64(c0, vld1q_f64(b0 + k + 2), d1);
        a1 = vfmaq_f64(a1, vld1q_f64(b1 + k), d0);
        c1 = vfmaq_f64(c1, vld1q_f64(b1 + k + 2), d1);
        a2 = vfmaq_f64(a2, vld1q_f64(b2 + k), d0);
        c2 = vfmaq_f64(c2, vld1q_f64(b2 + k + 2), d1);
        a3 = vfmaq_f64(a3, vld1q_f64(b3 + k), d0);
        c3 = vfmaq_f64(c3, vld1q_f64(b3 + k + 2), d1);
    }
    a0 = vaddq_f64(a0, c0);
    a1 = vaddq_f64(a1, c1);
    a2 = vaddq_f64(a2, c2);
    a3 = vaddq_f64(a3, c3);
    s0 = vaddvq_f64(a0);
    s1 = vaddvq_f64(a1);
    s2 = vaddvq_f64(a2);
    s3 = vaddvq_f64(a3);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (; k + 4 <= len; k += 4) {
        const __m256d d0 = _mm256_loadu_pd(dv + k);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(b0 + k), d0, a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(b1 + k), d0, a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(b2 + k), d0, a2);
        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(b3 + k), d0, a3);
    }
    double t[4];
    _mm256_storeu_pd(t, a0); s0 = (t[0] + t[1]) + (t[2] + t[3]);
    _mm256_storeu_pd(t, a1); s1 = (t[0] + t[1]) + (t[2] + t[3]);
    _mm256_storeu_pd(t, a2); s2 = (t[0] + t[1]) + (t[2] + t[3]);
    _mm256_storeu_pd(t, a3); s3 = (t[0] + t[1]) + (t[2] + t[3]);
#else
    for (; k < len; k++) {
        const double d = dv[k];
        s0 += b0[k] * d;
        s1 += b1[k] * d;
        s2 += b2[k] * d;
        s3 += b3[k] * d;
    }
#endif
    for (; k < len; k++) {
        const double d = dv[k];
        s0 += b0[k] * d;
        s1 += b1[k] * d;
        s2 += b2[k] * d;
        s3 += b3[k] * d;
    }
    *o0 += s0; *o1 += s1; *o2 += s2; *o3 += s3;
}

static inline double dot1_simd(const double *restrict bp, const double *restrict dv, int64_t len) {
    double s = 0.0;
    int64_t k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    for (; k + 4 <= len; k += 4) {
        a0 = vfmaq_f64(a0, vld1q_f64(bp + k), vld1q_f64(dv + k));
        a1 = vfmaq_f64(a1, vld1q_f64(bp + k + 2), vld1q_f64(dv + k + 2));
    }
    s = vaddvq_f64(vaddq_f64(a0, a1));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (; k + 8 <= len; k += 8) {
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(bp + k), _mm256_loadu_pd(dv + k), a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(bp + k + 4), _mm256_loadu_pd(dv + k + 4), a1);
    }
    double t[4];
    _mm256_storeu_pd(t, _mm256_add_pd(a0, a1));
    s = (t[0] + t[1]) + (t[2] + t[3]);
#else
    for (; k < len; k++)
        s += bp[k] * dv[k];
#endif
    for (; k < len; k++)
        s += bp[k] * dv[k];
    return s;
}

static inline void axpy4_simd(double *restrict dst, int64_t len,
    double g0, const double *restrict b0, double g1, const double *restrict b1,
    double g2, const double *restrict b2, double g3, const double *restrict b3) {
    int64_t j = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v0 = vdupq_n_f64(g0), v1 = vdupq_n_f64(g1);
    const float64x2_t v2 = vdupq_n_f64(g2), v3 = vdupq_n_f64(g3);
    for (; j + 4 <= len; j += 4) {
        float64x2_t p0 = vmulq_f64(v0, vld1q_f64(b0 + j));
        float64x2_t q0 = vmulq_f64(v0, vld1q_f64(b0 + j + 2));
        float64x2_t p2 = vmulq_f64(v2, vld1q_f64(b2 + j));
        float64x2_t q2 = vmulq_f64(v2, vld1q_f64(b2 + j + 2));
        p0 = vfmaq_f64(p0, v1, vld1q_f64(b1 + j));
        q0 = vfmaq_f64(q0, v1, vld1q_f64(b1 + j + 2));
        p2 = vfmaq_f64(p2, v3, vld1q_f64(b3 + j));
        q2 = vfmaq_f64(q2, v3, vld1q_f64(b3 + j + 2));
        vst1q_f64(dst + j, vaddq_f64(vld1q_f64(dst + j), vaddq_f64(p0, p2)));
        vst1q_f64(dst + j + 2, vaddq_f64(vld1q_f64(dst + j + 2), vaddq_f64(q0, q2)));
    }
    for (; j + 2 <= len; j += 2) {
        float64x2_t p0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(b0 + j)), v1, vld1q_f64(b1 + j));
        float64x2_t p2 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(b2 + j)), v3, vld1q_f64(b3 + j));
        vst1q_f64(dst + j, vaddq_f64(vld1q_f64(dst + j), vaddq_f64(p0, p2)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v0 = _mm256_set1_pd(g0), v1 = _mm256_set1_pd(g1);
    const __m256d v2 = _mm256_set1_pd(g2), v3 = _mm256_set1_pd(g3);
    for (; j + 4 <= len; j += 4) {
        __m256d p0 = _mm256_fmadd_pd(v1, _mm256_loadu_pd(b1 + j), _mm256_mul_pd(v0, _mm256_loadu_pd(b0 + j)));
        __m256d p2 = _mm256_fmadd_pd(v3, _mm256_loadu_pd(b3 + j), _mm256_mul_pd(v2, _mm256_loadu_pd(b2 + j)));
        _mm256_storeu_pd(dst + j, _mm256_add_pd(_mm256_loadu_pd(dst + j), _mm256_add_pd(p0, p2)));
    }
#else
    for (; j < len; j++)
        dst[j] += (g0 * b0[j] + g1 * b1[j]) + (g2 * b2[j] + g3 * b3[j]);
#endif
    for (; j < len; j++)
        dst[j] += (g0 * b0[j] + g1 * b1[j]) + (g2 * b2[j] + g3 * b3[j]);
}

static inline void axpy1_simd(double *restrict dst, int64_t len, double g, const double *restrict bp) {
    int64_t j = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t vg = vdupq_n_f64(g);
    for (; j + 4 <= len; j += 4) {
        vst1q_f64(dst + j, vfmaq_f64(vld1q_f64(dst + j), vg, vld1q_f64(bp + j)));
        vst1q_f64(dst + j + 2, vfmaq_f64(vld1q_f64(dst + j + 2), vg, vld1q_f64(bp + j + 2)));
    }
    for (; j + 2 <= len; j += 2)
        vst1q_f64(dst + j, vfmaq_f64(vld1q_f64(dst + j), vg, vld1q_f64(bp + j)));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vg = _mm256_set1_pd(g);
    for (; j + 4 <= len; j += 4)
        _mm256_storeu_pd(dst + j, _mm256_fmadd_pd(vg, _mm256_loadu_pd(bp + j), _mm256_loadu_pd(dst + j)));
#else
    for (; j < len; j++)
        dst[j] += g * bp[j];
#endif
    for (; j < len; j++)
        dst[j] += g * bp[j];
}

static const double _DF_PROJ_SKIP_TOL = 1e-14;

#include "df_pk.h"

static void df_coul_pk_one(const gdft_df_pk *restrict pk, const double *restrict dens,
    double *restrict proj, double *restrict coul, int64_t nthreads) {
    const int64_t n = pk->n, nfit = pk->nfit, nsig = pk->nsig;
    const int64_t sig_pad = gdft_pad_dbl(nsig > 0 ? nsig : 1);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    const int64_t nblk4 = nfit / 4;
    const int32_t *restrict pi = pk->pair_i, *restrict pj = pk->pair_j;
    const double *restrict data = pk->data;
    const gdft_mark jmk = gdft_arena_mark();
    double *d_sig = gdft_take((size_t)(nsig > 0 ? nsig : 1) * sizeof(double));
    double *parts = coul ? gdft_take((size_t)(nth * sig_pad) * sizeof(double)) : NULL;
    if (!d_sig || (coul && !parts)) {
        gdft_arena_free(jmk);
        return;
    }
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static)
        for (int64_t s = 0; s < nsig; s++) {
            const int64_t i = pi[s], j = pj[s];
            d_sig[s] = (i == j) ? dens[i * n + i] : 2.0 * dens[i * n + j];
        }
        const int tid = THREAD_ID();
        double *restrict loc = parts ? parts + (int64_t)tid * sig_pad : NULL;
        if (loc && nsig > 0)
            memset(loc, 0, (size_t)nsig * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t b = 0; b < nblk4; b++) {
            const int64_t p = b * 4;
            const double *restrict b0 = data + p * nsig;
            const double *restrict b1 = b0 + nsig;
            const double *restrict b2 = b1 + nsig;
            const double *restrict b3 = b2 + nsig;
            double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
            dot4_simd(b0, b1, b2, b3, d_sig, nsig, &g0, &g1, &g2, &g3);
            proj[p] = g0;
            proj[p + 1] = g1;
            proj[p + 2] = g2;
            proj[p + 3] = g3;
            if (loc && (fabs(g0) > _DF_PROJ_SKIP_TOL || fabs(g1) > _DF_PROJ_SKIP_TOL
                        || fabs(g2) > _DF_PROJ_SKIP_TOL || fabs(g3) > _DF_PROJ_SKIP_TOL))
                axpy4_simd(loc, nsig, g0, b0, g1, b1, g2, b2, g3, b3);
        }
#pragma omp for schedule(static)
        for (int64_t p = nblk4 * 4; p < nfit; p++) {
            const double *restrict bp = data + p * nsig;
            const double g = dot1_simd(bp, d_sig, nsig);
            proj[p] = g;
            if (loc && fabs(g) > _DF_PROJ_SKIP_TOL)
                axpy1_simd(loc, nsig, g, bp);
        }
        if (coul) {
#pragma omp for schedule(static)
            for (int64_t s = 0; s < nsig; s++) {
                double sum = parts[s];
                for (int64_t t = 1; t < nth; t++)
                    sum += parts[t * sig_pad + s];
                parts[s] = sum;
            }
        }
    }
    if (coul) {
        memset(coul, 0, (size_t)(n * n) * sizeof(double));
        for (int64_t s = 0; s < nsig; s++) {
            const int64_t i = pi[s], j = pj[s];
            const double v = parts[s];
            coul[i * n + j] = v;
            coul[j * n + i] = v;
        }
    }
    gdft_arena_free(jmk);
}

static void df_coul_pk_many(const gdft_blas *restrict blas, const gdft_df_pk *restrict pk,
    const double *restrict dens, int64_t cnt, double *restrict proj, double *restrict coul) {
    const int64_t n = pk->n, nn = n * n, nfit = pk->nfit, nsig = pk->nsig;
    const int32_t *restrict pi = pk->pair_i, *restrict pj = pk->pair_j;
    const gdft_mark jmk = gdft_arena_mark();
    double *dsig = gdft_take((size_t)(cnt * (nsig > 0 ? nsig : 1)) * sizeof(double));
    double *csig = coul ? gdft_take((size_t)(cnt * (nsig > 0 ? nsig : 1)) * sizeof(double)) : NULL;
    if (!dsig || (coul && !csig)) {
        gdft_arena_free(jmk);
        return;
    }
    for (int64_t c = 0; c < cnt; c++) {
        const double *dc = dens + c * nn;
        double *ds = dsig + c * nsig;
        for (int64_t s = 0; s < nsig; s++) {
            const int64_t i = pi[s], j = pj[s];
            ds[s] = (i == j) ? dc[i * n + i] : 2.0 * dc[i * n + j];
        }
    }
    if (nsig > 0)
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, nfit, nsig, 1.0, dsig, nsig, pk->data, nsig, 0.0, proj, nfit);
    else
        memset(proj, 0, (size_t)(cnt * nfit) * sizeof(double));
    if (coul) {
        if (nsig > 0)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, nsig, nfit, 1.0, proj, nfit, pk->data, nsig, 0.0, csig, nsig);
        memset(coul, 0, (size_t)(cnt * nn) * sizeof(double));
        for (int64_t c = 0; c < cnt; c++) {
            const double *cs = csig + c * nsig;
            double *cc = coul + c * nn;
            for (int64_t s = 0; s < nsig; s++) {
                const int64_t i = pi[s], j = pj[s];
                const double v = cs[s];
                cc[i * n + j] = v;
                cc[j * n + i] = v;
            }
        }
    }
    gdft_arena_free(jmk);
}

static void df_coul_full_one(const double *restrict stor, int64_t nfit, int64_t n,
    const double *restrict dens, double *restrict proj, double *restrict coul, int64_t nthreads) {
    const int64_t nn = n * n, pairs = n * (n + 1) / 2, tri_pad = gdft_pad_dbl(pairs);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    const int64_t nblk4 = nfit / 4;
    const gdft_mark jmk = gdft_arena_mark();
    double *d2 = gdft_take((size_t)pairs * sizeof(double));
    double *parts = coul ? gdft_take((size_t)(nth * tri_pad) * sizeof(double)) : NULL;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            const double *restrict dr = dens + i * n;
            double *restrict d2r = d2 + (size_t)(i * (i + 1) / 2);
            for (int64_t j = 0; j < i; j++)
                d2r[j] = 2.0 * dr[j];
            d2r[i] = dr[i];
        }
        const int tid = THREAD_ID();
        double *restrict loc = parts ? parts + (int64_t)tid * tri_pad : NULL;
        if (loc)
            memset(loc, 0, (size_t)pairs * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t b = 0; b < nblk4; b++) {
            const int64_t p = b * 4;
            const double *restrict b0 = stor + p * nn;
            const double *restrict b1 = b0 + nn;
            const double *restrict b2 = b1 + nn;
            const double *restrict b3 = b2 + nn;
            double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
            size_t tri = 0;
            for (int64_t i = 0; i < n; i++) {
                const int64_t ro = i * n;
                dot4_simd(b0 + ro, b1 + ro, b2 + ro, b3 + ro, d2 + tri, i + 1, &g0, &g1, &g2, &g3);
                tri += (size_t)(i + 1);
            }
            proj[p] = g0; proj[p + 1] = g1; proj[p + 2] = g2; proj[p + 3] = g3;
            if (loc && (fabs(g0) > _DF_PROJ_SKIP_TOL || fabs(g1) > _DF_PROJ_SKIP_TOL
                        || fabs(g2) > _DF_PROJ_SKIP_TOL || fabs(g3) > _DF_PROJ_SKIP_TOL)) {
                size_t ltri = 0;
                for (int64_t i = 0; i < n; i++) {
                    const int64_t ro = i * n;
                    axpy4_simd(loc + ltri, i + 1, g0, b0 + ro, g1, b1 + ro, g2, b2 + ro, g3, b3 + ro);
                    ltri += (size_t)(i + 1);
                }
            }
        }
#pragma omp for schedule(static)
        for (int64_t p = nblk4 * 4; p < nfit; p++) {
            const double *restrict bp = stor + p * nn;
            double g = 0.0;
            size_t tri = 0;
            for (int64_t i = 0; i < n; i++) {
                g += dot1_simd(bp + i * n, d2 + tri, i + 1);
                tri += (size_t)(i + 1);
            }
            proj[p] = g;
            if (loc && fabs(g) > _DF_PROJ_SKIP_TOL) {
                size_t ltri = 0;
                for (int64_t i = 0; i < n; i++) {
                    axpy1_simd(loc + ltri, i + 1, g, bp + i * n);
                    ltri += (size_t)(i + 1);
                }
            }
        }
        if (coul && parts) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; i++) {
                const size_t base = (size_t)(i * (i + 1) / 2);
                double *restrict cr = coul + i * n;
                memcpy(cr, parts + base, (size_t)(i + 1) * sizeof(double));
                for (int64_t t = 1; t < nth; t++)
                    axpy1_simd(cr, i + 1, 1.0, parts + t * tri_pad + base);
            }
            enum { MIRROR_TILE = 32 };
            const int64_t ntb = (n + MIRROR_TILE - 1) / MIRROR_TILE;
#pragma omp for schedule(guided) nowait
            for (int64_t bi = 0; bi < ntb; bi++) {
                const int64_t i0 = bi * MIRROR_TILE;
                const int64_t i1 = i0 + MIRROR_TILE < n ? i0 + MIRROR_TILE : n;
                for (int64_t j0 = 0; j0 <= i0; j0 += MIRROR_TILE) {
                    const int64_t j1 = j0 + MIRROR_TILE < n ? j0 + MIRROR_TILE : n;
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t jlim = j1 < i ? j1 : i;
                        const double *restrict src = coul + i * n;
                        for (int64_t j = j0; j < jlim; j++)
                            coul[j * n + i] = src[j];
                    }
                }
            }
        }
    }
    gdft_arena_free(jmk);
}

/* Single-density packed projection proj[p] = sum_k stor[p, k] * compact[k],
 * fused with lower-triangle density packing and 4-row SIMD strip mining. */
static void df_coul_pack_proj(const double *restrict stor, int64_t naux, int64_t n,
    const double *restrict dens, double *restrict compact, double *restrict proj, int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
    const int64_t nblk4 = naux / 4;
    (void)nthreads;
#pragma omp parallel num_threads(nthreads > 1 ? (int)nthreads : 1)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided)
        for (int64_t i = 0; i < n; i++) {
            double *restrict out = compact + i * (i + 1) / 2;
            const double *restrict row = dens + i * n;
            for (int64_t j = 0; j < i; j++)
                out[j] = row[j] + dens[j * n + i];
            out[i] = row[i];
        }
#pragma omp for schedule(static)
        for (int64_t b = 0; b < nblk4; b++) {
            const int64_t p = b * 4;
            const double *restrict b0 = stor + p * pairs;
            const double *restrict b1 = b0 + pairs;
            const double *restrict b2 = b1 + pairs;
            const double *restrict b3 = b2 + pairs;
            double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
            dot4_simd(b0, b1, b2, b3, compact, pairs, &g0, &g1, &g2, &g3);
            proj[p] = g0; proj[p + 1] = g1; proj[p + 2] = g2; proj[p + 3] = g3;
        }
#pragma omp for schedule(static) nowait
        for (int64_t p = nblk4 * 4; p < naux; p++) {
            const double *restrict bp = stor + p * pairs;
            proj[p] = dot1_simd(bp, compact, pairs);
        }
    }
}

/* Single-density packed J accumulation directly into symmetric coul(n, n).
 * Filters negligible symmetry-zero auxiliary coefficients and streams stor(naux, pairs)
 * sequentially per thread in 4-row SIMD strips with L2-friendly k-blocking. */
static void df_coul_pack_acc(const double *restrict stor, int64_t naux, int64_t n,
    const double *restrict proj, double *restrict coul, int64_t nthreads) {
    enum { K_BLK = 16384, P_BLK = 64, MIRROR_TILE = 32 };
    const int64_t pairs = n * (n + 1) / 2;
    const int64_t tri_pad = gdft_pad_dbl(pairs);
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    const gdft_mark amk = gdft_arena_mark();
    int64_t *nz_p = gdft_take((size_t)naux * sizeof(int64_t));
    double *nz_g = gdft_take((size_t)naux * sizeof(double));
    double *parts = gdft_take((size_t)(nth * tri_pad) * sizeof(double));
    if (!nz_p || !nz_g || !parts) {
        gdft_arena_free(amk);
        memset(coul, 0, (size_t)(n * n) * sizeof(double));
        return;
    }
    int64_t nnz = 0;
    for (int64_t p = 0; p < naux; p++)
        if (fabs(proj[p]) > _DF_PROJ_SKIP_TOL) {
            nz_p[nnz] = p;
            nz_g[nnz] = proj[p];
            nnz++;
        }
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        GDFT_SPAN_WORK("ints");
        const int tid = THREAD_ID();
        double *restrict loc = parts + (int64_t)tid * tri_pad;
        memset(loc, 0, (size_t)pairs * sizeof(double));
        const int64_t r_beg = (nnz * (int64_t)tid) / nth;
        const int64_t r_end = (nnz * (int64_t)(tid + 1)) / nth;
        for (int64_t rb = r_beg; rb < r_end; rb += P_BLK) {
            const int64_t re = rb + P_BLK < r_end ? rb + P_BLK : r_end;
            for (int64_t k0 = 0; k0 < pairs; k0 += K_BLK) {
                const int64_t len = pairs - k0 < K_BLK ? pairs - k0 : K_BLK;
                double *restrict lr = loc + k0;
                int64_t r = rb;
                for (; r + 4 <= re; r += 4) {
                    axpy4_simd(lr, len,
                        nz_g[r], stor + nz_p[r] * pairs + k0,
                        nz_g[r + 1], stor + nz_p[r + 1] * pairs + k0,
                        nz_g[r + 2], stor + nz_p[r + 2] * pairs + k0,
                        nz_g[r + 3], stor + nz_p[r + 3] * pairs + k0);
                }
                for (; r < re; r++)
                    axpy1_simd(lr, len, nz_g[r], stor + nz_p[r] * pairs + k0);
            }
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            const size_t base = (size_t)(i * (i + 1) / 2);
            double *restrict cr = coul + i * n;
            memcpy(cr, parts + base, (size_t)(i + 1) * sizeof(double));
            for (int64_t t = 1; t < nth; t++)
                axpy1_simd(cr, i + 1, 1.0, parts + t * tri_pad + base);
        }
        const int64_t ntb = (n + MIRROR_TILE - 1) / MIRROR_TILE;
#pragma omp for schedule(guided) nowait
        for (int64_t bi = 0; bi < ntb; bi++) {
            const int64_t i0 = bi * MIRROR_TILE;
            const int64_t i1 = i0 + MIRROR_TILE < n ? i0 + MIRROR_TILE : n;
            for (int64_t j0 = 0; j0 <= i0; j0 += MIRROR_TILE) {
                const int64_t j1 = j0 + MIRROR_TILE < n ? j0 + MIRROR_TILE : n;
                for (int64_t i = i0; i < i1; i++) {
                    const int64_t jlim = j1 < i ? j1 : i;
                    const double *restrict src = coul + i * n;
                    for (int64_t j = j0; j < jlim; j++)
                        coul[j * n + i] = src[j];
                }
            }
        }
    }
    gdft_arena_free(amk);
}

/* Fitting coefficients and, when coul is not null, J (cnt, n, n) of every density. */
void gdft_df_coul_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, int64_t pack, const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t naux = mf->naux, nfit = mf->nfit;
    const int is_stream = gdft_df_store_is_stream(store);
    const int use_pack = (pack != 0 || is_stream);
    const int64_t rows = use_pack ? naux : nfit, pairs = n * (n + 1) / 2;
    double *proj = scr(7, cnt * rows);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads > 1 ? (int)nthreads : 1);
    if (!use_pack && gdft_df_store_is_pk(store)) {
        if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0) {
            if (blas->set_threads)
                blas->set_threads(saved);
            return;
        }
        const gdft_df_pk *pk = gdft_df_store_pk_ptr(store);
        if (cnt == 1)
            df_coul_pk_one(pk, dens, proj, coul, nthreads);
        else
            df_coul_pk_many(blas, pk, dens, cnt, proj, coul);
    } else if (!use_pack && cnt == 1) {
        df_coul_full_one(store->u.dense, nfit, n, dens, proj, coul, nthreads);
    } else if (!use_pack) {
        const int64_t nn = n * n;
        const double *stor = store->u.dense;
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, nfit, nn, 1.0, dens, nn, stor, nn, 0.0, proj, nfit);
        if (coul)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, nn, nfit, 1.0, proj, nfit, stor, nn, 0.0, coul, nn);
    } else {
        if (is_stream) {
            gdft_3c_stream_proj(blas, store->u.stream, dens, cnt, proj, nthreads);
        } else {
            const double *stor = store->u.dense;
            double *compact = scr(12, cnt * pairs);
            if (cnt == 1) {
                df_coul_pack_proj(stor, naux, n, dens, compact, proj, nthreads);
            } else {
                pack_dens(dens, cnt, n, compact, nthreads);
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, naux, pairs, 1.0, compact, pairs, stor, pairs, 0.0, proj, naux);
            }
        }
        if (mf->low || mf->h2_ulv)
            gdft_metfac_solve(blas, mf, proj, cnt);
        else
            apply_imet(blas, mf->rm12, naux, nfit, cnt, proj);
        if (coul) {
            if (is_stream) {
                gdft_3c_stream_acc(blas, store->u.stream, proj, cnt, coul, nthreads);
            } else if (cnt == 1) {
                df_coul_pack_acc(store->u.dense, naux, n, proj, coul, nthreads);
            } else {
                const double *stor = store->u.dense;
                double *cpack = scr(13, cnt * pairs);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, pairs, naux, 1.0, proj, naux, stor, pairs, 0.0, cpack, pairs);
                gdft_unpack_df(cpack, cnt, n, coul, nthreads);
            }
        }
    }
    if (coeffs_out) {
        if (use_pack) {
            memcpy(coeffs_out, proj, (size_t)(cnt * rows) * sizeof(double));
        } else if (mf->h2_ulv) {
            memcpy(coeffs_out, proj, (size_t)(cnt * naux) * sizeof(double));
            gdft_metfac_coeff(blas, mf, coeffs_out, cnt);
        } else if (mf->low) {
            memcpy(coeffs_out, proj, (size_t)(cnt * naux) * sizeof(double));
            blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, naux, 1.0, mf->low, naux, coeffs_out, naux);
            for (int64_t m = 0; m < cnt; m++)
                for (int64_t p = 0; p < naux; p++)
                    coeffs_out[m * naux + p] *= mf->scl[p];
        } else {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, naux, nfit, 1.0, proj, nfit, mf->rm12, nfit, 0.0, coeffs_out, naux);
        }
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
}

void gdft_df_coul(const gdft_blas *restrict blas, const double *stor, const gdft_metfac *restrict mf, int64_t n, int64_t pack,
    const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads) {
    gdft_df_store s = { 0 };
    if (stor) {
        if (pack == 2) {
            s.kind = GDFT_DF_STORE_STREAM;
            s.u.stream = (void *)stor;
        } else {
            s.kind = GDFT_DF_STORE_DENSE;
            s.u.dense = (double *)stor;
        }
    }
    gdft_df_coul_store(blas, &s, mf, n, pack, dens, cnt, coeffs_out, coul, nthreads);
}

/* factors (nfit, n, n) = R^T storage of packed storage (naux, pairs). The product runs in double because R has entries
 * far above the factors and stays double in Python (measured: a single-precision transform loses 2.7e-4 relative). */
void gdft_df_facs(const gdft_blas *restrict blas, const double *stor, const double *rm12, int64_t naux,
    int64_t nfit, int64_t n, double *facs, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    const int64_t pairs = n * (n + 1) / 2;
    double *df = scr(8, nfit * pairs);
    /* a Cholesky factor is upper triangular, so each column block stops at its last nonzero row */
    enum { COLS = 256 };
    for (int64_t k0 = 0; k0 < nfit; k0 += COLS) {
        const int64_t kb = nfit - k0 < COLS ? nfit - k0 : COLS;
        int64_t last = naux;
        for (int zero = 1; last > 0; last--) {
            for (int64_t k = k0; k < k0 + kb; k++)
                if (rm12[(last - 1) * nfit + k] != 0.0)
                    zero = 0;
            if (!zero)
                break;
        }
        mul_f(blas, 1, 0, kb, pairs, last, rm12 + k0, nfit, stor, pairs, 0.0, df + k0 * pairs, pairs);
    }
    gdft_unpack_ff(df, nfit, n, facs, nthreads);
}

/* Fused direct and transposed MO-space RI exchange of a trial block, streamed once over the fitting functions:
 *   direct_c[i][a]    = sum_P sum_x B_oo_P[i][x] T_c[x][y] B_vv_P[y][a]
 *   transpose_c[i][a] = sum_P sum_x B_ov_P[i][x] T_c[y][x] B_ov_P[y][a]
 * Both products share the trial block and one pass over P, so the fitting factors are read once per chunk and the
 * trial block stays in cache; trial vectors are batched in blocks of 16 so the final contractions with B_vv and B_ov
 * run as single large GEMMs instead of per-vector reads. Each thread keeps one partial per output that a fixed-order
 * reduction sums, so repeated runs agree bit for bit. */

#ifdef _OPENMP
#endif

enum { TRIAL_BATCH = 16 };



/* One float worker: the factors are float32 and the GEMMs run in float32, while the per-thread partials summed in fixed
 * order stay double for the CPKS solve. Factors (naux, o, o) and (naux, o, v), trial (count, o, v).
 * Direct right operand: bvv (naux, v, v), or built from full (naux, n, n) with virtual (n, v).
 * Outputs (count, o, v), overwritten. */
int gdft_mo_exf(const gdft_blas *restrict blas, int64_t naux, int64_t o, int64_t v, int64_t n, int64_t count,
    const double *boo, const double *bov, const double *trial, const double *bvv,
    const double *full, const double *virt_, int64_t chunk, int nthreads, double *direct, double *trans) {
    GDFT_SPAN_FN("ints");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const int par_thr = (blas->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    if (blas->set_threads)
        blas->set_threads(1);
    const size_t size = (size_t)(count * o * v);
    const size_t size_pad = (size + 7) & ~(size_t)7;
    const int64_t batch_cap = count < TRIAL_BATCH ? count : TRIAL_BATCH;
    int failed = 0;
    double *direct_parts = gdft_scr(0, (size_t)par_thr * size_pad * sizeof(double));
    double *tparts = gdft_scr(1, (size_t)par_thr * size_pad * sizeof(double));
    double *trial_ov = gdft_scr(7, (size_t)(o * count * v) * sizeof(double));
    double *trial_vo = gdft_scr(8, (size_t)(v * count * o) * sizeof(double));
    if (!direct_parts || !tparts || !trial_ov || !trial_vo) {
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    memset(direct_parts, 0, (size_t)par_thr * size_pad * sizeof(double));
    memset(tparts, 0, (size_t)par_thr * size_pad * sizeof(double));
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < count; c++) {
            const double *tc = trial + c * o * v;
            for (int64_t i = 0; i < o; i++) {
                const double *restrict src = tc + i * v;
                double *restrict dst = trial_ov + (i * count + c) * v;
#pragma omp simd
                for (int64_t a = 0; a < v; a++)
                    dst[a] = src[a];
                for (int64_t a = 0; a < v; a++)
                    trial_vo[(a * count + c) * o + i] = src[a];
            }
        }
    }
    const int nth_f = par_thr > 1 ? par_thr : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * GDFT_PAD_I32) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *direct_rows = direct_parts + (size_t)gdft_tid() * size_pad;
        double *trows = tparts + (size_t)gdft_tid() * size_pad;
        double *direct_half = gdft_scr(2, (size_t)(batch_cap * o * chunk * v) * sizeof(double));
        double *thalf = gdft_scr(3, (size_t)(batch_cap * o * chunk * o) * sizeof(double));
        double *direct_part = gdft_scr(4, (size_t)(batch_cap * o * v) * sizeof(double));
        double *tpart = gdft_scr(5, (size_t)(batch_cap * o * v) * sizeof(double));
        double *tmp_ov = gdft_scr(9, (size_t)(o * batch_cap * v) * sizeof(double));
        double *tmp_oo = gdft_scr(10, (size_t)(o * batch_cap * o) * sizeof(double));
        double *built = bvv ? NULL : gdft_scr(6, (size_t)(chunk * v * v + n * v) * sizeof(double));
        double *half = built ? built + chunk * v * v : NULL;
        loc_fail = !direct_half || !thalf || !direct_part || !tpart || !tmp_ov || !tmp_oo || (!bvv && !built);
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < chunk ? naux - start : chunk;
            const double *right = bvv ? bvv + start * v * v : built;
            if (!bvv)
                for (int64_t p = 0; p < nb; p++) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, full + (start + p) * n * n, n, virt_, v,
                        0.0, half, v);
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt_, v, half, v, 0.0, built + p * v * v, v);
                }
            for (int64_t c0 = 0; c0 < count; c0 += batch_cap) {
                const int64_t cb = count - c0 < batch_cap ? count - c0 : batch_cap;
                for (int64_t p = 0; p < nb; p++) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * v, o, 1.0, boo + (start + p) * o * o,
                        o, trial_ov + c0 * v, count * v, 0.0, tmp_ov, cb * v);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * o, v, 1.0, bov + (start + p) * o * v,
                        v, trial_vo + c0 * o, count * o, 0.0, tmp_oo, cb * o);
                    for (int64_t c = 0; c < cb; c++)
                        for (int64_t i = 0; i < o; i++) {
                            const double *restrict sov = tmp_ov + (i * cb + c) * v;
                            double *restrict dov = direct_half + ((c * o + i) * nb + p) * v;
#pragma omp simd
                            for (int64_t a = 0; a < v; a++)
                                dov[a] = sov[a];
                            const double *restrict soo = tmp_oo + (i * cb + c) * o;
                            double *restrict doo = thalf + ((c * o + i) * nb + p) * o;
#pragma omp simd
                            for (int64_t j = 0; j < o; j++)
                                doo[j] = soo[j];
                        }
                }
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * v, 1.0, direct_half, nb * v, right, v, 0.0,
                    direct_part, v);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * o, 1.0, thalf, nb * o,
                    bov + start * o * v, v, 0.0, tpart, v);
                double *d_out = direct_rows + c0 * o * v;
                double *t_out = trows + c0 * o * v;
#pragma omp simd
                for (int64_t e = 0; e < cb * o * v; e++) {
                    d_out[e] += (double)direct_part[e];
                    t_out[e] += (double)tpart[e];
                }
            }
        }
        fail_pad[gdft_tid() * GDFT_PAD_I32] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * GDFT_PAD_I32];
    gdft_arena_free(fmark);
    if (!failed) {
        memset(direct, 0, size * sizeof(double));
        memset(trans, 0, size * sizeof(double));
        for (int t = 0; t < par_thr; t++) {
            const double *restrict dr = direct_parts + (size_t)t * size_pad;
            const double *restrict tr = tparts + (size_t)t * size_pad;
#pragma omp simd
            for (size_t e = 0; e < size; e++) {
                direct[e] += dr[e];
                trans[e] += tr[e];
            }
        }
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Triangular density-fitting transform; the metric factorization is in metric.c. */

enum { ROWS = 128,
    COLS = 384 };

/* output (nfit, m) = r^T x with r (naux, nfit), x (naux, m) */
void gdft_trans_mul(const gdft_blas *restrict blas, const double *r, const double *x, int64_t naux, int64_t nfit, int64_t m,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    (void)nthreads;
    mul_f(blas, 1, 0, nfit, m, naux, r, nfit, x, m, 0.0, out, m);
}

/* Bandwidth-bound tensor contractions for Coulomb and exchange builds: each streams its large operand once in storage
 * order with float64 accumulation, for float64 or float32 storage. */

enum { TILE = 32 };

#define NCTR_KIND(T, SUFFIX)                                                                                                       \
    /* y_r = sum_c M_rc v_c */                                                                                                     \
    void gdft_mv_##SUFFIX(const T *mat, const double *vec, int64_t rows, int64_t cols, double *out,                                \
        int64_t nthreads) {                                                                                                        \
        (void)nthreads; \
        _Pragma("omp parallel num_threads(nthreads)") {                                                                            \
            GDFT_SPAN_WORK("ints");                                                                                                \
            _Pragma("omp for schedule(static) nowait") for (int64_t r = 0; r < rows; r++) {                                        \
                const T *restrict row = mat + r * cols;                                                                            \
                double tot = 0.0;                                                                                                  \
                _Pragma("omp simd reduction(+ : tot)") for (int64_t c = 0; c < cols; c++) tot += (double)row[c] * vec[c];          \
                out[r] = tot;                                                                                                      \
            }                                                                                                                      \
        }                                                                                                                          \
    }                                                                                                                              \
    /* y_c = sum_r M_rc v_r, private column blocks, four rows per pass */                                                          \
    void gdft_trans_mv_##SUFFIX(const T *mat, const double *vec, int64_t rows, int64_t cols,                                       \
        int64_t blk, double *output, int64_t nthreads) {                                                                           \
        (void)nthreads; \
        _Pragma("omp parallel num_threads(nthreads)") {                                                                            \
            GDFT_SPAN_WORK("ints");                                                                                                \
            _Pragma("omp for schedule(dynamic, 1) nowait") for (int64_t h0 = 0; h0 < cols; h0 += blk) {                            \
                const int64_t wid = cols - h0 < blk ? cols - h0 : blk;                                                             \
                double *restrict out = output + h0;                                                                                \
                memset(out, 0, (size_t)wid * sizeof(double));                                                                      \
                int64_t r = 0;                                                                                                     \
                for (; r + 4 <= rows; r += 4) {                                                                                    \
                    const T *restrict a = mat + r * cols + h0, *restrict b = a + cols,                                             \
                                      *restrict c = b + cols, *restrict d = c + cols;                                              \
                    const double wa = vec[r], wb = vec[r + 1], wc = vec[r + 2], wd = vec[r + 3];                                   \
                    _Pragma("omp simd") for (int64_t k = 0; k < wid; k++)                                                          \
                        out[k]                                                                                                     \
                        += wa * (double)a[k] + wb * (double)b[k] + wc * (double)c[k] + wd * (double)d[k];                          \
                }                                                                                                                  \
                for (; r < rows; r++) {                                                                                            \
                    const T *restrict a = mat + r * cols + h0;                                                                     \
                    const double wa = vec[r];                                                                                      \
                    _Pragma("omp simd") for (int64_t k = 0; k < wid; k++) out[k] += wa * (double)a[k];                             \
                }                                                                                                                  \
            }                                                                                                                      \
        }                                                                                                                          \
    }                                                                                                                              \
    /* Row-major lower triangles (tril order) to full symmetric matrices, mirrored tile by tile. */                                \
    void gdft_unpack_##SUFFIX(const double *pack, int64_t cnt, int64_t size, T *out, int64_t nthreads) {                           \
        (void)nthreads; \
        GDFT_SPAN_FN("ints");                                                                                                      \
        const int64_t pairs = size * (size + 1) / 2;                                                                               \
        _Pragma("omp parallel num_threads(nthreads)") {                                                                            \
            GDFT_SPAN_WORK("ints");                                                                                                \
            _Pragma("omp for schedule(static) nowait") for (int64_t m = 0; m < cnt; m++) {                                         \
                T *restrict full = out + m * size * size;                                                                          \
                for (int64_t row = 0; row < size; row++) {                                                                         \
                    const double *restrict src = pack + m * pairs + row * (row + 1) / 2;                                           \
                    T *restrict tgt = full + row * size;                                                                           \
                    _Pragma("omp simd") for (int64_t col = 0; col <= row; col++) tgt[col] = (T)src[col];                           \
                }                                                                                                                  \
                for (int64_t rs = 0; rs < size; rs += TILE)                                                                        \
                    for (int64_t cs = rs; cs < size; cs += TILE)                                                                   \
                        for (int64_t row = rs; row < rs + TILE && row < size; row++)                                               \
                            for (int64_t col = cs > row + 1 ? cs : row + 1; col < cs + TILE && col < size;                         \
                                col++)                                                                                             \
                                full[row * size + col] = full[col * size + row];                                                   \
            }                                                                                                                      \
        }                                                                                                                          \
    }                                                                                                                              \
    /* (a, b, c) -> (b, a, c) */                                                                                                   \
    void gdft_trans_ld_##SUFFIX(const T *vals, int64_t a, int64_t b, int64_t c, T *out, int64_t nthreads) {                        \
        (void)nthreads;                                                                                                            \
        _Pragma("omp parallel num_threads(nthreads)") {                                                                            \
            GDFT_SPAN_WORK("ints");                                                                                                \
            _Pragma("omp for schedule(static) collapse(2) nowait") for (int64_t j = 0; j < b; j++) for (int64_t i = 0; i < a; i++) \
                memcpy(out + (j * a + i) * c, vals + (i * b + j) * c, (size_t)c * sizeof(T));                                      \
        }                                                                                                                          \
    }

NCTR_KIND(double, d)
NCTR_KIND(double, f)

/* Fused double-to-float32 lower triangle (tril order) to full symmetric float32 matrices with NUMA first-touch.
 * Eliminates the serial narrowing pass and extra RAM read/write in gdft_metfac_facs_d. */
void gdft_unpack_df(const double *restrict pack, int64_t cnt, int64_t size, double *restrict out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t pairs = size * (size + 1) / 2;
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t m = 0; m < cnt; m++) {
            double *restrict full = out + m * size * size;
            for (int64_t row = 0; row < size; row++) {
                const double *restrict src = pack + m * pairs + row * (row + 1) / 2;
                double *restrict tgt = full + row * size;
#pragma omp simd
                for (int64_t col = 0; col <= row; col++)
                    tgt[col] = src[col];
            }
            for (int64_t rs = 0; rs < size; rs += TILE)
                for (int64_t cs = rs; cs < size; cs += TILE)
                    for (int64_t row = rs; row < rs + TILE && row < size; row++)
                        for (int64_t col = cs > row + 1 ? cs : row + 1; col < cs + TILE && col < size; col++)
                            full[row * size + col] = full[col * size + row];
        }
    }
}

/* Row-major lower float32 triangles (tril order) to full symmetric float32 matrices, mirrored tile by tile. */
void gdft_unpack_ff(const double *restrict pack, int64_t cnt, int64_t size, double *restrict out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    const int64_t pairs = size * (size + 1) / 2;
    const int64_t nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t m = 0; m < cnt; m++) {
            double *restrict full = out + m * size * size;
            for (int64_t row = 0; row < size; row++) {
                const double *restrict src = pack + m * pairs + row * (row + 1) / 2;
                double *restrict tgt = full + row * size;
#pragma omp simd
                for (int64_t col = 0; col <= row; col++)
                    tgt[col] = src[col];
            }
            for (int64_t rs = 0; rs < size; rs += TILE)
                for (int64_t cs = rs; cs < size; cs += TILE)
                    for (int64_t row = rs; row < rs + TILE && row < size; row++)
                        for (int64_t col = cs > row + 1 ? cs : row + 1; col < cs + TILE && col < size; col++)
                            full[row * size + col] = full[col * size + row];
        }
    }
}

/* four floats at any alignment; <sys/types.h> takes the name quad_t */
typedef double f32q_t __attribute__((vector_size(32), aligned(8)));
#ifdef __clang__
#define SHUFFLE(a, b, i, j, k, l) __builtin_shufflevector(a, b, i, j, k, l)
#else
/* GCC before 12 selects four lanes of a and b by one vector of int indices */
typedef long long f32q_mask_t __attribute__((vector_size(32)));
#define SHUFFLE(a, b, i, j, k, l) __builtin_shuffle(a, b, (f32q_mask_t) { i, j, k, l })
#endif

static inline void trans_quad(const f32q_t *restrict in, f32q_t *restrict out) {
    const f32q_t a = SHUFFLE(in[0], in[1], 0, 4, 1, 5), b = SHUFFLE(in[0], in[1], 2, 6, 3, 7);
    const f32q_t c = SHUFFLE(in[2], in[3], 0, 4, 1, 5), d = SHUFFLE(in[2], in[3], 2, 6, 3, 7);
    out[0] = SHUFFLE(a, c, 0, 1, 4, 5), out[1] = SHUFFLE(a, c, 2, 3, 6, 7);
    out[2] = SHUFFLE(b, d, 0, 1, 4, 5), out[3] = SHUFFLE(b, d, 2, 3, 6, 7);
}

/* tiles (i, j) and (j, i) are read before either is written, so that out may be a */
static inline void symz_tile(int64_t n, const double *a, double alpha, double beta, int add, double *out, int64_t i,
    int64_t j) {
    f32q_t x[4], y[4], xt[4], yt[4];
    for (int r = 0; r < 4; r++) {
        memcpy(x + r, a + (i + r) * n + j, sizeof(f32q_t));
        memcpy(y + r, a + (j + r) * n + i, sizeof(f32q_t));
    }
    trans_quad(x, xt);
    trans_quad(y, yt);
    for (int r = 0; r < 4; r++) {
        f32q_t u = alpha * (x[r] + beta * yt[r]), v = alpha * (y[r] + beta * xt[r]), old;
        double *upper = out + (i + r) * n + j, *lower = out + (j + r) * n + i;
        if (add)
            memcpy(&old, upper, sizeof(old)), u += old;
        if (add && i != j)
            memcpy(&old, lower, sizeof(old)), v += old;
        memcpy(upper, &u, sizeof(u));
        if (i != j)
            memcpy(lower, &v, sizeof(v));
    }
}

static void symz_inplace(int64_t n, double *out, double alpha, double beta, int add, int nthreads) {
    (void)nthreads;
    const int64_t whole = n - n % 4;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("linalg");
#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t top = 0; top < whole; top += TILE)
            for (int64_t left = 0; left <= top; left += TILE)
                for (int64_t i = top; i < top + TILE && i < whole; i += 4)
                    for (int64_t j = left; j < left + TILE && j <= i; j += 4)
                        symz_tile(n, out, alpha, beta, add, out, i, j);
    }
    for (int64_t i = whole; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double x = out[i * n + j], y = out[j * n + i];
            const double u = alpha * (x + beta * y) + (add ? x : 0.0);
            const double v = alpha * (y + beta * x) + (add ? y : 0.0);
            out[i * n + j] = u;
            if (i != j)
                out[j * n + i] = v;
        }
}

void gdft_symz(int64_t n, const double *restrict a, double alpha, double beta, int add, double *restrict out, int nthreads) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
    if (a == out) {
        symz_inplace(n, out, alpha, beta, add, nthreads);
        return;
    }
    const int64_t whole = n - n % 4;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("linalg");
#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t top = 0; top < whole; top += TILE)
            for (int64_t left = 0; left <= top; left += TILE)
                for (int64_t i = top; i < top + TILE && i < whole; i += 4)
                    for (int64_t j = left; j < left + TILE && j <= i; j += 4)
                        symz_tile(n, a, alpha, beta, add, out, i, j);
    }
    for (int64_t i = whole; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double x = a[i * n + j], y = a[j * n + i];
            const double u = alpha * (x + beta * y) + (add ? out[i * n + j] : 0.0);
            const double v = alpha * (y + beta * x) + (add ? out[j * n + i] : 0.0);
            out[i * n + j] = u;
            if (i != j)
                out[j * n + i] = v;
        }
}

/* K_ij = sum_kl (ik|jl) D_kl */
void gdft_ex_tensor(const double *restrict eri, const double *restrict dens, int64_t n, double *restrict out, int64_t nthreads) {
    (void)nthreads;
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                double tot = 0.0;
                for (int64_t k = 0; k < n; k++) {
                    const double *restrict row = eri + ((i * n + k) * n + j) * n, *restrict d = dens + k * n;
#pragma omp simd reduction(+ : tot)
                    for (int64_t l = 0; l < n; l++)
                        tot += row[l] * d[l];
                }
                out[i * n + j] = tot;
            }
    }
}

/* Exchange of non-symmetric transition products T_c = L R_c^T over stored float32 factors. */

/* out (n, size k) holding B_p L side by side, from one product over the contiguous block so that L is packed once;
 * flat (size n, k) is scratch. */
static void blk_half(const gdft_blas *restrict blas, const double *facs, int64_t size, int64_t n, const double *left, int64_t k,
    double *flat, double *out) {
    mul_f(blas, 0, 0, size * n, k, n, facs, n, left, k, 0.0, flat, k);
    for (int64_t p = 0; p < size; p++)
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(out + mu * size * k + p * k, flat + (p * n + mu) * k, (size_t)k * sizeof(double));
}

/* K_c = sum_P (B_P L)(B_P R_c)^T. Each thread owns blocks of auxiliaries: B_P L is written once per block and shared by
 * every state; products and running sums are float32 and the output is widened for the double Davidson stacks. */
int gdft_df_tk_store(const gdft_blas *restrict blas, const gdft_df_store *store, int64_t nfit, int64_t n,
    const double *left, int64_t k, const double *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("nfit", nfit);
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return 1;
    const int64_t nn = n * n, wid = cnt * nn;
    const int par_thr = (blas->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? (int)nthreads : 1;
    const int nth_f = par_thr > 1 ? par_thr : 1;
    double *parts = nth_f > 1 ? gdft_scr(0, (size_t)(nth_f * wid) * sizeof(double)) : out;
    if (!parts)
        return 1;
    const int saved = (nth_f > 1 && blas->get_threads) ? blas->get_threads() : 0;
    if (nth_f > 1 && blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int is_pk = gdft_df_store_is_pk(store);
    const double *facs = gdft_df_store_dense(store);
    const int64_t cb = cnt > 8 ? 8 : cnt;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * GDFT_PAD_I32) * sizeof(int));
    /* Pack right (cnt, n, k) -> r_pack (n, cnt * k) so facs is read once per cb vectors (up to 8x less RAM traffic!) */
    double *r_pack = cnt > 1 ? gdft_take((size_t)(n * cnt * k) * sizeof(double)) : NULL;
    if (r_pack) {
        for (int64_t mu = 0; mu < n; mu++) {
            double *dst_r = r_pack + mu * cnt * k;
            for (int64_t c = 0; c < cnt; c++)
                memcpy(dst_r + c * k, right + (c * n + mu) * k, (size_t)k * sizeof(double));
        }
    }
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *shr = gdft_scr(1, (size_t)(n * blk * k) * sizeof(double));
        double *half = gdft_scr(2, (size_t)(n * blk * k) * sizeof(double));
        double *flat = gdft_scr(4, (size_t)(n * blk * k * (r_pack ? cb : 1)) * sizeof(double));
        const gdft_mark tmk = gdft_arena_mark();
        double *bfull = is_pk ? gdft_take_zeros((size_t)(blk * nn) * sizeof(double)) : NULL;
        double *mine = parts + THREAD_ID() * wid;
        memset(mine, 0, (size_t)wid * sizeof(double));
        loc_fail = !shr || !half || !flat || (is_pk && !bfull);
#pragma omp for schedule(static, 1)
        for (int64_t start = 0; start < nfit; start += blk) {
            if (loc_fail)
                continue;
            const int64_t size = nfit - start < blk ? nfit - start : blk, cols = size * k;
            const double *fsrc = facs + start * nn;
            if (is_pk) {
                for (int64_t p = 0; p < size; p++)
                    gdft_df_pk_unpack_nz(store, start + p, bfull + p * nn);
                fsrc = bfull;
            }
            blk_half(blas, fsrc, size, n, left, k, flat, shr);
            if (r_pack) {
                for (int64_t c0 = 0; c0 < cnt; c0 += cb) {
                    const int64_t cw = cnt - c0 < cb ? cnt - c0 : cb;
                    const int64_t cwk = cw * k;
                    mul_f(blas, 0, 0, size * n, cwk, n, fsrc, n, r_pack + c0 * k, cnt * k, 0.0, flat,
                        cwk);
                    for (int64_t cl = 0; cl < cw; cl++) {
                        for (int64_t p = 0; p < size; p++)
                            for (int64_t mu = 0; mu < n; mu++)
                                memcpy(half + mu * cols + p * k, flat + (p * n + mu) * cwk + cl * k,
                                    (size_t)k * sizeof(double));
                        mul_f(blas, 0, 1, n, n, cols, shr, cols, half, cols, 1.0, mine + (c0 + cl) * nn, n);
                    }
                }
            } else {
                for (int64_t c = 0; c < cnt; c++) {
                    blk_half(blas, fsrc, size, n, right + c * n * k, k, flat, half);
                    mul_f(blas, 0, 1, n, n, cols, shr, cols, half, cols, 1.0, mine + c * nn, n);
                }
            }
        }
        gdft_arena_free(tmk);
        fail_pad[gdft_tid() * GDFT_PAD_I32] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * GDFT_PAD_I32];
    gdft_arena_free(fmark);
    if (!failed && nth_f > 1) {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t e = 0; e < wid; e++) {
                double tot = 0.0;
                for (int64_t th = 0; th < nth_f; th++)
                    tot += parts[th * wid + e];
                out[e] = tot;
            }
        }
    }
    if (nth_f > 1 && blas->set_threads && saved > 0)
        blas->set_threads(saved);
    return failed;
}

int gdft_df_tk(const gdft_blas *restrict blas, const double *facs, int64_t nfit, int64_t n, const double *left, int64_t k,
    const double *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_df_tk_store(blas, &s, nfit, n, left, k, right, cnt, blk, out, nthreads);
}

enum { WTS_NB = 32 }; /* fitting functions half-transformed by one product */

/* exchange of one orbital set, D_s = occ occ^T: M loses hyb_x / 2 d d^T and W_P loses hyb_x / 2 occ d_P occ^T; the
 * first set also writes the Coulomb part c_P D of the weights */
static int set_wts(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf, int64_t n, const double *dens,
    const double *occ, int64_t no, double hyb_x, int64_t first, const double *coeff, double *wts,
    double *metric, int64_t nthreads) {
    const int64_t naux = mf->naux, nfit = mf->nfit, nn = n * n, oo = no * no;
    const double *rm12 = mf->rm12;
    double *x = gdft_scr(10, (size_t)(nfit * oo) * sizeof(double));
    /* the Cholesky back-substitution runs in place of x */
    double *d = mf->low ? x : gdft_scr(11, (size_t)(naux * oo) * sizeof(double));
    double *mm = gdft_scr(12, (size_t)(naux * naux) * sizeof(double));
    if (!x || !d || !mm)
        return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;

    const int is_pk = gdft_df_store_is_pk(store);
    const double *facs = gdft_df_store_dense(store);
    const int nth_f0 = nthreads > 1 ? nthreads : 1;
    const gdft_mark fmark0 = gdft_arena_mark();
    int *fail_pad0 = gdft_take_zeros((size_t)(nth_f0 * GDFT_PAD_I32) * sizeof(int));
#pragma omp parallel num_threads(nth_f0)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        const gdft_mark tmk = gdft_arena_mark();
        double *half = gdft_scr(13, (size_t)(WTS_NB * n * no) * sizeof(double));
        double *bfull = is_pk ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
        loc_fail = !half || (is_pk && !bfull);
#pragma omp for schedule(static)
        for (int64_t start = 0; start < nfit; start += WTS_NB) {
            if (loc_fail)
                continue;
            const int64_t size = nfit - start < WTS_NB ? nfit - start : WTS_NB;
            if (is_pk) {
                for (int64_t k = 0; k < size; k++) {
                    gdft_df_pk_unpack_nz(store, start + k, bfull);
                    mul_f(blas, 0, 0, n, no, n, bfull, n, occ, no, 0.0, half, no);
                    mul_f(blas, 1, 0, no, no, n, occ, no, half, no, 0.0, x + (start + k) * oo, no);
                }
            } else {
                mul_f(blas, 0, 0, size * n, no, n, facs + start * nn, n, occ, no, 0.0, half, no);
                for (int64_t k = 0; k < size; k++)
                    mul_f(blas, 1, 0, no, no, n, occ, no, half + k * n * no, no, 0.0, x + (start + k) * oo, no);
            }
        }
        gdft_arena_free(tmk);
        fail_pad0[gdft_tid() * GDFT_PAD_I32] = loc_fail;
    }
    for (int t = 0; t < nth_f0; t++)
        failed |= fail_pad0[t * GDFT_PAD_I32];
    gdft_arena_free(fmark0);
    if (blas->set_threads)
        blas->set_threads(saved);
    if (failed)
        return 1;
    if (mf->low)
        gdft_metfac_rx(blas, mf, oo, x, nthreads);
    else
        mul_f(blas, 0, 0, naux, oo, nfit, rm12, nfit, x, oo, 0.0, d, oo);
    mul_f(blas, 0, 1, naux, naux, oo, d, oo, d, oo, 0.0, mm, naux);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t e = 0; e < naux * naux; e++)
            metric[e] -= 0.5 * (double)hyb_x * (double)mm[e];
    }
    if (blas->set_threads)
        blas->set_threads(1);
    const int nth_f1 = nthreads > 1 ? nthreads : 1;
    const gdft_mark fmark1 = gdft_arena_mark();
    int *fail_pad1 = gdft_take_zeros((size_t)(nth_f1 * GDFT_PAD_I32) * sizeof(int));
#pragma omp parallel num_threads(nth_f1)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *half = gdft_scr(13, (size_t)(n * no) * sizeof(double));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (loc_fail)
                continue;
            double *restrict w = wts + p * nn;
            const double c = coeff[p];
#pragma omp simd
            for (int64_t e = 0; e < (first ? nn : 0); e++)
                w[e] = c * dens[e];
            mul_f(blas, 0, 0, n, no, no, occ, no, d + p * oo, no, 0.0, half, no);
            mul_f_add(blas, n, n, no, -0.5 * hyb_x, half, no, occ, no, w, n);
        }
        fail_pad1[gdft_tid() * GDFT_PAD_I32] = loc_fail;
    }
    for (int t = 0; t < nth_f1; t++)
        failed |= fail_pad1[t * GDFT_PAD_I32];
    gdft_arena_free(fmark1);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* fitted derivative weights: dE = sum_P W_P . d(P|..) - 1/2 sum_PQ M_PQ dV_PQ */

int gdft_df_gwts_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, const double *dens, const double *const *occ, const int64_t *restrict no, int64_t nset,
    double hyb_x, double *coeff, double *wts, double *metric, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return 1;
    const int64_t naux = mf->naux, nfit = mf->nfit;
    const double *rm12 = mf->rm12;
    const int64_t nn = n * n;
    int64_t most = 0;
    for (int64_t s = 0; hyb_x != 0.0 && s < nset; s++)
        most = no[s] > most ? no[s] : most;
    double *g = gdft_scr(9, (size_t)nfit * sizeof(double));
    if (!g)
        return 1;
    const int is_pk = gdft_df_store_is_pk(store);
    const gdft_df_pk *pk = gdft_df_store_pk_ptr(store);
    const double *facs = gdft_df_store_dense(store);
    const gdft_mark gmk = gdft_arena_mark();
    double *d_sig = NULL;
    if (is_pk) {
        d_sig = gdft_take((size_t)(pk->nsig > 0 ? pk->nsig : 1) * sizeof(double));
        if (!d_sig) {
            gdft_arena_free(gmk);
            return 1;
        }
        for (int64_t s = 0; s < pk->nsig; s++) {
            const int64_t i = pk->pair_i[s], j = pk->pair_j[s];
            d_sig[s] = (i == j) ? dens[i * n + i] : 2.0 * dens[i * n + j];
        }
    }
    if (mf->low) {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
            if (is_pk) {
#pragma omp for schedule(static) nowait
                for (int64_t k = 0; k < nfit; k++)
                    g[k] = dot1_simd(pk->data + k * pk->nsig, d_sig, pk->nsig);
            } else {
#pragma omp for schedule(static) nowait
                for (int64_t k = 0; k < nfit; k++) {
                    const double *restrict b = facs + k * nn;
                    double tot = 0.0;
                    for (int64_t i = 0; i < n; i++) {
                        double row = 0.0;
#pragma omp simd reduction(+ : row)
                        for (int64_t j = 0; j < n; j++)
                            row += b[i * n + j] * dens[i * n + j];
                        tot += (double)row;
                    }
                    g[k] = (double)tot;
                }
            }
        }
        memcpy(coeff, g, (size_t)naux * sizeof(double));
        gdft_metfac_coeff(blas, mf, coeff, 1);
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] = (double)(coeff[p] * coeff[q]);
        }
    } else {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
            if (is_pk) {
#pragma omp for schedule(static)
                for (int64_t k = 0; k < nfit; k++)
                    g[k] = dot1_simd(pk->data + k * pk->nsig, d_sig, pk->nsig);
            } else {
#pragma omp for schedule(static)
                for (int64_t k = 0; k < nfit; k++) {
                    const double *restrict b = facs + k * nn;
                    double tot = 0.0;
                    for (int64_t i = 0; i < n; i++) {
                        double row = 0.0;
#pragma omp simd reduction(+ : row)
                        for (int64_t j = 0; j < n; j++)
                            row += b[i * n + j] * dens[i * n + j];
                        tot += (double)row;
                    }
                    g[k] = (double)tot;
                }
            }
#pragma omp for schedule(static)
            for (int64_t p = 0; p < naux; p++) {
                double tot = 0.0;
                for (int64_t k = 0; k < nfit; k++)
                    tot += (double)rm12[p * nfit + k] * g[k];
                coeff[p] = (double)tot;
            }
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] = (double)(coeff[p] * coeff[q]);
        }
    }
    gdft_arena_free(gmk);
    /* the exchange of every orbital set adds to both weights */
    for (int64_t s = 0, first = 1; most && s < nset; s++) {
        if (!no[s])
            continue;
        if (set_wts(blas, store, mf, n, dens, occ[s], no[s], hyb_x, first, coeff, wts, metric, nthreads))
            return 1;
        first = 0;
    }
    return 0;
}

int gdft_df_gwts(const gdft_blas *restrict blas, const double *facs, const gdft_metfac *restrict mf, int64_t n, const double *dens,
    const double *const *occ, const int64_t *restrict no, int64_t nset, double hyb_x, double *coeff, double *wts,
    double *metric, int64_t nthreads) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_df_gwts_store(blas, &s, mf, n, dens, occ, no, nset, hyb_x, coeff, wts, metric, nthreads);
}

int gdft_df_proj_mat(const void *vblas, const gdft_df_store *store, int64_t nfit, int64_t n,
    const double *mat, double *out, int nthreads) {
    if (!store || !mat || !out || nfit <= 0 || n <= 0)
        return 0;
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return -1;
    const gdft_blas *blas = (const gdft_blas *)vblas;
    if (gdft_df_store_is_pk(store)) {
        const gdft_df_pk *pk = gdft_df_store_pk_ptr(store);
        const gdft_mark mk = gdft_arena_mark();
        double *m_sig = gdft_take((size_t)(pk->nsig > 0 ? pk->nsig : 1) * sizeof(double));
        if (!m_sig) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t s = 0; s < pk->nsig; s++) {
            const int64_t i = pk->pair_i[s], j = pk->pair_j[s];
            m_sig[s] = (i == j) ? mat[i * n + i] : (mat[i * n + j] + mat[j * n + i]);
        }
        const int nth = nthreads > 1 ? nthreads : 1;
        (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int64_t p = 0; p < nfit; p++)
            out[p] = dot1_simd(pk->data + p * pk->nsig, m_sig, pk->nsig);
        gdft_arena_free(mk);
        return 0;
    }
    const double *facs = gdft_df_store_dense(store);
    if (!facs)
        return -1;
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, n * n, 1.0, facs, n * n, mat, 1, 0.0, out, 1);
    return 0;
}

int gdft_df_half_mat(const void *vblas, const gdft_df_store *store, int64_t nfit, int64_t n, int64_t ncol,
    const double *mat, double *out, int nthreads) {
    if (!store || !mat || !out || nfit <= 0 || n <= 0 || ncol <= 0)
        return 0;
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return -1;
    const gdft_blas *blas = (const gdft_blas *)vblas;
    if (gdft_df_store_is_pk(store)) {
        const int nth = nthreads > 1 ? nthreads : 1;
        (void)nth;
        const int saved = blas->get_threads ? blas->get_threads() : 0;
        if (blas->set_threads)
            blas->set_threads(1);
        _Atomic int err = 0;
#pragma omp parallel num_threads(nth)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *bfull = gdft_take_zeros((size_t)(n * n) * sizeof(double));
            if (!bfull) {
                atomic_store_explicit(&err, 1, memory_order_relaxed);
            } else {
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    gdft_df_pk_unpack_nz(store, p, bfull);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncol, n, 1.0, bfull, n, mat, ncol, 0.0,
                        out + p * n * ncol, ncol);
                }
            }
            gdft_arena_free(tm);
        }
        if (blas->set_threads)
            blas->set_threads(saved);
        return err ? -1 : 0;
    }
    const double *facs = gdft_df_store_dense(store);
    if (!facs)
        return -1;
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, ncol, n, 1.0, facs, n, mat, ncol, 0.0, out, ncol);
    return 0;
}
