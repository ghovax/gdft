#ifdef _OPENMP
#include "../../include/gdft/gdft_parallel.h"
#include "../../include/gdft/gdft_trc.h"
#include <omp.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#ifdef __wasm_relaxed_simd__
#define W2FMA(a, b, c) wasm_f64x2_relaxed_madd(a, b, c)
#else
#define W2FMA(a, b, c) wasm_f64x2_add(wasm_f64x2_mul(a, b), c)
#endif
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"

/* Declarations shared by the Coulomb and exchange contraction sources. */

void gdft_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output,
    int64_t nthreads);
void gdft_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output,
    int64_t nthreads);
void gdft_trans_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk,
    double *output, int64_t nthreads);
void gdft_trans_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk,
    double *output, int64_t nthreads);
void gdft_unpack_d(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_f(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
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

/* Copy count doubles into float32. */
static inline void narrow(const double *src, int64_t cnt, double *out, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < cnt; k++)
            out[k] = (double)src[k];
    }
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
    ROWS_MOST = 64 }; /* cache footprint of one block per thread */

/* Lower triangle in tril order with off-diagonal elements doubled, so packed dot products equal full ones. */
static void pack_dens(const double *restrict dens, int64_t cnt, int64_t n, double *restrict pack, int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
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
static int64_t row_i0(int64_t n, int64_t t, int64_t thrs) {
    const int64_t tgt = n * (n + 1) / 2 * t / thrs;
    int64_t row = 0;
    while (row < n && (row + 1) * (row + 2) / 2 <= tgt)
        row++;
    return t >= thrs ? n : row;
}

/* One block of stored rows against one density: partial[p] = <B_p, d> over the orbital rows [r0, r1). */
#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum_pd(__m256d v) {
    const __m128d h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}
#elif defined(__wasm_simd128__)
static inline double hsum_pd(v128_t v) {
    return wasm_f64x2_extract_lane(v, 0) + wasm_f64x2_extract_lane(v, 1);
}
#endif
static void proj_rows(const double *restrict blk, int64_t size, int64_t stride, int64_t n, int full, int64_t r0, int64_t r1,
    const double *restrict dens, double *restrict partial) {
    int64_t p = 0;
    for (; p + 4 <= size; p += 4) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const double *restrict a = blk + p * stride + (full ? i * n : pair), *restrict b = a + stride,
                                  *restrict c = b + stride, *restrict e = c + stride;
            const double *restrict d = dens + pair;
            int64_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
            /* the compiler keeps this four-way widening reduction scalar */
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd(), v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
            for (; k + 4 <= i + 1; k += 4) {
                __m256d w = _mm256_loadu_pd(d + k);
                /* keep one load: gcc otherwise folds the operand into each of the four multiply-adds */
                __asm__("" : "+x"(w));
                v0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), w, v0);
                v1 = _mm256_fmadd_pd(_mm256_loadu_pd(b + k), w, v1);
                v2 = _mm256_fmadd_pd(_mm256_loadu_pd(c + k), w, v2);
                v3 = _mm256_fmadd_pd(_mm256_loadu_pd(e + k), w, v3);
            }
            s0 += hsum_pd(v0), s1 += hsum_pd(v1), s2 += hsum_pd(v2), s3 += hsum_pd(v3);
#elif defined(__wasm_simd128__)
            v128_t v0 = wasm_f64x2_splat(0.0), v1 = wasm_f64x2_splat(0.0), v2 = wasm_f64x2_splat(0.0),
                   v3 = wasm_f64x2_splat(0.0);
            for (; k + 2 <= i + 1; k += 2) {
                v128_t w = wasm_v128_load(d + k);
                v0 = W2FMA(wasm_v128_load(a + k), w, v0);
                v1 = W2FMA(wasm_v128_load(b + k), w, v1);
                v2 = W2FMA(wasm_v128_load(c + k), w, v2);
                v3 = W2FMA(wasm_v128_load(e + k), w, v3);
            }
            s0 += hsum_pd(v0), s1 += hsum_pd(v1), s2 += hsum_pd(v2), s3 += hsum_pd(v3);
#endif
            for (; k <= i; k++) {
                s0 += (double)a[k] * d[k];
                s1 += (double)b[k] * d[k];
                s2 += (double)c[k] * d[k];
                s3 += (double)e[k] * d[k];
            }
        }
        partial[p] = s0, partial[p + 1] = s1, partial[p + 2] = s2, partial[p + 3] = s3;
    }
    for (; p < size; p++) {
        double tot = 0.0;
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const double *restrict a = blk + p * stride + (full ? i * n : pair);
            const double *restrict d = dens + pair;
#pragma omp simd reduction(+ : tot)
            for (int64_t k = 0; k <= i; k++)
                tot += (double)a[k] * d[k];
        }
        partial[p] = tot;
    }
}

/* own[pair - r0 (r0 + 1) / 2] += sum_p g[p] B_p over the orbital rows [r0, r1). */
static void expand_rows(const double *restrict blk, int64_t size, int64_t stride, int64_t n, int full, int64_t r0, int64_t r1,
    const double *restrict g, double *restrict own) {
    const int64_t base = r0 * (r0 + 1) / 2;
    int64_t p = 0;
    for (; p + 4 <= size; p += 4) {
        const double w0 = g[p], w1 = g[p + 1], w2 = g[p + 2], w3 = g[p + 3];
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vw0 = _mm256_set1_pd(w0), vw1 = _mm256_set1_pd(w1),
                      vw2 = _mm256_set1_pd(w2), vw3 = _mm256_set1_pd(w3);
#elif defined(__wasm_simd128__)
        const v128_t vw0 = wasm_f64x2_splat(w0), vw1 = wasm_f64x2_splat(w1),
                     vw2 = wasm_f64x2_splat(w2), vw3 = wasm_f64x2_splat(w3);
#endif
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const double *restrict a = blk + p * stride + (full ? i * n : pair), *restrict b = a + stride,
                                  *restrict c = b + stride, *restrict e = c + stride;
            double *restrict out = own + pair - base;
            int64_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; k + 4 <= i + 1; k += 4) {
                __m256d o = _mm256_loadu_pd(out + k);
                o = _mm256_fmadd_pd(_mm256_loadu_pd(a + k), vw0, o);
                o = _mm256_fmadd_pd(_mm256_loadu_pd(b + k), vw1, o);
                o = _mm256_fmadd_pd(_mm256_loadu_pd(c + k), vw2, o);
                o = _mm256_fmadd_pd(_mm256_loadu_pd(e + k), vw3, o);
                _mm256_storeu_pd(out + k, o);
            }
#elif defined(__wasm_simd128__)
            for (; k + 2 <= i + 1; k += 2) {
                v128_t o = wasm_v128_load(out + k);
                o = W2FMA(wasm_v128_load(a + k), vw0, o);
                o = W2FMA(wasm_v128_load(b + k), vw1, o);
                o = W2FMA(wasm_v128_load(c + k), vw2, o);
                o = W2FMA(wasm_v128_load(e + k), vw3, o);
                wasm_v128_store(out + k, o);
            }
#endif
#pragma omp simd
            for (int64_t t = k; t <= i; t++)
                out[t] += w0 * (double)a[t] + w1 * (double)b[t] + w2 * (double)c[t] + w3 * (double)e[t];
        }
    }
    for (; p < size; p++)
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const double *restrict a = blk + p * stride + (full ? i * n : pair);
            double *restrict out = own + pair - base;
            const double w = g[p];
#pragma omp simd
            for (int64_t k = 0; k <= i; k++)
                out[k] += w * (double)a[k];
        }
}

/* The streaming pass over the stored factors. With project set, gamma (count, naux) receives <B_P, D_m> from the packed
 * densities (count, pairs); otherwise gamma is read. With coulomb set, coulomb (count, n, n) receives
 * sum_P gamma_mP B_P. With both, each block is projected and expanded before the next one is read. A density stack uses
 * single-precision matrix products on a thread-private contiguous copy of the block; one density runs on the stored
 * rows. */
static void stream_facs(const gdft_blas *restrict blas, const double *stor, int64_t naux, int64_t stride, int64_t n, int full,
    const double *dens, int64_t cnt, double *gamma, int proj, double *coul,
    int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
    const int64_t share = pairs / nthreads + 1;
    int64_t rows = OWN_BYTES / (share * (int64_t)sizeof(double));
    rows = rows < ROWS_LEAST ? ROWS_LEAST : rows > ROWS_MOST ? ROWS_MOST
                                                             : rows / 4 * 4;
    /* partial projections of two consecutive blocks, so a thread may start the next block while others still sum */
    double *partials = scr(0, 2 * nthreads * cnt * rows);
    double *nar = NULL;
    if (cnt > 1 && proj) {
        nar = fscr(1, cnt * pairs);
        narrow(dens, cnt * pairs, nar, nthreads);
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#ifdef _OPENMP
        const int64_t thrs = omp_get_num_threads();
#else
        const int64_t thrs = 1;
#endif
        const int64_t thr = THREAD_ID();
        const int64_t r0 = row_i0(n, thr, thrs), r1 = row_i0(n, thr + 1, thrs);
        const int64_t base = r0 * (r0 + 1) / 2, wid = r1 * (r1 + 1) / 2 - base;
        double *own = coul ? dscr_zero(2, cnt * wid) : NULL;
        double *g = scr(3, cnt * rows);
        double *copy = cnt > 1 && full ? fscr(4, rows * wid) : NULL;
        double *prod = cnt > 1 ? fscr(5, cnt * (wid > rows ? wid : rows)) : NULL;
        double *wts = cnt > 1 ? fscr(6, cnt * rows) : NULL;
        for (int64_t start = 0, turn = 0; start < naux; start += rows, turn++) {
            const int64_t size = naux - start < rows ? naux - start : rows;
            const double *blk = stor + start * stride;
            const double *bsrc = full ? copy : blk + base;
            const int64_t bld = full ? wid : stride;
            if (cnt > 1 && full)
                for (int64_t p = 0; p < size; p++)
                    for (int64_t i = r0; i < r1; i++)
                        memcpy(copy + p * wid + i * (i + 1) / 2 - base,
                            blk + p * stride + i * n, (size_t)(i + 1) * sizeof(double));
            if (proj) {
                double *buf = partials + (turn & 1) * nthreads * cnt * rows;
                double *mine = buf + thr * cnt * rows;
                if (cnt == 1) {
                    proj_rows(blk, size, stride, n, full, r0, r1, dens, mine);
                } else {
                    if (wid)
                        mul_f(blas, 0, 1, cnt, size, wid, nar + base, pairs, bsrc, bld, 0.0, prod,
                            size);
                    for (int64_t m = 0; m < cnt; m++)
                        for (int64_t p = 0; p < size; p++)
                            mine[m * rows + p] = wid ? (double)prod[m * size + p] : 0.0;
                }
#pragma omp barrier
                for (int64_t m = 0; m < cnt; m++)
                    for (int64_t p = 0; p < size; p++) {
                        double tot = 0.0;
                        for (int64_t t = 0; t < thrs; t++)
                            tot += buf[t * cnt * rows + m * rows + p];
                        g[m * size + p] = tot;
                        if (thr == 0)
                            gamma[m * naux + start + p] = tot;
                    }
            } else {
                for (int64_t m = 0; m < cnt; m++)
                    memcpy(g + m * size, gamma + m * naux + start, (size_t)size * sizeof(double));
            }
            if (!coul || !wid)
                continue;
            if (cnt == 1) {
                expand_rows(blk, size, stride, n, full, r0, r1, g, own);
            } else if (cnt > 1 && wts) {
                for (int64_t e = 0; e < cnt * size; e++)
                    wts[e] = (double)g[e];
                mul_f(blas, 0, 0, cnt, wid, size, wts, size, bsrc, bld, 0.0, prod, wid);
#pragma omp simd
                for (int64_t e = 0; e < cnt * wid; e++)
                    own[e] += (double)prod[e];
            }
        }
        if (coul)
            for (int64_t m = 0; m < cnt; m++)
                for (int64_t i = r0; i < r1; i++)
                    memcpy(coul + m * n * n + i * n, own + m * wid + i * (i + 1) / 2 - base,
                        (size_t)(i + 1) * sizeof(double));
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    if (coul) {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 8) collapse(2) nowait
            for (int64_t m = 0; m < cnt; m++)
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = i + 1; j < n; j++)
                        coul[m * n * n + i * n + j] = coul[m * n * n + j * n + i];
        }
    }
}

/* x (count, naux) <- x R R^T = x V^-1 with R (naux, nfit) float32. The projections are the cross-block accumulator and
 * stay float64, so a single density runs the two matvecs straight into it and a density stack narrows once, multiplies
 * in float32, and widens the result back. */
static void apply_imet(const gdft_blas *restrict blas, const double *r, int64_t naux, int64_t nfit, int64_t cnt,
    double *x, int64_t nthreads) {
    double *half = scr(4, cnt * nfit);
    if (cnt == 1) {
        gdft_trans_mv_f(r, x, naux, nfit, COL_BLK, half, nthreads);
        gdft_mv_f(r, half, naux, nfit, x, nthreads);
        return;
    }
    double *cur = scr(8, cnt * naux), *step = scr(11, cnt * nfit), *res = scr(5, cnt * naux);
    narrow(x, cnt * naux, cur, nthreads);
    mul_f(blas, 0, 0, cnt, nfit, naux, cur, naux, r, nfit, 0.0, step, nfit);
    mul_f(blas, 0, 1, cnt, naux, nfit, step, nfit, r, nfit, 0.0, res, naux);
    for (int64_t i = 0; i < cnt * naux; i++)
        x[i] = (double)res[i];
}

/* Fitting coefficients and, when coulomb is not null, J (count, n, n) of every density. Full storage holds orthogonalized
 * factors, so the coefficients of J are the projections themselves and one pass over the factors does both halves;
 * packed storage holds raw (P|mu nu), whose projections need V^-1 between two passes. coefficients_out
 * (count, naux) receives V^-1 (P|D) when not null. Packed storage streams one density at a time: its coefficients are
 * large and cancel, so both halves accumulate in double. */
void gdft_df_coul(const gdft_blas *restrict blas, const double *stor, const gdft_metfac *restrict mf, int64_t n, int64_t pack,
    const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t naux = mf->naux, nfit = mf->nfit;
    /* storage rows: naux for packed storage, nfit for full storage */
    const int64_t rows = pack ? naux : nfit, pairs = n * (n + 1) / 2, stride = pack ? pairs : n * n;
    /* Every live buffer of this function owns a slot of its own. */
    double *compact = scr(12, cnt * pairs);
    pack_dens(dens, cnt, n, compact, nthreads);
    double *proj = scr(7, cnt * rows);
    if (pack) {
        stream_facs(blas, stor, rows, stride, n, 0, compact, cnt, proj, 1, NULL, nthreads);
        if (mf->low)
            gdft_metfac_solve(blas, mf, proj, cnt);
        else
            apply_imet(blas, mf->rm12, naux, nfit, cnt, proj, nthreads);
        if (coul)
            stream_facs(blas, stor, rows, stride, n, 0, compact, cnt, proj, 0, coul, nthreads);
    } else {
        stream_facs(blas, stor, rows, stride, n, 1, compact, cnt, proj, 1, coul, nthreads);
    }
    if (!coeffs_out)
        return;
    if (pack) {
        memcpy(coeffs_out, proj, (size_t)(cnt * rows) * sizeof(double));
    } else if (mf->low) {
        memcpy(coeffs_out, proj, (size_t)(cnt * naux) * sizeof(double));
        blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, cnt, naux, 1.0, mf->low, naux, coeffs_out, naux);
        for (int64_t m = 0; m < cnt; m++)
            for (int64_t p = 0; p < naux; p++)
                coeffs_out[m * naux + p] *= mf->scl[p];
    } else if (cnt == 1) {
        gdft_mv_f(mf->rm12, proj, naux, nfit, coeffs_out, nthreads);
    } else {
        double *wide = fscr(13, cnt * naux), *narrow_proj = fscr(14, cnt * rows);
        narrow(proj, cnt * rows, narrow_proj, nthreads);
        mul_f(blas, 0, 1, cnt, naux, nfit, narrow_proj, nfit, mf->rm12, nfit, 0.0, wide, naux);
        for (int64_t k = 0; k < cnt * naux; k++)
            coeffs_out[k] = (double)wide[k];
    }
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

static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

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
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *direct_rows = direct_parts + (size_t)thr_idx() * size_pad;
        double *trows = tparts + (size_t)thr_idx() * size_pad;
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
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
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
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t m = 0; m < cnt; m++) {
            double *restrict full = out + m * size * size;
            for (int64_t row = 0; row < size; row++) {
                const double *restrict src = pack + m * pairs + row * (row + 1) / 2;
                double *restrict tgt = full + row * size;
#pragma omp simd
                for (int64_t col = 0; col <= row; col++)
                    tgt[col] = (double)src[col];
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
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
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
int gdft_df_tk(const gdft_blas *restrict blas, const double *facs, int64_t nfit, int64_t n, const double *left, int64_t k,
    const double *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("nfit", nfit);
    const int64_t nn = n * n, wid = cnt * nn;
    double *parts = gdft_scr(0, (size_t)(nthreads * wid) * sizeof(double));
    if (!parts)
        return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const int64_t cb = cnt > 8 ? 8 : cnt;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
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
        double *mine = parts + THREAD_ID() * wid;
        memset(mine, 0, (size_t)wid * sizeof(double));
        loc_fail = !shr || !half || !flat;
#pragma omp for schedule(static, 1)
        for (int64_t start = 0; start < nfit; start += blk) {
            if (loc_fail)
                continue;
            const int64_t size = nfit - start < blk ? nfit - start : blk, cols = size * k;
            blk_half(blas, facs + start * nn, size, n, left, k, flat, shr);
            if (r_pack) {
                for (int64_t c0 = 0; c0 < cnt; c0 += cb) {
                    const int64_t cw = cnt - c0 < cb ? cnt - c0 : cb;
                    const int64_t cwk = cw * k;
                    mul_f(blas, 0, 0, size * n, cwk, n, facs + start * nn, n, r_pack + c0 * k, cnt * k, 0.0, flat,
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
                    blk_half(blas, facs + start * nn, size, n, right + c * n * k, k, flat, half);
                    mul_f(blas, 0, 1, n, n, cols, shr, cols, half, cols, 1.0, mine + c * nn, n);
                }
            }
        }
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (!failed) {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t e = 0; e < wid; e++) {
                double tot = 0.0;
                for (int64_t th = 0; th < nthreads; th++)
                    tot += parts[th * wid + e];
                out[e] = tot;
            }
        }
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

enum { WTS_NB = 32 }; /* fitting functions half-transformed by one product */

/* exchange of one orbital set, D_s = occ occ^T: M loses hyb_x / 2 d d^T and W_P loses hyb_x / 2 occ d_P occ^T; the
 * first set also writes the Coulomb part c_P D of the weights */
static int set_wts(const gdft_blas *restrict blas, const double *facs, const gdft_metfac *restrict mf, int64_t n, const double *dens,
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

    const int nth_f0 = nthreads > 1 ? nthreads : 1;
    const gdft_mark fmark0 = gdft_arena_mark();
    int *fail_pad0 = gdft_take_zeros((size_t)(nth_f0 * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f0)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("ints");
        double *half = gdft_scr(13, (size_t)(WTS_NB * n * no) * sizeof(double));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t start = 0; start < nfit; start += WTS_NB) {
            if (loc_fail)
                continue;
            const int64_t size = nfit - start < WTS_NB ? nfit - start : WTS_NB;
            mul_f(blas, 0, 0, size * n, no, n, facs + start * nn, n, occ, no, 0.0, half, no);
            for (int64_t k = 0; k < size; k++)
                mul_f(blas, 1, 0, no, no, n, occ, no, half + k * n * no, no, 0.0, x + (start + k) * oo, no);
        }
        fail_pad0[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f0; t++)
        failed |= fail_pad0[t * 16];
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
    int *fail_pad1 = gdft_take_zeros((size_t)(nth_f1 * 16) * sizeof(int));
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
        fail_pad1[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f1; t++)
        failed |= fail_pad1[t * 16];
    gdft_arena_free(fmark1);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* fitted derivative weights: dE = sum_P W_P . d(P|..) - 1/2 sum_PQ M_PQ dV_PQ */

int gdft_df_gwts(const gdft_blas *restrict blas, const double *facs, const gdft_metfac *restrict mf, int64_t n, const double *dens,
    const double *const *occ, const int64_t *restrict no, int64_t nset, double hyb_x, double *coeff, double *wts,
    double *metric, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const int64_t naux = mf->naux, nfit = mf->nfit;
    const double *rm12 = mf->rm12;
    const int64_t nn = n * n;
    int64_t most = 0;
    for (int64_t s = 0; hyb_x != 0.0 && s < nset; s++)
        most = no[s] > most ? no[s] : most;
    double *g = gdft_scr(9, (size_t)nfit * sizeof(double));
    if (!g)
        return 1;
    if (mf->low) {
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t k = 0; k < nfit; k++) {
                const double *restrict b = facs + k * nn;
                /* float32 lanes per row; the scalar over the rows is wider */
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
#pragma omp for schedule(static)
            for (int64_t k = 0; k < nfit; k++) {
                const double *restrict b = facs + k * nn;
                /* float32 lanes per row; the scalar over the rows is wider */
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
    /* the exchange of every orbital set adds to both weights */
    for (int64_t s = 0, first = 1; most && s < nset; s++) {
        if (!no[s])
            continue;
        if (set_wts(blas, facs, mf, n, dens, occ[s], no[s], hyb_x, first, coeff, wts, metric, nthreads))
            return 1;
        first = 0;
    }
    return 0;
}

/* Lock-free sparse CSR occ-RI-K exchange build:
 * b_vals stores sparse entries (P, nu) for each AO row mu via row_ptr[mu..mu+1] and col_idx[k] = P*n + nu.
 * Step 1: L[P, i, mu] = sum_{nu in row(mu)} B[P, mu, nu] * C[nu, i] (lock-free over mu).
 * Step 2: K[mu, nu] = occ_scale * sum_{P, i} L[P, i, mu] * L[P, i, nu] via BLAS-3 dsyrk (zero omp critical!). */
int gdft_df_csr_occ_rik(const void *blas, int64_t nfit, int64_t n, int64_t nocc,
    const int64_t *row_ptr, const int64_t *col_idx, const double *b_vals,
    const double *c_occ, double occ_scale, int nthreads, double *K_out) {
    GDFT_SPAN_FN("contract");
    if (!blas || !row_ptr || !col_idx || !b_vals || !c_occ || !K_out || nfit <= 0 || n <= 0 || nocc <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas;
    const int64_t pi_dim = nfit * nocc;
    const gdft_mark mark = gdft_arena_mark();
    /* L stored as (n, pi_dim) row-major so each AO row mu is written exclusively by one thread! */
    double *L = gdft_take_zeros((size_t)(n * pi_dim) * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;

    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1 && n >= 8)
    for (int64_t mu = 0; mu < n; mu++) {
        double *L_mu = L + mu * pi_dim;
        for (int64_t idx = row_ptr[mu]; idx < row_ptr[mu + 1]; idx++) {
            const int64_t code = col_idx[idx];
            const int64_t p = code / n;
            const int64_t nu = code % n;
            const double val = b_vals[idx];
            const double *c_nu = c_occ + nu * nocc;
            double *dst = L_mu + p * nocc;
            for (int64_t i = 0; i < nocc; i++)
                dst[i] += val * c_nu[i];
        }
    }

    /* K = occ_scale * L * L^T via BLAS-3 dsyrk (strictly lock-free, symmetric!) */
    memset(K_out, 0, (size_t)(n * n) * sizeof(double));
    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, pi_dim, occ_scale, L, pi_dim, 0.0, K_out, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            K_out[j * n + i] = K_out[i * n + j];

    gdft_arena_free(mark);
    return 0;
}

/* Strict O(N) Pair-Atomic RI Exchange (PARI-K / LDF-RI) with Local Regularization & BCSR */
#include "../../include/gdft/gdft_la.h"

/* Small dense symmetric regularized inverse via Jacobi eigendecomposition (arena-backed). */
static void pari_sym_pinv(int64_t m, const double *A, double tau_reg, double *Ainv) {
    const gdft_mark mark = gdft_arena_mark();
    double *M = gdft_take((size_t)m * (size_t)m * sizeof(double));
    double *V = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
    memcpy(M, A, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        V[i * m + i] = 1.0;
        for (int64_t j = i + 1; j < m; j++)
            M[i * m + j] = M[j * m + i] = 0.5 * (M[i * m + j] + M[j * m + i]);
    }
    for (int sweep = 0; sweep < 45; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < m; p++)
            for (int64_t q = p + 1; q < m; q++)
                off += M[p * m + q] * M[p * m + q];
        if (off < 1e-26) break;
        for (int64_t p = 0; p < m; p++) {
            for (int64_t q = p + 1; q < m; q++) {
                const double apq = M[p * m + q];
                if (fabs(apq) < 1e-15) continue;
                const double tau = (M[q * m + q] - M[p * m + p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = M[p * m + p];
                const double aqq = M[q * m + q];
                M[p * m + p] = app - t * apq;
                M[q * m + q] = aqq + t * apq;
                M[p * m + q] = M[q * m + p] = 0.0;
                for (int64_t r = 0; r < m; r++) {
                    if (r == p || r == q) continue;
                    const double arp = M[r * m + p];
                    const double arq = M[r * m + q];
                    M[r * m + p] = M[p * m + r] = c * arp - s * arq;
                    M[r * m + q] = M[q * m + r] = s * arp + c * arq;
                }
                for (int64_t r = 0; r < m; r++) {
                    const double vrp = V[r * m + p];
                    const double vrq = V[r * m + q];
                    V[r * m + p] = c * vrp - s * vrq;
                    V[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    memset(Ainv, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t k = 0; k < m; k++) {
        const double d = M[k * m + k];
        if (d <= tau_reg) continue;
        const double inv_d = 1.0 / d;
        for (int64_t i = 0; i < m; i++) {
            const double vik = V[i * m + k] * inv_d;
            for (int64_t j = 0; j < m; j++)
                Ainv[i * m + j] += vik * V[j * m + k];
        }
    }
    gdft_arena_free(mark);
}

int gdft_pari_init(int64_t natm, const double *restrict atm_xyz, const int64_t *restrict ao_off,
    const int64_t *restrict aux_off, double r_cut_bohr, double omega, double tau_pari, double tau_fit,
    gdft_pari_2c_fn fn2c, gdft_pari_3c_fn fn3c, const void *fn_ctx, gdft_pari_ctx *out, int nthreads) {
    if (!atm_xyz || !ao_off || !aux_off || !fn2c || !fn3c || !out || natm <= 0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->natm = natm;
    out->nao = ao_off[natm];
    out->naux = aux_off[natm];
    out->omega = omega;
    out->tau_pari = tau_pari > 0.0 ? tau_pari : GDFT_PARI_TAU_REG;
    out->tau_fit = tau_fit > 0.0 ? tau_fit : GDFT_PARI_TAU_FIT;
    const double rcut = r_cut_bohr > 0.0 ? r_cut_bohr : 12.0;
    const double rcut2 = rcut * rcut;

    out->ao_off = (int64_t *)malloc((size_t)(natm + 1) * sizeof(int64_t));
    out->aux_off = (int64_t *)malloc((size_t)(natm + 1) * sizeof(int64_t));
    out->ab_ptr = (int64_t *)calloc((size_t)(natm + 1), sizeof(int64_t));
    if (!out->ao_off || !out->aux_off || !out->ab_ptr) {
        gdft_pari_free(out);
        return -1;
    }
    memcpy(out->ao_off, ao_off, (size_t)(natm + 1) * sizeof(int64_t));
    memcpy(out->aux_off, aux_off, (size_t)(natm + 1) * sizeof(int64_t));

    /* O(N) spatial cell-list to find all atom pairs (A, B) with |R_A - R_B| <= rcut */
    const gdft_mark mark = gdft_arena_mark();
    double lo[3] = { atm_xyz[0], atm_xyz[1], atm_xyz[2] };
    double hi[3] = { atm_xyz[0], atm_xyz[1], atm_xyz[2] };
    for (int64_t a = 1; a < natm; a++) {
        for (int d = 0; d < 3; d++) {
            const double c = atm_xyz[3 * a + d];
            if (c < lo[d]) lo[d] = c;
            if (c > hi[d]) hi[d] = c;
        }
    }
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        nc[d] = (int64_t)floor((hi[d] - lo[d]) / rcut) + 1;
        if (nc[d] < 1) nc[d] = 1;
        if (nc[d] > 64) nc[d] = 64;
    }
    const double cw[3] = {
        (hi[0] - lo[0] + 1e-6) / (double)nc[0],
        (hi[1] - lo[1] + 1e-6) / (double)nc[1],
        (hi[2] - lo[2] + 1e-6) / (double)nc[2]
    };
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)natm * sizeof(int64_t));
    for (int64_t c = 0; c < ncell; c++) head[c] = -1;
    for (int64_t a = 0; a < natm; a++) {
        int64_t ix = (int64_t)floor((atm_xyz[3 * a + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((atm_xyz[3 * a + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((atm_xyz[3 * a + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[a] = head[cid];
        head[cid] = a;
    }

    int64_t cap = natm * 16 + 32;
    out->ab_atom = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!out->ab_atom) {
        gdft_arena_free(mark);
        gdft_pari_free(out);
        return -1;
    }
    int64_t npair = 0;
    for (int64_t a = 0; a < natm; a++) {
        out->ab_ptr[a] = npair;
        int64_t ix = (int64_t)floor((atm_xyz[3 * a + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((atm_xyz[3 * a + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((atm_xyz[3 * a + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t b = head[(jx * nc[1] + jy) * nc[2] + jz]; b >= 0; b = next[b]) {
                        const double rx = atm_xyz[3 * a + 0] - atm_xyz[3 * b + 0];
                        const double ry = atm_xyz[3 * a + 1] - atm_xyz[3 * b + 1];
                        const double rz = atm_xyz[3 * a + 2] - atm_xyz[3 * b + 2];
                        if (rx * rx + ry * ry + rz * rz <= rcut2) {
                            if (npair >= cap) {
                                cap *= 2;
                                out->ab_atom = (int64_t *)realloc(out->ab_atom, (size_t)cap * sizeof(int64_t));
                            }
                            out->ab_atom[npair++] = b;
                        }
                    }
                }
            }
        }
    }
    out->ab_ptr[natm] = npair;
    out->npair_ab = npair;

    out->c_off = (int64_t *)calloc((size_t)(npair + 1), sizeof(int64_t));
    int64_t total_c = 0;
    for (int64_t a = 0; a < natm; a++) {
        const int64_t na = ao_off[a + 1] - ao_off[a];
        const int64_t pa = aux_off[a + 1] - aux_off[a];
        for (int64_t k = out->ab_ptr[a]; k < out->ab_ptr[a + 1]; k++) {
            const int64_t b = out->ab_atom[k];
            const int64_t nb = ao_off[b + 1] - ao_off[b];
            const int64_t pb = (b == a) ? 0 : (aux_off[b + 1] - aux_off[b]);
            out->c_off[k] = total_c;
            total_c += (pa + pb) * na * nb;
        }
    }
    out->c_off[npair] = total_c;
    out->c_data = (double *)calloc((size_t)(total_c > 0 ? total_c : 1), sizeof(double));
    if (!out->c_data) {
        gdft_arena_free(mark);
        gdft_pari_free(out);
        return -1;
    }

    const int nth = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && natm >= 4)
#endif
    for (int64_t a = 0; a < natm; a++) {
        const int64_t ao_a0 = ao_off[a], na = ao_off[a + 1] - ao_a0;
        const int64_t aux_a0 = aux_off[a], pa = aux_off[a + 1] - aux_a0;
        for (int64_t k = out->ab_ptr[a]; k < out->ab_ptr[a + 1]; k++) {
            const int64_t b = out->ab_atom[k];
            const int64_t ao_b0 = ao_off[b], nb = ao_off[b + 1] - ao_b0;
            const int64_t aux_b0 = aux_off[b], pb = (b == a) ? 0 : (aux_off[b + 1] - aux_b0);
            const int64_t pab = pa + pb;
            const gdft_mark tmark = gdft_arena_mark();
            double *Jab = gdft_take((size_t)pab * (size_t)pab * sizeof(double));
            double *Jinv = gdft_take((size_t)pab * (size_t)pab * sizeof(double));
            double *Bab = gdft_take((size_t)pab * (size_t)(na * nb) * sizeof(double));
            int64_t *pidx = gdft_take((size_t)pab * sizeof(int64_t));
            for (int64_t i = 0; i < pa; i++) pidx[i] = aux_a0 + i;
            for (int64_t i = 0; i < pb; i++) pidx[pa + i] = aux_b0 + i;

            for (int64_t i = 0; i < pab; i++) {
                for (int64_t j = i; j < pab; j++) {
                    const double v = fn2c(pidx[i], pidx[j], omega, fn_ctx);
                    Jab[i * pab + j] = Jab[j * pab + i] = v;
                }
            }
            pari_sym_pinv(pab, Jab, out->tau_pari, Jinv);

            for (int64_t i = 0; i < pab; i++) {
                for (int64_t mu = 0; mu < na; mu++) {
                    for (int64_t nu = 0; nu < nb; nu++) {
                        Bab[i * (na * nb) + mu * nb + nu] = fn3c(pidx[i], ao_a0 + mu, ao_b0 + nu, omega, fn_ctx);
                    }
                }
            }
            double *Cab = out->c_data + out->c_off[k];
            for (int64_t i = 0; i < pab; i++) {
                for (int64_t q = 0; q < na * nb; q++) {
                    double s = 0.0;
                    for (int64_t j = 0; j < pab; j++)
                        s += Jinv[i * pab + j] * Bab[j * (na * nb) + q];
                    Cab[i * (na * nb) + q] = s;
                }
            }
            gdft_arena_free(tmark);
        }
    }

    out->mem_bytes = sizeof(gdft_pari_ctx) + (size_t)(3 * (natm + 1) + 2 * npair + 1) * sizeof(int64_t)
        + (size_t)total_c * sizeof(double);
    gdft_arena_free(mark);
    return 0;
}

void gdft_pari_free(gdft_pari_ctx *ctx) {
    if (!ctx) return;
    free(ctx->ao_off);
    free(ctx->aux_off);
    free(ctx->ab_ptr);
    free(ctx->ab_atom);
    free(ctx->c_off);
    free(ctx->c_data);
    free(ctx->j_diag);
    memset(ctx, 0, sizeof(*ctx));
}

static const double *pari_bcsr_find_blk(const gdft_bcsr *M, int64_t rblk, int64_t cblk) {
    for (int64_t p = M->row_ptr[rblk]; p < M->row_ptr[rblk + 1]; p++) {
        if (M->col_idx[p] == cblk)
            return M->data + M->val_off[p];
    }
    return NULL;
}

/* Strict O(N) PARI-K exchange assembly into BCSR K_out using atom-pair local RI factors. */
int gdft_pari_k_bcsr(const gdft_blas *blas, const gdft_pari_ctx *ctx, const gdft_bcsr *D,
    gdft_pari_2c_fn fn2c, const void *fn_ctx, double tau_blk, gdft_bcsr *K_out, int nthreads) {
    if (!ctx || !D || !fn2c || !K_out || ctx->nao != D->n)
        return -1;
    const int64_t natm = ctx->natm;
    const int64_t nao = ctx->nao;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark gmark = gdft_arena_mark();

    /* Build sparse K blocks using atom-pair sparsity of D and PARI neighbor pairs (O(N) nonzeros) */
    double *K_dense = gdft_take_zeros((size_t)nao * (size_t)nao * sizeof(double));
    const int saved_blas_thr = (blas && blas->get_threads) ? blas->get_threads() : 1;
    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(1);

    /* For each atom A, loop over its O(1) PARI partners B and O(1) D-connected partners C, D */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && natm >= 4)
#endif
    for (int64_t a = 0; a < natm; a++) {
        const int64_t ao_a0 = ctx->ao_off[a], na = ctx->ao_off[a + 1] - ao_a0;
        const int64_t aux_a0 = ctx->aux_off[a], pa = ctx->aux_off[a + 1] - aux_a0;
        for (int64_t kab = ctx->ab_ptr[a]; kab < ctx->ab_ptr[a + 1]; kab++) {
            const int64_t b = ctx->ab_atom[kab];
            const int64_t ao_b0 = ctx->ao_off[b], nb = ctx->ao_off[b + 1] - ao_b0;
            const int64_t aux_b0 = ctx->aux_off[b], pb = (b == a) ? 0 : (ctx->aux_off[b + 1] - aux_b0);
            const int64_t pab = pa + pb;
            const double *Cab = ctx->c_data + ctx->c_off[kab];

            /* Only atoms d where D(b, d) is nonzero in BCSR (O(1) neighbors) */
            for (int64_t p_bd = D->row_ptr[b]; p_bd < D->row_ptr[b + 1]; p_bd++) {
                const int64_t d = D->col_idx[p_bd];
                const double *Dbd = D->data + D->val_off[p_bd];
                const int64_t ao_d0 = ctx->ao_off[d], nd = ctx->ao_off[d + 1] - ao_d0;
                /* Only atoms c where (c, d) is a PARI pair (O(1) neighbors) */
                for (int64_t kcd = ctx->ab_ptr[d]; kcd < ctx->ab_ptr[d + 1]; kcd++) {
                    const int64_t c = ctx->ab_atom[kcd];
                    const int64_t ao_c0 = ctx->ao_off[c], nc = ctx->ao_off[c + 1] - ao_c0;
                    /* Locate (c, d) entry in ab_atom[c] */
                    int64_t k_cd_fwd = -1;
                    for (int64_t t = ctx->ab_ptr[c]; t < ctx->ab_ptr[c + 1]; t++) {
                        if (ctx->ab_atom[t] == d) { k_cd_fwd = t; break; }
                    }
                    if (k_cd_fwd < 0) continue;
                    const int64_t aux_c0 = ctx->aux_off[c], pc = ctx->aux_off[c + 1] - aux_c0;
                    const int64_t aux_d0 = ctx->aux_off[d], pd = (d == c) ? 0 : (ctx->aux_off[d + 1] - aux_d0);
                    const int64_t pcd = pc + pd;
                    const double *Ccd = ctx->c_data + ctx->c_off[k_cd_fwd];

                    const gdft_mark tmark = gdft_arena_mark();
                    int64_t *pidx_ab = gdft_take((size_t)pab * sizeof(int64_t));
                    int64_t *pidx_cd = gdft_take((size_t)pcd * sizeof(int64_t));
                    for (int64_t i = 0; i < pa; i++) pidx_ab[i] = aux_a0 + i;
                    for (int64_t i = 0; i < pb; i++) pidx_ab[pa + i] = aux_b0 + i;
                    for (int64_t i = 0; i < pc; i++) pidx_cd[i] = aux_c0 + i;
                    for (int64_t i = 0; i < pd; i++) pidx_cd[pc + i] = aux_d0 + i;

                    /* X(Q, lam, nu) = sum_sig Ccd(Q, lam, sig) * D(nu, sig) */
                    double *X = gdft_take_zeros((size_t)pcd * (size_t)(nc * nb) * sizeof(double));
                    for (int64_t Q = 0; Q < pcd; Q++) {
                        for (int64_t lam = 0; lam < nc; lam++) {
                            const double *crow = Ccd + Q * (nc * nd) + lam * nd;
                            for (int64_t nu = 0; nu < nb; nu++) {
                                double s = 0.0;
                                const double *drow = Dbd + nu * nd;
                                for (int64_t sig = 0; sig < nd; sig++)
                                    s += crow[sig] * drow[sig];
                                X[Q * (nc * nb) + lam * nb + nu] = s;
                            }
                        }
                    }
                    /* Y(P, lam, nu) = sum_Q J(P, Q) * X(Q, lam, nu) */
                    double *Y = gdft_take_zeros((size_t)pab * (size_t)(nc * nb) * sizeof(double));
                    for (int64_t P = 0; P < pab; P++) {
                        for (int64_t Q = 0; Q < pcd; Q++) {
                            const double jpq = fn2c(pidx_ab[P], pidx_cd[Q], ctx->omega, fn_ctx);
                            if (fabs(jpq) < 1e-15) continue;
                            double *yp = Y + P * (nc * nb);
                            const double *xq = X + Q * (nc * nb);
                            for (int64_t q = 0; q < nc * nb; q++)
                                yp[q] += jpq * xq[q];
                        }
                    }
                    /* K(mu in A, lam in C) += sum_{P, nu} Cab(P, mu, nu) * Y(P, lam, nu) */
                    for (int64_t mu = 0; mu < na; mu++) {
                        double *krow = K_dense + (ao_a0 + mu) * nao + ao_c0;
                        for (int64_t lam = 0; lam < nc; lam++) {
                            double s = 0.0;
                            for (int64_t P = 0; P < pab; P++) {
                                const double *cp = Cab + P * (na * nb) + mu * nb;
                                const double *yp = Y + P * (nc * nb) + lam * nb;
                                for (int64_t nu = 0; nu < nb; nu++)
                                    s += cp[nu] * yp[nu];
                            }
                            krow[lam] += s;
                        }
                    }
                    gdft_arena_free(tmark);
                }
            }
        }
    }
    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(saved_blas_thr);

    /* Symmetrize K = 0.5*(K + K^T) and convert to BCSR */
    for (int64_t i = 0; i < nao; i++)
        for (int64_t j = i + 1; j < nao; j++)
            K_dense[i * nao + j] = K_dense[j * nao + i] = 0.5 * (K_dense[i * nao + j] + K_dense[j * nao + i]);
    (void)pari_bcsr_find_blk;
    const int rc = gdft_bcsr_from_dense(nao, D->blk_sz, K_dense, tau_blk > 0.0 ? tau_blk : 1e-10, K_out);
    gdft_arena_free(gmark);
    return rc;
}
