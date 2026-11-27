#ifdef _OPENMP
#include <omp.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_scratch.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"

/* Declarations shared by the Coulomb and exchange contraction sources. */

void gdft_mv_d(const double *matrix, const double *vector, int64_t rows, int64_t columns, double *output,
                   int64_t nthreads);
void gdft_mv_f(const float *matrix, const double *vector, int64_t rows, int64_t columns, double *output,
                   int64_t nthreads);
void gdft_trans_mv_d(const double *matrix, const double *vector, int64_t rows, int64_t columns, int64_t block,
                              double *output, int64_t nthreads);
void gdft_trans_mv_f(const float *matrix, const double *vector, int64_t rows, int64_t columns, int64_t block,
                              double *output, int64_t nthreads);
void gdft_unpack_d(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
void gdft_unpack_f(const double *packed, int64_t count, int64_t size, float *output, int64_t nthreads);
void gdft_unpack_ff(const float *packed, int64_t count, int64_t size, float *output, int64_t nthreads);
void gdft_ex_tensor(const double *eri, const double *density, int64_t n, double *output, int64_t nthreads);

/* c = alpha op(a) op(b) + beta c, row-major */
static inline void mul(const Blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                            const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
                            int64_t ldc) {
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a, lda, b, ldb,
                beta, c, ldc);
}

/* Widen count float32 factors to double, for the accumulation lanes that stay in double. */
static inline void widen(const float *src, int64_t off, int64_t cnt, double *out, int64_t nthreads) {
    const float *restrict vals = src + off;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < cnt; k++) out[k] = (double)vals[k];
}

/* c = op(a) op(b) + beta c, row-major, in the storage precision of the fitted factors. */
static inline void mul_f(const Blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                              const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c,
                              int64_t ldc) {
    blas->sgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0f, a, lda, b,
                ldb, beta, c, ldc);
}
/* c += alpha a b^T */
static inline void mul_f_add(const Blas *blas, int64_t m, int64_t n, int64_t k, float alpha, const float *a,
                             int64_t lda, const float *b, int64_t ldb, float *c, int64_t ldc) {
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, m, n, k, alpha, a, lda, b, ldb, 1.0f, c, ldc);
}

/* Copy count doubles into float32. */
static inline void narrow(const double *src, int64_t cnt, float *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < cnt; k++) out[k] = (float)src[k];
}

/* Coulomb and exchange of density stacks from the in-core four-center tensor (n, n, n, n). */

void gdft_conv_coul(const Blas *blas, const double *eri, const double *dm, int64_t cnt, int64_t n,
                               double *out, int64_t nthreads) {
    (void)nthreads;
    mul(blas, 0, 0, cnt, n * n, n * n, dm, n * n, eri, n * n, 0.0, out, n * n);
}

void gdft_conv_k(const double *eri, const double *dm, int64_t cnt, int64_t n, double *out,
                                int64_t nthreads) {
    for (int64_t c = 0; c < cnt; c++)
        gdft_ex_tensor(eri, dm + c * n * n, n, out + c * n * n, nthreads);
}

/* K(L R_c^T): left (n, k), right (count, n, k) */
void gdft_conv_tk(const Blas *blas, const double *eri, const double *left,
                                           const double *right, int64_t cnt, int64_t n, int64_t k, double *out,
                                           int64_t nthreads) {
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

enum { COLUMN_BLOCK = 1024 }; /* columns per worker of the metric back-transformation */
enum { OWN_BYTES = 1 << 20, ROWS_LEAST = 4, ROWS_MOST = 64 }; /* cache footprint of one block per thread */

/* Lower triangle in tril order with off-diagonal elements doubled, so packed dot products equal full ones. */
static void pack_dens(const double *dm, int64_t cnt, int64_t n, double *pack, int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t m = 0; m < cnt; m++)
        for (int64_t i = 0; i < n; i++) {
            const double *restrict dens = dm + m * n * n;
            double *restrict out = pack + m * pairs + i * (i + 1) / 2;
            for (int64_t j = 0; j < i; j++) out[j] = dens[i * n + j] + dens[j * n + i];
            out[i] = dens[i * n + i];
        }
}

/* First orbital row of thread t when the triangle is split into shares of equal pair count. */
static int64_t first_row(int64_t n, int64_t t, int64_t thrs) {
    const int64_t tgt = n * (n + 1) / 2 * t / thrs;
    int64_t row = 0;
    while (row < n && (row + 1) * (row + 2) / 2 <= tgt) row++;
    return t >= thrs ? n : row;
}

/* One block of stored rows against one density: partial[p] = <B_p, d> over the orbital rows [r0, r1). */
#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum_pd(__m256d v) {
    const __m128d h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}
#endif
static void proj_rows(const float *blk, int64_t size, int64_t stride, int64_t n, int full, int64_t r0, int64_t r1,
                         const double *dens, double *partial) {
    int64_t p = 0;
    for (; p + 4 <= size; p += 4) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const float *restrict a = blk + p * stride + (full ? i * n : pair), *restrict b = a + stride,
                                  *restrict c = b + stride, *restrict e = c + stride;
            const double *restrict d = dens + pair;
            int64_t k = 0;
#if defined(__AVX2__) && defined(__FMA__)
            /* the compiler keeps this four-way widening reduction scalar */
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd(), v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
            for (; k + 4 <= i + 1; k += 4) {
                const __m256d w = _mm256_loadu_pd(d + k);
                v0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + k)), w, v0);
                v1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(b + k)), w, v1);
                v2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(c + k)), w, v2);
                v3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(e + k)), w, v3);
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
            const float *restrict a = blk + p * stride + (full ? i * n : pair);
            const double *restrict d = dens + pair;
#pragma omp simd reduction(+ : tot)
            for (int64_t k = 0; k <= i; k++) tot += (double)a[k] * d[k];
        }
        partial[p] = tot;
    }
}

/* own[pair - r0 (r0 + 1) / 2] += sum_p g[p] B_p over the orbital rows [r0, r1). */
static void expand_rows(const float *blk, int64_t size, int64_t stride, int64_t n, int full, int64_t r0, int64_t r1,
                        const double *g, double *own) {
    const int64_t base = r0 * (r0 + 1) / 2;
    int64_t p = 0;
    for (; p + 4 <= size; p += 4) {
        const double w0 = g[p], w1 = g[p + 1], w2 = g[p + 2], w3 = g[p + 3];
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const float *restrict a = blk + p * stride + (full ? i * n : pair), *restrict b = a + stride,
                                  *restrict c = b + stride, *restrict e = c + stride;
            double *restrict out = own + pair - base;
#pragma omp simd
            for (int64_t k = 0; k <= i; k++)
                out[k] += w0 * (double)a[k] + w1 * (double)b[k] + w2 * (double)c[k] + w3 * (double)e[k];
        }
    }
    for (; p < size; p++)
        for (int64_t i = r0; i < r1; i++) {
            const int64_t pair = i * (i + 1) / 2;
            const float *restrict a = blk + p * stride + (full ? i * n : pair);
            double *restrict out = own + pair - base;
            const double w = g[p];
#pragma omp simd
            for (int64_t k = 0; k <= i; k++) out[k] += w * (double)a[k];
        }
}

/* The streaming pass over the stored factors. With project set, gamma (count, naux) receives <B_P, D_m> from the packed
 * densities (count, pairs); otherwise gamma is read. With coulomb set, coulomb (count, n, n) receives
 * sum_P gamma_mP B_P. With both, each block is projected and expanded before the next one is read. A density stack uses
 * single-precision matrix products on a thread-private contiguous copy of the block; one density runs on the stored
 * rows. */
static void stream_facs(const Blas *blas, const float *storage, int64_t naux, int64_t stride, int64_t n, int full,
                           const double *dm, int64_t cnt, double *gamma, int proj, double *coul,
                           int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
    const int64_t share = pairs / nthreads + 1;
    int64_t rows = OWN_BYTES / (share * (int64_t)sizeof(float));
    rows = rows < ROWS_LEAST ? ROWS_LEAST : rows > ROWS_MOST ? ROWS_MOST : rows / 4 * 4;
    /* partial projections of two consecutive blocks, so a thread may start the next block while others still sum */
    double *partials = scr(0, 2 * nthreads * cnt * rows);
    float *nar = NULL;
    if (cnt > 1 && proj) {
        nar = float_scr(1, cnt * pairs);
        narrow(dm, cnt * pairs, nar, nthreads);
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
        const int64_t thrs = omp_get_num_threads();
#else
        const int64_t thrs = 1;
#endif
        const int64_t thr = THREAD_ID();
        const int64_t r0 = first_row(n, thr, thrs), r1 = first_row(n, thr + 1, thrs);
        const int64_t base = r0 * (r0 + 1) / 2, wid = r1 * (r1 + 1) / 2 - base;
        double *own = coul ? scr_zeroed(2, cnt * wid) : NULL;
        double *g = scr(3, cnt * rows);
        float *copy = cnt > 1 ? float_scr(4, rows * wid) : NULL;
        float *prod = cnt > 1 ? float_scr(5, cnt * (wid > rows ? wid : rows)) : NULL;
        float *wts = cnt > 1 ? float_scr(6, cnt * rows) : NULL;
        for (int64_t start = 0, turn = 0; start < naux; start += rows, turn++) {
            const int64_t size = naux - start < rows ? naux - start : rows;
            const float *blk = storage + start * stride;
            if (cnt > 1)
                for (int64_t p = 0; p < size; p++)
                    for (int64_t i = r0; i < r1; i++)
                        memcpy(copy + p * wid + i * (i + 1) / 2 - base,
                               blk + p * stride + (full ? i * n : i * (i + 1) / 2), (size_t)(i + 1) * sizeof(float));
            if (proj) {
                double *buf = partials + (turn & 1) * nthreads * cnt * rows;
                double *mine = buf + thr * cnt * rows;
                if (cnt == 1) {
                    proj_rows(blk, size, stride, n, full, r0, r1, dm, mine);
                } else {
                    if (wid)
                        mul_f(blas, 0, 1, cnt, size, wid, nar + base, pairs, copy, wid, 0.0f, prod,
                                   size);
                    for (int64_t m = 0; m < cnt; m++)
                        for (int64_t p = 0; p < size; p++)
                            mine[m * rows + p] = wid ? (double)prod[m * size + p] : 0.0;
                }
#pragma omp barrier
                for (int64_t m = 0; m < cnt; m++)
                    for (int64_t p = 0; p < size; p++) {
                        double tot = 0.0;
                        for (int64_t t = 0; t < thrs; t++) tot += buf[t * cnt * rows + m * rows + p];
                        g[m * size + p] = tot;
                        if (thr == 0) gamma[m * naux + start + p] = tot;
                    }
            } else {
                for (int64_t m = 0; m < cnt; m++)
                    memcpy(g + m * size, gamma + m * naux + start, (size_t)size * sizeof(double));
            }
            if (!coul || !wid) continue;
            if (cnt == 1) {
                expand_rows(blk, size, stride, n, full, r0, r1, g, own);
            } else {
                for (int64_t e = 0; e < cnt * size; e++) wts[e] = (float)g[e];
                mul_f(blas, 0, 0, cnt, wid, size, wts, size, copy, wid, 0.0f, prod, wid);
#pragma omp simd
                for (int64_t e = 0; e < cnt * wid; e++) own[e] += (double)prod[e];
            }
        }
        if (coul)
            for (int64_t m = 0; m < cnt; m++)
                for (int64_t i = r0; i < r1; i++)
                    memcpy(coul + m * n * n + i * n, own + m * wid + i * (i + 1) / 2 - base,
                           (size_t)(i + 1) * sizeof(double));
    }
    if (blas->set_threads) blas->set_threads(saved);
    if (coul) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 8) collapse(2)
        for (int64_t m = 0; m < cnt; m++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i + 1; j < n; j++) coul[m * n * n + i * n + j] = coul[m * n * n + j * n + i];
    }
}

/* x (count, naux) <- x R R^T = x V^-1 with R (naux, nfit) float32. The projections are the cross-block accumulator and
 * stay float64, so a single density runs the two matvecs straight into it and a density stack narrows once, multiplies
 * in float32, and widens the result back. */
static void apply_inv_metric(const Blas *blas, const float *r, int64_t naux, int64_t nfit, int64_t cnt,
                                 double *x, int64_t nthreads) {
    double *half = scr(4, cnt * nfit);
    if (cnt == 1) {
        gdft_trans_mv_f(r, x, naux, nfit, COLUMN_BLOCK, half, nthreads);
        gdft_mv_f(r, half, naux, nfit, x, nthreads);
        return;
    }
    float *cur = scr(8, cnt * naux), *step = scr(11, cnt * nfit), *res = scr(5, cnt * naux);
    narrow(x, cnt * naux, cur, nthreads);
    mul_f(blas, 0, 0, cnt, nfit, naux, cur, naux, r, nfit, 0.0f, step, nfit);
    mul_f(blas, 0, 1, cnt, naux, nfit, step, nfit, r, nfit, 0.0f, res, naux);
    for (int64_t i = 0; i < cnt * naux; i++) x[i] = (double)res[i];
}

/* Fitting coefficients and, when coulomb is not null, J (count, n, n) of every density. Full storage holds orthogonalized
 * factors, so the coefficients of J are the projections themselves and one pass over the factors does both halves;
 * packed storage holds raw (P|mu nu), whose projections need V^-1 = R R^T between two passes. coefficients_out
 * (count, naux) receives V^-1 (P|D) = R (...) when not null. */
void gdft_df_coul(const Blas *blas, const float *storage, int64_t naux, int64_t n, int64_t pack,
                         const float *rm12, int64_t roots, int64_t nfit, const double *dm, int64_t cnt,
                         double *coeffs_out, double *coul, int64_t nthreads) {
    /* storage rows: naux for packed storage, nfit for full storage */
    const int64_t rows = pack ? roots : naux, pairs = n * (n + 1) / 2, stride = pack ? pairs : n * n;
    /* Every live buffer of this function owns a slot of its own. */
    double *compact = scr(12, cnt * pairs);
    pack_dens(dm, cnt, n, compact, nthreads);
    double *proj = scr(7, cnt * rows);
    if (pack) {
        stream_facs(blas, storage, rows, stride, n, 0, compact, cnt, proj, 1, NULL, nthreads);
        apply_inv_metric(blas, rm12, roots, nfit, cnt, proj, nthreads);
        if (coul)
            stream_facs(blas, storage, rows, stride, n, 0, compact, cnt, proj, 0, coul, nthreads);
    } else {
        stream_facs(blas, storage, rows, stride, n, 1, compact, cnt, proj, 1, coul, nthreads);
    }
    if (!coeffs_out) return;
    if (pack) {
        memcpy(coeffs_out, proj, (size_t)(cnt * rows) * sizeof(double));
    } else if (cnt == 1) {
        gdft_mv_f(rm12, proj, roots, nfit, coeffs_out, nthreads);
    } else {
        float *wide = float_scr(13, cnt * roots), *narrow_proj = float_scr(14, cnt * rows);
        narrow(proj, cnt * rows, narrow_proj, nthreads);
        mul_f(blas, 0, 1, cnt, roots, nfit, narrow_proj, nfit, rm12, nfit, 0.0f, wide, roots);
        for (int64_t k = 0; k < cnt * roots; k++) coeffs_out[k] = (double)wide[k];
    }
}

/* factors (nfit, n, n) = R^T storage of packed storage (naux, pairs). The product runs in double because R has entries
 * far above the factors and stays double in Python (measured: a single-precision transform loses 2.7e-4 relative). */
void gdft_df_facs(const Blas *blas, const float *storage, const float *rm12, int64_t naux,
                         int64_t nfit, int64_t n, float *facs, int64_t nthreads) {
    const int64_t pairs = n * (n + 1) / 2;
    float *df = scr(8, nfit * pairs);
    /* a Cholesky factor is upper triangular, so each column block stops at its last nonzero row */
    enum { COLS = 256 };
    for (int64_t k0 = 0; k0 < nfit; k0 += COLS) {
        const int64_t kb = nfit - k0 < COLS ? nfit - k0 : COLS;
        int64_t last = naux;
        for (int zero = 1; last > 0; last--) {
            for (int64_t k = k0; k < k0 + kb; k++)
                if (rm12[(last - 1) * nfit + k] != 0.0f) zero = 0;
            if (!zero) break;
        }
        mul_f(blas, 1, 0, kb, pairs, last, rm12 + k0, nfit, storage, pairs, 0.0f, df + k0 * pairs, pairs);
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
 * Direct right operand: virtual_virtual (naux, v, v), or built from full (naux, n, n) with virtual (n, v).
 * Outputs (count, o, v), overwritten. */
#define FUSED_EXCHANGE(T, NAME, GEMM)                                                                                      int NAME(const Blas *blas, int64_t naux, int64_t o, int64_t v, int64_t n, int64_t count,                                        const T *occupied_occupied, const T *occupied_virtual, const T *trial, const T *virtual_virtual,                       const T *full, const T *virtual_, int64_t chunk, int nthreads, double *direct, double *transposed) {              const int saved = blas->get_threads ? blas->get_threads() : 0;                                                         if (blas->set_threads) blas->set_threads(1);                                                                           const size_t size = (size_t)(count * o * v);                                                                           const int64_t batch_cap = count < TRIAL_BATCH ? count : TRIAL_BATCH;                                                   int failed = 0;                                                                                                        double *direct_parts = gdft_scr(0, (size_t)nthreads * size * sizeof(double));                                      double *transposed_parts = gdft_scr(1, (size_t)nthreads * size * sizeof(double));                                  T *trial_ov = gdft_scr(7, (size_t)(o * count * v) * sizeof(T));                                                    T *trial_vo = gdft_scr(8, (size_t)(v * count * o) * sizeof(T));                                                    if (!direct_parts || !transposed_parts || !trial_ov || !trial_vo) {                                                        if (blas->set_threads) blas->set_threads(saved);                                                                       return 1;                                                                                                          }                                                                                                                      memset(direct_parts, 0, (size_t)nthreads * size * sizeof(double));                                                     memset(transposed_parts, 0, (size_t)nthreads * size * sizeof(double));                                                 _Pragma("omp parallel for num_threads(nthreads) schedule(static)")                                                     for (int64_t c = 0; c < count; c++) {                                                                                      const T *tc = trial + c * o * v;                                                                                       for (int64_t i = 0; i < o; i++) {                                                                                          memcpy(trial_ov + (i * count + c) * v, tc + i * v, (size_t)v * sizeof(T));                                             for (int64_t a = 0; a < v; a++) trial_vo[(a * count + c) * o + i] = tc[i * v + a];                                 }                                                                                                                  }                                                                                                                      _Pragma("omp parallel num_threads(nthreads) reduction(| : failed)")                                                    {                                                                                                                          double *direct_rows = direct_parts + (size_t)thr_idx() * size;                                                    double *transposed_rows = transposed_parts + (size_t)thr_idx() * size;                                            T *direct_half = gdft_scr(2, (size_t)(batch_cap * o * chunk * v) * sizeof(T));                                     T *transposed_half = gdft_scr(3, (size_t)(batch_cap * o * chunk * o) * sizeof(T));                                 T *direct_part = gdft_scr(4, (size_t)(batch_cap * o * v) * sizeof(T));                                             T *transposed_part = gdft_scr(5, (size_t)(batch_cap * o * v) * sizeof(T));                                         T *tmp_ov = gdft_scr(9, (size_t)(o * batch_cap * v) * sizeof(T));                                                  T *tmp_oo = gdft_scr(10, (size_t)(o * batch_cap * o) * sizeof(T));                                                 T *built = virtual_virtual ? NULL : gdft_scr(6, (size_t)(chunk * v * v + n * v) * sizeof(T));                      T *half = built ? built + chunk * v * v : NULL;                                                                        failed = !direct_half || !transposed_half || !direct_part || !transposed_part || !tmp_ov || !tmp_oo ||                          (!virtual_virtual && !built);                                                                                 _Pragma("omp for schedule(dynamic, 1)")                                                                                for (int64_t start = 0; start < naux; start += chunk) {                                                                    if (failed) continue;                                                                                                  const int64_t nb = naux - start < chunk ? naux - start : chunk;                                                        const T *right = virtual_virtual ? virtual_virtual + start * v * v : built;                                            if (!virtual_virtual)                                                                                                      for (int64_t p = 0; p < nb; p++) {                                                                                         GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1, full + (start + p) * n * n, n, virtual_, v,                                0, half, v);                                                                                                      GEMM(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1, virtual_, v, half, v, 0, built + p * v * v, v);                      }                                                                                                                  for (int64_t c0 = 0; c0 < count; c0 += batch_cap) {                                                                        const int64_t cb = count - c0 < batch_cap ? count - c0 : batch_cap;                                                    for (int64_t p = 0; p < nb; p++) {                                                                                         GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * v, o, 1, occupied_occupied + (start + p) * o * o,                               o, trial_ov + c0 * v, count * v, 0, tmp_ov, cb * v);                                                              GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * o, v, 1, occupied_virtual + (start + p) * o * v,                                v, trial_vo + c0 * o, count * o, 0, tmp_oo, cb * o);                                                              for (int64_t c = 0; c < cb; c++)                                                                                           for (int64_t i = 0; i < o; i++) {                                                                                          memcpy(direct_half + ((c * o + i) * nb + p) * v, tmp_ov + (i * cb + c) * v,                                                   (size_t)v * sizeof(T));                                                                                         memcpy(transposed_half + ((c * o + i) * nb + p) * o, tmp_oo + (i * cb + c) * o,                                               (size_t)o * sizeof(T));                                                                                     }                                                                                                              }                                                                                                                      GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * v, 1, direct_half, nb * v, right, v, 0,                                 direct_part, v);                                                                                                  GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * o, 1, transposed_half, nb * o,                                          occupied_virtual + start * o * v, v, 0, transposed_part, v);                                                      double *d_out = direct_rows + c0 * o * v;                                                                              double *t_out = transposed_rows + c0 * o * v;                                                                          _Pragma("omp simd")                                                                                                    for (int64_t e = 0; e < cb * o * v; e++) {                                                                                 d_out[e] += (double)direct_part[e];                                                                                    t_out[e] += (double)transposed_part[e];                                                                            }                                                                                                                  }                                                                                                                  }                                                                                                                  }                                                                                                                      if (!failed) {                                                                                                             reduce(direct, direct_parts, (int64_t)size, nthreads);                                                                 reduce(transposed, transposed_parts, (int64_t)size, nthreads);                                                     }                                                                                                                      if (blas->set_threads) blas->set_threads(saved);                                                                       return failed;                                                                                                     }

FUSED_EXCHANGE(float, gdft_mo_exf, blas->sgemm)

/* Coulomb-metric transforms: the symmetric inverse square root and the triangular density-fitting transform. */


enum { ROWS = 128, COLUMNS = 384 };

/* output (nfit, m) = r^T x with r (naux, nfit), x (naux, m) */
void gdft_trans_mul(const Blas *blas, const float *r, const float *x, int64_t naux, int64_t nfit, int64_t m,
                              float *out, int64_t nthreads) {
    (void)nthreads;
    mul_f(blas, 1, 0, nfit, m, naux, r, nfit, x, m, 0.0f, out, m);
}

/* metric (n, n) symmetric wide -> inverse square root factor, contiguous in factor[n * n], columns returned (or
 * negated when the Cholesky route was taken: factor = L^-T, upper triangular). Returns 0 on failure.
 *
 * The metric arrives in double because libcint wrote it there, and it is consumed in double: the Coulomb metric of a
 * real auxiliary basis has a condition number of order 1e7, so narrowing it to float32 before the factorization costs
 * 3.3e-3 relative on V^-1/2 and 1.5e-6 on J (measured on water def2-universal-jkfit), while the float32 factor it
 * produces costs 1.1e-9. Storage stays single precision; only this once-per-molecule factorization reads wide.
 *
 * The factorization is Jacobi-equilibrated: with d_i = V_ii^(-1/2) the matrix D V D has a spectrum of order one, so the
 * float32 metric neither loses its small eigenvectors below an absolute cutoff nor pushes its large ones against the
 * float32 range, and the rejection threshold is *relative* to the largest magnitude eigenvalue of that equilibrated
 * matrix. d_i is folded back into the factor, so callers still see V^(-1/2). The eigensolver and the Cholesky routine
 * are the double LAPACK entries of gdft_linalg.h (the kernels' BLAS struct exposes no single-precision variants); the
 * metric, the equilibrating scale, and the factor stay float32. */
int64_t gdft_met_ifac(const Blas *blas, const double *metric, int64_t n, double tol, float *fac,
                                   int64_t nthreads) {
    (void)nthreads;
    if (n <= 0) return 0;
    /* Private buffers from the arena: gdft_eigh takes and releases its own arena mark inside this call, so nothing
     * reachable from here can free them, and no scratch slot is shared with a callee. */
    const gdft_mark mark = gdft_arena_mark();
    double *work = gdft_take((size_t)(n * n) * sizeof(double));
    double *vals = gdft_take((size_t)n * sizeof(double));
    double *scl = gdft_take((size_t)n * sizeof(double));
    /* Reject a corrupt metric before it reaches LAPACK: a non-finite entry or a non-positive diagonal cannot be
     * factorized, and handing it to dsyevd turns a soft failure into a crash. */
    for (int64_t i = 0; i < n; i++)
        if (!isfinite(metric[i * n + i]) || metric[i * n + i] <= 0.0) {
            gdft_arena_free(mark);
            return 0;
        }
    for (int64_t idx = 0; idx < n * n; idx++)
        if (!isfinite(metric[idx])) {
            gdft_arena_free(mark);
            return 0;
        }
    for (int64_t i = 0; i < n; i++)
        scl[i] = 1.0 / sqrt(metric[i * n + i]);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) work[i * n + j] = scl[i] * metric[i * n + j] * scl[j];
    if (!gdft_cholesky(blas, n, work)) {
        double min_val = INFINITY;
        for (int64_t i = 0; i < n; i++)
            if (work[i * n + i] < min_val) min_val = work[i * n + i];
        if (min_val > 1.0e-3 && !gdft_invert_lower(blas, n, work)) {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) fac[i * n + j] = j >= i ? (float)(scl[i] * work[j * n + i]) : 0.0f;
            gdft_arena_free(mark);
            return -n;
        }
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) work[i * n + j] = scl[i] * metric[i * n + j] * scl[j];
    int64_t kept = 0;
    if (!gdft_eigh(blas, n, work, vals)) {
        double max = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double magnitude = fabs(vals[i]);
            if (magnitude > max) max = magnitude;
        }
        const double cut = tol * max;
        int64_t first = 0;
        while (first < n && !(vals[first] > cut)) first++;
        kept = n - first;
        for (int64_t i = 0; i < n; i++)
            for (int64_t c = 0; c < kept; c++)
                fac[i * kept + c] = (float)(scl[i] * work[(first + c) * n + i] / sqrt(vals[first + c]));
    }
    gdft_arena_free(mark);
    return kept;
}

/* Bandwidth-bound tensor contractions for Coulomb and exchange builds: each streams its large operand once in storage
 * order with float64 accumulation, for float64 or float32 storage. */

enum { TILE = 32 };

#define CONTRACTIONS(T, SUFFIX)                                                                                        \
    /* y_r = sum_c M_rc v_c */                                                                                         \
    void gdft_mv_##SUFFIX(const T *mat, const double *vec, int64_t rows, int64_t cols, double *out,      \
                              int64_t nthreads) {                                                                        \
        _Pragma("omp parallel for num_threads(nthreads) schedule(static)")                                             \
        for (int64_t r = 0; r < rows; r++) {                                                                           \
            const T *restrict row = mat + r * cols;                                                              \
            double tot = 0.0;                                                                                        \
            _Pragma("omp simd reduction(+ : tot)")                                                                   \
            for (int64_t c = 0; c < cols; c++) tot += (double)row[c] * vec[c];                                 \
            out[r] = tot;                                                                                         \
        }                                                                                                              \
    }                                                                                                                  \
    /* y_c = sum_r M_rc v_r, private column blocks, four rows per pass */                                              \
    void gdft_trans_mv_##SUFFIX(const T *mat, const double *vec, int64_t rows, int64_t cols,         \
                                         int64_t blk, double *output, int64_t nthreads) {                                \
        _Pragma("omp parallel for num_threads(nthreads) schedule(dynamic, 1)")                                         \
        for (int64_t first = 0; first < cols; first += blk) {                                                     \
            const int64_t wid = cols - first < blk ? cols - first : blk;                                   \
            double *restrict out = output + first;                                                                     \
            memset(out, 0, (size_t)wid * sizeof(double));                                                            \
            int64_t r = 0;                                                                                             \
            for (; r + 4 <= rows; r += 4) {                                                                            \
                const T *restrict a = mat + r * cols + first, *restrict b = a + cols,                         \
                                  *restrict c = b + cols, *restrict d = c + cols;                                \
                const double wa = vec[r], wb = vec[r + 1], wc = vec[r + 2], wd = vec[r + 3];               \
                _Pragma("omp simd")                                                                                    \
                for (int64_t k = 0; k < wid; k++)                                                                    \
                    out[k] += wa * (double)a[k] + wb * (double)b[k] + wc * (double)c[k] + wd * (double)d[k];           \
            }                                                                                                          \
            for (; r < rows; r++) {                                                                                    \
                const T *restrict a = mat + r * cols + first;                                                    \
                const double wa = vec[r];                                                                           \
                _Pragma("omp simd")                                                                                    \
                for (int64_t k = 0; k < wid; k++) out[k] += wa * (double)a[k];                                       \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    /* Row-major lower triangles (tril order) to full symmetric matrices, mirrored tile by tile. */                    \
    void gdft_unpack_##SUFFIX(const double *pack, int64_t cnt, int64_t size, T *out, int64_t nthreads) {            \
        const int64_t pairs = size * (size + 1) / 2;                                                                   \
        _Pragma("omp parallel for num_threads(nthreads) schedule(static)")                                             \
        for (int64_t m = 0; m < cnt; m++) {                                                                          \
            T *restrict full = out + m * size * size;                                                               \
            for (int64_t row = 0; row < size; row++) {                                                                 \
                const double *restrict src = pack + m * pairs + row * (row + 1) / 2;                              \
                T *restrict tgt = full + row * size;                                                                \
                _Pragma("omp simd")                                                                                    \
                for (int64_t col = 0; col <= row; col++) tgt[col] = (T)src[col];                  \
            }                                                                                                          \
            for (int64_t rs = 0; rs < size; rs += TILE)                                                                \
                for (int64_t cs = rs; cs < size; cs += TILE)                                                           \
                    for (int64_t row = rs; row < rs + TILE && row < size; row++)                                       \
                        for (int64_t col = cs > row + 1 ? cs : row + 1; col < cs + TILE && col < size;        \
                             col++)                                                                                 \
                            full[row * size + col] = full[col * size + row];                                     \
        }                                                                                                              \
    }                                                                                                                  \
    /* (a, b, c) -> (b, a, c) */                                                                                       \
    void gdft_trans_ld_##SUFFIX(const T *vals, int64_t a, int64_t b, int64_t c, T *out, int64_t nthreads) {  \
        _Pragma("omp parallel for num_threads(nthreads) schedule(static) collapse(2)")                                 \
        for (int64_t j = 0; j < b; j++)                                                                                \
            for (int64_t i = 0; i < a; i++)                                                                            \
                memcpy(out + (j * a + i) * c, vals + (i * b + j) * c, (size_t)c * sizeof(T));                     \
    }

CONTRACTIONS(double, d)
CONTRACTIONS(float, f)

/* Row-major lower float32 triangles (tril order) to full symmetric float32 matrices, mirrored tile by tile. */
void gdft_unpack_ff(const float *pack, int64_t cnt, int64_t size, float *out, int64_t nthreads) {
    const int64_t pairs = size * (size + 1) / 2;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t m = 0; m < cnt; m++) {
        float *restrict full = out + m * size * size;
        for (int64_t row = 0; row < size; row++) {
            const float *restrict src = pack + m * pairs + row * (row + 1) / 2;
            float *restrict tgt = full + row * size;
#pragma omp simd
            for (int64_t col = 0; col <= row; col++) tgt[col] = src[col];
        }
        for (int64_t rs = 0; rs < size; rs += TILE)
            for (int64_t cs = rs; cs < size; cs += TILE)
                for (int64_t row = rs; row < rs + TILE && row < size; row++)
                    for (int64_t col = cs > row + 1 ? cs : row + 1; col < cs + TILE && col < size; col++)
                        full[row * size + col] = full[col * size + row];
    }
}

/* K_ij = sum_kl (ik|jl) D_kl */
void gdft_ex_tensor(const double *eri, const double *dens, int64_t n, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            double tot = 0.0;
            for (int64_t k = 0; k < n; k++) {
                const double *restrict row = eri + ((i * n + k) * n + j) * n, *restrict d = dens + k * n;
#pragma omp simd reduction(+ : tot)
                for (int64_t l = 0; l < n; l++) tot += row[l] * d[l];
            }
            out[i * n + j] = tot;
        }
}

/* Exchange of non-symmetric transition products T_c = L R_c^T over stored float32 factors. This is the CPKS/Z-vector
 * lane, so the products and their accumulation stay in double and only the factor storage is single precision. */

/* K_c = sum_P (B_P L)(B_P R_c)^T. Each thread owns blocks of auxiliaries: B_P L is written once per block and shared by
 * every state, products stay in float32 and only the running sum is double. */
int gdft_df_tk(const Blas *blas, const float *facs, int64_t nfit, int64_t n, const float *left, int64_t k,
               const float *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads) {
    const int64_t nn = n * n, wid = cnt * nn;
    double *parts = gdft_scr(0, (size_t)(nthreads * wid) * sizeof(double));
    if (!parts) return 1;
    memset(parts, 0, (size_t)(nthreads * wid) * sizeof(double));
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
    int failed = 0;
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
    {
        float *shr = gdft_scr(1, (size_t)(n * blk * k) * sizeof(float));
        float *half = gdft_scr(2, (size_t)(n * blk * k) * sizeof(float));
        float *prod = gdft_scr(3, (size_t)nn * sizeof(float));
        double *mine = parts + THREAD_ID() * wid;
        failed = !shr || !half || !prod;
#pragma omp for schedule(static, 1)
        for (int64_t start = 0; start < nfit; start += blk) {
            if (failed) continue;
            const int64_t size = nfit - start < blk ? nfit - start : blk, cols = size * k;
            for (int64_t p = 0; p < size; p++)
                mul_f(blas, 0, 0, n, k, n, facs + (start + p) * nn, n, left, k, 0.0f, shr + p * k, cols);
            for (int64_t c = 0; c < cnt; c++) {
                for (int64_t p = 0; p < size; p++)
                    mul_f(blas, 0, 0, n, k, n, facs + (start + p) * nn, n, right + c * n * k, k, 0.0f, half + p * k,
                          cols);
                mul_f(blas, 0, 1, n, n, cols, shr, cols, half, cols, 0.0f, prod, n);
                double *restrict acc = mine + c * nn;
#pragma omp simd
                for (int64_t e = 0; e < nn; e++) acc[e] += (double)prod[e];
            }
        }
    }
    if (!failed) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t e = 0; e < wid; e++) {
            double tot = 0.0;
            for (int64_t th = 0; th < nthreads; th++) tot += parts[th * wid + e];
            out[e] = tot;
        }
    }
    if (blas->set_threads) blas->set_threads(saved);
    return failed;
}

/* fitted derivative weights: dE = sum_P W_P . d(P|..) - 1/2 sum_PQ M_PQ dV_PQ */
int gdft_df_gwts(const Blas *blas, const float *facs, const float *rm12, int64_t naux, int64_t nfit, int64_t n,
                 const float *dens, const float *occ, int64_t no, float hyb_x, float *coeff, float *wts, double *met,
                 int64_t nthreads) {
    const int64_t nn = n * n, oo = hyb_x != 0.0f ? no * no : 0;
    double *g = gdft_scr(9, (size_t)nfit * sizeof(double));
    if (!g) return 1;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < nfit; k++) {
        const float *restrict b = facs + k * nn;
        double tot = 0.0;
#pragma omp simd reduction(+ : tot)
        for (int64_t e = 0; e < nn; e++) tot += (double)b[e] * (double)dens[e];
        g[k] = tot;
    }
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t p = 0; p < naux; p++) {
        double tot = 0.0;
        for (int64_t k = 0; k < nfit; k++) tot += (double)rm12[p * nfit + k] * g[k];
        coeff[p] = (float)tot;
    }
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t p = 0; p < naux; p++)
        for (int64_t q = 0; q < naux; q++) met[p * naux + q] = (double)coeff[p] * (double)coeff[q];
    if (!oo) return 0;
    float *x = gdft_scr(10, (size_t)(nfit * oo) * sizeof(float));
    float *d = gdft_scr(11, (size_t)(naux * oo) * sizeof(float));
    float *mm = gdft_scr(12, (size_t)(naux * naux) * sizeof(float));
    if (!x || !d || !mm) return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
    int failed = 0;
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
    {
        float *half = gdft_scr(13, (size_t)(n * no) * sizeof(float));
        failed = !half;
#pragma omp for schedule(static)
        for (int64_t k = 0; k < nfit; k++) {
            if (failed) continue;
            mul_f(blas, 0, 0, n, no, n, facs + k * nn, n, occ, no, 0.0f, half, no);
            mul_f(blas, 1, 0, no, no, n, occ, no, half, no, 0.0f, x + k * oo, no);
        }
    }
    if (blas->set_threads) blas->set_threads(saved);
    if (failed) return 1;
    mul_f(blas, 0, 0, naux, oo, nfit, rm12, nfit, x, oo, 0.0f, d, oo);
    mul_f(blas, 0, 1, naux, naux, oo, d, oo, d, oo, 0.0f, mm, naux);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t e = 0; e < naux * naux; e++) met[e] -= 0.5 * (double)hyb_x * (double)mm[e];
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
    {
        float *half = gdft_scr(13, (size_t)(n * no) * sizeof(float));
        failed = !half;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (failed) continue;
            float *restrict w = wts + p * nn;
            const float c = coeff[p];
#pragma omp simd
            for (int64_t e = 0; e < nn; e++) w[e] = c * dens[e];
            mul_f(blas, 0, 0, n, no, no, occ, no, d + p * oo, no, 0.0f, half, no);
            mul_f_add(blas, n, n, no, -0.5f * hyb_x, half, no, occ, no, w, n);
        }
    }
    if (blas->set_threads) blas->set_threads(saved);
    return failed;
}
