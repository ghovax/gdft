#ifdef __linux__
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <sys/mman.h>
#endif
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_align.h"
#include "gdft_arena.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif


/* Reductions that turn per-item rows into per-group rows, such as per-function gradient rows into per-atom rows. */


/* Accumulate rows (items, width) into output (groups, width) by the owner of each row, zeroing the output first. */
void gdft_grouped_sum(float *out, int64_t groups, const int64_t *owners, const float *rows, int64_t items,
                      int64_t wid) {
    memset(out, 0, (size_t)(groups * wid) * sizeof(float));
    for (int64_t item = 0; item < items; item++) {
        const int64_t group = owners[item];
        const float *restrict src = rows + item * wid;
        float *restrict tgt = out + group * wid;
#pragma omp simd
        for (int64_t col = 0; col < wid; col++) tgt[col] += src[col];
    }
}

/* Cache-tiled, register-blocked SGEMM (6x16) and SYRK kernels */

static void pack_a_f32(int ta, int64_t mc, int64_t kc, const float *a, int64_t lda, float *dst) {
    for (int64_t i = 0; i < mc; i += 6) {
        const int64_t mr = mc - i < 6 ? mc - i : 6;
        float *p_dst = dst + i * kc;
        if (mr == 6 && ta) {
            for (int64_t p = 0; p < kc; p++) memcpy(p_dst + p * 6, a + p * lda + i, 6 * sizeof(float));
        } else if (mr == 6) {
            const float *restrict r0 = a + i * lda, *restrict r1 = r0 + lda, *restrict r2 = r1 + lda;
            const float *restrict r3 = r2 + lda, *restrict r4 = r3 + lda, *restrict r5 = r4 + lda;
            for (int64_t p = 0; p < kc; p++) {
                float *restrict to = p_dst + p * 6;
                to[0] = r0[p], to[1] = r1[p], to[2] = r2[p], to[3] = r3[p], to[4] = r4[p], to[5] = r5[p];
            }
        } else if (!ta) {
            for (int64_t p = 0; p < kc; p++) {
                int64_t r = 0;
                for (; r < mr; r++) p_dst[p * 6 + r] = a[(i + r) * lda + p];
                for (; r < 6; r++) p_dst[p * 6 + r] = 0.0f;
            }
        } else {
            for (int64_t p = 0; p < kc; p++) {
                const float *ap = a + p * lda + i;
                int64_t r = 0;
                for (; r < mr; r++) p_dst[p * 6 + r] = ap[r];
                for (; r < 6; r++) p_dst[p * 6 + r] = 0.0f;
            }
        }
    }
}

static void pack_b_f32(int tb, int64_t kc, int64_t nc, const float *b, int64_t ldb, float *dst) {
    for (int64_t j = 0; j < nc; j += 16) {
        const int64_t nr = nc - j < 16 ? nc - j : 16;
        float *p_dst = dst + j * kc;
        if (nr == 16 && !tb) {
            for (int64_t p = 0; p < kc; p++) memcpy(p_dst + p * 16, b + p * ldb + j, 16 * sizeof(float));
        } else if (!tb) {
            for (int64_t p = 0; p < kc; p++) {
                const float *bp = b + p * ldb + j;
                int64_t c = 0;
                for (; c < nr; c++) p_dst[p * 16 + c] = bp[c];
                for (; c < 16; c++) p_dst[p * 16 + c] = 0.0f;
            }
        } else {
            for (int64_t p = 0; p < kc; p++) {
                int64_t c = 0;
                for (; c < nr; c++) p_dst[p * 16 + c] = b[(j + c) * ldb + p];
                for (; c < 16; c++) p_dst[p * 16 + c] = 0.0f;
            }
        }
    }
}

static inline void micro_6x16_f32(int64_t kc, float alpha, const float *restrict pa,
                                  const float *restrict pb, float *c, int64_t ldc, int64_t mr, int64_t nr) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
    for (int64_t p = 0; p < kc; p++) {
        const __m256 b0 = _mm256_load_ps(pb + p * 16);
        const __m256 b1 = _mm256_load_ps(pb + p * 16 + 8);
        const float *ap = pa + p * 6;
        __m256 a0 = _mm256_broadcast_ss(ap + 0);
        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
        __m256 a1 = _mm256_broadcast_ss(ap + 1);
        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
        __m256 a2 = _mm256_broadcast_ss(ap + 2);
        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
        __m256 a3 = _mm256_broadcast_ss(ap + 3);
        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
        __m256 a4 = _mm256_broadcast_ss(ap + 4);
        c40 = _mm256_fmadd_ps(a4, b0, c40); c41 = _mm256_fmadd_ps(a4, b1, c41);
        __m256 a5 = _mm256_broadcast_ss(ap + 5);
        c50 = _mm256_fmadd_ps(a5, b0, c50); c51 = _mm256_fmadd_ps(a5, b1, c51);
    }
    const __m256 va = _mm256_set1_ps(alpha);
    c00 = _mm256_mul_ps(c00, va); c01 = _mm256_mul_ps(c01, va);
    c10 = _mm256_mul_ps(c10, va); c11 = _mm256_mul_ps(c11, va);
    c20 = _mm256_mul_ps(c20, va); c21 = _mm256_mul_ps(c21, va);
    c30 = _mm256_mul_ps(c30, va); c31 = _mm256_mul_ps(c31, va);
    c40 = _mm256_mul_ps(c40, va); c41 = _mm256_mul_ps(c41, va);
    c50 = _mm256_mul_ps(c50, va); c51 = _mm256_mul_ps(c51, va);
    if (mr == 6 && nr == 16) {
        _mm256_storeu_ps(c + 0 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 0 * ldc),     c00));
        _mm256_storeu_ps(c + 0 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 0 * ldc + 8), c01));
        _mm256_storeu_ps(c + 1 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 1 * ldc),     c10));
        _mm256_storeu_ps(c + 1 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 1 * ldc + 8), c11));
        _mm256_storeu_ps(c + 2 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 2 * ldc),     c20));
        _mm256_storeu_ps(c + 2 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 2 * ldc + 8), c21));
        _mm256_storeu_ps(c + 3 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 3 * ldc),     c30));
        _mm256_storeu_ps(c + 3 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 3 * ldc + 8), c31));
        _mm256_storeu_ps(c + 4 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 4 * ldc),     c40));
        _mm256_storeu_ps(c + 4 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 4 * ldc + 8), c41));
        _mm256_storeu_ps(c + 5 * ldc,     _mm256_add_ps(_mm256_loadu_ps(c + 5 * ldc),     c50));
        _mm256_storeu_ps(c + 5 * ldc + 8, _mm256_add_ps(_mm256_loadu_ps(c + 5 * ldc + 8), c51));
    } else {
        float tmp[6][16] __attribute__((aligned(32)));
        _mm256_store_ps(tmp[0], c00); _mm256_store_ps(tmp[0] + 8, c01);
        _mm256_store_ps(tmp[1], c10); _mm256_store_ps(tmp[1] + 8, c11);
        _mm256_store_ps(tmp[2], c20); _mm256_store_ps(tmp[2] + 8, c21);
        _mm256_store_ps(tmp[3], c30); _mm256_store_ps(tmp[3] + 8, c31);
        _mm256_store_ps(tmp[4], c40); _mm256_store_ps(tmp[4] + 8, c41);
        _mm256_store_ps(tmp[5], c50); _mm256_store_ps(tmp[5] + 8, c51);
        for (int64_t r = 0; r < mr; r++)
            for (int64_t j = 0; j < nr; j++) c[r * ldc + j] += tmp[r][j];
    }
#else
    float acc[6][16] __attribute__((aligned(64)));
    memset(acc, 0, sizeof(acc));
    for (int64_t p = 0; p < kc; p++) {
        const float *restrict bp = pb + p * 16;
        const float *restrict ap = pa + p * 6;
        for (int r = 0; r < 6; r++) {
            const float av = ap[r];
#pragma omp simd
            for (int j = 0; j < 16; j++) acc[r][j] += av * bp[j];
        }
    }
    for (int64_t r = 0; r < mr; r++)
        for (int64_t j = 0; j < nr; j++) c[r * ldc + j] += alpha * acc[r][j];
#endif
}

static void sgemm_slice(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float *a, int64_t lda,
                        const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    if (beta == 0.0f) {
        for (int64_t i = 0; i < m; i++) memset(c + i * ldc, 0, (size_t)n * sizeof(float));
    } else if (beta != 1.0f) {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++) c[i * ldc + j] *= beta;
    }
    if (k <= 0 || alpha == 0.0f) return;
    enum { MC = 96, KC = 256, NC = 1024 };
    const gdft_mark mark = gdft_arena_mark();
    float *pa = gdft_take((size_t)((MC + 6) * KC) * sizeof(float));
    float *pb = gdft_take((size_t)(KC * (NC + 16)) * sizeof(float));
    for (int64_t j0 = 0; j0 < n; j0 += NC) {
        const int64_t nc = n - j0 < NC ? n - j0 : NC;
        for (int64_t p0 = 0; p0 < k; p0 += KC) {
            const int64_t kc = k - p0 < KC ? k - p0 : KC;
            const float *b_blk = tb ? (b + j0 * ldb + p0) : (b + p0 * ldb + j0);
            pack_b_f32(tb, kc, nc, b_blk, ldb, pb);
            for (int64_t i0 = 0; i0 < m; i0 += MC) {
                const int64_t mc = m - i0 < MC ? m - i0 : MC;
                const float *a_blk = ta ? (a + p0 * lda + i0) : (a + i0 * lda + p0);
                pack_a_f32(ta, mc, kc, a_blk, lda, pa);
                for (int64_t j = 0; j < nc; j += 16) {
                    const int64_t nr = nc - j < 16 ? nc - j : 16;
                    const float *pb_j = pb + j * kc;
                    for (int64_t i = 0; i < mc; i += 6) {
                        const int64_t mr = mc - i < 6 ? mc - i : 6;
                        micro_6x16_f32(kc, alpha, pa + i * kc, pb_j, c + (i0 + i) * ldc + (j0 + j), ldc, mr, nr);
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
}

/* a team pays off only above this many multiply-adds per thread */
enum { THREAD_FLOPS = 1 << 19 };

void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    int team = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) {
        const double share = (double)m * (double)n * (double)(k > 0 ? k : 0) / THREAD_FLOPS;
        const int most = omp_get_max_threads();
        team = share < most ? (int)share : most;
    }
#endif
    if (team < 2) {
        sgemm_slice(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    /* each thread owns whole register tiles of the longer output side */
    const int rows = m >= n;
    const int64_t len = rows ? m : n, tile = rows ? 6 : 16, tiles = (len + tile - 1) / tile;
#pragma omp parallel num_threads(team)
    {
#ifdef _OPENMP
        const int64_t id = omp_get_thread_num(), cnt = omp_get_num_threads();
#else
        const int64_t id = 0, cnt = 1;
#endif
        const int64_t lo = tiles * id / cnt * tile;
        int64_t hi = tiles * (id + 1) / cnt * tile;
        if (hi > len) hi = len;
        if (hi > lo) {
            if (rows)
                sgemm_slice(ta, tb, hi - lo, n, k, alpha, ta ? a + lo : a + lo * lda, lda, b, ldb, beta,
                            c + lo * ldc, ldc);
            else
                sgemm_slice(ta, tb, m, hi - lo, k, alpha, a, lda, tb ? b + lo * ldb : b + lo, ldb, beta, c + lo, ldc);
        }
    }
}

void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha, const float *a, int64_t lda, float beta, float *c,
                int64_t ldc) {
    if (n <= 0) return;
    enum { BLK = 64 };
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && (double)n * (double)n * (double)k > 2.0 * THREAD_FLOPS)
    for (int64_t i0 = 0; i0 < n; i0 += BLK) {
        float tmp[BLK * BLK];
        const int64_t bi = n - i0 < BLK ? n - i0 : BLK;
        const float *ai = trans ? (a + i0) : (a + i0 * lda);
        /* Diagonal block: compute into tmp and merge only the requested triangle. */
        gdft_sgemm(trans, !trans, bi, bi, k, alpha, ai, lda, ai, lda, 0.0f, tmp, bi);
        for (int64_t i = 0; i < bi; i++) {
            const int64_t j_lo = upper ? i : 0;
            const int64_t j_hi = upper ? bi : (i + 1);
            float *ci = c + (i0 + i) * ldc + i0;
            const float *ti = tmp + i * bi;
            if (beta == 0.0f) {
                for (int64_t j = j_lo; j < j_hi; j++) ci[j] = ti[j];
            } else if (beta == 1.0f) {
                for (int64_t j = j_lo; j < j_hi; j++) ci[j] += ti[j];
            } else {
                for (int64_t j = j_lo; j < j_hi; j++) ci[j] = beta * ci[j] + ti[j];
            }
        }
        /* Off-diagonal blocks in the requested triangle. */
        if (upper) {
            for (int64_t j0 = i0 + BLK; j0 < n; j0 += BLK) {
                const int64_t bj = n - j0 < BLK ? n - j0 : BLK;
                const float *aj = trans ? (a + j0) : (a + j0 * lda);
                gdft_sgemm(trans, !trans, bi, bj, k, alpha, ai, lda, aj, lda, beta, c + i0 * ldc + j0, ldc);
            }
        } else {
            for (int64_t j0 = 0; j0 < i0; j0 += BLK) {
                const int64_t bj = n - j0 < BLK ? n - j0 : BLK;
                const float *aj = trans ? (a + j0) : (a + j0 * lda);
                gdft_sgemm(trans, !trans, bi, bj, k, alpha, ai, lda, aj, lda, beta, c + i0 * ldc + j0, ldc);
            }
        }
    }
}

void *gdft_big_alloc(size_t bytes) {
    const size_t page = (size_t)1 << 21, size = (bytes / page + 1) * page;
    void *mem = NULL;
    if (posix_memalign(&mem, page, size)) return NULL;
#ifdef __linux__
    madvise(mem, size, MADV_HUGEPAGE);
#endif
    char *p = mem;
#pragma omp parallel for schedule(static)
    for (int64_t at = 0; at < (int64_t)(size / page); at++) memset(p + (size_t)at * page, 0, page);
    return mem;
}
