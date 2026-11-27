#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "gdft_align.h"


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

void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    if (beta == 0.0f) {
        for (int64_t i = 0; i < m; i++) memset(c + i * ldc, 0, (size_t)n * sizeof(float));
    } else if (beta != 1.0f) {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++) c[i * ldc + j] *= beta;
    }
    if (k <= 0) return;
    if (!ta && !tb) {
        for (int64_t i = 0; i < m; i++) {
            float *ci = c + i * ldc;
            for (int64_t p = 0; p < k; p++) {
                const float aip = alpha * a[i * lda + p];
                const float *bp = b + p * ldb;
#pragma omp simd
                for (int64_t j = 0; j < n; j++) ci[j] += aip * bp[j];
            }
        }
    } else if (!ta && tb) {
        for (int64_t i = 0; i + 3 < m; i += 4) {
            float *c0 = c + (i + 0) * ldc, *c1 = c + (i + 1) * ldc, *c2 = c + (i + 2) * ldc, *c3 = c + (i + 3) * ldc;
            const float *a0 = a + (i + 0) * lda, *a1 = a + (i + 1) * lda, *a2 = a + (i + 2) * lda, *a3 = a + (i + 3) * lda;
            for (int64_t j = 0; j < n; j++) {
                const float *bj = b + j * ldb;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
                for (int64_t p = 0; p < k; p++) {
                    const float bp = bj[p];
                    s0 += a0[p] * bp; s1 += a1[p] * bp; s2 += a2[p] * bp; s3 += a3[p] * bp;
                }
                c0[j] += alpha * s0; c1[j] += alpha * s1; c2[j] += alpha * s2; c3[j] += alpha * s3;
            }
        }
        for (int64_t i = (m & ~3LL); i < m; i++) {
            float *ci = c + i * ldc;
            const float *ai = a + i * lda;
            for (int64_t j = 0; j < n; j++) {
                const float *bj = b + j * ldb;
                float s = 0.0f;
#pragma omp simd reduction(+ : s)
                for (int64_t p = 0; p < k; p++) s += ai[p] * bj[p];
                ci[j] += alpha * s;
            }
        }
    } else if (ta && !tb) {
        for (int64_t p = 0; p < k; p++) {
            const float *ap = a + p * lda, *bp = b + p * ldb;
            for (int64_t i = 0; i < m; i++) {
                const float api = alpha * ap[i];
                float *ci = c + i * ldc;
#pragma omp simd
                for (int64_t j = 0; j < n; j++) ci[j] += api * bp[j];
            }
        }
    } else {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++) {
                float s = 0.0f;
                for (int64_t p = 0; p < k; p++) s += a[p * lda + i] * b[j * ldb + p];
                c[i * ldc + j] += alpha * s;
            }
    }
}
