/* Row-major dense linear algebra on top of the LAPACK pointers of Blas. Each returns 0 on success. */
#pragma once
#include "gdft_arena.h"
#include "gdft_blas.h"

/* Symmetric a (n, n) -> eigenvalues ascending in w; eigenvectors overwrite a as ROWS (a[k] is vector k). */
static inline int gdft_eigh(const Blas *blas, int64_t n, double *a, double *w) {
    const int64_t query = -1;
    int64_t info = 0, integer_size = 0;
    double size = 0.0;
    blas->dsyevd("V", "U", &n, a, &n, w, &size, &query, &integer_size, &query, &info, 1, 1);
    if (info) return (int)info;
    const int64_t len = (int64_t)size;
    const gdft_mark mark = gdft_arena_mark();
    double *work = gdft_take((size_t)len * sizeof(double));
    int64_t *integers = gdft_take((size_t)integer_size * sizeof(int64_t));
    blas->dsyevd("V", "U", &n, a, &n, w, work, &len, integers, &integer_size, &info, 1, 1);
    gdft_arena_release(mark);
    return (int)info;
}

/* Single-precision twin: symmetric a (n, n) -> eigenvalues ascending in w; eigenvectors overwrite a as ROWS. */
static inline int gdft_eigh_f32(const Blas *blas, int64_t n, float *a, float *w) {
    const int64_t query = -1;
    int64_t info = 0, integer_size = 0;
    float size = 0.0f;
    blas->ssyevd("V", "U", &n, a, &n, w, &size, &query, &integer_size, &query, &info, 1, 1);
    if (info) return (int)info;
    const int64_t len = (int64_t)size;
    const gdft_mark mark = gdft_arena_mark();
    float *work = gdft_take((size_t)len * sizeof(float));
    int64_t *integers = gdft_take((size_t)integer_size * sizeof(int64_t));
    blas->ssyevd("V", "U", &n, a, &n, w, work, &len, integers, &integer_size, &info, 1, 1);
    gdft_arena_release(mark);
    return (int)info;
}

/* a = L L^T: L overwrites the lower triangle, the strict upper triangle is zeroed. */
static inline int gdft_cholesky(const Blas *blas, int64_t n, double *a) {
    int64_t info = 0;
    blas->dpotrf("U", &n, a, &n, &info, 1); /* column-major upper = row-major lower */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) a[i * n + j] = 0.0;
    return (int)info;
}

/* Invert a lower-triangular row-major matrix in place. */
static inline int gdft_invert_lower(const Blas *blas, int64_t n, double *a) {
    int64_t info = 0;
    blas->dtrtri("U", "N", &n, a, &n, &info, 1, 1);
    return (int)info;
}

/* Solve a x = b for x; a (n, n) is destroyed; b (nrhs, n) holds one right-hand side per ROW and receives x. */
static inline int gdft_solve(const Blas *blas, int64_t n, int64_t nrhs, double *a, double *b) {
    int64_t info = 0;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *pivots = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            const double swap = a[i * n + j];
            a[i * n + j] = a[j * n + i];
            a[j * n + i] = swap;
        }
    blas->dgesv(&n, &nrhs, a, &n, pivots, b, &n, &info);
    gdft_arena_release(mark);
    return (int)info;
}
