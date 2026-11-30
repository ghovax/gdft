/**
 * @file gdft_linalg.h
 * @brief Row-major dense linear algebra wrappers over the LAPACK pointers in gdft_blas.
 */
#pragma once
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_trc.h"

/**
 * @brief Diagonalize a symmetric double-precision matrix in place.
 *
 * Computes ascending eigenvalues in @p w and overwrites @p a with eigenvectors stored as rows
 * (row @c k of @p a holds eigenvector @c k).
 *
 * @param blas BLAS/LAPACK dispatch table.
 * @param n    Matrix dimension (@p n x @p n).
 * @param a    Symmetric matrix (@p n, @p n), overwritten with row-wise eigenvectors.
 * @param w    Output eigenvalues (@p n,) in ascending order.
 * @return 0 on success, or non-zero LAPACK info code on failure.
 */
static inline int gdft_eigh(const gdft_blas *blas, int64_t n, double *a, double *w) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
    const int64_t query = -1;
    int64_t info = 0, integer_size = 0;
    double size = 0.0;
    blas->dsyevd("V", "U", &n, a, &n, w, &size, &query, &integer_size, &query, &info, 1, 1);
    if (info)
        return (int)info;
    const int64_t len = (int64_t)size;
    const gdft_mark mark = gdft_arena_mark();
    double *work = gdft_take((size_t)len * sizeof(double));
    int64_t *integers = gdft_take((size_t)integer_size * sizeof(int64_t));
    blas->dsyevd("V", "U", &n, a, &n, w, work, &len, integers, &integer_size, &info, 1, 1);
    gdft_arena_free(mark);
    return (int)info;
}

/**
 * @brief Diagonalize a symmetric single-precision matrix in place.
 *
 * Computes ascending eigenvalues in @p w and overwrites @p a with eigenvectors stored as rows.
 *
 * @param blas BLAS/LAPACK dispatch table.
 * @param n    Matrix dimension (@p n x @p n).
 * @param a    Symmetric matrix (@p n, @p n), overwritten with row-wise eigenvectors.
 * @param w    Output eigenvalues (@p n,) in ascending order.
 * @return 0 on success, or non-zero LAPACK info code on failure.
 */
static inline int gdft_eigh_f32(const gdft_blas *blas, int64_t n, float *a, float *w) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
    const int64_t query = -1;
    int64_t info = 0, integer_size = 0;
    float size = 0.0f;
    blas->ssyevd("V", "U", &n, a, &n, w, &size, &query, &integer_size, &query, &info, 1, 1);
    if (info)
        return (int)info;
    const int64_t len = (int64_t)size;
    const gdft_mark mark = gdft_arena_mark();
    float *work = gdft_take((size_t)len * sizeof(float));
    int64_t *integers = gdft_take((size_t)integer_size * sizeof(int64_t));
    blas->ssyevd("V", "U", &n, a, &n, w, work, &len, integers, &integer_size, &info, 1, 1);
    gdft_arena_free(mark);
    return (int)info;
}

/**
 * @brief Compute Cholesky factorization @c a = L * L^T in place.
 *
 * The lower triangle receives @c L and the strict upper triangle is zeroed.
 *
 * @param blas BLAS/LAPACK dispatch table.
 * @param n    Matrix dimension (@p n x @p n).
 * @param a    Symmetric positive-definite matrix (@p n, @p n), overwritten with @c L.
 * @return 0 on success, or non-zero LAPACK info code if not positive definite.
 */
static inline int gdft_chol(const gdft_blas *blas, int64_t n, double *a) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
    int64_t info = 0;
    blas->dpotrf("U", &n, a, &n, &info, 1); /* column-major upper = row-major lower */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            a[i * n + j] = 0.0;
    return (int)info;
}

/**
 * @brief Invert a lower-triangular row-major double-precision matrix in place.
 * @param blas BLAS/LAPACK dispatch table.
 * @param n    Matrix dimension (@p n x @p n).
 * @param a    Lower-triangular matrix (@p n, @p n), overwritten with its inverse.
 * @return 0 on success, or non-zero LAPACK info code on failure.
 */
static inline int gdft_inv_lower(const gdft_blas *blas, int64_t n, double *a) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
    int64_t info = 0;
    blas->dtrtri("U", "N", &n, a, &n, &info, 1, 1);
    return (int)info;
}

/**
 * @brief Solve the linear system @c a * x = b for @c x in place.
 *
 * @param blas BLAS/LAPACK dispatch table.
 * @param n    System dimension (@p n x @p n).
 * @param nrhs Number of right-hand sides (rows of @p b).
 * @param a    Coefficient matrix (@p n, @p n), destroyed on exit.
 * @param b    Right-hand sides (@p nrhs, @p n), overwritten with solutions @c x.
 * @return 0 on success, or non-zero LAPACK info code on singular matrix.
 */
static inline int gdft_solve(const gdft_blas *blas, int64_t n, int64_t nrhs, double *a, double *b) {
    GDFT_SPAN_FN("linalg");
    GDFT_SPAN_N("n", n);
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
    gdft_arena_free(mark);
    return (int)info;
}
