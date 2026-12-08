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

/**
 * @brief Diagonalize a real symmetric matrix and return eigenvectors as columns.
 *
 * Symmetrizes @p a_in, computes ascending eigenvalues in @p w, and stores
 * orthonormal eigenvectors as columns in @p evecs (@c evecs[r * n + k] is
 * component @c r of eigenvector @c k). Uses LAPACK @c dsyevd via @p blas when
 * available, or falls back to a pure-C11 arena-backed Householder/QL solver
 * when @p blas is NULL. Safe for in-place (@c evecs == a_in) or @c evecs == NULL.
 *
 * @param blas  Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n     Matrix dimension (@p n x @p n).
 * @param a_in  Input real symmetric matrix (@p n, @p n).
 * @param w     Output ascending eigenvalues (@p n,).
 * @param evecs Optional output column-wise eigenvectors (@p n, @p n), or NULL.
 * @return 0 on success, or non-zero error code on failure.
 */
int gdft_eigh_cols(const gdft_blas *blas, int64_t n, const double *a_in, double *w, double *evecs);

/**
 * @brief Diagonalize a complex Hermitian matrix stored as split real/imaginary arrays.
 *
 * Reduces the @p n x @p n Hermitian eigenproblem to a @c 2n x 2n real symmetric
 * eigenproblem (using @p blas @c dsyevd when provided or the pure-C11 fallback
 * when @p blas is NULL), then applies two-pass modified Gram-Schmidt over the
 * lifted real eigenvectors so degenerate (e.g. Kramers) pairs yield exact
 * orthonormal complex eigenvectors stored as columns in @p v_re and @p v_im.
 *
 * @param blas Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n    Matrix dimension (@p n x @p n).
 * @param h_re Real part of the Hermitian matrix (@p n, @p n).
 * @param h_im Imaginary part of the Hermitian matrix (@p n, @p n).
 * @param w    Output ascending eigenvalues (@p n,).
 * @param v_re Optional output real part of column-wise eigenvectors (@p n, @p n), or NULL.
 * @param v_im Optional output imaginary part of column-wise eigenvectors (@p n, @p n), or NULL.
 * @return 0 on success, or non-zero error code on failure.
 */
int gdft_zheev(const gdft_blas *blas, int64_t n, const double *h_re, const double *h_im,
    double *w, double *v_re, double *v_im);

/**
 * @brief Diagonalize a complex Hermitian matrix stored as an interleaved complex array.
 *
 * Interleaved wrapper around gdft_zheev() accepting @p h_z in @c [re, im] pair
 * layout (binary identical to C11 @c const double _Complex *).
 *
 * @param blas     Optional BLAS/LAPACK dispatch table (may be NULL).
 * @param n        Matrix dimension (@p n x @p n).
 * @param h_z      Input interleaved Hermitian matrix of length @c 2 * n * n.
 * @param w        Output ascending eigenvalues (@p n,).
 * @param v_z      Optional output interleaved eigenvectors of length @c 2 * n * n, or NULL.
 * @param col_vecs Non-zero for column-wise eigenvectors (@c v[r*n+k]); 0 for row-wise (@c v[k*n+r]).
 * @return 0 on success, or non-zero error code on failure.
 */
int gdft_zheev_z(const gdft_blas *blas, int64_t n, const double *h_z, double *w, double *v_z, int col_vecs);

/**
 * @brief Perform Pulay or Anderson DIIS extrapolation over real or complex vector histories.
 *
 * Solves the constrained least-squares Pulay system over @p n_hist error vectors
 * @p e_re (and optional @p e_im), then forms
 * @f$ x_{\mathrm{out}} = \sum_{i=0}^{n_{\mathrm{hist}}-1} c_i (x_i + \beta e_i) @f$.
 * Set @p x_im and @p e_im (and @p out_im) to NULL for real-valued DIIS.
 *
 * @param blas   Optional BLAS/LAPACK dispatch table (may be NULL; uses arena Gaussian elimination).
 * @param n_hist Number of history vectors (>= 2).
 * @param len    Number of elements per history vector.
 * @param x_re   Array of @p n_hist pointers to real state vectors of length @p len.
 * @param x_im   Optional array of @p n_hist pointers to imaginary state vectors, or NULL.
 * @param e_re   Array of @p n_hist pointers to real residual/error vectors of length @p len.
 * @param e_im   Optional array of @p n_hist pointers to imaginary residual vectors, or NULL.
 * @param beta   Anderson mixing step factor (0.0 for standard Pulay Fock DIIS).
 * @param reg    Diagonal regularization added to the normalized B-matrix (e.g. 1e-12).
 * @param out_re Output extrapolated real vector of length @p len.
 * @param out_im Optional output extrapolated imaginary vector of length @p len, or NULL.
 * @return 0 on success, or -1 if @p n_hist < 2, system is singular, or arena is exhausted.
 */
int gdft_diis_extrap(const gdft_blas *blas, int n_hist, int64_t len,
    const double *const *x_re, const double *const *x_im,
    const double *const *e_re, const double *const *e_im,
    double beta, double reg, double *out_re, double *out_im);
