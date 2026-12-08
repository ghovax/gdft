/**
 * @file gdft_blas.h
 * @brief CBLAS and ILP64 Fortran LAPACK function pointer table passed from Python.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

/** @brief CBLAS layout, transpose, and triangle constants. */
enum {
    ROW_MAJOR = 101, /**< Row-major matrix storage order. */
    NO_TRANS = 111, /**< Do not transpose matrix operand. */
    TRANS = 112, /**< Transpose matrix operand. */
    UPPER = 121, /**< Reference upper triangle of symmetric/triangular matrix. */
    LOWER = 122, /**< Reference lower triangle of symmetric/triangular matrix. */
    NON_UNIT = 131, /**< Triangular matrix with an explicit diagonal. */
    SIDE_LEFT = 141, /**< Triangular operand on the left. */
    SIDE_RIGHT = 142 /**< Triangular operand on the right. */
};

/** @brief CBLAS and ILP64 LAPACK entry points handed over by gdft.kernels.blas.Blas. */
typedef struct {
    void (*dgemm)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t,
        double, double *, int64_t); /**< CBLAS double-precision general matrix-matrix multiply. */
    void (*sgemm)(int, int, int, int64_t, int64_t, int64_t, float, const float *, int64_t, const float *, int64_t,
        float, float *, int64_t); /**< CBLAS single-precision general matrix-matrix multiply. */
    void (*set_threads)(int); /**< Set BLAS thread count. */
    int (*get_threads)(void); /**< Query current BLAS thread count. */
    void (*dsyrk)(int, int, int, int64_t, int64_t, double, const double *, int64_t, double, double *, int64_t); /**< CBLAS double-precision symmetric rank-k update. */
    void (*ssyrk)(int, int, int, int64_t, int64_t, float, const float *, int64_t, float, float *, int64_t); /**< CBLAS single-precision symmetric rank-k update. */
    void (*dsyevd)(const char *, const char *, const int64_t *, double *, const int64_t *, double *, double *,
        const int64_t *, int64_t *, const int64_t *, int64_t *, size_t, size_t); /**< ILP64 LAPACK double-precision symmetric eigensolver (divide-and-conquer). */
    void (*dpotrf)(const char *, const int64_t *, double *, const int64_t *, int64_t *, size_t); /**< ILP64 LAPACK double-precision Cholesky factorization. */
    void (*dtrtri)(const char *, const char *, const int64_t *, double *, const int64_t *, int64_t *, size_t, size_t); /**< ILP64 LAPACK double-precision triangular matrix inversion. */
    void (*dgesv)(const int64_t *, const int64_t *, double *, const int64_t *, int64_t *, double *, const int64_t *,
        int64_t *); /**< ILP64 LAPACK double-precision general linear system solver. */
    void (*sgetrf)(const int64_t *, const int64_t *, float *, const int64_t *, int64_t *, int64_t *); /**< ILP64 LAPACK single-precision LU factorization. */
    void (*sgetrs)(const char *, const int64_t *, const int64_t *, const float *, const int64_t *, const int64_t *,
        float *, const int64_t *, int64_t *, size_t); /**< ILP64 LAPACK single-precision LU triangular solve. */
    void (*ssyevd)(const char *, const char *, const int64_t *, float *, const int64_t *, float *, float *,
        const int64_t *, int64_t *, const int64_t *, int64_t *, size_t, size_t); /**< ILP64 LAPACK single-precision symmetric eigensolver (divide-and-conquer). */
    void (*ssyr2k)(int, int, int, int64_t, int64_t, float, const float *, int64_t, const float *, int64_t, float, float *,
        int64_t); /**< CBLAS single-precision symmetric rank-2k update. */
    void (*dtrsm)(int, int, int, int, int, int64_t, int64_t, double, const double *, int64_t, double *,
        int64_t); /**< CBLAS double-precision triangular solve with multiple right-hand sides. */
    void (*strsm)(int, int, int, int, int, int64_t, int64_t, float, const float *, int64_t, float *,
        int64_t); /**< CBLAS single-precision triangular solve with multiple right-hand sides. */
    void (*dgetrf)(const int64_t *, const int64_t *, double *, const int64_t *, int64_t *, int64_t *); /**< ILP64 LAPACK double-precision LU factorization. */
    void (*dgetrs)(const char *, const int64_t *, const int64_t *, const double *, const int64_t *, const int64_t *,
        double *, const int64_t *, int64_t *, size_t); /**< ILP64 LAPACK double-precision LU triangular solve. */
    void (*dsyr2k)(int, int, int, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t, double,
        double *, int64_t); /**< CBLAS double-precision symmetric rank-2k update. */
} gdft_blas;

/** @brief Factored fitting metric: equilibrated Cholesky when @c low is set, else the truncated factor @c rm12. */
typedef struct {
    int64_t naux, nfit;
    double *low, *scl; /**< (naux, naux) lower factor of D V D and the diagonal D, in double by design. */
    double *lowf; /**< float32 copy of @c low for the gradient-weight solves. */
    double *rm12; /**< (naux, nfit) R with R R^T = V^-1, the eigendecomposition fallback. */
    void *h2_ulv; /**< Optional O(M log M) H2-ULV factorization of equilibrated D V D. */
} gdft_metfac;

/** @brief Factor the metric (naux, naux); returns nfit, 0 on failure. Release with gdft_metfac_free(). */
int64_t gdft_metfac_init(const gdft_blas *blas, const double *metric, int64_t naux, double tol, gdft_metfac *mf,
    int64_t nthreads);
/* Factorize the auxiliary metric matrix using hierarchical H2 compression with tolerance `tol`; returns 0 on success. */
int64_t gdft_metfac_init_h2(const double *metric, const double *aux_coords3, int64_t naux, double tol,
    gdft_metfac *mf, int64_t nthreads);
/* Release all buffers owned by an auxiliary metric factorization `mf`. */
void gdft_metfac_free(gdft_metfac *mf);
/** @brief x (cnt, naux) <- x V^-1 (Cholesky factors only). */
void gdft_metfac_solve(const gdft_blas *blas, const gdft_metfac *mf, double *x, int64_t cnt);
/** @brief x (cnt, naux) <- R x in float32 (Cholesky factors only). */
void gdft_metfac_coeff(const gdft_blas *blas, const gdft_metfac *mf, double *x, int64_t cnt);
/** @brief x (naux, m) <- R x in place (Cholesky factors only). */
void gdft_metfac_rx(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, int64_t nthreads);
/** @brief out (nfit, m) = R^T x of x (naux, m) in double; x is overwritten. Returns 0 on success. */
int gdft_metfac_rtx_d(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, double *out,
    int64_t nthreads);
/** @brief out (naux, m) = R x of x (nfit, m) in double; x is overwritten. Returns 0 on success. */
int gdft_metfac_rx_d(const gdft_blas *blas, const gdft_metfac *mf, int64_t m, double *x, double *out);
/** @brief facs (nfit, n, n) = R^T raw; the Cholesky path overwrites raw (naux, pairs). Returns 0 on success. */
int gdft_metfac_facs(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads);
/** @brief gdft_metfac_facs with the raw integrals kept in double, the metric-solve exception to float32. */
int gdft_metfac_facs_d(const gdft_blas *blas, const gdft_metfac *mf, double *raw, int64_t n, double *facs,
    int64_t nthreads);
