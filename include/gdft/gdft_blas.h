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
    NO_TRANS = 111,  /**< Do not transpose matrix operand. */
    TRANS = 112,     /**< Transpose matrix operand. */
    UPPER = 121,     /**< Reference upper triangle of symmetric/triangular matrix. */
    LOWER = 122      /**< Reference lower triangle of symmetric/triangular matrix. */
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
} gdft_blas;
