#pragma once
#include "gdft_blas.h"
#include <stdlib.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#define BLAS_INT long
#else
#include <cblas.h>
#define BLAS_INT int
void dsyevd_(const char *, const char *, const int *, double *, const int *, double *, double *,
             const int *, int *, const int *, int *);
void dpotrf_(const char *, const int *, double *, const int *, int *);
void dtrtri_(const char *, const char *, const int *, double *, const int *, int *);
void dgesv_(const int *, const int *, double *, const int *, int *, double *, const int *, int *);
void sgetrf_(const int *, const int *, float *, const int *, int *, int *);
void sgetrs_(const char *, const int *, const int *, const float *, const int *, const int *,
             float *, const int *, int *);
void ssyevd_(const char *, const char *, const int *, float *, const int *, float *, float *,
             const int *, int *, const int *, int *);
#endif

static void _dgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    cblas_dgemm((enum CBLAS_ORDER)order, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                (BLAS_INT)m, (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
#ifndef __APPLE__
#include <string.h>
static void _fast_sgemm_rm(int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha,
                           const float *A, int64_t lda, const float *B, int64_t ldb, float beta, float *C, int64_t ldc) {
    if (beta == 0.0f) {
        for (int64_t i = 0; i < M; i++) memset(C + i * ldc, 0, (size_t)N * sizeof(float));
    } else if (beta != 1.0f) {
        for (int64_t i = 0; i < M; i++) for (int64_t j = 0; j < N; j++) C[i * ldc + j] *= beta;
    }
    if (!ta && !tb) {
        for (int64_t i = 0; i < M; i++) {
            float *ci = C + i * ldc;
            for (int64_t k = 0; k < K; k++) {
                const float aik = alpha * A[i * lda + k];
                const float *bk = B + k * ldb;
                #pragma omp simd
                for (int64_t j = 0; j < N; j++) ci[j] += aik * bk[j];
            }
        }
    } else if (!ta && tb) {
        for (int64_t i = 0; i + 3 < M; i += 4) {
            float *c0 = C + (i + 0) * ldc, *c1 = C + (i + 1) * ldc, *c2 = C + (i + 2) * ldc, *c3 = C + (i + 3) * ldc;
            const float *a0 = A + (i + 0) * lda, *a1 = A + (i + 1) * lda, *a2 = A + (i + 2) * lda, *a3 = A + (i + 3) * lda;
            for (int64_t j = 0; j < N; j++) {
                const float *bj = B + j * ldb;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                #pragma omp simd reduction(+:s0,s1,s2,s3)
                for (int64_t k = 0; k < K; k++) {
                    float b = bj[k];
                    s0 += a0[k] * b; s1 += a1[k] * b; s2 += a2[k] * b; s3 += a3[k] * b;
                }
                c0[j] += alpha * s0; c1[j] += alpha * s1; c2[j] += alpha * s2; c3[j] += alpha * s3;
            }
        }
        for (int64_t i = (M & ~3LL); i < M; i++) {
            float *ci = C + i * ldc;
            const float *ai = A + i * lda;
            for (int64_t j = 0; j < N; j++) {
                const float *bj = B + j * ldb;
                float s = 0;
                #pragma omp simd reduction(+:s)
                for (int64_t k = 0; k < K; k++) s += ai[k] * bj[k];
                ci[j] += alpha * s;
            }
        }
    } else if (ta && !tb) {
        for (int64_t k = 0; k < K; k++) {
            const float *ak = A + k * lda, *bk = B + k * ldb;
            for (int64_t i = 0; i < M; i++) {
                const float aki = alpha * ak[i];
                float *ci = C + i * ldc;
                #pragma omp simd
                for (int64_t j = 0; j < N; j++) ci[j] += aki * bk[j];
            }
        }
    } else {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasTrans, (BLAS_INT)M, (BLAS_INT)N, (BLAS_INT)K,
                    alpha, A, (BLAS_INT)lda, B, (BLAS_INT)ldb, 1.0f, C, (BLAS_INT)ldc);
    }
}
#endif
static void _sgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
#ifndef __APPLE__
    if (order == 101 && m > 0 && n > 0 && k > 0) {
        _fast_sgemm_rm(ta != 111, tb != 111, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
#endif
    cblas_sgemm((enum CBLAS_ORDER)order, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                (BLAS_INT)m, (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
static void _dsyrk(int order, int uplo, int trans, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    cblas_dsyrk((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, beta, c, (BLAS_INT)ldc);
}
static void _ssyrk(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, float beta, float *c, int64_t ldc) {
    cblas_ssyrk((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, beta, c, (BLAS_INT)ldc);
}
static void _ssyr2k(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
                    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    cblas_ssyr2k((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                 (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
static void _dsyevd(const char *jobz, const char *uplo, const int64_t *n, double *a, const int64_t *lda, double *w,
                    double *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
                    size_t jlen, size_t ulen) {
    (void)jlen; (void)ulen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, lwi = (BLAS_INT)*lwork, liwi = (BLAS_INT)*liwork, inf = 0;
    BLAS_INT *iw = malloc((size_t)(liwi > 0 ? liwi : 1) * sizeof(BLAS_INT));
    dsyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, iw, &liwi, &inf);
    if (liwi == -1) iwork[0] = (int64_t)iw[0];
    free(iw);
    *info = inf;
}
static void _ssyevd(const char *jobz, const char *uplo, const int64_t *n, float *a, const int64_t *lda, float *w,
                    float *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
                    size_t jlen, size_t ulen) {
    (void)jlen; (void)ulen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, lwi = (BLAS_INT)*lwork, liwi = (BLAS_INT)*liwork, inf = 0;
    BLAS_INT *iw = malloc((size_t)(liwi > 0 ? liwi : 1) * sizeof(BLAS_INT));
    ssyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, iw, &liwi, &inf);
    if (liwi == -1) iwork[0] = (int64_t)iw[0];
    free(iw);
    *info = inf;
}
static void _dpotrf(const char *uplo, const int64_t *n, double *a, const int64_t *lda, int64_t *info, size_t ulen) {
    (void)ulen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    dpotrf_(uplo, &ni, a, &ldai, &inf);
    *info = inf;
}
static void _dtrtri(const char *uplo, const char *diag, const int64_t *n, double *a, const int64_t *lda, int64_t *info,
                    size_t ulen, size_t dlen) {
    (void)ulen; (void)dlen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    dtrtri_(uplo, diag, &ni, a, &ldai, &inf);
    *info = inf;
}
static void _dgesv(const int64_t *n, const int64_t *nrhs, double *a, const int64_t *lda, int64_t *ipiv,
                   double *b, const int64_t *ldb, int64_t *info) {
    BLAS_INT ni = (BLAS_INT)*n, nr = (BLAS_INT)*nrhs, ldai = (BLAS_INT)*lda, ldbi = (BLAS_INT)*ldb, inf = 0;
    BLAS_INT *ip = malloc((size_t)(ni > 0 ? ni : 1) * sizeof(BLAS_INT));
    dgesv_(&ni, &nr, a, &ldai, ip, b, &ldbi, &inf);
    for (BLAS_INT i = 0; i < ni; i++) ipiv[i] = ip[i];
    free(ip);
    *info = inf;
}
static void _sgetrf(const int64_t *m, const int64_t *n, float *a, const int64_t *lda, int64_t *ipiv, int64_t *info) {
    BLAS_INT mi = (BLAS_INT)*m, ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    BLAS_INT k = mi < ni ? mi : ni;
    BLAS_INT *ip = malloc((size_t)(k > 0 ? k : 1) * sizeof(BLAS_INT));
    sgetrf_(&mi, &ni, a, &ldai, ip, &inf);
    for (BLAS_INT i = 0; i < k; i++) ipiv[i] = ip[i];
    free(ip);
    *info = inf;
}
static void _sgetrs(const char *trans, const int64_t *n, const int64_t *nrhs, const float *a, const int64_t *lda,
                    const int64_t *ipiv, float *b, const int64_t *ldb, int64_t *info, size_t tlen) {
    (void)tlen;
    BLAS_INT ni = (BLAS_INT)*n, nr = (BLAS_INT)*nrhs, ldai = (BLAS_INT)*lda, ldbi = (BLAS_INT)*ldb, inf = 0;
    BLAS_INT *ip = malloc((size_t)(ni > 0 ? ni : 1) * sizeof(BLAS_INT));
    for (BLAS_INT i = 0; i < ni; i++) ip[i] = (BLAS_INT)ipiv[i];
    sgetrs_(trans, &ni, &nr, (float *)a, &ldai, ip, b, &ldbi, &inf);
    free(ip);
    *info = inf;
}

static inline Blas test_blas(void) {
    return (Blas){
        .dgemm = _dgemm, .sgemm = _sgemm, .set_threads = NULL, .get_threads = NULL,
        .dsyrk = _dsyrk, .ssyrk = _ssyrk, .dsyevd = _dsyevd, .dpotrf = _dpotrf,
        .dtrtri = _dtrtri, .dgesv = _dgesv, .sgetrf = _sgetrf, .sgetrs = _sgetrs,
        .ssyevd = _ssyevd, .ssyr2k = _ssyr2k,
    };
}
