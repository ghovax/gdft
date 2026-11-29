#pragma once
#include "gdft_blas.h"
#include "gdft_trc.h"
#include <stdint.h>
#include <stdlib.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#define BLAS_INT long
#else
#include <cblas.h>
/* GDFT_ILP64: link an OpenBLAS built with 64-bit integers */
#ifdef GDFT_ILP64
#define BLAS_INT int64_t
#else
#define BLAS_INT int
#endif
void dsyevd_(const char *, const char *, const BLAS_INT *, double *, const BLAS_INT *, double *, double *,
             const BLAS_INT *, BLAS_INT *, const BLAS_INT *, BLAS_INT *);
void dpotrf_(const char *, const BLAS_INT *, double *, const BLAS_INT *, BLAS_INT *);
void dtrtri_(const char *, const char *, const BLAS_INT *, double *, const BLAS_INT *, BLAS_INT *);
void dgesv_(const BLAS_INT *, const BLAS_INT *, double *, const BLAS_INT *, BLAS_INT *, double *, const BLAS_INT *, BLAS_INT *);
void sgetrf_(const BLAS_INT *, const BLAS_INT *, float *, const BLAS_INT *, BLAS_INT *, BLAS_INT *);
void sgetrs_(const char *, const BLAS_INT *, const BLAS_INT *, const float *, const BLAS_INT *, const BLAS_INT *,
             float *, const BLAS_INT *, BLAS_INT *);
void ssyevd_(const char *, const char *, const BLAS_INT *, float *, const BLAS_INT *, float *, float *,
             const BLAS_INT *, BLAS_INT *, const BLAS_INT *, BLAS_INT *);
#endif

static void _dgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    GDFT_COUNTER("flops", 2.0 * (double)m * (double)n * (double)(k > 0 ? k : 0));
    cblas_dgemm((enum CBLAS_ORDER)order, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                (BLAS_INT)m, (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
#ifndef __APPLE__
void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc);
#endif
static void _sgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
#ifndef __APPLE__
    if (order == 101 && m > 0 && n > 0 && k > 0) {
        gdft_sgemm(ta != 111, tb != 111, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
#endif
    GDFT_COUNTER("flops", 2.0 * (double)m * (double)n * (double)(k > 0 ? k : 0));
    cblas_sgemm((enum CBLAS_ORDER)order, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                (BLAS_INT)m, (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
static void _dsyrk(int order, int uplo, int trans, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    GDFT_COUNTER("flops", (double)n * (double)n * (double)(k > 0 ? k : 0));
    cblas_dsyrk((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, beta, c, (BLAS_INT)ldc);
}
static void _ssyrk(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, float beta, float *c, int64_t ldc) {
    GDFT_COUNTER("flops", (double)n * (double)n * (double)(k > 0 ? k : 0));
    cblas_ssyrk((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, beta, c, (BLAS_INT)ldc);
}
static void _dtrsm(int order, int side, int uplo, int trans, int diag, int64_t m, int64_t n, double alpha,
                   const double *a, int64_t lda, double *b, int64_t ldb) {
    GDFT_COUNTER("flops", (double)(side == 141 ? m : n) * (double)m * (double)n);
    cblas_dtrsm((enum CBLAS_ORDER)order, (enum CBLAS_SIDE)side, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (enum CBLAS_DIAG)diag, (BLAS_INT)m, (BLAS_INT)n, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb);
}
static void _strsm(int order, int side, int uplo, int trans, int diag, int64_t m, int64_t n, float alpha,
                   const float *a, int64_t lda, float *b, int64_t ldb) {
    cblas_strsm((enum CBLAS_ORDER)order, (enum CBLAS_SIDE)side, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                (enum CBLAS_DIAG)diag, (BLAS_INT)m, (BLAS_INT)n, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb);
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

static inline gdft_blas test_blas(void) {
    return (gdft_blas){
        .dgemm = _dgemm, .sgemm = _sgemm, .set_threads = NULL, .get_threads = NULL,
        .dsyrk = _dsyrk, .ssyrk = _ssyrk, .dsyevd = _dsyevd, .dpotrf = _dpotrf,
        .dtrtri = _dtrtri, .dgesv = _dgesv, .sgetrf = _sgetrf, .sgetrs = _sgetrs,
        .ssyevd = _ssyevd, .ssyr2k = _ssyr2k, .dtrsm = _dtrsm, .strsm = _strsm,
    };
}
