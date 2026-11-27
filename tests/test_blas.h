#pragma once
#include "gdft_blas.h"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
void dsyevd_(const char *, const char *, const int64_t *, double *, const int64_t *, double *, double *,
             const int64_t *, int64_t *, const int64_t *, int64_t *);
void dpotrf_(const char *, const int64_t *, double *, const int64_t *, int64_t *);
void dtrtri_(const char *, const char *, const int64_t *, double *, const int64_t *, int64_t *);
void dgesv_(const int64_t *, const int64_t *, double *, const int64_t *, int64_t *, double *, const int64_t *,
            int64_t *);
void sgetrf_(const int64_t *, const int64_t *, float *, const int64_t *, int64_t *, int64_t *);
void sgetrs_(const char *, const int64_t *, const int64_t *, const float *, const int64_t *, const int64_t *,
             float *, const int64_t *, int64_t *);
void ssyevd_(const char *, const char *, const int64_t *, float *, const int64_t *, float *, float *,
             const int64_t *, int64_t *, const int64_t *, int64_t *);
#endif

static void _dgemm(int ord, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    cblas_dgemm((enum CBLAS_ORDER)ord, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
static void _sgemm(int ord, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    cblas_sgemm((enum CBLAS_ORDER)ord, (enum CBLAS_TRANSPOSE)ta, (enum CBLAS_TRANSPOSE)tb,
                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
static void _dsyrk(int ord, int uplo, int trans, int64_t n, int64_t k, double alpha,
                   const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    cblas_dsyrk((enum CBLAS_ORDER)ord, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                n, k, alpha, a, lda, beta, c, ldc);
}
static void _ssyrk(int ord, int uplo, int trans, int64_t n, int64_t k, float alpha,
                   const float *a, int64_t lda, float beta, float *c, int64_t ldc) {
    cblas_ssyrk((enum CBLAS_ORDER)ord, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                n, k, alpha, a, lda, beta, c, ldc);
}
static void _ssyr2k(int ord, int uplo, int trans, int64_t n, int64_t k, float alpha,
                    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    cblas_ssyr2k((enum CBLAS_ORDER)ord, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
                 n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
static void _dsyevd(const char *jobz, const char *uplo, const int64_t *n, double *a, const int64_t *lda, double *w,
                    double *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
                    size_t jlen, size_t ulen) {
    (void)jlen; (void)ulen;
    long ni = *n, ldai = *lda, lwi = *lwork, liwi = *liwork, inf = 0;
    dsyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, (long *)iwork, &liwi, &inf);
    *info = inf;
}
static void _ssyevd(const char *jobz, const char *uplo, const int64_t *n, float *a, const int64_t *lda, float *w,
                    float *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
                    size_t jlen, size_t ulen) {
    (void)jlen; (void)ulen;
    long ni = *n, ldai = *lda, lwi = *lwork, liwi = *liwork, inf = 0;
    ssyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, (long *)iwork, &liwi, &inf);
    *info = inf;
}
static void _dpotrf(const char *uplo, const int64_t *n, double *a, const int64_t *lda, int64_t *info, size_t ulen) {
    (void)ulen;
    long ni = *n, ldai = *lda, inf = 0;
    dpotrf_(uplo, &ni, a, &ldai, &inf);
    *info = inf;
}
static void _dtrtri(const char *uplo, const char *diag, const int64_t *n, double *a, const int64_t *lda, int64_t *info,
                    size_t ulen, size_t dlen) {
    (void)ulen; (void)dlen;
    long ni = *n, ldai = *lda, inf = 0;
    dtrtri_(uplo, diag, &ni, a, &ldai, &inf);
    *info = inf;
}
static void _dgesv(const int64_t *n, const int64_t *nrhs, double *a, const int64_t *lda, int64_t *ipiv,
                   double *b, const int64_t *ldb, int64_t *info) {
    long ni = *n, nr = *nrhs, ldai = *lda, ldbi = *ldb, inf = 0;
    dgesv_(&ni, &nr, a, &ldai, (long *)ipiv, b, &ldbi, &inf);
    *info = inf;
}
static void _sgetrf(const int64_t *m, const int64_t *n, float *a, const int64_t *lda, int64_t *ipiv, int64_t *info) {
    long mi = *m, ni = *n, ldai = *lda, inf = 0;
    sgetrf_(&mi, &ni, a, &ldai, (long *)ipiv, &inf);
    *info = inf;
}
static void _sgetrs(const char *trans, const int64_t *n, const int64_t *nrhs, const float *a, const int64_t *lda,
                    const int64_t *ipiv, float *b, const int64_t *ldb, int64_t *info, size_t tlen) {
    (void)tlen;
    long ni = *n, nr = *nrhs, ldai = *lda, ldbi = *ldb, inf = 0;
    sgetrs_(trans, &ni, &nr, a, &ldai, (long *)ipiv, b, &ldbi, &inf);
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
