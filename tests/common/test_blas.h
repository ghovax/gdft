#pragma once
#include "gdft_blas.h"
#include "gdft_trc.h"
#include <stdint.h>
#include <stdlib.h>
#ifdef __wasm__
#include <math.h>
#include <string.h>

void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc);
#ifdef __EMSCRIPTEN__
__attribute__((weak)) int gdft_webgpu_dgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc);
#endif

static void _dgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    GDFT_COUNTER("flops", 2.0 * (double)m * (double)n * (double)(k > 0 ? k : 0));
    const int row = order == ROW_MAJOR, tA = ta != NO_TRANS, tB = tb != NO_TRANS;
#ifdef __EMSCRIPTEN__
    if (row && gdft_webgpu_dgemm && gdft_webgpu_dgemm(tA, tB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc))
        return;
#endif
    if (row && !tB) {
        for (int64_t i = 0; i < m; i++) {
            double *__restrict ci = c + i * ldc;
            if (beta == 0.0)
                for (int64_t j = 0; j < n; j++)
                    ci[j] = 0.0;
            else if (beta != 1.0)
                for (int64_t j = 0; j < n; j++)
                    ci[j] *= beta;
            for (int64_t p = 0; p < k; p++) {
                const double av = alpha * (tA ? a[p * lda + i] : a[i * lda + p]);
                const double *__restrict bp = b + p * ldb;
                for (int64_t j = 0; j < n; j++)
                    ci[j] += av * bp[j];
            }
        }
        return;
    }
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double av = row ? (tA ? a[p * lda + i] : a[i * lda + p]) : (tA ? a[i * lda + p] : a[p * lda + i]);
                const double bv = row ? (tB ? b[j * ldb + p] : b[p * ldb + j]) : (tB ? b[p * ldb + j] : b[j * ldb + p]);
                s += av * bv;
            }
            double *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0 ? 0.0 : beta * (*dst)) + alpha * s;
        }
}
static void _sgemm(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    if (order == ROW_MAJOR && m > 0 && n > 0 && k > 0) {
        gdft_sgemm(ta != NO_TRANS, tb != NO_TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    GDFT_COUNTER("flops", 2.0 * (double)m * (double)n * (double)(k > 0 ? k : 0));
    const int row = order == ROW_MAJOR, tA = ta != NO_TRANS, tB = tb != NO_TRANS;
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) {
                const float av = row ? (tA ? a[p * lda + i] : a[i * lda + p]) : (tA ? a[i * lda + p] : a[p * lda + i]);
                const float bv = row ? (tB ? b[j * ldb + p] : b[p * ldb + j]) : (tB ? b[p * ldb + j] : b[j * ldb + p]);
                s += av * bv;
            }
            float *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0f ? 0.0f : beta * (*dst)) + alpha * s;
        }
}
static void _dsyrk(int order, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    GDFT_COUNTER("flops", (double)n * (double)n * (double)(k > 0 ? k : 0));
    const int row = order == ROW_MAJOR, t = trans != NO_TRANS, up = uplo == UPPER;
#ifdef __EMSCRIPTEN__
    if (row && gdft_webgpu_dgemm && gdft_webgpu_dgemm(t, !t, n, n, k, alpha, a, lda, a, lda, beta, c, ldc))
        return;
#endif
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = up ? i : 0; j < (up ? n : i + 1); j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double ai = row ? (t ? a[p * lda + i] : a[i * lda + p]) : (t ? a[i * lda + p] : a[p * lda + i]);
                const double aj = row ? (t ? a[p * lda + j] : a[j * lda + p]) : (t ? a[j * lda + p] : a[p * lda + j]);
                s += ai * aj;
            }
            double *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0 ? 0.0 : beta * (*dst)) + alpha * s;
        }
}
static void _ssyrk(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, float beta, float *c, int64_t ldc) {
    GDFT_COUNTER("flops", (double)n * (double)n * (double)(k > 0 ? k : 0));
    const int row = order == ROW_MAJOR, t = trans != NO_TRANS, up = uplo == UPPER;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = up ? i : 0; j < (up ? n : i + 1); j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) {
                const float ai = row ? (t ? a[p * lda + i] : a[i * lda + p]) : (t ? a[i * lda + p] : a[p * lda + i]);
                const float aj = row ? (t ? a[p * lda + j] : a[j * lda + p]) : (t ? a[j * lda + p] : a[p * lda + j]);
                s += ai * aj;
            }
            float *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0f ? 0.0f : beta * (*dst)) + alpha * s;
        }
}
static void _dsyr2k(int order, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    const int row = order == ROW_MAJOR, t = trans != NO_TRANS, up = uplo == UPPER;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = up ? i : 0; j < (up ? n : i + 1); j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double ai = row ? (t ? a[p * lda + i] : a[i * lda + p]) : (t ? a[i * lda + p] : a[p * lda + i]);
                const double bj = row ? (t ? b[p * ldb + j] : b[j * ldb + p]) : (t ? b[j * ldb + p] : b[p * ldb + j]);
                const double bi = row ? (t ? b[p * ldb + i] : b[i * ldb + p]) : (t ? b[i * ldb + p] : b[p * ldb + i]);
                const double aj = row ? (t ? a[p * lda + j] : a[j * lda + p]) : (t ? a[j * lda + p] : a[p * lda + j]);
                s += ai * bj + bi * aj;
            }
            double *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0 ? 0.0 : beta * (*dst)) + alpha * s;
        }
}
static void _ssyr2k(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    const int row = order == ROW_MAJOR, t = trans != NO_TRANS, up = uplo == UPPER;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = up ? i : 0; j < (up ? n : i + 1); j++) {
            float s = 0.0f;
            for (int64_t p = 0; p < k; p++) {
                const float ai = row ? (t ? a[p * lda + i] : a[i * lda + p]) : (t ? a[i * lda + p] : a[p * lda + i]);
                const float bj = row ? (t ? b[p * ldb + j] : b[j * ldb + p]) : (t ? b[j * ldb + p] : b[p * ldb + j]);
                const float bi = row ? (t ? b[p * ldb + i] : b[i * ldb + p]) : (t ? b[i * ldb + p] : b[p * ldb + i]);
                const float aj = row ? (t ? a[p * lda + j] : a[j * lda + p]) : (t ? a[j * lda + p] : a[p * lda + j]);
                s += ai * bj + bi * aj;
            }
            float *dst = row ? &c[i * ldc + j] : &c[j * ldc + i];
            *dst = (beta == 0.0f ? 0.0f : beta * (*dst)) + alpha * s;
        }
}
static void _dtrsm(int order, int side, int uplo, int trans, int diag, int64_t m, int64_t n, double alpha,
    const double *a, int64_t lda, double *b, int64_t ldb) {
    GDFT_COUNTER("flops", (double)(side == SIDE_LEFT ? m : n) * (double)m * (double)n);
    const int row = order == ROW_MAJOR, left = side == SIDE_LEFT, up = uplo == UPPER, tr = trans != NO_TRANS, unit = diag != NON_UNIT;
    if (left) {
        const int upper_eff = row ? (up ^ tr) : (up ^ tr);
        (void)upper_eff;
        for (int64_t j = 0; j < n; j++) {
            if ((!tr && !up) || (tr && up)) {
                for (int64_t i = 0; i < m; i++) {
                    double s = alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = 0; k < i; k++) {
                        const double aik = row ? (tr ? a[k * lda + i] : a[i * lda + k]) : (tr ? a[i * lda + k] : a[k * lda + i]);
                        s -= aik * (row ? b[k * ldb + j] : b[j * ldb + k]);
                    }
                    const double dii = unit ? 1.0 : a[i * lda + i];
                    if (row)
                        b[i * ldb + j] = s / dii;
                    else
                        b[j * ldb + i] = s / dii;
                }
            } else {
                for (int64_t i = m - 1; i >= 0; i--) {
                    double s = alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = i + 1; k < m; k++) {
                        const double aik = row ? (tr ? a[k * lda + i] : a[i * lda + k]) : (tr ? a[i * lda + k] : a[k * lda + i]);
                        s -= aik * (row ? b[k * ldb + j] : b[j * ldb + k]);
                    }
                    const double dii = unit ? 1.0 : a[i * lda + i];
                    if (row)
                        b[i * ldb + j] = s / dii;
                    else
                        b[j * ldb + i] = s / dii;
                }
            }
        }
    } else {
        for (int64_t i = 0; i < m; i++) {
            if ((!tr && up) || (tr && !up)) {
                for (int64_t j = 0; j < n; j++) {
                    double s = alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = 0; k < j; k++) {
                        const double akj = row ? (tr ? a[j * lda + k] : a[k * lda + j]) : (tr ? a[k * lda + j] : a[j * lda + k]);
                        s -= (row ? b[i * ldb + k] : b[k * ldb + i]) * akj;
                    }
                    const double djj = unit ? 1.0 : a[j * lda + j];
                    if (row)
                        b[i * ldb + j] = s / djj;
                    else
                        b[j * ldb + i] = s / djj;
                }
            } else {
                for (int64_t j = n - 1; j >= 0; j--) {
                    double s = alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = j + 1; k < n; k++) {
                        const double akj = row ? (tr ? a[j * lda + k] : a[k * lda + j]) : (tr ? a[k * lda + j] : a[j * lda + k]);
                        s -= (row ? b[i * ldb + k] : b[k * ldb + i]) * akj;
                    }
                    const double djj = unit ? 1.0 : a[j * lda + j];
                    if (row)
                        b[i * ldb + j] = s / djj;
                    else
                        b[j * ldb + i] = s / djj;
                }
            }
        }
    }
}
static void _strsm(int order, int side, int uplo, int trans, int diag, int64_t m, int64_t n, float alpha,
    const float *a, int64_t lda, float *b, int64_t ldb) {
    const int row = order == ROW_MAJOR, left = side == SIDE_LEFT, up = uplo == UPPER, tr = trans != NO_TRANS, unit = diag != NON_UNIT;
    if (left) {
        for (int64_t j = 0; j < n; j++) {
            if ((!tr && !up) || (tr && up)) {
                for (int64_t i = 0; i < m; i++) {
                    double s = (double)alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = 0; k < i; k++) {
                        const double aik = row ? (tr ? a[k * lda + i] : a[i * lda + k]) : (tr ? a[i * lda + k] : a[k * lda + i]);
                        s -= aik * (row ? b[k * ldb + j] : b[j * ldb + k]);
                    }
                    const double dii = unit ? 1.0 : a[i * lda + i];
                    if (row)
                        b[i * ldb + j] = (float)(s / dii);
                    else
                        b[j * ldb + i] = (float)(s / dii);
                }
            } else {
                for (int64_t i = m - 1; i >= 0; i--) {
                    double s = (double)alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = i + 1; k < m; k++) {
                        const double aik = row ? (tr ? a[k * lda + i] : a[i * lda + k]) : (tr ? a[i * lda + k] : a[k * lda + i]);
                        s -= aik * (row ? b[k * ldb + j] : b[j * ldb + k]);
                    }
                    const double dii = unit ? 1.0 : a[i * lda + i];
                    if (row)
                        b[i * ldb + j] = (float)(s / dii);
                    else
                        b[j * ldb + i] = (float)(s / dii);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < m; i++) {
            if ((!tr && up) || (tr && !up)) {
                for (int64_t j = 0; j < n; j++) {
                    double s = (double)alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = 0; k < j; k++) {
                        const double akj = row ? (tr ? a[j * lda + k] : a[k * lda + j]) : (tr ? a[k * lda + j] : a[j * lda + k]);
                        s -= (row ? b[i * ldb + k] : b[k * ldb + i]) * akj;
                    }
                    const double djj = unit ? 1.0 : a[j * lda + j];
                    if (row)
                        b[i * ldb + j] = (float)(s / djj);
                    else
                        b[j * ldb + i] = (float)(s / djj);
                }
            } else {
                for (int64_t j = n - 1; j >= 0; j--) {
                    double s = (double)alpha * (row ? b[i * ldb + j] : b[j * ldb + i]);
                    for (int64_t k = j + 1; k < n; k++) {
                        const double akj = row ? (tr ? a[j * lda + k] : a[k * lda + j]) : (tr ? a[k * lda + j] : a[j * lda + k]);
                        s -= (row ? b[i * ldb + k] : b[k * ldb + i]) * akj;
                    }
                    const double djj = unit ? 1.0 : a[j * lda + j];
                    if (row)
                        b[i * ldb + j] = (float)(s / djj);
                    else
                        b[j * ldb + i] = (float)(s / djj);
                }
            }
        }
    }
}
static void _dsyevd(const char *jobz, const char *uplo, const int64_t *np, double *a, const int64_t *ldap, double *w,
    double *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
    size_t jlen, size_t ulen) {
    (void)jlen;
    (void)ulen;
    const int64_t n = *np, lda = *ldap;
    if (*lwork == -1 || *liwork == -1) {
        work[0] = (double)(1 + 6 * n + 2 * n * n);
        iwork[0] = 3 + 5 * n;
        *info = 0;
        return;
    }
    const int up = (uplo[0] | 32) == 'u', wantv = (jobz[0] | 32) == 'v';
    double *mat = malloc((size_t)(n * n + 1) * sizeof(double)), *vec = malloc((size_t)(n * n + 1) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) {
            const int64_t r = up ? (i <= j ? i : j) : (i >= j ? i : j), c = up ? (i <= j ? j : i) : (i >= j ? j : i);
            mat[i * n + j] = a[c * lda + r];
            vec[i * n + j] = (double)(i == j);
        }
    for (int it = 0; it < 64; it++) {
        double off = 0.0;
        for (int64_t p = 0; p < n; p++)
            for (int64_t q = p + 1; q < n; q++) {
                const double apq = mat[p * n + q];
                off += apq * apq;
                if (fabs(apq) <= 1e-15 * (fabs(mat[p * n + p]) + fabs(mat[q * n + q]) + 1.0))
                    continue;
                const double tau = (mat[q * n + q] - mat[p * n + p]) / (2.0 * apq);
                const double t = tau >= 0.0 ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                const double app = mat[p * n + p], aqq = mat[q * n + q];
                mat[p * n + p] = app - t * apq;
                mat[q * n + q] = aqq + t * apq;
                mat[p * n + q] = mat[q * n + p] = 0.0;
                for (int64_t k = 0; k < n; k++) {
                    if (k != p && k != q) {
                        const double akp = mat[k * n + p], akq = mat[k * n + q];
                        mat[k * n + p] = mat[p * n + k] = c * akp - s * akq;
                        mat[k * n + q] = mat[q * n + k] = s * akp + c * akq;
                    }
                    if (wantv) {
                        const double vkp = vec[k * n + p], vkq = vec[k * n + q];
                        vec[k * n + p] = c * vkp - s * vkq;
                        vec[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        if (off <= 1e-28)
            break;
    }
    int64_t *ord = malloc((size_t)(n + 1) * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) {
        w[i] = mat[i * n + i];
        ord[i] = i;
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            if (w[ord[j]] < w[ord[i]]) {
                int64_t tmp = ord[i];
                ord[i] = ord[j];
                ord[j] = tmp;
            }
    double *ws = malloc((size_t)(n + 1) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        ws[i] = w[ord[i]];
    memcpy(w, ws, (size_t)n * sizeof(double));
    if (wantv)
        for (int64_t col = 0; col < n; col++)
            for (int64_t row = 0; row < n; row++)
                a[col * lda + row] = vec[row * n + ord[col]];
    free(ws);
    free(ord);
    free(vec);
    free(mat);
    *info = 0;
}
static void _ssyevd(const char *jobz, const char *uplo, const int64_t *np, float *a, const int64_t *ldap, float *w,
    float *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
    size_t jlen, size_t ulen) {
    const int64_t n = *np, lda = *ldap;
    if (*lwork == -1 || *liwork == -1) {
        work[0] = (float)(1 + 6 * n + 2 * n * n);
        iwork[0] = 3 + 5 * n;
        *info = 0;
        return;
    }
    double *da = malloc((size_t)(n * n + 1) * sizeof(double)), *dw = malloc((size_t)(n + 1) * sizeof(double));
    double *dwork = malloc(sizeof(double));
    int64_t lw = 1, liw = 1;
    for (int64_t c = 0; c < n; c++)
        for (int64_t r = 0; r < n; r++)
            da[c * n + r] = a[c * lda + r];
    _dsyevd(jobz, uplo, np, da, np, dw, dwork, &lw, iwork, &liw, info, jlen, ulen);
    for (int64_t i = 0; i < n; i++)
        w[i] = (float)dw[i];
    if ((jobz[0] | 32) == 'v')
        for (int64_t c = 0; c < n; c++)
            for (int64_t r = 0; r < n; r++)
                a[c * lda + r] = (float)da[c * n + r];
    free(dwork);
    free(dw);
    free(da);
}
static void _dpotrf(const char *uplo, const int64_t *np, double *a, const int64_t *ldap, int64_t *info, size_t ulen) {
    (void)ulen;
    const int64_t n = *np, lda = *ldap;
    const int up = (uplo[0] | 32) == 'u';
    for (int64_t j = 0; j < n; j++) {
        if (up) {
            for (int64_t i = 0; i < j; i++) {
                double s = a[j * lda + i];
                for (int64_t k = 0; k < i; k++)
                    s -= a[i * lda + k] * a[j * lda + k];
                a[j * lda + i] = s / a[i * lda + i];
            }
            double d = a[j * lda + j];
            for (int64_t k = 0; k < j; k++)
                d -= a[j * lda + k] * a[j * lda + k];
            if (!(d > 0.0)) {
                *info = j + 1;
                return;
            }
            a[j * lda + j] = sqrt(d);
        } else {
            for (int64_t i = 0; i < j; i++) {
                double s = a[i * lda + j];
                for (int64_t k = 0; k < i; k++)
                    s -= a[k * lda + i] * a[k * lda + j];
                a[i * lda + j] = s / a[i * lda + i];
            }
            double d = a[j * lda + j];
            for (int64_t k = 0; k < j; k++)
                d -= a[k * lda + j] * a[k * lda + j];
            if (!(d > 0.0)) {
                *info = j + 1;
                return;
            }
            a[j * lda + j] = sqrt(d);
        }
    }
    *info = 0;
}
static void _dtrtri(const char *uplo, const char *diag, const int64_t *np, double *a, const int64_t *ldap, int64_t *info,
    size_t ulen, size_t dlen) {
    (void)ulen;
    (void)dlen;
    const int64_t n = *np, lda = *ldap;
    const int up = (uplo[0] | 32) == 'u', unit = (diag[0] | 32) == 'u';
    if (up) {
        for (int64_t j = 0; j < n; j++) {
            const double djj = unit ? 1.0 : a[j * lda + j];
            if (djj == 0.0) {
                *info = j + 1;
                return;
            }
            if (!unit)
                a[j * lda + j] = 1.0 / djj;
            for (int64_t i = 0; i < j; i++) {
                double s = 0.0;
                for (int64_t k = i; k < j; k++)
                    s += a[k * lda + i] * a[j * lda + k];
                a[j * lda + i] = -s * (unit ? 1.0 : a[j * lda + j]);
            }
            for (int64_t i = 0; i < j; i++)
                a[j * lda + i] *= 1.0;
        }
    } else {
        for (int64_t j = n - 1; j >= 0; j--) {
            const double djj = unit ? 1.0 : a[j * lda + j];
            if (djj == 0.0) {
                *info = j + 1;
                return;
            }
            if (!unit)
                a[j * lda + j] = 1.0 / djj;
            for (int64_t i = j + 1; i < n; i++) {
                double s = 0.0;
                for (int64_t k = j + 1; k <= i; k++)
                    s += a[k * lda + i] * a[j * lda + k];
                a[j * lda + i] = -s * (unit ? 1.0 : a[j * lda + j]);
            }
        }
    }
    *info = 0;
}
static void _dgesv(const int64_t *np, const int64_t *nrhsp, double *a, const int64_t *ldap, int64_t *ipiv,
    double *b, const int64_t *ldbp, int64_t *info) {
    const int64_t n = *np, nrhs = *nrhsp, lda = *ldap, ldb = *ldbp;
    for (int64_t k = 0; k < n; k++) {
        int64_t piv = k;
        double mx = fabs(a[k * lda + k]);
        for (int64_t i = k + 1; i < n; i++)
            if (fabs(a[k * lda + i]) > mx) {
                mx = fabs(a[k * lda + i]);
                piv = i;
            }
        ipiv[k] = piv + 1;
        if (mx == 0.0) {
            *info = k + 1;
            return;
        }
        if (piv != k) {
            for (int64_t j = 0; j < n; j++) {
                double t = a[j * lda + k];
                a[j * lda + k] = a[j * lda + piv];
                a[j * lda + piv] = t;
            }
            for (int64_t j = 0; j < nrhs; j++) {
                double t = b[j * ldb + k];
                b[j * ldb + k] = b[j * ldb + piv];
                b[j * ldb + piv] = t;
            }
        }
        for (int64_t i = k + 1; i < n; i++) {
            const double f = a[k * lda + i] / a[k * lda + k];
            a[k * lda + i] = f;
            for (int64_t j = k + 1; j < n; j++)
                a[j * lda + i] -= f * a[j * lda + k];
            for (int64_t j = 0; j < nrhs; j++)
                b[j * ldb + i] -= f * b[j * ldb + k];
        }
    }
    for (int64_t j = 0; j < nrhs; j++)
        for (int64_t i = n - 1; i >= 0; i--) {
            double s = b[j * ldb + i];
            for (int64_t k = i + 1; k < n; k++)
                s -= a[k * lda + i] * b[j * ldb + k];
            b[j * ldb + i] = s / a[i * lda + i];
        }
    *info = 0;
}
static void _dgetrf(const int64_t *mp, const int64_t *np, double *a, const int64_t *ldap, int64_t *ipiv, int64_t *info) {
    const int64_t m = *mp, n = *np, lda = *ldap, mn = m < n ? m : n;
    *info = 0;
    for (int64_t k = 0; k < mn; k++) {
        int64_t piv = k;
        double mx = fabs(a[k * lda + k]);
        for (int64_t i = k + 1; i < m; i++) {
            const double v = fabs(a[k * lda + i]);
            if (v > mx) mx = v, piv = i;
        }
        ipiv[k] = piv + 1;
        if (mx == 0.0) { if (!*info) *info = k + 1; continue; }
        if (piv != k)
            for (int64_t j = 0; j < n; j++) {
                const double t = a[j * lda + k];
                a[j * lda + k] = a[j * lda + piv];
                a[j * lda + piv] = t;
            }
        const double inv = 1.0 / a[k * lda + k];
        for (int64_t i = k + 1; i < m; i++) {
            a[k * lda + i] *= inv;
            const double lik = a[k * lda + i];
            for (int64_t j = k + 1; j < n; j++)
                a[j * lda + i] -= lik * a[j * lda + k];
        }
    }
}
static void _dgetrs(const char *trans, const int64_t *np, const int64_t *nrhsp, const double *a, const int64_t *ldap,
    const int64_t *ipiv, double *b, const int64_t *ldbp, int64_t *info, size_t tlen) {
    (void)tlen;
    const int64_t n = *np, nrhs = *nrhsp, lda = *ldap, ldb = *ldbp;
    *info = 0;
    if (*trans == 'N' || *trans == 'n') {
        for (int64_t k = 0; k < n; k++) {
            const int64_t piv = ipiv[k] - 1;
            if (piv != k)
                for (int64_t r = 0; r < nrhs; r++) {
                    const double t = b[r * ldb + k];
                    b[r * ldb + k] = b[r * ldb + piv];
                    b[r * ldb + piv] = t;
                }
        }
        for (int64_t r = 0; r < nrhs; r++) {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < i; j++)
                    b[r * ldb + i] -= a[j * lda + i] * b[r * ldb + j];
            for (int64_t i = n - 1; i >= 0; i--) {
                for (int64_t j = i + 1; j < n; j++)
                    b[r * ldb + i] -= a[j * lda + i] * b[r * ldb + j];
                b[r * ldb + i] /= a[i * lda + i];
            }
        }
    } else {
        for (int64_t r = 0; r < nrhs; r++) {
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j < i; j++)
                    b[r * ldb + i] -= a[i * lda + j] * b[r * ldb + j];
                b[r * ldb + i] /= a[i * lda + i];
            }
            for (int64_t i = n - 1; i >= 0; i--)
                for (int64_t j = i + 1; j < n; j++)
                    b[r * ldb + i] -= a[i * lda + j] * b[r * ldb + j];
        }
        for (int64_t k = n - 1; k >= 0; k--) {
            const int64_t piv = ipiv[k] - 1;
            if (piv != k)
                for (int64_t r = 0; r < nrhs; r++) {
                    const double t = b[r * ldb + k];
                    b[r * ldb + k] = b[r * ldb + piv];
                    b[r * ldb + piv] = t;
                }
        }
    }
}
static void _sgetrf(const int64_t *mp, const int64_t *np, float *a, const int64_t *ldap, int64_t *ipiv, int64_t *info) {
    const int64_t m = *mp, n = *np, lda = *ldap, mn = m < n ? m : n;
    for (int64_t k = 0; k < mn; k++) {
        int64_t piv = k;
        float mx = fabsf(a[k * lda + k]);
        for (int64_t i = k + 1; i < m; i++)
            if (fabsf(a[k * lda + i]) > mx) {
                mx = fabsf(a[k * lda + i]);
                piv = i;
            }
        ipiv[k] = piv + 1;
        if (mx == 0.0f) {
            *info = k + 1;
            return;
        }
        if (piv != k)
            for (int64_t j = 0; j < n; j++) {
                float t = a[j * lda + k];
                a[j * lda + k] = a[j * lda + piv];
                a[j * lda + piv] = t;
            }
        for (int64_t i = k + 1; i < m; i++) {
            const float f = a[k * lda + i] / a[k * lda + k];
            a[k * lda + i] = f;
            for (int64_t j = k + 1; j < n; j++)
                a[j * lda + i] -= f * a[j * lda + k];
        }
    }
    *info = 0;
}
static void _sgetrs(const char *trans, const int64_t *np, const int64_t *nrhsp, const float *a, const int64_t *ldap,
    const int64_t *ipiv, float *b, const int64_t *ldbp, int64_t *info, size_t tlen) {
    (void)tlen;
    const int64_t n = *np, nrhs = *nrhsp, lda = *ldap, ldb = *ldbp;
    const int tr = (trans[0] | 32) != 'n';
    if (!tr) {
        for (int64_t k = 0; k < n; k++) {
            const int64_t piv = ipiv[k] - 1;
            if (piv != k)
                for (int64_t j = 0; j < nrhs; j++) {
                    float t = b[j * ldb + k];
                    b[j * ldb + k] = b[j * ldb + piv];
                    b[j * ldb + piv] = t;
                }
        }
        for (int64_t j = 0; j < nrhs; j++) {
            for (int64_t i = 0; i < n; i++)
                for (int64_t k = 0; k < i; k++)
                    b[j * ldb + i] -= a[k * lda + i] * b[j * ldb + k];
            for (int64_t i = n - 1; i >= 0; i--) {
                for (int64_t k = i + 1; k < n; k++)
                    b[j * ldb + i] -= a[k * lda + i] * b[j * ldb + k];
                b[j * ldb + i] /= a[i * lda + i];
            }
        }
    } else {
        for (int64_t j = 0; j < nrhs; j++) {
            for (int64_t i = 0; i < n; i++) {
                for (int64_t k = 0; k < i; k++)
                    b[j * ldb + i] -= a[i * lda + k] * b[j * ldb + k];
                b[j * ldb + i] /= a[i * lda + i];
            }
            for (int64_t i = n - 1; i >= 0; i--)
                for (int64_t k = i + 1; k < n; k++)
                    b[j * ldb + i] -= a[i * lda + k] * b[j * ldb + k];
        }
        for (int64_t k = n - 1; k >= 0; k--) {
            const int64_t piv = ipiv[k] - 1;
            if (piv != k)
                for (int64_t j = 0; j < nrhs; j++) {
                    float t = b[j * ldb + k];
                    b[j * ldb + k] = b[j * ldb + piv];
                    b[j * ldb + piv] = t;
                }
        }
    }
    *info = 0;
}
#else
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#define BLAS_INT long
#else
#include <cblas.h>
#ifdef GDFT_HAVE_OPENBLAS
#include <stdatomic.h>
void openblas_set_num_threads(int);
int openblas_get_num_threads(void);
static _Atomic int _gdft_ob_threads = -1;
static inline void _gdft_ob_set_threads(int n) {
    if (n < 1)
        n = 1;
    int prev = atomic_load_explicit(&_gdft_ob_threads, memory_order_relaxed);
    if (prev == n)
        return;
    atomic_store_explicit(&_gdft_ob_threads, n, memory_order_relaxed);
    openblas_set_num_threads(n);
}
static inline int _gdft_ob_get_threads(void) {
    int prev = atomic_load_explicit(&_gdft_ob_threads, memory_order_relaxed);
    return prev > 0 ? prev : openblas_get_num_threads();
}
#endif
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
void dgetrf_(const BLAS_INT *, const BLAS_INT *, double *, const BLAS_INT *, BLAS_INT *, BLAS_INT *);
void dgetrs_(const char *, const BLAS_INT *, const BLAS_INT *, const double *, const BLAS_INT *, const BLAS_INT *,
    double *, const BLAS_INT *, BLAS_INT *);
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
static void _dsyr2k(int order, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    cblas_dsyr2k((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
        (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
static void _ssyr2k(int order, int uplo, int trans, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    cblas_ssyr2k((enum CBLAS_ORDER)order, (enum CBLAS_UPLO)uplo, (enum CBLAS_TRANSPOSE)trans,
        (BLAS_INT)n, (BLAS_INT)k, alpha, a, (BLAS_INT)lda, b, (BLAS_INT)ldb, beta, c, (BLAS_INT)ldc);
}
static void _dsyevd(const char *jobz, const char *uplo, const int64_t *n, double *a, const int64_t *lda, double *w,
    double *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
    size_t jlen, size_t ulen) {
    (void)jlen;
    (void)ulen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, lwi = (BLAS_INT)*lwork, liwi = (BLAS_INT)*liwork, inf = 0;
    BLAS_INT *iw = malloc((size_t)(liwi > 0 ? liwi : 1) * sizeof(BLAS_INT));
    dsyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, iw, &liwi, &inf);
    if (liwi == -1)
        iwork[0] = (int64_t)iw[0];
    free(iw);
    *info = inf;
}
static void _ssyevd(const char *jobz, const char *uplo, const int64_t *n, float *a, const int64_t *lda, float *w,
    float *work, const int64_t *lwork, int64_t *iwork, const int64_t *liwork, int64_t *info,
    size_t jlen, size_t ulen) {
    (void)jlen;
    (void)ulen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, lwi = (BLAS_INT)*lwork, liwi = (BLAS_INT)*liwork, inf = 0;
    BLAS_INT *iw = malloc((size_t)(liwi > 0 ? liwi : 1) * sizeof(BLAS_INT));
    ssyevd_(jobz, uplo, &ni, a, &ldai, w, work, &lwi, iw, &liwi, &inf);
    if (liwi == -1)
        iwork[0] = (int64_t)iw[0];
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
    (void)ulen;
    (void)dlen;
    BLAS_INT ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    dtrtri_(uplo, diag, &ni, a, &ldai, &inf);
    *info = inf;
}
static void _dgesv(const int64_t *n, const int64_t *nrhs, double *a, const int64_t *lda, int64_t *ipiv,
    double *b, const int64_t *ldb, int64_t *info) {
    BLAS_INT ni = (BLAS_INT)*n, nr = (BLAS_INT)*nrhs, ldai = (BLAS_INT)*lda, ldbi = (BLAS_INT)*ldb, inf = 0;
    BLAS_INT *ip = malloc((size_t)(ni > 0 ? ni : 1) * sizeof(BLAS_INT));
    dgesv_(&ni, &nr, a, &ldai, ip, b, &ldbi, &inf);
    for (BLAS_INT i = 0; i < ni; i++)
        ipiv[i] = ip[i];
    free(ip);
    *info = inf;
}
static void _dgetrf(const int64_t *m, const int64_t *n, double *a, const int64_t *lda, int64_t *ipiv, int64_t *info) {
    BLAS_INT mi = (BLAS_INT)*m, ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    const int64_t mn = *m < *n ? *m : *n;
    BLAS_INT *ip = malloc((size_t)(mn + 1) * sizeof(BLAS_INT));
    dgetrf_(&mi, &ni, a, &ldai, ip, &inf);
    for (int64_t i = 0; i < mn; i++) ipiv[i] = (int64_t)ip[i];
    free(ip);
    *info = (int64_t)inf;
}
static void _dgetrs(const char *trans, const int64_t *n, const int64_t *nrhs, const double *a, const int64_t *lda,
    const int64_t *ipiv, double *b, const int64_t *ldb, int64_t *info, size_t tlen) {
    (void)tlen;
    BLAS_INT ni = (BLAS_INT)*n, nr = (BLAS_INT)*nrhs, ldai = (BLAS_INT)*lda, ldbi = (BLAS_INT)*ldb, inf = 0;
    BLAS_INT *ip = malloc((size_t)(*n + 1) * sizeof(BLAS_INT));
    for (int64_t i = 0; i < *n; i++) ip[i] = (BLAS_INT)ipiv[i];
    dgetrs_(trans, &ni, &nr, (double *)a, &ldai, ip, b, &ldbi, &inf);
    free(ip);
    *info = (int64_t)inf;
}
static void _sgetrf(const int64_t *m, const int64_t *n, float *a, const int64_t *lda, int64_t *ipiv, int64_t *info) {
    BLAS_INT mi = (BLAS_INT)*m, ni = (BLAS_INT)*n, ldai = (BLAS_INT)*lda, inf = 0;
    BLAS_INT k = mi < ni ? mi : ni;
    BLAS_INT *ip = malloc((size_t)(k > 0 ? k : 1) * sizeof(BLAS_INT));
    sgetrf_(&mi, &ni, a, &ldai, ip, &inf);
    for (BLAS_INT i = 0; i < k; i++)
        ipiv[i] = ip[i];
    free(ip);
    *info = inf;
}
static void _sgetrs(const char *trans, const int64_t *n, const int64_t *nrhs, const float *a, const int64_t *lda,
    const int64_t *ipiv, float *b, const int64_t *ldb, int64_t *info, size_t tlen) {
    (void)tlen;
    BLAS_INT ni = (BLAS_INT)*n, nr = (BLAS_INT)*nrhs, ldai = (BLAS_INT)*lda, ldbi = (BLAS_INT)*ldb, inf = 0;
    BLAS_INT *ip = malloc((size_t)(ni > 0 ? ni : 1) * sizeof(BLAS_INT));
    for (BLAS_INT i = 0; i < ni; i++)
        ip[i] = (BLAS_INT)ipiv[i];
    sgetrs_(trans, &ni, &nr, (float *)a, &ldai, ip, b, &ldbi, &inf);
    free(ip);
    *info = inf;
}

#endif
static inline gdft_blas test_blas(void) {
    return (gdft_blas) {
        .dgemm = _dgemm,
        .sgemm = _sgemm,
#ifdef GDFT_HAVE_OPENBLAS
        .set_threads = _gdft_ob_set_threads,
        .get_threads = _gdft_ob_get_threads,
#else
        .set_threads = NULL,
        .get_threads = NULL,
#endif
        .dsyrk = _dsyrk,
        .ssyrk = _ssyrk,
        .dsyevd = _dsyevd,
        .dpotrf = _dpotrf,
        .dtrtri = _dtrtri,
        .dgesv = _dgesv,
        .sgetrf = _sgetrf,
        .sgetrs = _sgetrs,
        .ssyevd = _ssyevd,
        .ssyr2k = _ssyr2k,
        .dtrsm = _dtrsm,
        .strsm = _strsm,
        .dgetrf = _dgetrf,
        .dgetrs = _dgetrs,
        .dsyr2k = _dsyr2k,
    };
}
