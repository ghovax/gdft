#include "pgauss/pg_la.h"
#include "pgauss/pg_mem.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void pg_mm(const double *a, const double *b, double *c, int m, int k, int n) {
    for (int i = 0; i < m; i++) {
        double *ci = c + (size_t)i * n;
        memset(ci, 0, (size_t)n * sizeof(double));
        for (int p = 0; p < k; p++) {
            const double x = a[(size_t)i * k + p];
            if (x == 0.0) continue;
            const double *bp = b + (size_t)p * n;
            for (int j = 0; j < n; j++) ci[j] += x * bp[j];
        }
    }
}
void pg_eigh(int n, const double *a, double *w, double *v) {
    const size_t mk_ = pg_mark(pg_tmp());
    double *m = pg_tmalloc((size_t)n * n * sizeof(double));
    memcpy(m, a, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) v[i * n + j] = i == j;
    double norm = 0;
    for (int i = 0; i < n * n; i++) norm += m[i] * m[i];
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) off += m[i * n + j] * m[i * n + j];
        if (off <= 1e-30 * norm) break;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                double apq = m[p * n + q];
                if (fabs(apq) < 1e-300) continue;
                double th = (m[q * n + q] - m[p * n + p]) / (2 * apq);
                double t = copysign(1.0, th) / (fabs(th) + sqrt(th * th + 1));
                double c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < n; k++) {
                    double x = m[k * n + p], y = m[k * n + q];
                    m[k * n + p] = c * x - s * y;
                    m[k * n + q] = s * x + c * y;
                }
                for (int k = 0; k < n; k++) {
                    double x = m[p * n + k], y = m[q * n + k];
                    m[p * n + k] = c * x - s * y;
                    m[q * n + k] = s * x + c * y;
                }
                for (int k = 0; k < n; k++) {
                    double x = v[k * n + p], y = v[k * n + q];
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
    }
    for (int i = 0; i < n; i++) w[i] = m[i * n + i];
    for (int i = 0; i < n - 1; i++) {
        int k = i;
        for (int j = i + 1; j < n; j++) if (w[j] < w[k]) k = j;
        if (k == i) continue;
        double t = w[i]; w[i] = w[k]; w[k] = t;
        for (int r = 0; r < n; r++) { t = v[r * n + i]; v[r * n + i] = v[r * n + k]; v[r * n + k] = t; }
    }
    pg_release(pg_tmp(), mk_);
}
/* one-sided Jacobi on a tall matrix held by columns */
static void svd_tall(int m, int n, double *col, double *s, double *v) {
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) v[i * n + j] = i == j;
    for (int sweep = 0; sweep < 60; sweep++) {
        int rotated = 0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                double *x = col + (size_t)p * m, *y = col + (size_t)q * m, a = 0, b = 0, g = 0;
                for (int k = 0; k < m; k++) a += x[k] * x[k], b += y[k] * y[k], g += x[k] * y[k];
                if (fabs(g) <= 1e-15 * sqrt(a * b) || g == 0) continue;
                rotated = 1;
                double z = (b - a) / (2 * g), t = copysign(1.0, z) / (fabs(z) + sqrt(1 + z * z));
                double c = 1 / sqrt(1 + t * t), sn = c * t;
                for (int k = 0; k < m; k++) {
                    double u = x[k], w = y[k];
                    x[k] = c * u - sn * w; y[k] = sn * u + c * w;
                }
                for (int k = 0; k < n; k++) {
                    double u = v[k * n + p], w = v[k * n + q];
                    v[k * n + p] = c * u - sn * w; v[k * n + q] = sn * u + c * w;
                }
            }
        if (!rotated) break;
    }
    for (int j = 0; j < n; j++) {
        double *x = col + (size_t)j * m, a = 0;
        for (int k = 0; k < m; k++) a += x[k] * x[k];
        s[j] = sqrt(a);
        if (s[j] > 0) for (int k = 0; k < m; k++) x[k] /= s[j];
    }
}
void pg_svd(int m, int n, const double *a, double *u, double *s, double *vt) {
    const size_t mk_ = pg_mark(pg_tmp());
    const int tr = m < n, tm = tr ? n : m, tn = tr ? m : n;
    double *col = pg_tmalloc((size_t)tm * tn * sizeof(double)), *v = pg_tmalloc((size_t)tn * tn * sizeof(double));
    double *sv = pg_tmalloc((size_t)tn * sizeof(double));
    int *order = pg_tmalloc((size_t)tn * sizeof(int));
    for (int j = 0; j < tn; j++) for (int i = 0; i < tm; i++) col[(size_t)j * tm + i] = tr ? a[(size_t)j * n + i] : a[(size_t)i * n + j];
    svd_tall(tm, tn, col, sv, v);
    for (int j = 0; j < tn; j++) order[j] = j;
    for (int i = 1; i < tn; i++) {
        int k = order[i], j = i;
        while (j && sv[order[j - 1]] < sv[k]) order[j] = order[j - 1], j--;
        order[j] = k;
    }
    for (int j = 0; j < tn; j++) {
        const int o = order[j];
        s[j] = sv[o];
        if (!tr) {
            for (int i = 0; i < m; i++) u[(size_t)i * tn + j] = col[(size_t)o * tm + i];
            for (int i = 0; i < n; i++) vt[(size_t)j * n + i] = v[(size_t)i * tn + o];
        } else {
            for (int i = 0; i < m; i++) u[(size_t)i * tn + j] = v[(size_t)i * tn + o];
            for (int i = 0; i < n; i++) vt[(size_t)j * n + i] = col[(size_t)o * tm + i];
        }
    }
    pg_release(pg_tmp(), mk_);
}
/* full column rank: (a^T a) x = a^T by Cholesky, far cheaper than the decomposition; 0 when it declines */
static int pinv_normal(int m, int n, const double *a, double *out) {
    double *g = pg_tzalloc((size_t)n * n, sizeof(double)), *l = pg_tmalloc((size_t)n * n * sizeof(double));
    for (int k = 0; k < m; k++) {
        const double *r = a + (size_t)k * n;
        for (int i = 0; i < n; i++) {
            const double x = r[i];
            double *gi = g + (size_t)i * n;
            for (int j = 0; j <= i; j++) gi[j] += x * r[j];
        }
    }
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) g[(size_t)i * n + j] = g[(size_t)j * n + i];
    if (pg_cholesky(n, g, l)) return 0;
    double lo = INFINITY, hi = 0;
    for (int i = 0; i < n; i++) { const double d = l[(size_t)i * n + i]; lo = d < lo ? d : lo; hi = d > hi ? d : hi; }
    if (!(lo > 1e-3 * hi)) return 0;
    /* forward then back substitution on the rows of a^T */
    for (int i = 0; i < n; i++) for (int k = 0; k < m; k++) out[(size_t)i * m + k] = a[(size_t)k * n + i];
    for (int i = 0; i < n; i++) {
        double *oi = out + (size_t)i * m;
        for (int j = 0; j < i; j++) {
            const double f = l[(size_t)i * n + j], *oj = out + (size_t)j * m;
            for (int k = 0; k < m; k++) oi[k] -= f * oj[k];
        }
        const double d = 1 / l[(size_t)i * n + i];
        for (int k = 0; k < m; k++) oi[k] *= d;
    }
    for (int i = n - 1; i >= 0; i--) {
        double *oi = out + (size_t)i * m;
        for (int j = i + 1; j < n; j++) {
            const double f = l[(size_t)j * n + i], *oj = out + (size_t)j * m;
            for (int k = 0; k < m; k++) oi[k] -= f * oj[k];
        }
        const double d = 1 / l[(size_t)i * n + i];
        for (int k = 0; k < m; k++) oi[k] *= d;
    }
    return 1;
}
void pg_pinv(int m, int n, const double *a, double *out) {
    const size_t mk_ = pg_mark(pg_tmp());
    if (m >= n && pinv_normal(m, n, a, out)) { pg_release(pg_tmp(), mk_); return; }
    const int k = m < n ? m : n;
    double *u = pg_tmalloc((size_t)m * k * sizeof(double)), *s = pg_tmalloc((size_t)k * sizeof(double));
    double *vt = pg_tmalloc((size_t)k * n * sizeof(double));
    pg_svd(m, n, a, u, s, vt);
    const double cut = 1e-15 * (k ? s[0] : 0);
    memset(out, 0, (size_t)n * m * sizeof(double));
    for (int r = 0; r < k; r++) {
        if (s[r] <= cut) continue;
        for (int i = 0; i < n; i++) {
            const double x = vt[(size_t)r * n + i] / s[r];
            for (int j = 0; j < m; j++) out[(size_t)i * m + j] += x * u[(size_t)j * k + r];
        }
    }
    pg_release(pg_tmp(), mk_);
}
int pg_rank(int m, int n, const double *a, double tol) {
    const size_t mk_ = pg_mark(pg_tmp());
    const int k = m < n ? m : n;
    double *u = pg_tmalloc((size_t)m * k * sizeof(double)), *s = pg_tmalloc((size_t)k * sizeof(double));
    double *vt = pg_tmalloc((size_t)k * n * sizeof(double));
    pg_svd(m, n, a, u, s, vt);
    int r = 0;
    for (int i = 0; i < k; i++) r += s[i] > tol;
    pg_release(pg_tmp(), mk_);
    return r;
}
int pg_cholesky(int n, const double *a, double *l) {
    memset(l, 0, (size_t)n * n * sizeof(double));
    for (int j = 0; j < n; j++) {
        double d = a[j * n + j];
        for (int k = 0; k < j; k++) d -= l[j * n + k] * l[j * n + k];
        if (d <= 0) return -1;
        l[j * n + j] = sqrt(d);
        for (int i = j + 1; i < n; i++) {
            double s = a[i * n + j];
            for (int k = 0; k < j; k++) s -= l[i * n + k] * l[j * n + k];
            l[i * n + j] = s / l[j * n + j];
        }
    }
    return 0;
}
int pg_solve(int n, int nrhs, const double *a, const double *b, double *x) {
    const size_t mk_ = pg_mark(pg_tmp());
    double *m = pg_tmalloc((size_t)n * n * sizeof(double));
    memcpy(m, a, (size_t)n * n * sizeof(double));
    memcpy(x, b, (size_t)n * nrhs * sizeof(double));
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (fabs(m[(size_t)r * n + c]) > fabs(m[(size_t)p * n + c])) p = r;
        if (fabs(m[(size_t)p * n + c]) < 1e-300) { pg_release(pg_tmp(), mk_); return -1; }
        if (p != c) {
            for (int j = 0; j < n; j++) { double t = m[(size_t)c * n + j]; m[(size_t)c * n + j] = m[(size_t)p * n + j]; m[(size_t)p * n + j] = t; }
            for (int j = 0; j < nrhs; j++) { double t = x[(size_t)c * nrhs + j]; x[(size_t)c * nrhs + j] = x[(size_t)p * nrhs + j]; x[(size_t)p * nrhs + j] = t; }
        }
        for (int r = c + 1; r < n; r++) {
            const double f = m[(size_t)r * n + c] / m[(size_t)c * n + c];
            if (f == 0) continue;
            for (int j = c; j < n; j++) m[(size_t)r * n + j] -= f * m[(size_t)c * n + j];
            for (int j = 0; j < nrhs; j++) x[(size_t)r * nrhs + j] -= f * x[(size_t)c * nrhs + j];
        }
    }
    for (int c = n - 1; c >= 0; c--)
        for (int j = 0; j < nrhs; j++) {
            double s = x[(size_t)c * nrhs + j];
            for (int k = c + 1; k < n; k++) s -= m[(size_t)c * n + k] * x[(size_t)k * nrhs + j];
            x[(size_t)c * nrhs + j] = s / m[(size_t)c * n + c];
        }
    pg_release(pg_tmp(), mk_);
    return 0;
}
