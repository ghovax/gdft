#include "priv.h"

/* Hessenberg reduction + Francis QR (EISPACK elmhes/hqr2) for small real non-symmetric matrices (n <= 32).
 * Returns 0 on convergence, writing eigenvalues (wr, wi) and right eigenvectors in columns of z[n*n]. */
static int eom_hqr2(int n, double *a, double *wr, double *wi, double *z) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            z[i * n + j] = (i == j) ? 1.0 : 0.0;
    /* Reduce a to upper Hessenberg form, accumulating transformations in z */
    for (int m = 1; m < n - 1; m++) {
        double x = 0.0;
        int i_piv = m;
        for (int j = m; j < n; j++) {
            if (fabs(a[j * n + (m - 1)]) > fabs(x)) {
                x = a[j * n + (m - 1)];
                i_piv = j;
            }
        }
        if (i_piv != m) {
            for (int j = m - 1; j < n; j++) {
                double t = a[i_piv * n + j];
                a[i_piv * n + j] = a[m * n + j];
                a[m * n + j] = t;
            }
            for (int j = 0; j < n; j++) {
                double t = a[j * n + i_piv];
                a[j * n + i_piv] = a[j * n + m];
                a[j * n + m] = t;
                t = z[j * n + i_piv];
                z[j * n + i_piv] = z[j * n + m];
                z[j * n + m] = t;
            }
        }
        if (x != 0.0) {
            for (int i = m + 1; i < n; i++) {
                double y = a[i * n + (m - 1)];
                if (y != 0.0) {
                    y /= x;
                    a[i * n + (m - 1)] = y;
                    for (int j = m; j < n; j++)
                        a[i * n + j] -= y * a[m * n + j];
                    for (int j = 0; j < n; j++)
                        a[j * n + m] += y * a[j * n + i];
                    for (int j = 0; j < n; j++)
                        z[j * n + m] += y * z[j * n + i];
                }
            }
        }
    }
    double norm = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = (i > 0 ? i - 1 : 0); j < n; j++)
            norm += fabs(a[i * n + j]);
    int nn = n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int its = 0;
        int l;
        do {
            for (l = nn; l >= 1; l--) {
                double s = fabs(a[(l - 1) * n + (l - 1)]) + fabs(a[l * n + l]);
                if (s == 0.0)
                    s = norm;
                if (fabs(a[l * n + (l - 1)]) <= 1e-13 * s) {
                    a[l * n + (l - 1)] = 0.0;
                    break;
                }
            }
            double x = a[nn * n + nn];
            if (l == nn) {
                wr[nn] = a[nn * n + nn] = x + t;
                wi[nn] = 0.0;
                nn--;
            } else {
                double y = a[(nn - 1) * n + (nn - 1)];
                double w = a[nn * n + (nn - 1)] * a[(nn - 1) * n + nn];
                if (l == nn - 1) {
                    double p = 0.5 * (y - x);
                    double q = p * p + w;
                    double zz = sqrt(fabs(q));
                    x += t;
                    a[nn * n + nn] = x;
                    a[(nn - 1) * n + (nn - 1)] = y + t;
                    if (q >= 0.0) {
                        zz = p + (p >= 0.0 ? zz : -zz);
                        wr[nn - 1] = wr[nn] = x + zz;
                        if (zz != 0.0)
                            wr[nn] = x - w / zz;
                        wi[nn - 1] = wi[nn] = 0.0;
                        x = a[nn * n + (nn - 1)];
                        double s = fabs(x) + fabs(zz);
                        p = x / s;
                        q = zz / s;
                        double r = sqrt(p * p + q * q);
                        p /= r;
                        q /= r;
                        for (int j = nn - 1; j < n; j++) {
                            zz = a[(nn - 1) * n + j];
                            a[(nn - 1) * n + j] = q * zz + p * a[nn * n + j];
                            a[nn * n + j] = q * a[nn * n + j] - p * zz;
                        }
                        for (int i = 0; i <= nn; i++) {
                            zz = a[i * n + (nn - 1)];
                            a[i * n + (nn - 1)] = q * zz + p * a[i * n + nn];
                            a[i * n + nn] = q * a[i * n + nn] - p * zz;
                        }
                        for (int i = 0; i < n; i++) {
                            zz = z[i * n + (nn - 1)];
                            z[i * n + (nn - 1)] = q * zz + p * z[i * n + nn];
                            z[i * n + nn] = q * z[i * n + nn] - p * zz;
                        }
                    } else {
                        wr[nn - 1] = wr[nn] = x + p;
                        wi[nn - 1] = zz;
                        wi[nn] = -zz;
                    }
                    nn -= 2;
                } else {
                    if (its == 60)
                        return -1;
                    if (its == 10 || its == 20) {
                        t += x;
                        for (int i = 0; i <= nn; i++)
                            a[i * n + i] -= x;
                        double s = fabs(a[nn * n + (nn - 1)]) + fabs(a[(nn - 1) * n + (nn - 2)]);
                        y = x = 0.75 * s;
                        w = -0.4375 * s * s;
                    }
                    its++;
                    int m;
                    double p = 0.0, q = 0.0, r = 0.0;
                    for (m = nn - 2; m >= l; m--) {
                        double zz = a[m * n + m];
                        r = x - zz;
                        double s = y - zz;
                        p = (r * s - w) / a[(m + 1) * n + m] + a[m * n + (m + 1)];
                        q = a[(m + 1) * n + (m + 1)] - zz - r - s;
                        r = a[(m + 2) * n + (m + 1)];
                        s = fabs(p) + fabs(q) + fabs(r);
                        p /= s;
                        q /= s;
                        r /= s;
                        if (m == l)
                            break;
                        double u = fabs(a[m * n + (m - 1)]) * (fabs(q) + fabs(r));
                        double v = fabs(p) * (fabs(a[(m - 1) * n + (m - 1)]) + fabs(zz) + fabs(a[(m + 1) * n + (m + 1)]));
                        if (u <= 1e-13 * v)
                            break;
                    }
                    for (int i = m + 2; i <= nn; i++) {
                        a[i * n + (i - 2)] = 0.0;
                        if (i != m + 2)
                            a[i * n + (i - 3)] = 0.0;
                    }
                    for (int k = m; k < nn; k++) {
                        int notlast = (k != nn - 1);
                        if (k != m) {
                            p = a[k * n + (k - 1)];
                            q = a[(k + 1) * n + (k - 1)];
                            r = notlast ? a[(k + 2) * n + (k - 1)] : 0.0;
                            x = fabs(p) + fabs(q) + fabs(r);
                            if (x == 0.0)
                                continue;
                            p /= x;
                            q /= x;
                            r /= x;
                        }
                        double s = sqrt(p * p + q * q + r * r);
                        if (p < 0.0)
                            s = -s;
                        if (k != m)
                            a[k * n + (k - 1)] = -s * x;
                        else if (l != m)
                            a[k * n + (k - 1)] = -a[k * n + (k - 1)];
                        p += s;
                        x = p / s;
                        y = q / s;
                        double zz = r / s;
                        q /= p;
                        r /= p;
                        for (int j = k; j < n; j++) {
                            p = a[k * n + j] + q * a[(k + 1) * n + j];
                            if (notlast) {
                                p += r * a[(k + 2) * n + j];
                                a[(k + 2) * n + j] -= p * zz;
                            }
                            a[(k + 1) * n + j] -= p * y;
                            a[k * n + j] -= p * x;
                        }
                        int mmin = (nn < k + 3) ? nn : (k + 3);
                        for (int i = 0; i <= mmin; i++) {
                            p = x * a[i * n + k] + y * a[i * n + (k + 1)];
                            if (notlast) {
                                p += zz * a[i * n + (k + 2)];
                                a[i * n + (k + 2)] -= p * r;
                            }
                            a[i * n + (k + 1)] -= p * q;
                            a[i * n + k] -= p;
                        }
                        for (int i = 0; i < n; i++) {
                            p = x * z[i * n + k] + y * z[i * n + (k + 1)];
                            if (notlast) {
                                p += zz * z[i * n + (k + 2)];
                                z[i * n + (k + 2)] -= p * r;
                            }
                            z[i * n + (k + 1)] -= p * q;
                            z[i * n + k] -= p;
                        }
                    }
                }
            }
        } while (l + 1 < nn);
    }
    /* Backsubstitute on real Schur form to get right eigenvectors for real eigenvalues */
    if (norm == 0.0)
        return 0;
    for (int en = n - 1; en >= 0; en--) {
        double p = wr[en], q = wi[en];
        if (q == 0.0) {
            int l = en;
            a[en * n + en] = 1.0;
            for (int i = en - 1; i >= 0; i--) {
                double w = a[i * n + i] - p;
                double r = 0.0;
                for (int j = l; j <= en; j++)
                    r += a[i * n + j] * a[j * n + en];
                if (wi[i] < 0.0) {
                    l = i;
                } else {
                    l = i;
                    if (wi[i] == 0.0) {
                        double t2 = (w != 0.0) ? w : (1e-13 * norm);
                        a[i * n + en] = -r / t2;
                    } else {
                        double x = a[i * n + (i + 1)];
                        double y = a[(i + 1) * n + i];
                        double t2 = (x * 0.0 - r * (wr[i] - p)); /* real RHS only */
                        double r2 = 0.0;
                        for (int j = i + 1; j <= en; j++)
                            r2 += a[(i + 1) * n + j] * a[j * n + en];
                        double t3 = (x * r2 - r * (wr[i] - p));
                        (void)t2;
                        double denom = w * (wr[i] - p) - x * y;
                        a[i * n + en] = (fabs(denom) > 1e-14 * norm) ? t3 / denom : 0.0;
                    }
                }
            }
        }
    }
    /* Multiply by Schur vectors z */
    double *tmp = malloc((size_t)n * sizeof(double));
    if (!tmp)
        return -1;
    for (int j = 0; j < n; j++) {
        if (wi[j] != 0.0)
            continue;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k <= j; k++)
                s += z[i * n + k] * a[k * n + j];
            tmp[i] = s;
        }
        double nrm = 0.0;
        for (int i = 0; i < n; i++)
            nrm += tmp[i] * tmp[i];
        nrm = nrm > 0.0 ? sqrt(nrm) : 1.0;
        for (int i = 0; i < n; i++)
            z[i * n + j] = tmp[i] / nrm;
    }
    free(tmp);
    return 0;
}

/* Exact EOM-CCSD (Hbar - E_CC) * R matrix-vector product (analytic linearization of CCSD residual). */
static void eom_sigma(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t m, const double *restrict eps, int64_t core,
    const double *restrict eri, const double *restrict e_oovv_cd, const double *restrict e_ooov,
    const double *restrict e_vvvo, const double *restrict e_ovov_j, const double *restrict e_ovov_k,
    const double *restrict t1, const double *restrict t2, const double *restrict tau,
    const double *restrict foo, const double *restrict fvv, const double *restrict fov, const double *restrict loo,
    const double *restrict lvv, const double *restrict woo, const double *restrict wvv, const double *restrict wvoov,
    const double *restrict wvovo, const double *restrict r1, const double *restrict r2, double *restrict s1,
    double *restrict s2, double *restrict dtau, double *restrict dtau_t, double *restrict dfoo, double *restrict dfvv,
    double *restrict dfov, double *restrict dloo, double *restrict dlvv, double *restrict dwoo, double *restrict dwvv,
    double *restrict dwvoov, double *restrict dwvovo) {
#define ERI(p, q, r, s) eri[(((int64_t)(p) * m + (q)) * m + (r)) * m + (s)]
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
    const gdft_mark smark = gdft_arena_mark();
    double *e_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_v4 = gdft_take((size_t)(v2 * v2) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    const double tv = r2[idx] + r1[i * v + a] * t1[j * v + b] + t1[i * v + a] * r1[j * v + b];
                    dtau[idx] = tv;
                    dtau_t[((a * v + b) * o + i) * o + j] = tv;
                }
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * r1[l * v + d];
            dfov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * dtau[((i * o + l) * v + c) * v + d];
            dfoo[k * o + i] = s;
            double sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0 * ERI(l, o + c, k, i) - ERI(k, o + c, l, i)) * r1[l * v + c];
            dloo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * dtau[((k * o + l) * v + a) * v + d];
            dfvv[a * v + c] = s;
            double sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0 * ERI(k, o + d, o + a, o + c) - ERI(k, o + c, o + a, o + d)) * r1[k * v + d];
            dlvv[a * v + c] = sl;
        }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, r1, v, 0.0, tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * o2 >= 4096)
    for (int64_t k = 0; k < o; k++) {
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    dwoo[((k * o + l) * o + i) * o + j] = tmp_o4[((k * o + i) * o + l) * o + j]
                        + tmp_o4[((l * o + j) * o + k) * o + i];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, dtau, v2, 1.0, dwoo, o2);

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2 * v, v, o, 1.0, e_vvvo, o, r1, v, 0.0, tmp_v4, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && v2 * v2 >= 4096)
    for (int64_t a = 0; a < v; a++) {
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++)
                    dwvv[((a * v + b) * v + c) * v + d] = -(tmp_v4[((a * v + c) * v + d) * v + b]
                        + tmp_v4[((b * v + d) * v + c) * v + a]);
    }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
    for (int64_t i = 0; i < o; i++) {
        for (int64_t a = 0; a < v; a++) {
            const int64_t row = (i * v + a) * ov;
            for (int64_t l = 0; l < o; l++) {
                const double tla = t1[l * v + a], rla = r1[l * v + a];
                for (int64_t d = 0; d < v; d++) {
                    const double r_ilda = r2[((i * o + l) * v + d) * v + a];
                    const double r_ilad = r2[((i * o + l) * v + a) * v + d];
                    const double dr1 = r1[i * v + d] * tla + t1[i * v + d] * rla;
                    const double t3 = 0.5 * r_ilda + dr1;
                    e_a1[row + l * v + d] = r_ilad - t3;
                    e_a2[row + l * v + d] = r_ilad;
                    e_a3[row + l * v + d] = t3;
                }
            }
        }
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, e_ovov_j, ov, 0.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, e_a2, ov, e_ovov_k, ov, 1.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, e_a3, ov, e_ovov_k, ov, 0.0, e_s2, ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
    for (int64_t a = 0; a < v; a++) {
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++) {
                    double d1 = e_s1[(i * v + a) * ov + k * v + c];
                    double d2 = e_s2[(i * v + a) * ov + k * v + c];
                    for (int64_t d = 0; d < v; d++) {
                        d1 += ERI(k, o + c, o + a, o + d) * r1[i * v + d];
                        d2 += ERI(k, o + d, o + a, o + c) * r1[i * v + d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        d1 -= ERI(k, o + c, l, i) * r1[l * v + a];
                        d2 -= ERI(l, o + c, k, i) * r1[l * v + a];
                    }
                    dwvoov[((a * o + k) * o + i) * v + c] = d1;
                    dwvovo[((a * o + k) * v + c) * o + i] = d2;
                }
    }
    /* s1 */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            double r = (double)(eps[core + o + a] - eps[core + i]) * r1[i * v + a];
            for (int64_t c = 0; c < v; c++)
                r += dfvv[a * v + c] * t1[i * v + c] + fvv[a * v + c] * r1[i * v + c];
            for (int64_t k = 0; k < o; k++)
                r -= dfoo[k * o + i] * t1[k * v + a] + foo[k * o + i] * r1[k * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const double tv = 2.0 * t2[((k * o + i) * v + c) * v + a] - t2[((i * o + k) * v + c) * v + a]
                        + t1[i * v + c] * t1[k * v + a];
                    const double rv = 2.0 * r2[((k * o + i) * v + c) * v + a] - r2[((i * o + k) * v + c) * v + a]
                        + r1[i * v + c] * t1[k * v + a] + t1[i * v + c] * r1[k * v + a];
                    r += dfov[k * v + c] * tv + fov[k * v + c] * rv;
                    r += (2.0 * ERI(k, o + c, o + a, i) - ERI(k, i, o + a, o + c)) * r1[k * v + c];
                }
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        const double e_kdac = ERI(k, o + d, o + a, o + c);
                        const double e_kcad = ERI(k, o + c, o + a, o + d);
                        const double rv = r2[((i * o + k) * v + c) * v + d]
                            + r1[k * v + d] * t1[i * v + c] + t1[k * v + d] * r1[i * v + c];
                        r += (2.0 * e_kdac - e_kcad) * rv;
                    }
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++) {
                        const double e_lcki = ERI(l, o + c, k, i);
                        const double e_kcli = ERI(k, o + c, l, i);
                        const double rv = r2[((k * o + l) * v + a) * v + c]
                            + r1[l * v + c] * t1[k * v + a] + t1[l * v + c] * r1[k * v + a];
                        r -= (2.0 * e_lcki - e_kcli) * rv;
                    }
            s1[i * v + a] = r;
        }
    /* s2 */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, dtau, v2, 0.0, s2, v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, dwoo, o2, tau, v2, 1.0, s2, v2);
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *vvtau = gdft_take((size_t)(v2 * o2) * sizeof(double));
        double *tau_t = gdft_take((size_t)(v2 * o2) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        tau_t[((a * v + b) * o + i) * o + j] = tau[((i * o + j) * v + a) * v + b];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0, wvv, v2, dtau_t, o2, 0.0, vvtau, o2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0, dwvv, v2, tau_t, o2, 1.0, vvtau, o2);
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        s2[((i * o + j) * v + a) * v + b] += vvtau[((a * v + b) * o + i) * o + j];
        gdft_arena_free(tmark);
    }
    /* W * R2 + dW * T2 via BLAS-3 sgemm(ov, ov, ov) */
    {
        const gdft_mark wmark = gdft_arena_mark();
        double *r_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *r_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t k = 0; k < o; k++) {
            for (int64_t c = 0; c < v; c++) {
                const int64_t row = (k * v + c) * ov;
                for (int64_t j = 0; j < o; j++)
                    for (int64_t b = 0; b < v; b++) {
                        r_kcjb[row + j * v + b] = r2[((k * o + j) * v + c) * v + b];
                        r_kcbj[row + j * v + b] = r2[((k * o + j) * v + b) * v + c];
                        t_kcjb[row + j * v + b] = t2[((k * o + j) * v + c) * v + b];
                        t_kcbj[row + j * v + b] = t2[((k * o + j) * v + b) * v + c];
                    }
            }
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t a = 0; a < v; a++) {
                const int64_t row = (i * v + a) * ov;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        const double va = wvoov[((a * o + k) * o + i) * v + c];
                        const double wa = wvovo[((a * o + k) * v + c) * o + i];
                        e_a1[row + k * v + c] = 2.0 * va - wa;
                        e_a2[row + k * v + c] = va;
                        e_a3[row + k * v + c] = wa;
                    }
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, r_kcjb, ov, 0.0, e_s1, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, e_a2, ov, r_kcbj, ov, 1.0, e_s1, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, r_kcbj, ov, 0.0, e_s2, ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t a = 0; a < v; a++) {
                const int64_t row = (i * v + a) * ov;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        const double dva = dwvoov[((a * o + k) * o + i) * v + c];
                        const double dwa = dwvovo[((a * o + k) * v + c) * o + i];
                        e_a1[row + k * v + c] = 2.0 * dva - dwa;
                        e_a2[row + k * v + c] = dva;
                        e_a3[row + k * v + c] = dwa;
                    }
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, t_kcjb, ov, 1.0, e_s1, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, e_a2, ov, t_kcbj, ov, 1.0, e_s1, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, t_kcbj, ov, 1.0, e_s2, ov);
        gdft_arena_free(wmark);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * v2 >= 4096)
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    double r = s2[idx] + (double)(eps[core + o + a] + eps[core + o + b] - eps[core + i] - eps[core + j]) * r2[idx];
                    for (int64_t c = 0; c < v; c++) {
                        double abic = ERI(o + a, o + c, i, o + b);
                        double bajc = ERI(o + b, o + c, j, o + a);
                        double dabic = 0.0, dbajc = 0.0;
                        for (int64_t k = 0; k < o; k++) {
                            abic -= ERI(k, i, o + b, o + c) * t1[k * v + a];
                            bajc -= ERI(k, j, o + a, o + c) * t1[k * v + b];
                            dabic -= ERI(k, i, o + b, o + c) * r1[k * v + a];
                            dbajc -= ERI(k, j, o + a, o + c) * r1[k * v + b];
                        }
                        r += abic * r1[j * v + c] + dabic * t1[j * v + c] + bajc * r1[i * v + c] + dbajc * t1[i * v + c];
                        r += dlvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[a * v + c] * r2[((i * o + j) * v + c) * v + b];
                        r += dlvv[b * v + c] * t2[((j * o + i) * v + c) * v + a] + lvv[b * v + c] * r2[((j * o + i) * v + c) * v + a];
                    }
                    for (int64_t k = 0; k < o; k++) {
                        double akij = ERI(k, i, o + a, j);
                        double bkji = ERI(k, j, o + b, i);
                        double dakij = 0.0, dbkji = 0.0;
                        for (int64_t c = 0; c < v; c++) {
                            akij += ERI(k, o + c, o + a, i) * t1[j * v + c];
                            bkji += ERI(k, o + c, o + b, j) * t1[i * v + c];
                            dakij += ERI(k, o + c, o + a, i) * r1[j * v + c];
                            dbkji += ERI(k, o + c, o + b, j) * r1[i * v + c];
                        }
                        r -= akij * r1[k * v + b] + dakij * t1[k * v + b] + bkji * r1[k * v + a] + dbkji * t1[k * v + a];
                        r -= dloo[k * o + i] * t2[((k * o + j) * v + a) * v + b] + loo[k * o + i] * r2[((k * o + j) * v + a) * v + b];
                        r -= dloo[k * o + j] * t2[((k * o + i) * v + b) * v + a] + loo[k * o + j] * r2[((k * o + i) * v + b) * v + a];
                    }
                    r += e_s1[(i * v + a) * ov + j * v + b] + e_s1[(j * v + b) * ov + i * v + a]
                        - e_s2[(i * v + b) * ov + j * v + a] - e_s2[(j * v + a) * ov + i * v + b];
                    s2[idx] = r;
                }
    }
    gdft_arena_free(smark);
#undef ERI
}

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    (void)is_sacci;
    double ec = 0.0;
    /* EOM MaxCyc/Convergence cap the reused ground-state solve; 0 keeps the CC defaults, not the CC job caps */
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const double tol = job->eom_conv > 0.0 ? job->eom_conv : CC_TOL;
    double *t1 = NULL, *t2 = NULL, *eri = NULL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec, &t1, &t2, &eri) != 0)
        return -1;
    res->e_corr = ec;
    res->energy += ec;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = w->nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return free(t1), free(t2), free(eri), 0;
    const int64_t nov = o * v, o2 = o * o, v2 = v * v, namp = nov + o2 * v2;
    const int nst = job->nstates > 0 ? (job->nstates < (int)nov ? job->nstates : (int)nov) : (3 < (int)nov ? 3 : (int)nov);

    /* Precompute converged ground-state intermediates for eom_sigma in gdft_arena */
    const gdft_mark emark = gdft_arena_mark();
    double *tau = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double)), *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *loo = gdft_take((size_t)o2 * sizeof(double)), *lvv = gdft_take((size_t)v2 * sizeof(double));
    double *fov = gdft_take((size_t)nov * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double)), *wvv = gdft_take((size_t)(v2 * v2) * sizeof(double));
    double *wvoov = gdft_take((size_t)(o2 * v2) * sizeof(double)), *wvovo = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *dtau = gdft_take((size_t)(o2 * v2) * sizeof(double)), *dtau_t = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *dfoo = gdft_take((size_t)o2 * sizeof(double)), *dfvv = gdft_take((size_t)v2 * sizeof(double));
    double *dloo = gdft_take((size_t)o2 * sizeof(double)), *dlvv = gdft_take((size_t)v2 * sizeof(double));
    double *dfov = gdft_take((size_t)nov * sizeof(double));
    double *dwoo = gdft_take((size_t)(o2 * o2) * sizeof(double)), *dwvv = gdft_take((size_t)(v2 * v2) * sizeof(double));
    double *dwvoov = gdft_take((size_t)(o2 * v2) * sizeof(double)), *dwvovo = gdft_take((size_t)(o2 * v2) * sizeof(double));
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * o * v) * sizeof(double));
    double *e_vvvo = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_ovov_j = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)(nov * nov) * sizeof(double));
    if (!tau || !foo || !fvv || !loo || !lvv || !fov || !woo || !wvv || !wvoov || !wvovo
        || !dtau || !dtau_t || !dfoo || !dfvv || !dloo || !dlvv || !dfov || !dwoo || !dwvv || !dwvoov || !dwvovo
        || !e_oovv_cd || !e_ooov || !e_vvvo || !e_ovov_j || !e_ovov_k) {
        gdft_arena_free(emark);
        free(t1), free(t2), free(eri);
        return -1;
    }
#define ERI(p, q, r, s) eri[(((int64_t)(p) * m + (q)) * m + (r)) * m + (s)]
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    tau[((i * o + j) * v + a) * v + b] = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * t1[l * v + d];
            fov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((i * o + l) * v + c) * v + d];
            foo[k * o + i] = s;
            double sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0 * ERI(l, o + c, k, i) - ERI(k, o + c, l, i)) * t1[l * v + c];
            loo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((k * o + l) * v + a) * v + d];
            fvv[a * v + c] = s;
            double sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0 * ERI(k, o + d, o + a, o + c) - ERI(k, o + c, o + a, o + d)) * t1[k * v + d];
            lvv[a * v + c] = sl;
        }
#pragma omp parallel num_threads(nth) if (nth > 1 && (o2 * v2 >= 4096 || o2 * o * v >= 4096 || v2 * v * o >= 4096))
    {
#pragma omp for collapse(2) schedule(static) nowait
        for (int64_t k = 0; k < o; k++) {
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        const double val = ERI(k, o + c, l, o + d);
                        e_oovv_cd[(k * o + l) * v2 + c * v + d] = val;
                        e_ovov_j[(k * v + c) * nov + l * v + d] = val;
                        e_ovov_k[(k * v + d) * nov + l * v + c] = val;
                    }
        }
#pragma omp for collapse(2) schedule(static) nowait
        for (int64_t k = 0; k < o; k++) {
            for (int64_t i = 0; i < o; i++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        e_ooov[((k * o + i) * o + l) * v + c] = ERI(l, o + c, k, i);
        }
#pragma omp for collapse(2) schedule(static) nowait
        for (int64_t a = 0; a < v; a++) {
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t k = 0; k < o; k++)
                        e_vvvo[((a * v + c) * v + d) * o + k] = ERI(k, o + d, o + a, o + c);
        }
    }
    {
        const gdft_mark gmark = gdft_arena_mark();
        double *g_a1 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_a2 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_a3 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_s1 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_s2 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *tmp_v4 = gdft_take((size_t)(v2 * v2) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * o2 >= 4096)
        for (int64_t k = 0; k < o; k++) {
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        woo[((k * o + l) * o + i) * o + j] = ERI(k, i, l, j)
                            + tmp_o4[((k * o + i) * o + l) * o + j] + tmp_o4[((l * o + j) * o + k) * o + i];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 1.0, woo, o2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2 * v, v, o, 1.0, e_vvvo, o, t1, v, 0.0, tmp_v4, v);
#pragma omp parallel num_threads(nth) if (nth > 1 && (v2 * v2 >= 4096 || nov * nov >= 4096))
        {
#pragma omp for collapse(2) schedule(static) nowait
            for (int64_t a = 0; a < v; a++) {
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++)
                            wvv[((a * v + b) * v + c) * v + d] = ERI(o + a, o + c, o + b, o + d)
                                - tmp_v4[((a * v + c) * v + d) * v + b] - tmp_v4[((b * v + d) * v + c) * v + a];
            }
#pragma omp for collapse(2) schedule(static) nowait
            for (int64_t i = 0; i < o; i++) {
                for (int64_t a = 0; a < v; a++) {
                    const int64_t row = (i * v + a) * nov;
                    for (int64_t l = 0; l < o; l++) {
                        const double tla = t1[l * v + a];
                        for (int64_t d = 0; d < v; d++) {
                            const double t_ilda = t2[((i * o + l) * v + d) * v + a];
                            const double t_ilad = t2[((i * o + l) * v + a) * v + d];
                            const double t3 = 0.5 * t_ilda + t1[i * v + d] * tla;
                            g_a1[row + l * v + d] = t_ilad - t3;
                            g_a2[row + l * v + d] = t_ilad;
                            g_a3[row + l * v + d] = t3;
                        }
                    }
                }
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, 1.0, g_a1, nov, e_ovov_j, nov, 0.0, g_s1, nov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, -0.5, g_a2, nov, e_ovov_k, nov, 1.0, g_s1, nov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, -1.0, g_a3, nov, e_ovov_k, nov, 0.0, g_s2, nov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && nov * nov >= 4096)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t c = 0; c < v; c++) {
                        double s1 = ERI(k, o + c, o + a, i) + g_s1[(i * v + a) * nov + k * v + c];
                        double s2 = ERI(k, i, o + a, o + c) + g_s2[(i * v + a) * nov + k * v + c];
                        for (int64_t d = 0; d < v; d++) {
                            s1 += ERI(k, o + c, o + a, o + d) * t1[i * v + d];
                            s2 += ERI(k, o + d, o + a, o + c) * t1[i * v + d];
                        }
                        for (int64_t l = 0; l < o; l++) {
                            s1 -= ERI(k, o + c, l, i) * t1[l * v + a];
                            s2 -= ERI(l, o + c, k, i) * t1[l * v + a];
                        }
                        wvoov[((a * o + k) * o + i) * v + c] = s1;
                        wvovo[((a * o + k) * v + c) * o + i] = s2;
                    }
        }
        gdft_arena_free(gmark);
    }

    /* Seed subspace with CIS eigenvectors */
    enum { EOM_MSUB = 48,
        EOM_MAXDAV = 60 };
    const int max_sub = (int)namp < EOM_MSUB ? (int)namp : EOM_MSUB;
    int k0 = nst + 4;
    if (k0 > (int)nov)
        k0 = (int)nov;
    if (k0 > max_sub)
        k0 = max_sub;
    double *cis_h = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *cis_e = gdft_take((size_t)nov * sizeof(double));
    double *diag = gdft_take((size_t)namp * sizeof(double));
    double *B = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(double));
    double *S = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(double));
    double *res_v = gdft_take((size_t)namp * sizeof(double));
    double *Bnew = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(double));
    if (!cis_h || !cis_e || !diag || !B || !S || !res_v || !Bnew) {
        gdft_arena_free(emark);
        free(t1), free(t2), free(eri);
        return -1;
    }
    memset(B, 0, (size_t)(EOM_MSUB * namp) * sizeof(double));
    memset(S, 0, (size_t)(EOM_MSUB * namp) * sizeof(double));
    for (int64_t ia = 0; ia < nov; ia++) {
        const int64_t i = ia / v, a = ia % v;
        diag[ia] = (double)(w->eps[core + o + a] - w->eps[core + i]);
        for (int64_t jb = 0; jb < nov; jb++) {
            const int64_t j = jb / v, b = jb % v;
            double val = (ia == jb) ? diag[ia] : 0.0;
            val += 2.0 * ERI(i, o + a, j, o + b) - ERI(i, j, o + a, o + b);
            cis_h[ia * nov + jb] = val;
        }
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    diag[nov + ((i * o + j) * v + a) * v + b]
                        = (double)(w->eps[core + o + a] + w->eps[core + o + b] - w->eps[core + i] - w->eps[core + j]);
#undef ERI
    gdft_eigh(job->bl, nov, cis_h, cis_e);
    for (int s = 0; s < k0; s++)
        memcpy(B + (size_t)s * (size_t)namp, cis_h + (size_t)s * (size_t)nov, (size_t)nov * sizeof(double));
    /* cis_h/cis_e stay in arena until emark free */

    int n_cur = k0, n_done = 0, best_take = 0;
    double out_e[EOM_MSUB] = { 0 };
    for (int dav = 0; dav < EOM_MAXDAV; dav++) {
        for (int j = n_done; j < n_cur; j++) {
            const double *bj = B + (size_t)j * (size_t)namp;
            double *sj = S + (size_t)j * (size_t)namp;
            eom_sigma(bl, nth, o, v, m, w->eps, core, eri, e_oovv_cd, e_ooov, e_vvvo, e_ovov_j, e_ovov_k, t1, t2, tau, foo, fvv, fov, loo, lvv, woo, wvv, wvoov, wvovo,
                bj, bj + nov, sj, sj + nov, dtau, dtau_t, dfoo, dfvv, dfov, dloo, dlvv, dwoo, dwvv, dwvoov, dwvovo);
        }
        n_done = n_cur;
        double hsub[EOM_MSUB * EOM_MSUB], wr[EOM_MSUB], wi[EOM_MSUB], vr[EOM_MSUB * EOM_MSUB];
        for (int i = 0; i < n_cur; i++)
            for (int j = 0; j < n_cur; j++) {
                double d = 0.0;
                const double *bi = B + (size_t)i * (size_t)namp;
                const double *sj = S + (size_t)j * (size_t)namp;
                CC_VEC_REDUCE
                for (int64_t k = 0; k < namp; k++)
                    d += (double)bi[k] * (double)sj[k];
                hsub[i * n_cur + j] = d;
            }
        if (eom_hqr2(n_cur, hsub, wr, wi, vr) != 0)
            break;
        int ord[EOM_MSUB], nreal = 0;
        for (int i = 0; i < n_cur; i++) {
            /* Keep real positive roots AND the positive-imaginary half of any transient complex pair
             * so non-Hermitian root coalescence never drops a low-lying state from correction. */
            if (wr[i] > 1e-5 && wi[i] >= -1e-6)
                ord[nreal++] = i;
        }
        for (int i = 0; i < nreal; i++)
            for (int j = i + 1; j < nreal; j++)
                if (wr[ord[j]] < wr[ord[i]]) {
                    int tmp = ord[i];
                    ord[i] = ord[j], ord[j] = tmp;
                }
        const int take = nst < nreal ? nst : nreal;
        if (take >= best_take) {
            best_take = take;
            for (int s = 0; s < take; s++)
                out_e[s] = wr[ord[s]];
        }
        int all_conv = (take == nst);
        int n_add = 0;
        for (int s = 0; s < take; s++) {
            const int idx = ord[s];
            const double ev = wr[idx];
            const double eim = wi[idx];
            const int is_cplx = fabs(eim) >= 1e-6 && (idx + 1 < n_cur);
            if (is_cplx)
                all_conv = 0;
            memset(res_v, 0, (size_t)namp * sizeof(double));
            if (!is_cplx) {
                for (int j = 0; j < n_cur; j++) {
                    const double c = (double)vr[j * n_cur + idx];
                    const double cev = c * (double)ev;
                    const double *restrict bj = B + (size_t)j * (size_t)namp;
                    const double *restrict sj = S + (size_t)j * (size_t)namp;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] += c * sj[k] - cev * bj[k];
                }
            } else {
                /* Real part of H*v - (ev + i*eim)*v where v = vr[:,idx] + i*vr[:,idx+1] */
                for (int j = 0; j < n_cur; j++) {
                    const double cr = (double)vr[j * n_cur + idx];
                    const double ci = (double)vr[j * n_cur + idx + 1];
                    const double br_c = cr * (double)ev - ci * (double)eim;
                    const double *restrict bj = B + (size_t)j * (size_t)namp;
                    const double *restrict sj = S + (size_t)j * (size_t)namp;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] += cr * sj[k] - br_c * bj[k];
                }
            }
            double rnorm = 0.0;
            CC_VEC_REDUCE
            for (int64_t k = 0; k < namp; k++)
                rnorm += (double)res_v[k] * (double)res_v[k];
            rnorm = sqrt(rnorm);
            if (!is_cplx && rnorm < 1e-4)
                continue;
            all_conv = 0;
            if (n_cur + n_add >= max_sub)
                continue;
            for (int64_t k = 0; k < namp; k++) {
                double d = (double)ev - diag[k];
                if (fabs(d) < 0.1)
                    d = d >= 0.0 ? 0.1 : -0.1;
                res_v[k] /= d;
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < n_cur + n_add; j++) {
                    const double *bj = B + (size_t)j * (size_t)namp;
                    double dot = 0.0;
                    CC_VEC_REDUCE
                    for (int64_t k = 0; k < namp; k++)
                        dot += (double)bj[k] * (double)res_v[k];
                    const double fdot = (double)dot;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] -= fdot * bj[k];
                }
            }
            double nrm = 0.0;
            CC_VEC_REDUCE
            for (int64_t k = 0; k < namp; k++)
                nrm += (double)res_v[k] * (double)res_v[k];
            nrm = sqrt(nrm);
            if (nrm > 1e-5) {
                double *bn = B + (size_t)(n_cur + n_add) * (size_t)namp;
                for (int64_t k = 0; k < namp; k++)
                    bn[k] = res_v[k] / (double)nrm;
                n_add++;
            }
        }
        if (all_conv || n_add == 0) {
            if (all_conv)
                break;
            /* Subspace full without convergence: collapse keeping at least k0 vectors */
            if (n_cur >= max_sub && nreal > 0) {
                int keep = take + 4;
                if (keep > nreal)
                    keep = nreal;
                if (keep > max_sub / 2)
                    keep = max_sub / 2;
                memset(Bnew, 0, (size_t)(keep * namp) * sizeof(double));
                int kept = 0;
                for (int s = 0; s < keep; s++) {
                    const int idx = ord[s];
                    double *dst = Bnew + (size_t)kept * (size_t)namp;
                    memset(dst, 0, (size_t)namp * sizeof(double));
                    for (int j = 0; j < n_cur; j++) {
                        const double c = (double)vr[j * n_cur + idx];
                        const double *bj = B + (size_t)j * (size_t)namp;
                        for (int64_t k = 0; k < namp; k++)
                            dst[k] += c * bj[k];
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        for (int p = 0; p < kept; p++) {
                            const double *bp = Bnew + (size_t)p * (size_t)namp;
                            double dot = 0.0;
                            for (int64_t k = 0; k < namp; k++)
                                dot += (double)bp[k] * (double)dst[k];
                            for (int64_t k = 0; k < namp; k++)
                                dst[k] -= (double)dot * bp[k];
                        }
                    }
                    double nrm = 0.0;
                    for (int64_t k = 0; k < namp; k++)
                        nrm += (double)dst[k] * (double)dst[k];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-5) {
                        for (int64_t k = 0; k < namp; k++)
                            dst[k] /= (double)nrm;
                        kept++;
                    }
                }
                if (kept > 0) {
                    memcpy(B, Bnew, (size_t)(kept * namp) * sizeof(double));
                    n_cur = kept;
                    n_done = 0;
                    continue;
                }
            }
            break;
        }
        n_cur += n_add;
    }

    if (res->states && res->state_cap > 0) {
        const int write_n = nst < res->state_cap ? nst : res->state_cap;
        for (int s = 0; s < write_n; s++) {
            memset(&res->states[s], 0, sizeof(gdft_state));
            res->states[s].ha = out_e[s] > 0.0 ? out_e[s] : 0.01;
            res->states[s].mult = 1;
            snprintf(res->states[s].sym, sizeof(res->states[s].sym), "A");
        }
        res->n_ex = write_n;
        if (job->root > 0 && job->root <= write_n)
            res->energy_root = res->energy + res->states[job->root - 1].ha;
    }
    int eom_st = 0;
    if (res->grad) {
        /* Analytic EOM-CCSD gradient (left-eigenvector L + Z-vector) is unimplemented; fail loud. */
        eom_st = -1;
    }
    gdft_arena_free(emark);
    free(t1), free(t2), free(eri);
    return eom_st;
}
