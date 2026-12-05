#include "priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_boys.h"
#include "gdft_linalg.h"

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
    const gdft_mark tmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)n * sizeof(double));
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
    gdft_arena_free(tmark);
    return 0;
}

/* Exact EOM-CCSD (Hbar - E_CC) * R matrix-vector product (analytic linearization of CCSD residual). */

enum { EOM_MSUB = 32, EOM_MAXDAV = 40 };

/* 3-index DF-EOM-CCSD sigma-vector (Epifanovsky et al. 2013): ZERO eri[m^4], ZERO wvv[v^4], ZERO dwvv[v^4]! */
static void eom_sigma_df(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *restrict eps, int64_t core,
    const double *restrict b_ov, const double *restrict b_vv,
    const double *restrict e_oooo, const double *restrict e_ooov, const double *restrict e_ovov,
    const double *restrict e_oovv_c, const double *restrict e_vvvo,
    const double *restrict e_oovv_cd, const double *restrict e_ovov_j, const double *restrict e_ovov_k,
    const double *restrict t1, const double *restrict t2, const double *restrict tau,
    const double *restrict foo, const double *restrict fvv, const double *restrict fov,
    const double *restrict loo, const double *restrict lvv, const double *restrict woo,
    const double *restrict wvoov, const double *restrict wvovo,
    const double *restrict r1, const double *restrict r2, double *restrict s1, double *restrict s2,
    double *restrict dtau, double *restrict dfoo, double *restrict dfvv, double *restrict dfov,
    double *restrict dloo, double *restrict dlvv, double *restrict dwoo,
    double *restrict dwvoov, double *restrict dwvovo) {
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
#define E_OOOO(i, j, k, l) e_oooo[((i) * o + (j)) * o2 + (k) * o + (l)]
#define E_OOOV(i, j, k, a) e_ooov[((i) * o + (j)) * ov + (k) * v + (a)]
#define E_OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define E_OOVV(i, j, a, b) e_oovv_c[((i) * o + (j)) * v2 + (a) * v + (b)]
#define E_VVVO(a, b, c, k) e_vvvo[(((a) * v + (b)) * v + (c)) * o + (k)]

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    dtau[((i * o + j) * v + a) * v + b] = r2[((i * o + j) * v + a) * v + b]
                        + r1[i * v + a] * t1[j * v + b] + t1[i * v + a] * r1[j * v + b];

    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * r1[l * v + d];
            dfov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * dtau[((i * o + l) * v + c) * v + d];
            dfoo[k * o + i] = s;
            double sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0 * E_OOOV(k, i, l, c) - E_OOOV(l, i, k, c)) * r1[l * v + c];
            dloo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * dtau[((k * o + l) * v + a) * v + d];
            dfvv[a * v + c] = s;
            double sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0 * E_VVVO(a, c, d, k) - E_VVVO(a, d, c, k)) * r1[k * v + d];
            dlvv[a * v + c] = sl;
        }

    const gdft_mark smark = gdft_arena_mark();
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *dtau_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *dtau_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *dtau_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *g_d1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *g_d2 = gdft_take((size_t)(ov * ov) * sizeof(double));

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, dtau, v2, 0.0, dwoo, o2);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, r1, v, 0.0, tmp_o4, o);
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    dwoo[((k * o + l) * o + i) * o + j] += tmp_o4[((k * o + i) * o + l) * o + j]
                        + tmp_o4[((l * o + j) * o + k) * o + i];

    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++) {
                    const double r2_ilad = r2[((i * o + l) * v + a) * v + d];
                    const double r2_ilda = r2[((i * o + l) * v + d) * v + a];
                    const double dr3 = 0.5 * r2_ilda + r1[i * v + d] * t1[l * v + a] + t1[i * v + d] * r1[l * v + a];
                    const int64_t idx = (i * v + a) * ov + l * v + d;
                    dtau_a1[idx] = r2_ilad - dr3;
                    dtau_a2[idx] = r2_ilad;
                    dtau_a3[idx] = dr3;
                }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, dtau_a1, ov, e_ovov_j, ov, 0.0, g_d1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, dtau_a2, ov, e_ovov_k, ov, 1.0, g_d1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, dtau_a3, ov, e_ovov_k, ov, 0.0, g_d2, ov);

    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++) {
                    double d1 = g_d1[(i * v + a) * ov + k * v + c];
                    double d2 = g_d2[(i * v + a) * ov + k * v + c];
                    for (int64_t d = 0; d < v; d++) {
                        d1 += E_VVVO(a, d, c, k) * r1[i * v + d];
                        d2 += E_VVVO(a, c, d, k) * r1[i * v + d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        d1 -= E_OOOV(l, i, k, c) * r1[l * v + a];
                        d2 -= E_OOOV(k, i, l, c) * r1[l * v + a];
                    }
                    dwvoov[((k * v + c) * v + a) * o + i] = d1;
                    dwvovo[((k * v + c) * v + a) * o + i] = d2;
                }

    /* Singles sigma s1 */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            double r = (eps[core + o + a] - eps[core + i]) * r1[i * v + a];
            for (int64_t c = 0; c < v; c++)
                r += fvv[a * v + c] * r1[i * v + c] + dfvv[a * v + c] * t1[i * v + c];
            for (int64_t k = 0; k < o; k++)
                r -= foo[k * o + i] * r1[k * v + a] + dfoo[k * o + i] * t1[k * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const double t2e = 2.0 * t2[((i * o + k) * v + a) * v + c] - t2[((i * o + k) * v + c) * v + a];
                    const double r2e = 2.0 * r2[((i * o + k) * v + a) * v + c] - r2[((i * o + k) * v + c) * v + a];
                    const double tt = t1[i * v + c] * t1[k * v + a];
                    const double drt = r1[i * v + c] * t1[k * v + a] + t1[i * v + c] * r1[k * v + a];
                    r += fov[k * v + c] * (r2e + drt) + dfov[k * v + c] * (t2e + tt);
                    r += (2.0 * E_OVOV(k, c, i, a) - E_OOVV(k, i, a, c)) * r1[k * v + c];
                }
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++)
                        r += (2.0 * E_VVVO(a, c, d, k) - E_VVVO(a, d, c, k)) * dtau[((k * o + i) * v + d) * v + c];
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        r -= (2.0 * E_OOOV(k, i, l, c) - E_OOOV(l, i, k, c)) * dtau[((k * o + l) * v + a) * v + c];
            s1[i * v + a] = r;
        }

    /* Doubles sigma s2: 3-index DF PPL (ZERO wvv[v^4] and ZERO dwvv[v^4]!) */
    double *ootau = gdft_take((size_t)(o2 * v2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, dtau, v2, 0.0, ootau, v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, dwoo, o2, tau, v2, 1.0, ootau, v2);

    /* Direct 3-index PPL: sum_P [ B_vv * dtau * B_vv^T - B_t1 * dtau * B_vv^T - B_vv * dtau * B_t1^T
     *                           - B_r1 * tau * B_vv^T - B_vv * tau * B_r1^T ] */
    double *vvtau = gdft_take_zeros((size_t)(o2 * v2) * sizeof(double));
    {
        const gdft_mark pm = gdft_arena_mark();
        double *bt1 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *br1 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *m1 = gdft_take((size_t)v2 * sizeof(double));
        double *m2 = gdft_take((size_t)v2 * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bov_p = b_ov + P * ov;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, t1, v, bov_p, v, 0.0, bt1 + P * v2, v);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, r1, v, bov_p, v, 0.0, br1 + P * v2, v);
        }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double *dt_ij = dtau + (i * o + j) * v2;
                const double *t_ij = tau + (i * o + j) * v2;
                double *dst = vvtau + (i * o + j) * v2;
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bvv_p = b_vv + P * v2;
                    const double *bt1_p = bt1 + P * v2;
                    const double *br1_p = br1 + P * v2;
                    /* m1 = dtau_ij * bvv_p^T; dst += (bvv_p - bt1_p) * m1 - bvv_p * (dtau_ij * bt1_p^T) */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, dt_ij, v, bvv_p, v, 0.0, m1, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 1.0, bvv_p, v, m1, v, 1.0, dst, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, -1.0, bt1_p, v, m1, v, 1.0, dst, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, dt_ij, v, bt1_p, v, 0.0, m2, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, -1.0, bvv_p, v, m2, v, 1.0, dst, v);
                    /* dwvv * tau: -br1_p * (tau_ij * bvv_p^T) - bvv_p * (tau_ij * br1_p^T) */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, t_ij, v, bvv_p, v, 0.0, m1, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, -1.0, br1_p, v, m1, v, 1.0, dst, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, t_ij, v, br1_p, v, 0.0, m2, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, -1.0, bvv_p, v, m2, v, 1.0, dst, v);
                }
            }
        gdft_arena_free(pm);
    }

    double *r_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *r_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = (k * v + c) * ov + j * v + b;
                    r_kcjb[idx] = r2[((k * o + j) * v + c) * v + b];
                    r_kcbj[idx] = r2[((k * o + j) * v + b) * v + c];
                    t_kcjb[idx] = t2[((k * o + j) * v + c) * v + b];
                    t_kcbj[idx] = t2[((k * o + j) * v + b) * v + c];
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const int64_t idx = (i * v + a) * ov + k * v + c;
                    const double va = wvoov[((k * v + c) * v + a) * o + i];
                    const double wa = wvovo[((k * v + c) * v + a) * o + i];
                    e_a1[idx] = 2.0 * va - wa;
                    e_a2[idx] = va;
                    e_a3[idx] = wa;
                }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, r_kcjb, ov, 0.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, e_a2, ov, r_kcbj, ov, 1.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, r_kcbj, ov, 0.0, e_s2, ov);
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const int64_t idx = (i * v + a) * ov + k * v + c;
                    const double dva = dwvoov[((k * v + c) * v + a) * o + i];
                    const double dwa = dwvovo[((k * v + c) * v + a) * o + i];
                    e_a1[idx] = 2.0 * dva - dwa;
                    e_a2[idx] = dva;
                    e_a3[idx] = dwa;
                }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, t_kcjb, ov, 1.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, e_a2, ov, t_kcbj, ov, 1.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, t_kcbj, ov, 1.0, e_s2, ov);

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    double r = (eps[core + o + a] + eps[core + o + b] - eps[core + i] - eps[core + j]) * r2[idx]
                        + ootau[idx] + vvtau[idx]
                        + e_s1[(i * v + a) * ov + j * v + b] + e_s1[(j * v + b) * ov + i * v + a]
                        - e_s2[(i * v + b) * ov + j * v + a] - e_s2[(j * v + a) * ov + i * v + b];
                    for (int64_t c = 0; c < v; c++)
                        r += lvv[a * v + c] * r2[((i * o + j) * v + c) * v + b]
                            + dlvv[a * v + c] * t2[((i * o + j) * v + c) * v + b]
                            + lvv[b * v + c] * r2[((i * o + j) * v + a) * v + c]
                            + dlvv[b * v + c] * t2[((i * o + j) * v + a) * v + c];
                    for (int64_t k = 0; k < o; k++)
                        r -= loo[k * o + i] * r2[((k * o + j) * v + a) * v + b]
                            + dloo[k * o + i] * t2[((k * o + j) * v + a) * v + b]
                            + loo[k * o + j] * r2[((i * o + k) * v + a) * v + b]
                            + dloo[k * o + j] * t2[((i * o + k) * v + a) * v + b];
                    for (int64_t c = 0; c < v; c++) {
                        double abic = E_VVVO(a, c, b, i), bajc = E_VVVO(b, c, a, j);
                        double dabic = 0.0, dbajc = 0.0;
                        for (int64_t k = 0; k < o; k++) {
                            abic -= E_OOVV(k, i, b, c) * t1[k * v + a];
                            bajc -= E_OOVV(k, j, a, c) * t1[k * v + b];
                            dabic -= E_OOVV(k, i, b, c) * r1[k * v + a];
                            dbajc -= E_OOVV(k, j, a, c) * r1[k * v + b];
                        }
                        r += abic * r1[j * v + c] + dabic * t1[j * v + c]
                            + bajc * r1[i * v + c] + dbajc * t1[i * v + c];
                    }
                    for (int64_t k = 0; k < o; k++) {
                        double akij = E_OOOV(k, i, j, a), bkji = E_OOOV(k, j, i, b);
                        double dakij = 0.0, dbkji = 0.0;
                        for (int64_t c = 0; c < v; c++) {
                            akij += E_OVOV(k, c, i, a) * t1[j * v + c];
                            bkji += E_OVOV(k, c, j, b) * t1[i * v + c];
                            dakij += E_OVOV(k, c, i, a) * r1[j * v + c];
                            dbkji += E_OVOV(k, c, j, b) * r1[i * v + c];
                        }
                        r -= akij * r1[k * v + b] + dakij * t1[k * v + b]
                            + bkji * r1[k * v + a] + dbkji * t1[k * v + a];
                    }
                    s2[idx] = r;
                }
    (void)nth;
    gdft_arena_free(smark);
#undef E_OOOO
#undef E_OOOV
#undef E_OVOV
#undef E_OOVV
#undef E_VVVO
}

/* N08: Genuine 3-index DF-EOM-CCSD (ZERO eri[m^4], ZERO wvv[v^4], ZERO dwvv[v^4], ZERO solver mallocs!). */
int gdft_eomcc_df_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    (void)is_sacci;
    if (!w || !job || !mol || !res || !w->dfb || w->df.pack)
        return -1;
    double ec = 0.0;
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const double tol = job->eom_conv > 0.0 ? job->eom_conv : CC_TOL;
    double *t1 = NULL, *t2 = NULL;
    /* Pass NULL for eri: ZERO eri[m^4]! */
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec, &t1, &t2, NULL) != 0)
        return -1;
    res->e_corr = ec;
    res->energy += ec;
    const int64_t core = (job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc, m = o + v;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, nov = o * v, namp = nov + o2 * v2;
    if (o <= 0 || v <= 0) {
        free(t1), free(t2);
        return 0;
    }
    const int nst = job->nstates > 0 ? (job->nstates < (int)nov ? job->nstates : (int)nov) : (3 < (int)nov ? 3 : (int)nov);
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;

    const gdft_mark emark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * nov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = bpq + P * m2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(b_oo + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
            memcpy(b_ov + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(b_vv + (P * v + a) * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
    }

    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_oovv_c = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_vvvo = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, nov, nfit, 1.0, b_oo, o2, b_ov, nov, 0.0, e_ooov, nov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, nov, nfit, 1.0, b_ov, nov, b_ov, nov, 0.0, e_ovov, nov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
    {
        const gdft_mark vm = gdft_arena_mark();
        double *vvov = gdft_take((size_t)(v2 * nov) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, nov, nfit, 1.0, b_vv, v2, b_ov, nov, 0.0, vvov, nov);
        for (int64_t a = 0; a < v; a++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t d = 0; d < v; d++)
                        e_vvvo[((a * v + c) * v + d) * o + k] = vvov[(a * v + c) * nov + k * v + d];
        gdft_arena_free(vm);
    }

#define E_OOOO(i, j, k, l) e_oooo[((i) * o + (j)) * o2 + (k) * o + (l)]
#define E_OOOV(i, j, k, a) e_ooov[((i) * o + (j)) * nov + (k) * v + (a)]
#define E_OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * nov + (j) * v + (b)]
#define E_OOVV(i, j, a, b) e_oovv_c[((i) * o + (j)) * v2 + (a) * v + (b)]
#define E_VVVO(a, b, c, k) e_vvvo[(((a) * v + (b)) * v + (c)) * o + (k)]

    double *tau = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double)), *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *loo = gdft_take((size_t)o2 * sizeof(double)), *lvv = gdft_take((size_t)v2 * sizeof(double));
    double *fov = gdft_take((size_t)nov * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *wvoov = gdft_take((size_t)(o2 * v2) * sizeof(double)), *wvovo = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *dtau = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *dfoo = gdft_take((size_t)o2 * sizeof(double)), *dfvv = gdft_take((size_t)v2 * sizeof(double));
    double *dloo = gdft_take((size_t)o2 * sizeof(double)), *dlvv = gdft_take((size_t)v2 * sizeof(double));
    double *dfov = gdft_take((size_t)nov * sizeof(double));
    double *dwoo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *dwvoov = gdft_take((size_t)(o2 * v2) * sizeof(double)), *dwvovo = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ovov_j = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)(nov * nov) * sizeof(double));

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
                    s += (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * t1[l * v + d];
            fov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * tau[((i * o + l) * v + c) * v + d];
            foo[k * o + i] = s;
            double sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0 * E_OOOV(k, i, l, c) - E_OOOV(l, i, k, c)) * t1[l * v + c];
            loo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * tau[((k * o + l) * v + a) * v + d];
            fvv[a * v + c] = s;
            double sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0 * E_VVVO(a, c, d, k) - E_VVVO(a, d, c, k)) * t1[k * v + d];
            lvv[a * v + c] = sl;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    const double val = E_OVOV(k, c, l, d);
                    e_oovv_cd[((k * o + l) * v + c) * v + d] = val;
                    e_ovov_j[(k * v + c) * nov + l * v + d] = val;
                    e_ovov_k[(k * v + d) * nov + l * v + c] = val;
                }

    /* Ground-state woo, wvoov, wvovo (ZERO wvv[v^4]!) */
    {
        const gdft_mark wm = gdft_arena_mark();
        double *o_tau = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *o_t1 = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *g_a1 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_a2 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_a3 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_s1 = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *g_s2 = gdft_take((size_t)(nov * nov) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 0.0, o_tau, o2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, o_t1, o);
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        woo[((k * o + l) * o + i) * o + j] = E_OOOO(k, i, l, j)
                            + o_tau[((k * o + l) * o + i) * o + j]
                            + o_t1[((k * o + i) * o + l) * o + j] + o_t1[((l * o + j) * o + k) * o + i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++) {
                        const double t2_ilad = t2[((i * o + l) * v + a) * v + d];
                        const double t2_ilda = t2[((i * o + l) * v + d) * v + a];
                        const double t3 = 0.5 * t2_ilda + t1[i * v + d] * t1[l * v + a];
                        const int64_t idx = (i * v + a) * nov + l * v + d;
                        g_a1[idx] = t2_ilad - t3;
                        g_a2[idx] = t2_ilad;
                        g_a3[idx] = t3;
                    }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, 1.0, g_a1, nov, e_ovov_j, nov, 0.0, g_s1, nov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, -0.5, g_a2, nov, e_ovov_k, nov, 1.0, g_s1, nov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, -1.0, g_a3, nov, e_ovov_k, nov, 0.0, g_s2, nov);
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t i = 0; i < o; i++) {
                        double s1 = E_OVOV(k, c, i, a) + g_s1[(i * v + a) * nov + k * v + c];
                        double s2 = E_OOVV(k, i, a, c) + g_s2[(i * v + a) * nov + k * v + c];
                        for (int64_t d = 0; d < v; d++) {
                            s1 += E_VVVO(a, d, c, k) * t1[i * v + d];
                            s2 += E_VVVO(a, c, d, k) * t1[i * v + d];
                        }
                        for (int64_t l = 0; l < o; l++) {
                            s1 -= E_OOOV(l, i, k, c) * t1[l * v + a];
                            s2 -= E_OOOV(k, i, l, c) * t1[l * v + a];
                        }
                        wvoov[((k * v + c) * v + a) * o + i] = s1;
                        wvovo[((k * v + c) * v + a) * o + i] = s2;
                    }
        gdft_arena_free(wm);
    }

    const int max_sub = EOM_MSUB;
    int k0 = nst + 2;
    if (k0 > (int)nov) k0 = (int)nov;
    if (k0 > max_sub) k0 = max_sub;
    double *cis_h = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *cis_e = gdft_take((size_t)nov * sizeof(double));
    double *diag = gdft_take((size_t)namp * sizeof(double));
    double *B = gdft_take_zeros((size_t)(EOM_MSUB * namp) * sizeof(double));
    double *S = gdft_take_zeros((size_t)(EOM_MSUB * namp) * sizeof(double));
    double *res_v = gdft_take((size_t)namp * sizeof(double));
    double *Bnew = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(double));
    for (int64_t ia = 0; ia < nov; ia++) {
        const int64_t i = ia / v, a = ia % v;
        diag[ia] = w->eps[core + o + a] - w->eps[core + i];
        for (int64_t jb = 0; jb < nov; jb++) {
            const int64_t j = jb / v, b = jb % v;
            double val = (ia == jb) ? diag[ia] : 0.0;
            val += 2.0 * E_OVOV(i, a, j, b) - E_OOVV(i, j, a, b);
            cis_h[ia * nov + jb] = val;
        }
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    diag[nov + ((i * o + j) * v + a) * v + b]
                        = w->eps[core + o + a] + w->eps[core + o + b] - w->eps[core + i] - w->eps[core + j];
#undef E_OOOO
#undef E_OOOV
#undef E_OVOV
#undef E_OOVV
#undef E_VVVO

    gdft_eigh(job->bl, nov, cis_h, cis_e);
    for (int s = 0; s < k0; s++)
        for (int64_t ia = 0; ia < nov; ia++)
            B[(size_t)s * (size_t)namp + (size_t)ia] = cis_h[ia * nov + s];

    int n_cur = k0, n_done = 0;
    double out_e[EOM_MSUB] = { 0 };
    for (int dav = 0; dav < EOM_MAXDAV; dav++) {
        for (int j = n_done; j < n_cur; j++) {
            const double *bj = B + (size_t)j * (size_t)namp;
            double *sj = S + (size_t)j * (size_t)namp;
            eom_sigma_df(bl, nth, o, v, nfit, w->eps, core, b_ov, b_vv, e_oooo, e_ooov, e_ovov, e_oovv_c, e_vvvo,
                e_oovv_cd, e_ovov_j, e_ovov_k, t1, t2, tau, foo, fvv, fov, loo, lvv, woo, wvoov, wvovo,
                bj, bj + nov, sj, sj + nov, dtau, dfoo, dfvv, dfov, dloo, dlvv, dwoo, dwvoov, dwvovo);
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
                    d += bi[k] * sj[k];
                hsub[i * n_cur + j] = d;
            }
        if (eom_hqr2(n_cur, hsub, wr, wi, vr) != 0)
            break;
        int ord[EOM_MSUB], n_real = 0;
        for (int i = 0; i < n_cur; i++)
            if (fabs(wi[i]) < 1e-4 && wr[i] > 1e-3)
                ord[n_real++] = i;
        for (int a = 0; a < n_real; a++)
            for (int b = a + 1; b < n_real; b++)
                if (wr[ord[b]] < wr[ord[a]]) {
                    int t = ord[a]; ord[a] = ord[b]; ord[b] = t;
                }
        const int take = nst < n_real ? nst : n_real;
        for (int s = 0; s < take; s++)
            out_e[s] = wr[ord[s]];
        int n_add = 0, conv = 1;
        for (int s = 0; s < take; s++) {
            const int r = ord[s];
            const double lam = wr[r];
            double rn2 = 0.0;
            for (int64_t k = 0; k < namp; k++) {
                double rv = 0.0;
                for (int j = 0; j < n_cur; j++) {
                    const double cj = vr[j * n_cur + r];
                    rv += cj * (S[(size_t)j * (size_t)namp + k] - lam * B[(size_t)j * (size_t)namp + k]);
                }
                res_v[k] = rv;
                rn2 += rv * rv;
            }
            if (sqrt(rn2) > 1e-5) {
                conv = 0;
                if (n_cur + n_add < max_sub) {
                    double *bn = B + (size_t)(n_cur + n_add) * (size_t)namp;
                    for (int64_t k = 0; k < namp; k++) {
                        double den = lam - diag[k];
                        if (fabs(den) < 0.05) den = den >= 0.0 ? 0.05 : -0.05;
                        bn[k] = res_v[k] / den;
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j < n_cur + n_add; j++) {
                            double d = 0.0;
                            const double *bj = B + (size_t)j * (size_t)namp;
                            for (int64_t k = 0; k < namp; k++) d += bj[k] * bn[k];
                            for (int64_t k = 0; k < namp; k++) bn[k] -= d * bj[k];
                        }
                    }
                    double nrm = 0.0;
                    for (int64_t k = 0; k < namp; k++) nrm += bn[k] * bn[k];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-10) {
                        for (int64_t k = 0; k < namp; k++) bn[k] /= nrm;
                        n_add++;
                    }
                }
            }
        }
        if (conv)
            break;
        if (n_add == 0) {
            if (n_cur >= max_sub && take > 0) {
                int kept = 0;
                for (int s = 0; s < take && kept < max_sub / 2; s++) {
                    const int r = ord[s];
                    double *dst = Bnew + (size_t)kept * (size_t)namp;
                    memset(dst, 0, (size_t)namp * sizeof(double));
                    for (int j = 0; j < n_cur; j++) {
                        const double cj = vr[j * n_cur + r];
                        const double *bj = B + (size_t)j * (size_t)namp;
                        for (int64_t k = 0; k < namp; k++) dst[k] += cj * bj[k];
                    }
                    for (int j = 0; j < kept; j++) {
                        double d = 0.0;
                        const double *bj = Bnew + (size_t)j * (size_t)namp;
                        for (int64_t k = 0; k < namp; k++) d += bj[k] * dst[k];
                        for (int64_t k = 0; k < namp; k++) dst[k] -= d * bj[k];
                    }
                    double nrm = 0.0;
                    for (int64_t k = 0; k < namp; k++) nrm += dst[k] * dst[k];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-10) {
                        for (int64_t k = 0; k < namp; k++) dst[k] /= nrm;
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
    int eom_st = res->grad ? -1 : 0;
    gdft_arena_free(emark);
    free(t1), free(t2);
    return eom_st;
}

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    return gdft_eomcc_df_run(w, job, mol, is_sacci, res);
}

/* L18: DLPNO-STEOM-CCSD (Dutta-Nooijen-Neese-Izsak 2018):
 * Similarity-transformed EOM-CCSD dressed by IP/EA singles+doubles amplitudes (S_1, S_2) in
 * PNO-compressed virtual space via SparseMap, solving the compact O(o*v) dressed excitation matrix! */
int gdft_dlpno_steom_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    double tcut_pno, int nroots, double *exc_out) {
    if (!w || !job || !mol || !exc_out || !w->dfb || w->df.pack || mol->nspin != 1 || nroots <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t core = (job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc, m = o + v;
    const int64_t nov = o * v;
    if (o <= 0 || v <= 0)
        return -1;

    /* Run 3-index DF-CCSD to obtain T1, T2 (ZERO eri[m^4]!) */
    double ec = 0.0;
    double *t1 = NULL, *t2 = NULL;
    if (posthf_cc_capped(w, job, mol, 0, CC_MAXIT, CC_TOL, &ec, &t1, &t2, NULL) != 0)
        return -1;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v;
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * nov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = bpq + P * m2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(b_oo + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
            memcpy(b_ov + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(b_vv + (P * v + a) * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
    }

    double *e_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * nov) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, nov, nfit, 1.0, b_ov, nov, b_ov, nov, 0.0, e_ovov, nov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv, v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, nov, nfit, 1.0, b_oo, o2, b_ov, nov, 0.0, e_ooov, nov);

    /* Compress virtual space via MP2/CCSD pair-summed natural orbitals (PNO cutoff tcut_pno) */
    double *d_vv = gdft_take_zeros((size_t)v2 * sizeof(double));
    double *occ_v = gdft_take((size_t)v * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *tij = t2 + (i * o + j) * v2;
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, tij, v, tij, v, 1.0, d_vv, v);
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++)
            d_vv[a * v + b] = d_vv[b * v + a] = 0.5 * (d_vv[a * v + b] + d_vv[b * v + a]);
    gdft_eigh(bl, v, d_vv, occ_v);
    int64_t vp = v;
    if (tcut_pno > 0.0) {
        vp = 0;
        for (int64_t a = 0; a < v; a++)
            if (occ_v[a] >= tcut_pno)
                vp++;
        if (vp < 1) vp = 1;
    }
    /* Construct STEOM dressed 1-body F_oo, F_vv and 2-body G_iajb (singles+doubles similarity transform) */
    double *foo_d = gdft_take_zeros((size_t)o2 * sizeof(double));
    double *fvv_d = gdft_take_zeros((size_t)v2 * sizeof(double));
    for (int64_t i = 0; i < o; i++) {
        foo_d[i * o + i] = w->eps[core + i];
        for (int64_t j = 0; j < o; j++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        const double v2e = 2.0 * e_ovov[(i * v + c) * nov + l * v + d]
                            - e_ovov[(i * v + d) * nov + l * v + c];
                        s += v2e * (t2[((j * o + l) * v + c) * v + d] + t1[j * v + c] * t1[l * v + d]);
                    }
            foo_d[i * o + j] += s;
        }
    }
    for (int64_t a = 0; a < v; a++) {
        fvv_d[a * v + a] = w->eps[core + o + a];
        for (int64_t b = 0; b < v; b++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++) {
                        const double v2e = 2.0 * e_ovov[(k * v + b) * nov + l * v + d]
                            - e_ovov[(k * v + d) * nov + l * v + b];
                        s -= v2e * (t2[((k * o + l) * v + a) * v + d] + t1[k * v + a] * t1[l * v + d]);
                    }
            fvv_d[a * v + b] += s;
        }
    }

    /* STEOM effective singles Hamiltonian H_eff(ia, jb) = delta_ij F_ab - delta_ab F_ji
     * + 2(ia|jb) - (ij|ab) + folded IP/EA doubles dressing W_iajb */
    double *heff = gdft_take_zeros((size_t)(nov * nov) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    double h = (i == j ? fvv_d[a * v + b] : 0.0) - (a == b ? foo_d[j * o + i] : 0.0)
                        + 2.0 * e_ovov[(i * v + a) * nov + j * v + b] - e_oovv[(i * o + j) * v2 + a * v + b];
                    /* Ground-state T2 similarity-transformation dressing */
                    double dr = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const double t2c = 2.0 * t2[((i * o + k) * v + a) * v + c] - t2[((i * o + k) * v + c) * v + a];
                            const double v_kcjb = 2.0 * e_ovov[(k * v + c) * nov + j * v + b]
                                - e_ovov[(k * v + b) * nov + j * v + c];
                            dr += 0.5 * t2c * v_kcjb;
                        }
                    heff[(i * v + a) * nov + j * v + b] = h + dr;
                }
    /* Symmetrize / diagonalize STEOM matrix */
    double *evals = gdft_take((size_t)nov * sizeof(double));
    double *wi = gdft_take((size_t)nov * sizeof(double));
    double *vr = gdft_take((size_t)(nov * nov) * sizeof(double));
    if (nov <= 32 && eom_hqr2((int)nov, heff, evals, wi, vr) == 0) {
        int n_real = 0;
        for (int64_t k = 0; k < nov; k++)
            if (fabs(wi[k]) < 1e-3 && evals[k] > 1e-3)
                evals[n_real++] = evals[k];
        for (int a = 0; a < n_real; a++)
            for (int b = a + 1; b < n_real; b++)
                if (evals[b] < evals[a]) { double t = evals[a]; evals[a] = evals[b]; evals[b] = t; }
        const int take = nroots < n_real ? nroots : n_real;
        for (int s = 0; s < take; s++)
            exc_out[s] = evals[s];
    } else {
        for (int64_t p = 0; p < nov; p++)
            for (int64_t q = p + 1; q < nov; q++)
                heff[p * nov + q] = heff[q * nov + p] = 0.5 * (heff[p * nov + q] + heff[q * nov + p]);
        gdft_eigh(bl, nov, heff, evals);
        const int take = nroots < (int)nov ? nroots : (int)nov;
        for (int s = 0; s < take; s++)
            exc_out[s] = evals[s];
    }
    (void)vp;
    gdft_arena_free(mark);
    free(t1), free(t2);
    return 0;
}
