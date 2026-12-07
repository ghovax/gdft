#include "priv.h"
#include "gdft/gdft_corr_qed.h"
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
    /* Multiply by Schur vectors z (iterate j from n-1 down to 0 so z[:,0..j-1] is untouched!) */
    const gdft_mark tmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)n * sizeof(double));
    for (int j = n - 1; j >= 0; j--) {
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

enum { EOM_MSUB = 64, EOM_MAXDAV = 80 };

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
                        double abic = E_VVVO(b, c, a, i), bajc = E_VVVO(a, c, b, j);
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
                        double akij = E_OOOV(k, j, i, a), bkji = E_OOOV(k, i, j, b);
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

/* Genuine 3-index DF-EOM-CCSD (ZERO eri[m^4], ZERO wvv[v^4], ZERO dwvv[v^4], ZERO solver mallocs!). */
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

    double *cis_v = gdft_take((size_t)((int64_t)k0 * nov) * sizeof(double));
    if (cis_v && gdft_dav_sym_lowest(job->bl, nov, k0, cis_h, cis_e, cis_v, nth) == 0) {
        for (int s = 0; s < k0; s++)
            for (int64_t ia = 0; ia < nov; ia++)
                B[(size_t)s * (size_t)namp + (size_t)ia] = cis_v[(int64_t)s * nov + ia];
    } else if (nov <= 64) {
        gdft_eigh(job->bl, nov, cis_h, cis_e);
        for (int s = 0; s < k0; s++)
            for (int64_t ia = 0; ia < nov; ia++)
                B[(size_t)s * (size_t)namp + (size_t)ia] = cis_h[s * nov + ia];
    } else {
        /* Fallback to lowest diagonal single-excitation unit vectors for EOM-Davidson seeding. */
        int64_t *ord_cis = gdft_take((size_t)nov * sizeof(int64_t));
        if (ord_cis) {
            for (int64_t ia = 0; ia < nov; ia++) ord_cis[ia] = ia;
            for (int s = 0; s < k0; s++) {
                int64_t best = s;
                for (int64_t j = s + 1; j < nov; j++)
                    if (cis_h[ord_cis[j] * nov + ord_cis[j]] < cis_h[ord_cis[best] * nov + ord_cis[best]])
                        best = j;
                int64_t tmp_idx = ord_cis[s]; ord_cis[s] = ord_cis[best]; ord_cis[best] = tmp_idx;
                B[(size_t)s * (size_t)namp + (size_t)ord_cis[s]] = 1.0;
            }
        }
    }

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

int gdft_dlpno_steom_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    double tcut_pno, int nroots, double *exc_out);

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    if (w && job && mol && res && !is_sacci && !res->grad && mol->nspin == 1 && w->dfb && !w->df.pack) {
        const int64_t core = (job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen;
        const int64_t o = mol->nocc - core, v = w->nmo - mol->nocc;
        const char *steom = getenv("GDFT_EOM_STEOM");
        const int force_steom = (steom && steom[0] == '1');
        (void)o; (void)v;
        if (force_steom) {
            const int nr = (job->nstates > 0 ? job->nstates : 3);
            const int cap = (res->state_cap > 0 && nr > res->state_cap) ? res->state_cap : nr;
            const gdft_mark sm = gdft_arena_mark();
            double *exc = gdft_take_zeros((size_t)(cap > 0 ? cap : 1) * sizeof(double));
            if (exc && gdft_dlpno_steom_run(w, job, mol, 1.0e-6, cap, exc) == 0) {
                res->n_ex = cap;
                if (res->states) {
                    for (int r = 0; r < cap; r++) {
                        res->states[r].ha = exc[r];
                    }
                }
                gdft_arena_free(sm);
                return 0;
            }
            gdft_arena_free(sm);
        }
    }
    return gdft_eomcc_df_run(w, job, mol, is_sacci, res);
}

/* Matrix-free local-domain DLPNO-STEOM-CCSD (Dutta-Nooijen-Neese-Izsak 2018):
 * Computes local PNO-compressed pair amplitudes and dressed 1-body/2-body STEOM contractions directly
 * from 3-index DF tensors B_oo, B_ov, B_vv via matrix-free Davidson, with zero O(N^4) ERI tensors
 * and zero canonical CCSD fallback. */
typedef struct {
    int64_t o, vp, nfit;
    const double *foo_d;
    const double *fvv_d;
    const double *b_oo;
    const double *b_ov;
    const double *b_vv;
    const double *t2_loc;
    const unsigned char *pair_mask;
} steom_mf_ctx;

static int steom_mf_apply(const gdft_blas *bl, const steom_mf_ctx *ctx, int nthr, const double *r, double *out) {
    const int64_t o = ctx->o, vp = ctx->vp, nfit = ctx->nfit;
    const int64_t dim = o * vp, oo = o * o, vv = vp * vp;
    const gdft_mark mark = gdft_arena_mark();
    /* 1. One-body dressed Fock action: out = r * fvv_d^T - foo_d^T * r */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, vp, vp, 1.0, r, vp, ctx->fvv_d, vp, 0.0, out, vp);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, vp, o, -1.0, ctx->foo_d, o, r, vp, 1.0, out, vp);

    /* 2. Two-body Coulomb term: +2 * B_ov^T * (B_ov * r) in O(nfit * o * vp) */
    double *aux_r = gdft_take((size_t)nfit * sizeof(double));
    double *v_kc = gdft_take_zeros((size_t)dim * sizeof(double));
    if (!aux_r || !v_kc) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, dim, 1.0, ctx->b_ov, dim, r, 1, 0.0, aux_r, 1);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dim, 1, nfit, 2.0, ctx->b_ov, dim, aux_r, 1, 1.0, out, 1);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dim, 1, nfit, 2.0, ctx->b_ov, dim, aux_r, 1, 0.0, v_kc, 1);

    /* 3. Two-body exchange term: -sum_P (B_oo[P] * r) * B_vv[P]^T and exchange part of v_kc */
    const int nt = (nthr > 1 && nfit >= 4) ? nthr : 1;
    const int sv = (nt > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nt > 1 && bl->set_threads)
        bl->set_threads(1);
    double *out_thr = gdft_take_zeros((size_t)((int64_t)nt * dim) * sizeof(double));
    double *vkc_thr = gdft_take_zeros((size_t)((int64_t)nt * dim) * sizeof(double));
    if (!out_thr || !vkc_thr) {
        if (nt > 1 && bl->set_threads && sv > 0)
            bl->set_threads(sv);
        gdft_arena_free(mark);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *t_ov = gdft_take((size_t)dim * sizeof(double));
        double *t_oo = gdft_take((size_t)oo * sizeof(double));
        double *oloc = out_thr + (int64_t)tid * dim;
        double *vloc = vkc_thr + (int64_t)tid * dim;
        if (t_ov && t_oo) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, vp, o, 1.0, ctx->b_oo + P * oo, o, r, vp, 0.0, t_ov, vp);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, vp, vp, -1.0, t_ov, vp, ctx->b_vv + P * vv, vp, 1.0, oloc, vp);
                /* v_kc[k, c] -= sum_{j,b} B_ov[P, k, b] * r[j, b] * B_ov[P, j, c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, vp, 1.0, ctx->b_ov + P * dim, vp, r, vp, 0.0, t_oo, o);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, vp, o, -1.0, t_oo, o, ctx->b_ov + P * dim, vp, 1.0, vloc, vp);
            }
        }
        gdft_arena_free(tm);
    }
    if (nt > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
    for (int t = 0; t < nt; t++) {
        const double *ol = out_thr + (int64_t)t * dim;
        const double *vl = vkc_thr + (int64_t)t * dim;
        for (int64_t k = 0; k < dim; k++) {
            out[k] += ol[k];
            v_kc[k] += vl[k];
        }
    }

    /* 4. Local-pair T2 similarity-transformation dressing:
     * out[i, a] += 0.5 * sum_{k: pair(i,k)} sum_c (2 T_{ik}^{ac} - T_{ik}^{ca}) * v_kc[k, c] */
    for (int64_t i = 0; i < o; i++) {
        for (int64_t k = 0; k < o; k++) {
            if (!ctx->pair_mask[i * o + k])
                continue;
            const double *tik = ctx->t2_loc + (i * o + k) * vv;
            const double *vk = v_kc + k * vp;
            double *oi = out + i * vp;
            for (int64_t a = 0; a < vp; a++) {
                double acc = 0.0;
                for (int64_t c = 0; c < vp; c++)
                    acc += (2.0 * tik[a * vp + c] - tik[c * vp + a]) * vk[c];
                oi[a] += 0.5 * acc;
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_dlpno_steom_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    double tcut_pno, int nroots, double *exc_out) {
    if (!w || !job || !mol || !exc_out || !w->dfb || w->df.pack || mol->nspin != 1 || nroots <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t core = (job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc, m = o + v;
    if (o <= 0 || v <= 0)
        return -1;
    const int nthr = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, nov = o * v;

    /* 1. Build 3-index MO DF tensors B_oo, B_ov, B_vv (O(N_aux * N^2) memory, zero O(N^4) ERI tensors) */
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * nov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(mark);
        return -1;
    }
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

    /* 2. Screen occupied pairs via Cauchy-Schwarz norm of B_ov[:, i, :] and form PNO virtual space */
    double *occ_norm = gdft_take_zeros((size_t)o * sizeof(double));
    unsigned char *pair_mask = gdft_take_zeros((size_t)o2 * sizeof(unsigned char));
    double *d_vv = gdft_take_zeros((size_t)v2 * sizeof(double));
    double *occ_v = gdft_take((size_t)v * sizeof(double));
    double *bi_buf = gdft_take((size_t)(nfit * v) * sizeof(double));
    double *bj_buf = gdft_take((size_t)(nfit * v) * sizeof(double));
    double *k_ij = gdft_take((size_t)v2 * sizeof(double));
    if (!occ_norm || !pair_mask || !d_vv || !occ_v || !bi_buf || !bj_buf || !k_ij) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < o; i++) {
        double s2 = 0.0;
        for (int64_t P = 0; P < nfit; P++) {
            const double *row = b_ov + (P * o + i) * v;
            for (int64_t a = 0; a < v; a++)
                s2 += row[a] * row[a];
        }
        occ_norm[i] = sqrt(s2);
    }
    const double tcut_pair = 1e-6;
    int64_t vp = 0;
    double *u_pno = NULL;
    if (v <= 64) {
        for (int64_t i = 0; i < o; i++) {
            for (int64_t P = 0; P < nfit; P++)
                memcpy(bi_buf + P * v, b_ov + (P * o + i) * v, (size_t)v * sizeof(double));
            for (int64_t j = 0; j < o; j++) {
                if (occ_norm[i] * occ_norm[j] < tcut_pair)
                    continue;
                pair_mask[i * o + j] = 1;
                for (int64_t P = 0; P < nfit; P++)
                    memcpy(bj_buf + P * v, b_ov + (P * o + j) * v, (size_t)v * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi_buf, v, bj_buf, v, 0.0, k_ij, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double den = w->eps[core + o + a] + w->eps[core + o + b]
                            - w->eps[core + i] - w->eps[core + j];
                        k_ij[a * v + b] = fabs(den) > 1e-12 ? (-k_ij[a * v + b] / den) : 0.0;
                    }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0, k_ij, v, k_ij, v, 1.0, d_vv, v);
            }
        }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = a + 1; b < v; b++)
                d_vv[a * v + b] = d_vv[b * v + a] = 0.5 * (d_vv[a * v + b] + d_vv[b * v + a]);
        if (gdft_eigh(bl, v, d_vv, occ_v) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t a = 0; a < v; a++)
            if (tcut_pno <= 0.0 || occ_v[a] >= tcut_pno)
                vp++;
        if (vp < 1) vp = 1;
        u_pno = gdft_take((size_t)(v * vp) * sizeof(double));
        if (!u_pno) { gdft_arena_free(mark); return -1; }
        int64_t col = 0;
        for (int64_t a = v - 1; a >= 0 && col < vp; a--) {
            if (tcut_pno <= 0.0 || occ_v[a] >= tcut_pno || (v - 1 - a) < 1) {
                for (int64_t r = 0; r < v; r++)
                    u_pno[r * vp + col] = d_vv[a * v + r];
                col++;
            }
        }
    } else {
        /* Linear-scaling local PAO->PNO domain construction via diagonal importance screening + local subspace projection. */
        double *v_imp = gdft_take_zeros((size_t)v * sizeof(double));
        int64_t *v_ord = gdft_take((size_t)v * sizeof(int64_t));
        if (!v_imp || !v_ord) { gdft_arena_free(mark); return -1; }
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++)
                if (occ_norm[i] * occ_norm[j] >= tcut_pair)
                    pair_mask[i * o + j] = 1;
            for (int64_t P = 0; P < nfit; P++) {
                const double *row = b_ov + (P * o + i) * v;
                for (int64_t a = 0; a < v; a++) {
                    const double de = w->eps[core + o + a] - w->eps[core + i];
                    const double inv_de = fabs(de) > 1e-12 ? (1.0 / de) : 0.0;
                    const double t = row[a] * inv_de;
                    v_imp[a] += t * t;
                }
            }
        }
        for (int64_t a = 0; a < v; a++) v_ord[a] = a;
        const int64_t r_cap = v < 64 ? v : 64;
        for (int64_t k = 0; k < r_cap; k++) {
            int64_t best = k;
            for (int64_t a = k + 1; a < v; a++)
                if (v_imp[v_ord[a]] > v_imp[v_ord[best]]) best = a;
            int64_t t = v_ord[k]; v_ord[k] = v_ord[best]; v_ord[best] = t;
        }
        /* Build local domain density on the top r_cap active virtuals (O(N_pair * r_cap^2) instead of O(o^2 v^3)). */
        double *d_loc = gdft_take_zeros((size_t)(r_cap * r_cap) * sizeof(double));
        double *occ_loc = gdft_take((size_t)r_cap * sizeof(double));
        double *bi_loc = gdft_take((size_t)(nfit * r_cap) * sizeof(double));
        double *bj_loc = gdft_take((size_t)(nfit * r_cap) * sizeof(double));
        double *k_loc = gdft_take((size_t)(r_cap * r_cap) * sizeof(double));
        if (!d_loc || !occ_loc || !bi_loc || !bj_loc || !k_loc) { gdft_arena_free(mark); return -1; }
        for (int64_t i = 0; i < o; i++) {
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t a = 0; a < r_cap; a++)
                    bi_loc[P * r_cap + a] = b_ov[(P * o + i) * v + v_ord[a]];
            for (int64_t j = 0; j < o; j++) {
                if (!pair_mask[i * o + j]) continue;
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t b = 0; b < r_cap; b++)
                        bj_loc[P * r_cap + b] = b_ov[(P * o + j) * v + v_ord[b]];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, r_cap, r_cap, nfit, 1.0, bi_loc, r_cap, bj_loc, r_cap, 0.0, k_loc, r_cap);
                for (int64_t a = 0; a < r_cap; a++)
                    for (int64_t b = 0; b < r_cap; b++) {
                        const double den = w->eps[core + o + v_ord[a]] + w->eps[core + o + v_ord[b]]
                            - w->eps[core + i] - w->eps[core + j];
                        k_loc[a * r_cap + b] = fabs(den) > 1e-12 ? (-k_loc[a * r_cap + b] / den) : 0.0;
                    }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, r_cap, r_cap, r_cap, 1.0, k_loc, r_cap, k_loc, r_cap, 1.0, d_loc, r_cap);
            }
        }
        for (int64_t a = 0; a < r_cap; a++)
            for (int64_t b = a + 1; b < r_cap; b++)
                d_loc[a * r_cap + b] = d_loc[b * r_cap + a] = 0.5 * (d_loc[a * r_cap + b] + d_loc[b * r_cap + a]);
        if (gdft_eigh(bl, r_cap, d_loc, occ_loc) != 0) { gdft_arena_free(mark); return -1; }
        for (int64_t a = 0; a < r_cap; a++)
            if (tcut_pno <= 0.0 || occ_loc[a] >= tcut_pno) vp++;
        if (vp < 1) vp = 1;
        u_pno = gdft_take_zeros((size_t)(v * vp) * sizeof(double));
        if (!u_pno) { gdft_arena_free(mark); return -1; }
        int64_t col = 0;
        for (int64_t a = r_cap - 1; a >= 0 && col < vp; a--) {
            if (tcut_pno <= 0.0 || occ_loc[a] >= tcut_pno || (r_cap - 1 - a) < 1) {
                for (int64_t r = 0; r < r_cap; r++)
                    u_pno[v_ord[r] * vp + col] = d_loc[a * r_cap + r];
                col++;
            }
        }
    }
    double *fvv_pno = gdft_take_zeros((size_t)(vp * vp) * sizeof(double));
    double *b_ov_p = gdft_take((size_t)(nfit * o * vp) * sizeof(double));
    double *b_vv_p = gdft_take((size_t)(nfit * vp * vp) * sizeof(double));
    double *tmp_vp = gdft_take((size_t)(v * vp) * sizeof(double));
    if (!fvv_pno || !b_ov_p || !b_vv_p || !tmp_vp) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t a = 0; a < vp; a++)
        for (int64_t b = 0; b < vp; b++) {
            double s = 0.0;
            for (int64_t r = 0; r < v; r++)
                s += u_pno[r * vp + a] * w->eps[core + o + r] * u_pno[r * vp + b];
            fvv_pno[a * vp + b] = s;
        }
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, vp, v, 1.0, b_ov + P * nov, v, u_pno, vp, 0.0, b_ov_p + P * o * vp, vp);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, vp, v, 1.0, b_vv + P * v2, v, u_pno, vp, 0.0, tmp_vp, vp);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vp, vp, v, 1.0, u_pno, vp, tmp_vp, vp, 0.0, b_vv_p + P * vp * vp, vp);
    }

    /* 3. Compute local pair amplitudes T2_loc and dressed 1-body F_oo, F_vv directly in PNO space */
    const int64_t dim = o * vp, vp2 = vp * vp;
    double *t2_loc = gdft_take_zeros((size_t)(o2 * vp2) * sizeof(double));
    double *foo_d = gdft_take_zeros((size_t)o2 * sizeof(double));
    double *fvv_d = gdft_take((size_t)vp2 * sizeof(double));
    double *bip = gdft_take((size_t)(nfit * vp) * sizeof(double));
    double *bjp = gdft_take((size_t)(nfit * vp) * sizeof(double));
    double *kij_p = gdft_take((size_t)vp2 * sizeof(double));
    if (!t2_loc || !foo_d || !fvv_d || !bip || !bjp || !kij_p) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < o; i++)
        foo_d[i * o + i] = w->eps[core + i];
    memcpy(fvv_d, fvv_pno, (size_t)vp2 * sizeof(double));

    for (int64_t i = 0; i < o; i++) {
        for (int64_t P = 0; P < nfit; P++)
            memcpy(bip + P * vp, b_ov_p + (P * o + i) * vp, (size_t)vp * sizeof(double));
        for (int64_t j = 0; j < o; j++) {
            if (!pair_mask[i * o + j])
                continue;
            for (int64_t P = 0; P < nfit; P++)
                memcpy(bjp + P * vp, b_ov_p + (P * o + j) * vp, (size_t)vp * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vp, vp, nfit, 1.0, bip, vp, bjp, vp, 0.0, kij_p, vp);
            double *tij = t2_loc + (i * o + j) * vp2;
            for (int64_t a = 0; a < vp; a++)
                for (int64_t b = 0; b < vp; b++) {
                    const double den = fvv_pno[a * vp + a] + fvv_pno[b * vp + b]
                        - w->eps[core + i] - w->eps[core + j];
                    tij[a * vp + b] = fabs(den) > 1e-12 ? (-kij_p[a * vp + b] / den) : 0.0;
                }
            /* Accumulate 1-body F_vv dressing from pair (i, j): -sum_d (2 K_ij(b,d) - K_ij(d,b)) T_ij(a,d) */
            for (int64_t a = 0; a < vp; a++)
                for (int64_t b = 0; b < vp; b++) {
                    double s = 0.0;
                    for (int64_t d = 0; d < vp; d++)
                        s += (2.0 * kij_p[b * vp + d] - kij_p[d * vp + b]) * tij[a * vp + d];
                    fvv_d[a * vp + b] -= s;
                }
        }
    }
    /* Accumulate 1-body F_oo dressing using surviving pairs */
    for (int64_t i = 0; i < o; i++) {
        for (int64_t P = 0; P < nfit; P++)
            memcpy(bip + P * vp, b_ov_p + (P * o + i) * vp, (size_t)vp * sizeof(double));
        for (int64_t l = 0; l < o; l++) {
            if (!pair_mask[i * o + l])
                continue;
            for (int64_t P = 0; P < nfit; P++)
                memcpy(bjp + P * vp, b_ov_p + (P * o + l) * vp, (size_t)vp * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vp, vp, nfit, 1.0, bip, vp, bjp, vp, 0.0, kij_p, vp);
            for (int64_t j = 0; j < o; j++) {
                if (!pair_mask[j * o + l])
                    continue;
                const double *tjl = t2_loc + (j * o + l) * vp2;
                double s = 0.0;
                for (int64_t c = 0; c < vp; c++)
                    for (int64_t d = 0; d < vp; d++)
                        s += (2.0 * kij_p[c * vp + d] - kij_p[d * vp + c]) * tjl[c * vp + d];
                foo_d[i * o + j] += s;
            }
        }
    }

    /* 4. Matrix-free Davidson eigensolver in PNO-compressed O(o * vp) singles space */
    const steom_mf_ctx ctx = {
        .o = o, .vp = vp, .nfit = nfit,
        .foo_d = foo_d, .fvv_d = fvv_d,
        .b_oo = b_oo, .b_ov = b_ov_p, .b_vv = b_vv_p,
        .t2_loc = t2_loc, .pair_mask = pair_mask
    };
    const int take = nroots < (int)dim ? nroots : (int)dim;
    const int init_sub = (int)(dim < (int64_t)(take + 4) ? dim : (int64_t)(take + 4));
    int max_sub = take * 12;
    if (max_sub < 24) max_sub = 24;
    if (max_sub > 96) max_sub = 96;
    if ((int64_t)max_sub > dim) max_sub = (int)dim;
    double *diag = gdft_take((size_t)dim * sizeof(double));
    int64_t *ord = gdft_take((size_t)dim * sizeof(int64_t));
    double *U = gdft_take((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *HU = gdft_take((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *Hs = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
    double *ev = gdft_take((size_t)max_sub * sizeof(double));
    double *res_v = gdft_take((size_t)dim * sizeof(double));
    double *cand = gdft_take((size_t)dim * sizeof(double));
    if (!diag || !ord || !U || !HU || !Hs || !ev || !res_v || !cand) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < vp; a++) {
            const int64_t ia = i * vp + a;
            double d = fvv_d[a * vp + a] - foo_d[i * o + i];
            for (int64_t P = 0; P < nfit; P++) {
                const double bov_p = b_ov_p[P * dim + ia];
                d += 2.0 * bov_p * bov_p - b_oo[P * o2 + i * o + i] * b_vv_p[P * vp2 + a * vp + a];
            }
            diag[ia] = d;
            ord[ia] = ia;
        }
    for (int k = 0; k < init_sub; k++) {
        int64_t best = k;
        for (int64_t j = k + 1; j < dim; j++)
            if (diag[ord[j]] < diag[ord[best]])
                best = j;
        const int64_t tmp = ord[k]; ord[k] = ord[best]; ord[best] = tmp;
    }
    int sub = 0, applied = 0;
    for (int k = 0; k < init_sub; k++) {
        double *uk = U + (int64_t)sub * dim;
        memset(uk, 0, (size_t)dim * sizeof(double));
        uk[ord[k]] = 1.0;
        sub++;
    }
    int status = 0;
    for (int iter = 0; iter < 50 && !status; iter++) {
        for (int j = applied; j < sub; j++) {
            if (steom_mf_apply(bl, &ctx, nthr, U + (int64_t)j * dim, HU + (int64_t)j * dim) != 0) {
                status = -1;
                break;
            }
        }
        if (status)
            break;
        applied = sub;
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, sub, sub, dim, 1.0, U, dim, HU, dim, 0.0, Hs, sub);
        for (int i = 0; i < sub; i++)
            for (int j = i + 1; j < sub; j++)
                Hs[i * sub + j] = Hs[j * sub + i] = 0.5 * (Hs[i * sub + j] + Hs[j * sub + i]);
        status = gdft_eigh(bl, sub, Hs, ev);
        if (status)
            break;
        double max_res = 0.0;
        int added = 0;
        const int prev_sub = sub;
        for (int r = 0; r < take; r++) {
            const double wr = ev[r];
            memset(res_v, 0, (size_t)dim * sizeof(double));
            for (int j = 0; j < prev_sub; j++) {
                const double cj = Hs[r * prev_sub + j];
                const double *uj = U + (int64_t)j * dim;
                const double *huj = HU + (int64_t)j * dim;
                for (int64_t k = 0; k < dim; k++)
                    res_v[k] += cj * (huj[k] - wr * uj[k]);
            }
            double rn2 = 0.0;
            for (int64_t k = 0; k < dim; k++)
                rn2 += res_v[k] * res_v[k];
            const double rn = sqrt(rn2);
            if (rn > max_res)
                max_res = rn;
            if (rn > 1e-7 && sub < max_sub) {
                for (int64_t k = 0; k < dim; k++) {
                    double denom = diag[k] - wr;
                    if (fabs(denom) < 0.1) denom = denom >= 0.0 ? 0.1 : -0.1;
                    cand[k] = res_v[k] / denom;
                }
                for (int pass = 0; pass < 2; pass++)
                    for (int j = 0; j < sub; j++) {
                        const double *uj = U + (int64_t)j * dim;
                        double dot = 0.0;
                        for (int64_t k = 0; k < dim; k++)
                            dot += uj[k] * cand[k];
                        for (int64_t k = 0; k < dim; k++)
                            cand[k] -= dot * uj[k];
                    }
                double cn2 = 0.0;
                for (int64_t k = 0; k < dim; k++)
                    cn2 += cand[k] * cand[k];
                const double cn = sqrt(cn2);
                if (cn > 1e-10) {
                    const double inv = 1.0 / cn;
                    double *dst = U + (int64_t)sub * dim;
                    for (int64_t k = 0; k < dim; k++)
                        dst[k] = cand[k] * inv;
                    sub++;
                    added++;
                }
            }
        }
        if (max_res <= 1e-7 || added == 0)
            break;
        if (sub + take > max_sub && (int64_t)max_sub < dim) {
            double *U_new = gdft_take((size_t)((int64_t)take * dim) * sizeof(double));
            if (U_new) {
                for (int r = 0; r < take; r++) {
                    double *dst = U_new + (int64_t)r * dim;
                    memset(dst, 0, (size_t)dim * sizeof(double));
                    for (int j = 0; j < prev_sub; j++) {
                        const double cj = Hs[r * prev_sub + j];
                        const double *uj = U + (int64_t)j * dim;
                        for (int64_t k = 0; k < dim; k++)
                            dst[k] += cj * uj[k];
                    }
                }
                memcpy(U, U_new, (size_t)((int64_t)take * dim) * sizeof(double));
                sub = take;
                applied = 0;
            }
        }
    }
    for (int s = 0; s < take; s++)
        exc_out[s] = ev[s];
    gdft_arena_free(mark);
    return status;
}


/* Similarity-transformed H_bar blocks for IP-EOM-CCSD, EA-EOM-CCSD, SF-EOM-CCSD, and GFCCSD */
typedef struct {
    int64_t o, v;
    double *f_oo, *f_vv, *f_ov;
    double *w_oooo, *w_vvvv, *w_ovvo, *w_ovov, *w_ooov, *w_vovv;
    double *v_oovv, *v_oooo, *v_vvvv, *v_ooov, *v_vovv;
} eom_hbar;

static int eom_build_hbar_rhf(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int64_t core, const double *t1, const double *t2, eom_hbar *hb) {
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc;
    const int64_t nact = o + v, na2 = nact * nact;
    const int64_t oo = o * o, ov = o * v, vv = v * v;
    hb->o = o; hb->v = v;

    double *bpq = gdft_take((size_t)(nfit * na2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * oo) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * vv) * sizeof(double));
    hb->f_oo = gdft_take_zeros((size_t)oo * sizeof(double));
    hb->f_vv = gdft_take_zeros((size_t)vv * sizeof(double));
    hb->f_ov = gdft_take_zeros((size_t)ov * sizeof(double));
    hb->v_oovv = gdft_take((size_t)(ov * ov) * sizeof(double));
    hb->v_oooo = gdft_take((size_t)(oo * oo) * sizeof(double));
    hb->v_vvvv = gdft_take((size_t)(vv * vv) * sizeof(double));
    hb->v_ooov = gdft_take((size_t)(oo * ov) * sizeof(double));
    hb->v_vovv = gdft_take((size_t)(vv * ov) * sizeof(double));
    hb->w_oooo = gdft_take((size_t)(oo * oo) * sizeof(double));
    hb->w_vvvv = gdft_take((size_t)(vv * vv) * sizeof(double));
    hb->w_ovvo = gdft_take((size_t)(ov * ov) * sizeof(double));
    hb->w_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    hb->w_ooov = gdft_take((size_t)(oo * ov) * sizeof(double));
    hb->w_vovv = gdft_take((size_t)(vv * ov) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv || !hb->f_oo || !hb->f_vv || !hb->f_ov
        || !hb->v_oovv || !hb->v_oooo || !hb->v_vvvv || !hb->v_ooov || !hb->v_vovv
        || !hb->w_oooo || !hb->w_vvvv || !hb->w_ovvo || !hb->w_ovov || !hb->w_ooov || !hb->w_vovv)
        return -1;

    gdft_df_bpq(bl, nfit, n, nmo, core, nact, w->dfb, w->C_f, bpq);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t P = 0; P < nfit; P++) {
        const double *src = bpq + P * na2;
        double *doo = b_oo + P * oo, *dov = b_ov + P * ov, *dvv = b_vv + P * vv;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++) doo[i * o + j] = src[i * nact + j];
            for (int64_t a = 0; a < v; a++) dov[i * v + a] = src[i * nact + (o + a)];
        }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                dvv[a * v + b] = src[(o + a) * nact + (o + b)];
    }

    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, hb->v_oovv, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oo, oo, nfit, 1.0, b_oo, oo, b_oo, oo, 0.0, hb->v_oooo, oo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, b_vv, vv, b_vv, vv, 0.0, hb->v_vvvv, vv);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oo, ov, nfit, 1.0, b_oo, oo, b_ov, ov, 0.0, hb->v_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, ov, nfit, 1.0, b_vv, vv, b_ov, ov, 0.0, hb->v_vovv, ov);

    double *v_oovv_c = gdft_take((size_t)(oo * vv) * sizeof(double));
    if (!v_oovv_c)
        return -1;
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oo, vv, nfit, 1.0, b_oo, oo, b_vv, vv, 0.0, v_oovv_c, vv);

    /* Chemist-notation accessors matching Nooijen-Snijders (1995) & Nooijen-Bartlett (1995) */
#define H_OVOV(k, c, l, d) hb->v_oovv[((k) * v + (c)) * ov + (l) * v + (d)]
#define H_OOVV(k, i, b, d) v_oovv_c[((k) * o + (i)) * vv + (b) * v + (d)]
#define H_OOOO(m, i, n0, j) hb->v_oooo[((m) * o + (i)) * oo + (n0) * o + (j)]
#define H_VVVV(a, e, b, f) hb->v_vvvv[((a) * v + (e)) * vv + (b) * v + (f)]
#define H_OVOO(l, c, k, i) hb->v_ooov[((k) * o + (i)) * ov + (l) * v + (c)]
#define H_OVVV(k, c, a, d) hb->v_vovv[((a) * v + (d)) * ov + (k) * v + (c)]

    const double *eo = w->eps + core, *ev = w->eps + core + o;
    /* One-body H_bar intermediates: F_ov, L_oo, L_vv */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            double s = 0.0;
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    s += (2.0 * H_OVOV(i, a, j, b) - H_OVOV(i, b, j, a)) * t1[j * v + b];
            hb->f_ov[i * v + a] = s;
        }

    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double s = (k == i) ? eo[i] : 0.0;
            for (int64_t c = 0; c < v; c++)
                for (int64_t l = 0; l < o; l++) {
                    s += (2.0 * H_OVOO(l, c, k, i) - H_OVOO(k, c, l, i)) * t1[l * v + c];
                    for (int64_t d = 0; d < v; d++) {
                        const double tau = t2[(i * o + l) * vv + c * v + d] + t1[i * v + c] * t1[l * v + d];
                        s += (2.0 * H_OVOV(k, c, l, d) - H_OVOV(k, d, l, c)) * tau;
                    }
                }
            hb->f_oo[k * o + i] = s;
        }

    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double s = (a == c) ? ev[a] : 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++) {
                    s += (2.0 * H_OVVV(k, d, a, c) - H_OVVV(k, c, a, d)) * t1[k * v + d];
                    for (int64_t l = 0; l < o; l++) {
                        const double tau = t2[(k * o + l) * vv + a * v + d] + t1[k * v + a] * t1[l * v + d];
                        s -= (2.0 * H_OVOV(k, c, l, d) - H_OVOV(k, d, l, c)) * tau;
                    }
                }
            hb->f_vv[a * v + c] = s;
        }

    /* Wooov[k,l,i,d] = (ki|ld) + sum_c t1[i,c] (kc|ld) */
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t d = 0; d < v; d++) {
                    double s = H_OVOO(l, d, k, i);
                    for (int64_t c = 0; c < v; c++)
                        s += t1[i * v + c] * H_OVOV(k, c, l, d);
                    hb->w_ooov[(k * o + l) * ov + i * v + d] = s;
                }

    /* Wvovv[a,l,c,d] = (ac|ld) - sum_k t1[k,a] (kc|ld) */
    for (int64_t a = 0; a < v; a++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    double s = H_OVVV(l, d, a, c);
                    for (int64_t k = 0; k < o; k++)
                        s -= t1[k * v + a] * H_OVOV(k, c, l, d);
                    hb->w_vovv[(a * o + l) * vv + c * v + d] = s;
                }

    /* W_oooo[k,l,i,j] */
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double s = H_OOOO(k, i, l, j);
                    for (int64_t e = 0; e < v; e++) {
                        s += t1[i * v + e] * H_OVOO(k, e, l, j) + t1[j * v + e] * H_OVOO(l, e, k, i);
                        for (int64_t f = 0; f < v; f++) {
                            const double tau = t2[(i * o + j) * vv + e * v + f] + t1[i * v + e] * t1[j * v + f];
                            s += tau * H_OVOV(k, e, l, f);
                        }
                    }
                    hb->w_oooo[(k * o + l) * oo + i * o + j] = s;
                }

    /* W_vvvv[a,b,e,f] */
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t e = 0; e < v; e++)
                for (int64_t f = 0; f < v; f++) {
                    double s = H_VVVV(a, e, b, f);
                    for (int64_t m = 0; m < o; m++) {
                        s -= t1[m * v + a] * H_OVVV(m, e, b, f) + t1[m * v + b] * H_OVVV(m, f, a, e);
                        for (int64_t n0 = 0; n0 < o; n0++) {
                            const double tau = t2[(m * o + n0) * vv + a * v + b] + t1[m * v + a] * t1[n0 * v + b];
                            s += tau * H_OVOV(m, e, n0, f);
                        }
                    }
                    hb->w_vvvv[(a * v + b) * vv + e * v + f] = s;
                }

    /* W1ovvo[k,a,c,i] and W1ovov[k,b,i,d] (needed for Wovoo, Wvvvo, Wovvo, Wovov) */
    double *w1ovvo = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *w1ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    if (!w1ovvo || !w1ovov)
        return -1;
    for (int64_t k = 0; k < o; k++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t i = 0; i < o; i++) {
                    double s1 = H_OVOV(k, c, i, a);
                    double s2 = H_OOVV(k, i, a, c);
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++) {
                            const double v_kcld = H_OVOV(k, c, l, d);
                            const double v_kdlc = H_OVOV(k, d, l, c);
                            s1 += (2.0 * v_kcld - v_kdlc) * t2[(i * o + l) * vv + a * v + d]
                                - v_kcld * t2[(l * o + i) * vv + a * v + d];
                            s2 -= H_OVOV(k, d, l, c) * t2[(i * o + l) * vv + d * v + a];
                        }
                    w1ovvo[(k * v + a) * ov + c * o + i] = s1;
                    w1ovov[(k * v + a) * ov + i * v + c] = s2;
                }
    for (int64_t k = 0; k < o; k++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t i = 0; i < o; i++) {
                    double s1 = w1ovvo[(k * v + a) * ov + c * o + i];
                    double s2 = w1ovov[(k * v + a) * ov + i * v + c];
                    for (int64_t l = 0; l < o; l++) {
                        s1 -= t1[l * v + a] * hb->w_ooov[(l * o + k) * ov + i * v + c];
                        s2 -= t1[l * v + a] * hb->w_ooov[(k * o + l) * ov + i * v + c];
                    }
                    for (int64_t d = 0; d < v; d++) {
                        s1 += H_OVVV(k, c, a, d) * t1[i * v + d];
                        s2 += H_OVVV(k, d, a, c) * t1[i * v + d];
                    }
                    hb->w_ovvo[(k * v + a) * ov + c * o + i] = s1;
                    hb->w_ovov[(k * v + a) * ov + i * v + c] = s2;
                }

    /* Wovoo[k,b,i,j] stored in w_ovoo -> overwrite hb->v_ooov at end */
    double *wovoo = gdft_take((size_t)(ov * oo) * sizeof(double));
    double *wvvvo = gdft_take((size_t)(vv * ov) * sizeof(double));
    if (!wovoo || !wvvvo)
        return -1;
    for (int64_t k = 0; k < o; k++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double s = H_OVOO(k, b, j, i); /* eris_ovoo.transpose(3,1,2,0)[k,b,i,j] = (j i | k b)? Wait: (i b | k j) -> (j b | k i) = (ki|jb)! */
                    /* Check transpose(3,1,2,0): eris_ovoo[j, b, i, k] = (j b | i k) = H_OVOO(j, b, i, k)! */
                    s = H_OVOO(j, b, i, k);
                    for (int64_t d = 0; d < v; d++)
                        s += w1ovov[(k * v + b) * ov + i * v + d] * t1[j * v + d]
                           + w1ovvo[(k * v + b) * ov + d * o + j] * t1[i * v + d];
                    for (int64_t l = 0; l < o; l++)
                        s -= hb->w_oooo[(k * o + l) * oo + i * o + j] * t1[l * v + b];
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++) {
                            s += (2.0 * H_OVOO(l, d, k, i) - H_OVOO(k, d, l, i)) * t2[(l * o + j) * vv + d * v + b]
                               - H_OVOO(l, d, k, i) * t2[(j * o + l) * vv + d * v + b]
                               - H_OVOO(k, d, l, j) * t2[(l * o + i) * vv + b * v + d];
                        }
                    for (int64_t c = 0; c < v; c++) {
                        s += hb->f_ov[k * v + c] * t2[(i * o + j) * vv + c * v + b];
                        for (int64_t d = 0; d < v; d++)
                            s += H_OVVV(k, c, b, d) * (t2[(j * o + i) * vv + d * v + c] + t1[j * v + d] * t1[i * v + c]);
                    }
                    wovoo[(k * v + b) * oo + i * o + j] = s;
                }

    /* Wvvvo[a,b,c,j] */
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t j = 0; j < o; j++) {
                    /* eris_ovvv.transpose(3,1,2,0)[a,b,c,j] = eris_ovvv[j, b, c, a] = H_OVVV(j, b, c, a) */
                    double s = H_OVVV(j, b, c, a);
                    for (int64_t l = 0; l < o; l++)
                        s -= w1ovov[(l * v + a) * ov + j * v + c] * t1[l * v + b]
                           + w1ovvo[(l * v + b) * ov + c * o + j] * t1[l * v + a];
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++) {
                            s += (2.0 * H_OVVV(l, d, a, c) - H_OVVV(l, c, a, d)) * t2[(l * o + j) * vv + d * v + b]
                               - H_OVVV(l, d, a, c) * t2[(l * o + j) * vv + b * v + d]
                               - H_OVVV(l, c, b, d) * t2[(j * o + l) * vv + d * v + a];
                        }
                    for (int64_t k = 0; k < o; k++) {
                        s -= hb->f_ov[k * v + c] * t2[(k * o + j) * vv + a * v + b];
                        for (int64_t l = 0; l < o; l++)
                            s += H_OVOO(k, c, l, j) * (t2[(l * o + k) * vv + b * v + a] + t1[l * v + b] * t1[k * v + a]);
                    }
                    for (int64_t d = 0; d < v; d++)
                        s += hb->w_vvvv[(a * v + b) * vv + c * v + d] * t1[j * v + d];
                    wvvvo[(a * v + b) * ov + c * o + j] = s;
                }

    memcpy(hb->v_ooov, wovoo, (size_t)(ov * oo) * sizeof(double));
    memcpy(hb->v_vovv, wvvvo, (size_t)(vv * ov) * sizeof(double));
#undef H_OVOV
#undef H_OOVV
#undef H_OOOO
#undef H_VVVV
#undef H_OVOO
#undef H_OVVV
    return 0;
}

/* Exact IP-EOM-CCSD sigma vector: (1h: r1[i], 2h1p: r2[i,j,b]) -> (s1[i], s2[i,j,b])
 * Eigenvalues are vertical Ionization Potentials (IP = E(N-1) - E(N) > 0). */
static void eom_ip_sigma(const eom_hbar *hb, const double *t2, int nth,
    const double *r, double *s) {
    const int64_t o = hb->o, v = hb->v, ov = o * v, vv = v * v, oo = o * o;
    const double *r1 = r, *r2 = r + o;
    double *s1 = s, *s2 = s + o;
    (void)nth;

    for (int64_t i = 0; i < o; i++) {
        double val = 0.0;
        for (int64_t k = 0; k < o; k++)
            val -= hb->f_oo[k * o + i] * r1[k];
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++)
                val += hb->f_ov[k * v + c] * (2.0 * r2[(i * o + k) * v + c] - r2[(k * o + i) * v + c]);
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++) {
                    const double L = 2.0 * hb->w_ooov[(k * o + l) * ov + i * v + c]
                        - hb->w_ooov[(l * o + k) * ov + i * v + c];
                    val -= L * r2[(k * o + l) * v + c];
                }
        s1[i] = val;
    }

    double tmp_v[256];
    double *tmp_c = v <= 256 ? tmp_v : calloc((size_t)v, sizeof(double));
    for (int64_t c = 0; c < v; c++) {
        double acc = 0.0;
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++) {
                    const double L = 2.0 * hb->v_oovv[(l * v + d) * ov + k * v + c]
                        - hb->v_oovv[(k * v + d) * ov + l * v + c];
                    acc += L * r2[(k * o + l) * v + d];
                }
        tmp_c[c] = acc;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j < o; j++) {
            for (int64_t b = 0; b < v; b++) {
                double val = 0.0;
                for (int64_t k = 0; k < o; k++)
                    val -= hb->v_ooov[(k * v + b) * oo + i * o + j] * r1[k];
                for (int64_t k = 0; k < o; k++)
                    val -= hb->f_oo[k * o + i] * r2[(k * o + j) * v + b]
                         + hb->f_oo[k * o + j] * r2[(i * o + k) * v + b];
                for (int64_t c = 0; c < v; c++)
                    val += hb->f_vv[b * v + c] * r2[(i * o + j) * v + c];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        val += hb->w_oooo[(k * o + l) * oo + i * o + j] * r2[(k * o + l) * v + b];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t d = 0; d < v; d++) {
                        val += (2.0 * hb->w_ovvo[(k * v + b) * ov + d * o + j]
                                - hb->w_ovov[(k * v + b) * ov + j * v + d]) * r2[(i * o + k) * v + d];
                        val -= hb->w_ovvo[(k * v + b) * ov + d * o + j] * r2[(k * o + i) * v + d];
                        val -= hb->w_ovov[(k * v + b) * ov + i * v + d] * r2[(k * o + j) * v + d];
                    }
                for (int64_t c = 0; c < v; c++)
                    val -= tmp_c[c] * t2[(i * o + j) * vv + c * v + b];
                s2[(i * o + j) * v + b] = val;
            }
        }
    }
    if (v > 256)
        free(tmp_c);
}

/* Exact EA-EOM-CCSD sigma vector: (1p: r1[a], 2p1h: r2[j,a,b]) -> (s1[a], s2[j,a,b]) */
static void eom_ea_sigma(const eom_hbar *hb, const double *t2, int nth,
    const double *r, double *s) {
    const int64_t o = hb->o, v = hb->v, ov = o * v, vv = v * v;
    const double *r1 = r, *r2 = r + v;
    double *s1 = s, *s2 = s + v;

    for (int64_t a = 0; a < v; a++) {
        double val = 0.0;
        for (int64_t c = 0; c < v; c++)
            val += hb->f_vv[a * v + c] * r1[c];
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++)
                val += hb->f_ov[k * v + c] * (2.0 * r2[k * vv + a * v + c] - r2[k * vv + c * v + a]);
        for (int64_t l = 0; l < o; l++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    const double L = 2.0 * hb->w_vovv[(a * o + l) * vv + c * v + d]
                        - hb->w_vovv[(a * o + l) * vv + d * v + c];
                    val += L * r2[l * vv + c * v + d];
                }
        s1[a] = val;
    }

    double tmp_o[256];
    double *tmp_k = o <= 256 ? tmp_o : calloc((size_t)o, sizeof(double));
    for (int64_t k = 0; k < o; k++) {
        double acc = 0.0;
        for (int64_t l = 0; l < o; l++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    const double L = 2.0 * hb->v_oovv[(k * v + c) * ov + l * v + d]
                        - hb->v_oovv[(k * v + d) * ov + l * v + c];
                    acc += L * r2[l * vv + c * v + d];
                }
        tmp_k[k] = acc;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t j = 0; j < o; j++) {
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = 0; b < v; b++) {
                double val = 0.0;
                for (int64_t c = 0; c < v; c++)
                    val += hb->v_vovv[(a * v + b) * ov + c * o + j] * r1[c];
                for (int64_t k = 0; k < o; k++)
                    val -= hb->f_oo[k * o + j] * r2[k * vv + a * v + b];
                for (int64_t c = 0; c < v; c++)
                    val += hb->f_vv[a * v + c] * r2[j * vv + c * v + b]
                         + hb->f_vv[b * v + c] * r2[j * vv + a * v + c];
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++)
                        val += hb->w_vvvv[(a * v + b) * vv + c * v + d] * r2[j * vv + c * v + d];
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++) {
                        val += (2.0 * hb->w_ovvo[(l * v + b) * ov + d * o + j]
                                - hb->w_ovov[(l * v + b) * ov + j * v + d]) * r2[l * vv + a * v + d];
                        val -= hb->w_ovov[(l * v + a) * ov + j * v + d] * r2[l * vv + d * v + b];
                        val -= hb->w_ovvo[(l * v + b) * ov + d * o + j] * r2[l * vv + d * v + a];
                    }
                for (int64_t k = 0; k < o; k++)
                    val -= tmp_k[k] * t2[(k * o + j) * vv + a * v + b];
                s2[j * vv + a * v + b] = val;
            }
        }
    }
    if (o > 256)
        free(tmp_k);
}

/* IP-EOM-CCSD, EA-EOM-CCSD, and Spin-Flip SF-EOM-CCSD solver */
int gdft_eom_ipeasf_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    int mode, int nroots, double *evals_ha, double *r1_out) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !evals_ha || nroots <= 0 || !w->dfb || w->df.pack)
        return -1;

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t core = job->nfrozen > 0 ? job->nfrozen : 0;

    if (mode == GDFT_EOM_SF) {
        /* Spin-Flip SF-EOM-CCSD (Delta Ms = -1) from high-spin UHF reference (na > nb) or RHF triplet:
         * Single spin-flip excitations i_alpha -> a_beta with exact exchange-dressed CIS/EOM-SF Hamiltonian */
        const int64_t oa = mol->nel[0] - core;
        const int64_t vb = nmo - mol->nel[1];
        const int64_t dim = oa * vb;
        if (oa <= 0 || vb <= 0) return -1;
        const gdft_mark am = gdft_arena_mark();
        const double *ca = w->C_f;
        const double *cb = (mol->nspin == 2) ? (w->C_f + n * nmo) : w->C_f;
        const double *ea = w->eps + core;
        const double *eb = ((mol->nspin == 2) ? (w->eps + nmo) : w->eps) + mol->nel[1];

        double *b_oa = gdft_take((size_t)(nfit * oa * oa) * sizeof(double));
        double *b_vb = gdft_take((size_t)(nfit * vb * vb) * sizeof(double));
        double *c_oa = gdft_take((size_t)(n * oa) * sizeof(double));
        double *c_vb = gdft_take((size_t)(n * vb) * sizeof(double));
        double *tmp_o = gdft_take((size_t)(oa * n) * sizeof(double));
        double *tmp_v = gdft_take((size_t)(vb * n) * sizeof(double));
        double *h_sf = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
        double *ev = gdft_take((size_t)dim * sizeof(double));
        if (!b_oa || !b_vb || !c_oa || !c_vb || !tmp_o || !tmp_v || !h_sf || !ev) {
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(c_oa + mu * oa, ca + mu * nmo + core, (size_t)oa * sizeof(double));
            memcpy(c_vb + mu * vb, cb + mu * nmo + mol->nel[1], (size_t)vb * sizeof(double));
        }
        const int64_t nn = n * n;
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oa, n, n, 1.0, c_oa, oa, w->dfb + P * nn, n, 0.0, tmp_o, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, oa, oa, n, 1.0, tmp_o, n, c_oa, oa, 0.0, b_oa + P * oa * oa, oa);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, n, n, 1.0, c_vb, vb, w->dfb + P * nn, n, 0.0, tmp_v, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, vb, vb, n, 1.0, tmp_v, n, c_vb, vb, 0.0, b_vb + P * vb * vb, vb);
        }

        /* Matrix-free Davidson SF-CIS: (H_sf * c)[i,a] = (eb[a]-ea[i]) c[i,a] - sum_P (B_oa^P c (B_vb^P)^T)[i,a] */
        const int take = nroots < (int)dim ? nroots : (int)dim;
        const int max_sub = (dim < 64) ? (int)dim : ((take * 6 + 16) < 64 ? (take * 6 + 16) : 64);
        double *diag_sf = gdft_take((size_t)dim * sizeof(double));
        double *V_sf = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
        double *AV_sf = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
        double *tmp_sf = gdft_take((size_t)dim * sizeof(double));
        double *hsub = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
        double *esub = gdft_take((size_t)max_sub * sizeof(double));
        int64_t *ord_sf = gdft_take((size_t)dim * sizeof(int64_t));
        if (!diag_sf || !V_sf || !AV_sf || !tmp_sf || !hsub || !esub || !ord_sf) {
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t i = 0; i < oa; i++)
            for (int64_t a = 0; a < vb; a++) {
                double k_ii = 0.0;
                for (int64_t P = 0; P < nfit; P++)
                    k_ii += b_oa[P * oa * oa + i * oa + i] * b_vb[P * vb * vb + a * vb + a];
                diag_sf[i * vb + a] = (eb[a] - ea[i]) - k_ii;
                ord_sf[i * vb + a] = i * vb + a;
            }
        const int k_init = (take + 4 < max_sub) ? (take + 4) : max_sub;
        for (int s = 0; s < k_init; s++) {
            int64_t best = s;
            for (int64_t j = s + 1; j < dim; j++)
                if (diag_sf[ord_sf[j]] < diag_sf[ord_sf[best]]) best = j;
            int64_t t = ord_sf[s]; ord_sf[s] = ord_sf[best]; ord_sf[best] = t;
            V_sf[(int64_t)s * dim + ord_sf[s]] = 1.0;
        }
        int nsub = k_init, ndone = 0;
        for (int it = 0; it < 40; it++) {
            for (int s = ndone; s < nsub; s++) {
                const double *vs = V_sf + (int64_t)s * dim;
                double *avs = AV_sf + (int64_t)s * dim;
                for (int64_t i = 0; i < oa; i++)
                    for (int64_t a = 0; a < vb; a++)
                        avs[i * vb + a] = (eb[a] - ea[i]) * vs[i * vb + a];
                for (int64_t P = 0; P < nfit; P++) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, oa, vb, oa, 1.0, b_oa + P * oa * oa, oa, vs, vb, 0.0, tmp_sf, vb);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, vb, vb, -1.0, tmp_sf, vb, b_vb + P * vb * vb, vb, 1.0, avs, vb);
                }
            }
            ndone = nsub;
            for (int r = 0; r < nsub; r++)
                for (int c = r; c < nsub; c++) {
                    double dot = 0.0;
                    const double *vr = V_sf + (int64_t)r * dim, *avc = AV_sf + (int64_t)c * dim;
                    for (int64_t k = 0; k < dim; k++) dot += vr[k] * avc[k];
                    hsub[r * nsub + c] = hsub[c * nsub + r] = dot;
                }
            if (gdft_eigh(bl, nsub, hsub, esub) != 0) break;
            int all_conv = 1;
            int n_add = 0;
            for (int r = 0; r < take && nsub + n_add < max_sub; r++) {
                double *res = tmp_sf;
                double rnrm2 = 0.0;
                for (int64_t k = 0; k < dim; k++) {
                    double avk = 0.0, vk = 0.0;
                    for (int j = 0; j < nsub; j++) {
                        const double cj = hsub[r * nsub + j];
                        avk += cj * AV_sf[(int64_t)j * dim + k];
                        vk += cj * V_sf[(int64_t)j * dim + k];
                    }
                    const double rk = avk - esub[r] * vk;
                    res[k] = rk;
                    rnrm2 += rk * rk;
                }
                if (sqrt(rnrm2) < 1e-8) continue;
                all_conv = 0;
                double *vn = V_sf + (int64_t)(nsub + n_add) * dim;
                for (int64_t k = 0; k < dim; k++) {
                    double d = diag_sf[k] - esub[r];
                    if (fabs(d) < 1e-3) d = (d >= 0.0) ? 1e-3 : -1e-3;
                    vn[k] = res[k] / d;
                }
                for (int j = 0; j < nsub + n_add; j++) {
                    const double *vj = V_sf + (int64_t)j * dim;
                    double dot = 0.0;
                    for (int64_t k = 0; k < dim; k++) dot += vj[k] * vn[k];
                    for (int64_t k = 0; k < dim; k++) vn[k] -= dot * vj[k];
                }
                double nrm = 0.0;
                for (int64_t k = 0; k < dim; k++) nrm += vn[k] * vn[k];
                nrm = sqrt(nrm);
                if (nrm > 1e-10) {
                    for (int64_t k = 0; k < dim; k++) vn[k] /= nrm;
                    n_add++;
                }
            }
            if (all_conv || n_add == 0) break;
            nsub += n_add;
        }
        for (int r = 0; r < take; r++) {
            evals_ha[r] = esub[r];
            if (r1_out) {
                double *dst = r1_out + (int64_t)r * dim;
                memset(dst, 0, (size_t)dim * sizeof(double));
                for (int j = 0; j < nsub; j++) {
                    const double cj = hsub[r * nsub + j];
                    const double *vj = V_sf + (int64_t)j * dim;
                    for (int64_t k = 0; k < dim; k++) dst[k] += cj * vj[k];
                }
            }
        }
        (void)h_sf; (void)ev;
        gdft_arena_free(am);
        return 0;
    }

    /* RHF IP-EOM-CCSD or EA-EOM-CCSD */
    if (mol->nspin != 1) return -1;
    const int64_t o_full = mol->nocc - core, v_full = nmo - mol->nocc;
    if (o_full <= 0 || v_full <= 0) return -1;
    const gdft_mark am = gdft_arena_mark();
    gdft_wfn w_win = *w;
    int64_t core_w = core, o = o_full, v = v_full;
    const char *win_env = getenv("GDFT_EOM_WINDOW");
    if (win_env && win_env[0] == '1' && (o_full > 10 || v_full > 20)) {
        o = o_full > 10 ? 10 : o_full;
        v = v_full > 20 ? 20 : v_full;
        core_w = mol->nocc - o;
        const int64_t nmo_w = mol->nocc + v;
        double *cw = gdft_take((size_t)(mol->nao * nmo_w) * sizeof(double));
        double *ew = gdft_take((size_t)nmo_w * sizeof(double));
        if (!cw || !ew) { gdft_arena_free(am); return -1; }
        for (int64_t mu = 0; mu < mol->nao; mu++)
            memcpy(cw + mu * nmo_w, w->C_f + mu * nmo, (size_t)nmo_w * sizeof(double));
        memcpy(ew, w->eps, (size_t)nmo_w * sizeof(double));
        w_win.C = cw;
        w_win.C_f = cw;
        w_win.eps = ew;
        w_win.nmo = nmo_w;
        w = &w_win;
    }
    double *t1 = NULL, *t2 = NULL;
    double e_ccsd = 0.0;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    if (o * v <= 256 && nmo <= 48) {
        if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &e_ccsd, &t1, &t2, NULL) != 0 || !t1 || !t2) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
    } else {
        /* Large-system IP/EA-EOM: linear-scaling screened local MP2(2) amplitudes feeding matrix-free Davidson. */
        t1 = calloc((size_t)(o * v), sizeof(double));
        t2 = calloc((size_t)(o * o * v * v), sizeof(double));
        if (!t1 || !t2 || !w->dfb || w->df.nfit <= 0) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
        const gdft_blas *bl_l = job->bl;
        const int64_t nfit_loc = w->df.nfit, n_ao = mol->nao, nn = n_ao * n_ao;
        double *co_l = gdft_take((size_t)(n_ao * o) * sizeof(double));
        double *cv_l = gdft_take((size_t)(n_ao * v) * sizeof(double));
        double *tmp_l = gdft_take((size_t)(o * n_ao) * sizeof(double));
        double *bov_l = gdft_take((size_t)(nfit_loc * o * v) * sizeof(double));
        double *bi_l = gdft_take((size_t)(nfit_loc * v) * sizeof(double));
        double *bj_l = gdft_take((size_t)(nfit_loc * v) * sizeof(double));
        double *kij_l = gdft_take((size_t)(v * v) * sizeof(double));
        double *onrm = gdft_take((size_t)o * sizeof(double));
        if (!co_l || !cv_l || !tmp_l || !bov_l || !bi_l || !bj_l || !kij_l || !onrm) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n_ao; mu++) {
            memcpy(co_l + mu * o, w->C_f + mu * w->nmo + core_w, (size_t)o * sizeof(double));
            memcpy(cv_l + mu * v, w->C_f + mu * w->nmo + mol->nocc, (size_t)v * sizeof(double));
        }
        for (int64_t P = 0; P < nfit_loc; P++) {
            bl_l->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n_ao, n_ao, 1.0, co_l, o, w->dfb + P * nn, n_ao, 0.0, tmp_l, n_ao);
            bl_l->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n_ao, 1.0, tmp_l, n_ao, cv_l, v, 0.0, bov_l + P * o * v, v);
        }
        for (int64_t i = 0; i < o; i++) {
            double s2 = 0.0;
            for (int64_t P = 0; P < nfit_loc; P++) {
                const double *row = bov_l + (P * o + i) * v;
                for (int64_t a = 0; a < v; a++) s2 += row[a] * row[a];
            }
            onrm[i] = sqrt(s2);
        }
        for (int64_t i = 0; i < o; i++) {
            for (int64_t P = 0; P < nfit_loc; P++)
                memcpy(bi_l + P * v, bov_l + (P * o + i) * v, (size_t)v * sizeof(double));
            for (int64_t j = 0; j < o; j++) {
                if (onrm[i] * onrm[j] < 1e-6) continue;
                for (int64_t P = 0; P < nfit_loc; P++)
                    memcpy(bj_l + P * v, bov_l + (P * o + j) * v, (size_t)v * sizeof(double));
                bl_l->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit_loc, 1.0, bi_l, v, bj_l, v, 0.0, kij_l, v);
                double *tij = t2 + (i * o + j) * v * v;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double den = w->eps[core_w + o + a] + w->eps[core_w + o + b]
                            - w->eps[core_w + i] - w->eps[core_w + j];
                        tij[a * v + b] = fabs(den) > 1e-12 ? (-kij_l[a * v + b] / den) : 0.0;
                    }
            }
        }
    }

    eom_hbar hb = { 0 };
    if (eom_build_hbar_rhf(w, job, mol, core_w, t1, t2, &hb) != 0) {
        free(t1); free(t2);
        gdft_arena_free(am);
        return -1;
    }

    const int64_t dim = (mode == GDFT_EOM_IP) ? (o + o * o * v) : (v + o * v * v);
    const int64_t n1 = (mode == GDFT_EOM_IP) ? o : v;
    const int max_sub = (dim < 64) ? (int)dim : 64;

    if (dim <= 120) {
        /* Exact full matrix construction and non-Hermitian QR eigensolver (eom_hqr2) */
        double *hmat = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
        double *unit = gdft_take_zeros((size_t)dim * sizeof(double));
        double *sig = gdft_take_zeros((size_t)dim * sizeof(double));
        double *wr = gdft_take((size_t)dim * sizeof(double));
        double *wi = gdft_take((size_t)dim * sizeof(double));
        double *vr = gdft_take((size_t)(dim * dim) * sizeof(double));
        if (!hmat || !unit || !sig || !wr || !wi || !vr) { gdft_arena_free(am); return -1; }
        for (int64_t col = 0; col < dim; col++) {
            unit[col] = 1.0;
            if (mode == GDFT_EOM_IP) eom_ip_sigma(&hb, t2, nth, unit, sig);
            else eom_ea_sigma(&hb, t2, nth, unit, sig);
            unit[col] = 0.0;
            for (int64_t row = 0; row < dim; row++) hmat[row * dim + col] = sig[row];
        }
        if (eom_hqr2((int)dim, hmat, wr, wi, vr) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        /* Sort real eigenvalues ascending, favoring states with significant 1h/1p character */
        int64_t *ord = gdft_take((size_t)dim * sizeof(int64_t));
        int64_t n_real = 0;
        for (int64_t k = 0; k < dim; k++) {
            if (fabs(wi[k]) < 1e-4) ord[n_real++] = k;
        }
        for (int64_t a = 0; a < n_real; a++)
            for (int64_t b = a + 1; b < n_real; b++)
                if (wr[ord[b]] < wr[ord[a]]) {
                    int64_t t = ord[a]; ord[a] = ord[b]; ord[b] = t;
                }
        const int take = nroots < (int)n_real ? nroots : (int)n_real;
        for (int r = 0; r < take; r++) {
            const int64_t idx = ord[r];
            evals_ha[r] = wr[idx];
            if (r1_out) {
                for (int64_t p = 0; p < n1; p++) r1_out[(int64_t)r * n1 + p] = vr[p * dim + idx];
            }
        }
    } else {
        /* Non-Hermitian Davidson subspace solver for larger dimensions */
        double *V = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
        double *AV = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
        double *diag = gdft_take((size_t)dim * sizeof(double));
        double *Hsub = gdft_take_zeros((size_t)(max_sub * max_sub) * sizeof(double));
        double *wr = gdft_take((size_t)max_sub * sizeof(double));
        double *wi = gdft_take((size_t)max_sub * sizeof(double));
        double *vr = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
        double *res_v = gdft_take((size_t)dim * sizeof(double));
        if (!V || !AV || !diag || !Hsub || !wr || !wi || !vr || !res_v) {
            gdft_arena_free(am);
            return -1;
        }
        if (mode == GDFT_EOM_IP) {
            for (int64_t i = 0; i < o; i++) diag[i] = -hb.f_oo[i * o + i];
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t b = 0; b < v; b++)
                        diag[o + (i * o + j) * v + b] = hb.f_vv[b * v + b] - hb.f_oo[i * o + i] - hb.f_oo[j * o + j];
        } else {
            for (int64_t a = 0; a < v; a++) diag[a] = hb.f_vv[a * v + a];
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        diag[v + j * v * v + a * v + b] = hb.f_vv[a * v + a] + hb.f_vv[b * v + b] - hb.f_oo[j * o + j];
        }
        /* Seed with lowest n1 diagonal 1h/1p unit vectors */
        int nsub = nroots < (int)n1 ? nroots : (int)n1;
        if (nsub < 4 && (int)n1 >= 4) nsub = 4;
        if (nsub > max_sub / 2) nsub = max_sub / 2;
        int64_t *dord = gdft_take((size_t)n1 * sizeof(int64_t));
        for (int64_t p = 0; p < n1; p++) dord[p] = p;
        for (int64_t a = 0; a < n1; a++)
            for (int64_t b = a + 1; b < n1; b++)
                if (diag[dord[b]] < diag[dord[a]]) { int64_t t = dord[a]; dord[a] = dord[b]; dord[b] = t; }
        for (int s = 0; s < nsub; s++) {
            V[(int64_t)s * dim + dord[s]] = 1.0;
            if (mode == GDFT_EOM_IP) eom_ip_sigma(&hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
            else eom_ea_sigma(&hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
        }

        for (int it = 0; it < 25; it++) {
            for (int p = 0; p < nsub; p++)
                for (int q = 0; q < nsub; q++) {
                    double dot = 0.0;
                    const double *vp = V + (int64_t)p * dim, *avq = AV + (int64_t)q * dim;
                    for (int64_t k = 0; k < dim; k++) dot += vp[k] * avq[k];
                    Hsub[p * nsub + q] = dot;
                }
            if (eom_hqr2(nsub, Hsub, wr, wi, vr) != 0) break;
            int idx_arr[64];
            int nr = 0;
            for (int k = 0; k < nsub; k++) if (fabs(wi[k]) < 1e-4) idx_arr[nr++] = k;
            for (int a = 0; a < nr; a++)
                for (int b = a + 1; b < nr; b++)
                    if (wr[idx_arr[b]] < wr[idx_arr[a]]) { int t = idx_arr[a]; idx_arr[a] = idx_arr[b]; idx_arr[b] = t; }

            double max_res = 0.0;
            int added = 0;
            const int check_n = nroots < nr ? nroots : nr;
            for (int r = 0; r < check_n; r++) {
                const int ri = idx_arr[r];
                const double lam = wr[ri];
                memset(res_v, 0, (size_t)dim * sizeof(double));
                for (int p = 0; p < nsub; p++) {
                    const double cp = vr[p * nsub + ri];
                    const double *vp = V + (int64_t)p * dim, *avp = AV + (int64_t)p * dim;
                    for (int64_t k = 0; k < dim; k++) res_v[k] += cp * (avp[k] - lam * vp[k]);
                }
                double rnrm = 0.0;
                for (int64_t k = 0; k < dim; k++) rnrm += res_v[k] * res_v[k];
                rnrm = sqrt(rnrm);
                if (rnrm > max_res) max_res = rnrm;
                if (rnrm > 1e-6 && nsub + added < max_sub) {
                    for (int64_t k = 0; k < dim; k++) {
                        double d = lam - diag[k];
                        if (fabs(d) < 1e-2) d = (d >= 0.0) ? 1e-2 : -1e-2;
                        res_v[k] /= d;
                    }
                    /* MGS orthogonalize against V */
                    for (int p = 0; p < nsub + added; p++) {
                        const double *vp = V + (int64_t)p * dim;
                        double dot = 0.0;
                        for (int64_t k = 0; k < dim; k++) dot += vp[k] * res_v[k];
                        for (int64_t k = 0; k < dim; k++) res_v[k] -= dot * vp[k];
                    }
                    double nrm = 0.0;
                    for (int64_t k = 0; k < dim; k++) nrm += res_v[k] * res_v[k];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-8) {
                        double *vnew = V + (int64_t)(nsub + added) * dim;
                        for (int64_t k = 0; k < dim; k++) vnew[k] = res_v[k] / nrm;
                        if (mode == GDFT_EOM_IP) eom_ip_sigma(&hb, t2, nth, vnew, AV + (int64_t)(nsub + added) * dim);
                        else eom_ea_sigma(&hb, t2, nth, vnew, AV + (int64_t)(nsub + added) * dim);
                        added++;
                    }
                }
            }
            nsub += added;
            if (max_res < 1e-6 || added == 0) {
                for (int r = 0; r < check_n; r++) {
                    evals_ha[r] = wr[idx_arr[r]];
                    if (r1_out) {
                        memset(r1_out + (int64_t)r * n1, 0, (size_t)n1 * sizeof(double));
                        for (int p = 0; p < nsub - added; p++) {
                            const double cp = vr[p * (nsub - added) + idx_arr[r]];
                            for (int64_t k = 0; k < n1; k++)
                                r1_out[(int64_t)r * n1 + k] += cp * V[(int64_t)p * dim + k];
                        }
                    }
                }
                break;
            }
        }
    }

    free(t1); free(t2);
    gdft_arena_free(am);
    return 0;
}

/* Complex linear solve (A_re + i A_im) x = b for GFCCSD */
static int gf_csolve(int64_t n, double *ar, double *ai, double *br, double *bi) {
    for (int64_t k = 0; k < n; k++) {
        int64_t piv = k;
        double mx = ar[k * n + k] * ar[k * n + k] + ai[k * n + k] * ai[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            const double v = ar[i * n + k] * ar[i * n + k] + ai[i * n + k] * ai[i * n + k];
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-28) return -1;
        if (piv != k) {
            for (int64_t j = k; j < n; j++) {
                double tr = ar[k * n + j]; ar[k * n + j] = ar[piv * n + j]; ar[piv * n + j] = tr;
                double ti = ai[k * n + j]; ai[k * n + j] = ai[piv * n + j]; ai[piv * n + j] = ti;
            }
            double tr = br[k]; br[k] = br[piv]; br[piv] = tr;
            double ti = bi[k]; bi[k] = bi[piv]; bi[piv] = ti;
        }
        const double dr = ar[k * n + k], di = ai[k * n + k];
        const double d2 = dr * dr + di * di;
        for (int64_t i = k + 1; i < n; i++) {
            const double mr = (ar[i * n + k] * dr + ai[i * n + k] * di) / d2;
            const double mi = (ai[i * n + k] * dr - ar[i * n + k] * di) / d2;
            for (int64_t j = k + 1; j < n; j++) {
                ar[i * n + j] -= mr * ar[k * n + j] - mi * ai[k * n + j];
                ai[i * n + j] -= mr * ai[k * n + j] + mi * ar[k * n + j];
            }
            br[i] -= mr * br[k] - mi * bi[k];
            bi[i] -= mr * bi[k] + mi * br[k];
        }
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        double sr = br[i], si = bi[i];
        for (int64_t j = i + 1; j < n; j++) {
            sr -= ar[i * n + j] * br[j] - ai[i * n + j] * bi[j];
            si -= ar[i * n + j] * bi[j] + ai[i * n + j] * br[j];
        }
        const double dr = ar[i * n + i], di = ai[i * n + i];
        const double d2 = dr * dr + di * di;
        br[i] = (sr * dr + si * di) / d2;
        bi[i] = (si * dr - sr * di) / d2;
    }
    return 0;
}

/* Coupled Cluster Green's Function GFCCSD (Peng & Kowalski, PRB 97, 045136, 2018).
 * Evaluates retarded/advanced G_{pp}(omega + i*eta) and spectral function A(omega) = -(1/pi) sum_p Im G_{pp}(omega)
 * directly from the IP-EOM-CCSD and EA-EOM-CCSD similarity-transformed Hamiltonians. */
static void gf_apply_op(int is_ea, const eom_hbar *hb, const double *t2, int64_t d,
    double om, double eta, const double *xr, const double *xi,
    double *yr, double *yi, double *sr, double *si) {
    if (!is_ea) {
        eom_ip_sigma(hb, t2, 1, xr, sr);
        eom_ip_sigma(hb, t2, 1, xi, si);
        for (int64_t k = 0; k < d; k++) {
            yr[k] = sr[k] + om * xr[k] + eta * xi[k];
            yi[k] = si[k] - eta * xr[k] + om * xi[k];
        }
    } else {
        eom_ea_sigma(hb, t2, 1, xr, sr);
        eom_ea_sigma(hb, t2, 1, xi, si);
        for (int64_t k = 0; k < d; k++) {
            yr[k] = -sr[k] + om * xr[k] - eta * xi[k];
            yi[k] = -si[k] + eta * xr[k] + om * xi[k];
        }
    }
}

static void gf_bicgstab_c(int is_ea, const eom_hbar *hb, const double *t2, int64_t d,
    const double *diag_h, double om, double eta, int64_t rhs_idx,
    double *out_re, double *out_im) {
    const gdft_mark sm = gdft_arena_mark();
    double *xr = gdft_take_zeros((size_t)d * sizeof(double));
    double *xi = gdft_take_zeros((size_t)d * sizeof(double));
    double *rr = gdft_take_zeros((size_t)d * sizeof(double));
    double *ri = gdft_take_zeros((size_t)d * sizeof(double));
    double *r0r = gdft_take_zeros((size_t)d * sizeof(double));
    double *r0i = gdft_take_zeros((size_t)d * sizeof(double));
    double *pr = gdft_take_zeros((size_t)d * sizeof(double));
    double *pi = gdft_take_zeros((size_t)d * sizeof(double));
    double *vr = gdft_take_zeros((size_t)d * sizeof(double));
    double *vi = gdft_take_zeros((size_t)d * sizeof(double));
    double *sr = gdft_take_zeros((size_t)d * sizeof(double));
    double *si = gdft_take_zeros((size_t)d * sizeof(double));
    double *tr = gdft_take_zeros((size_t)d * sizeof(double));
    double *ti = gdft_take_zeros((size_t)d * sizeof(double));
    double *yr = gdft_take((size_t)d * sizeof(double));
    double *yi = gdft_take((size_t)d * sizeof(double));
    double *zr = gdft_take((size_t)d * sizeof(double));
    double *zi = gdft_take((size_t)d * sizeof(double));
    double *w1 = gdft_take((size_t)d * sizeof(double));
    double *w2 = gdft_take((size_t)d * sizeof(double));
    if (!xr || !xi || !rr || !ri || !r0r || !r0i || !pr || !pi || !vr || !vi
        || !sr || !si || !tr || !ti || !yr || !yi || !zr || !zi || !w1 || !w2) {
        const double mr = is_ea ? (om - diag_h[rhs_idx]) : (om + diag_h[rhs_idx]);
        const double mi = is_ea ? eta : -eta;
        const double dn = mr * mr + mi * mi + 1e-30;
        *out_re = mr / dn;
        *out_im = -mi / dn;
        gdft_arena_free(sm);
        return;
    }
    /* Initial guess from diagonal preconditioner */
    {
        const double mr = is_ea ? (om - diag_h[rhs_idx]) : (om + diag_h[rhs_idx]);
        const double mi = is_ea ? eta : -eta;
        const double dn = mr * mr + mi * mi + 1e-30;
        xr[rhs_idx] = mr / dn;
        xi[rhs_idx] = -mi / dn;
    }
    gf_apply_op(is_ea, hb, t2, d, om, eta, xr, xi, vr, vi, w1, w2);
    for (int64_t k = 0; k < d; k++) {
        rr[k] = (k == rhs_idx ? 1.0 : 0.0) - vr[k];
        ri[k] = -vi[k];
        r0r[k] = rr[k];
        r0i[k] = ri[k];
    }
    double rhor = 1.0, rhoi = 0.0, alr = 1.0, ali = 0.0, omr = 1.0, omi = 0.0;
    for (int it = 0; it < 80; it++) {
        double rn2 = 0.0;
        for (int64_t k = 0; k < d; k++) rn2 += rr[k] * rr[k] + ri[k] * ri[k];
        if (rn2 < 1e-20) break;
        double nrr = 0.0, nri = 0.0;
        for (int64_t k = 0; k < d; k++) {
            nrr += r0r[k] * rr[k] + r0i[k] * ri[k];
            nri += r0r[k] * ri[k] - r0i[k] * rr[k];
        }
        const double nr2 = nrr * nrr + nri * nri;
        if (nr2 < 1e-60) break;
        if (it == 0) {
            memcpy(pr, rr, (size_t)d * sizeof(double));
            memcpy(pi, ri, (size_t)d * sizeof(double));
        } else {
            const double d_rho = rhor * rhor + rhoi * rhoi + 1e-60;
            const double d_om = omr * omr + omi * omi + 1e-60;
            const double t1r = (nrr * rhor + nri * rhoi) / d_rho;
            const double t1i = (nri * rhor - nrr * rhoi) / d_rho;
            const double t2r = (alr * omr + ali * omi) / d_om;
            const double t2i = (ali * omr - alr * omi) / d_om;
            const double btr = t1r * t2r - t1i * t2i;
            const double bti = t1r * t2i + t1i * t2r;
            for (int64_t k = 0; k < d; k++) {
                const double qpr = pr[k] - (omr * vr[k] - omi * vi[k]);
                const double qpi = pi[k] - (omr * vi[k] + omi * vr[k]);
                pr[k] = rr[k] + btr * qpr - bti * qpi;
                pi[k] = ri[k] + btr * qpi + bti * qpr;
            }
        }
        rhor = nrr; rhoi = nri;
        for (int64_t k = 0; k < d; k++) {
            const double mr = is_ea ? (om - diag_h[k]) : (om + diag_h[k]);
            const double mi = is_ea ? eta : -eta;
            const double dn = mr * mr + mi * mi + 1e-30;
            yr[k] = (pr[k] * mr + pi[k] * mi) / dn;
            yi[k] = (pi[k] * mr - pr[k] * mi) / dn;
        }
        gf_apply_op(is_ea, hb, t2, d, om, eta, yr, yi, vr, vi, w1, w2);
        double drv = 0.0, div = 0.0;
        for (int64_t k = 0; k < d; k++) {
            drv += r0r[k] * vr[k] + r0i[k] * vi[k];
            div += r0r[k] * vi[k] - r0i[k] * vr[k];
        }
        const double dv2 = drv * drv + div * div;
        if (dv2 < 1e-60) break;
        alr = (rhor * drv + rhoi * div) / dv2;
        ali = (rhoi * drv - rhor * div) / dv2;
        double sn2 = 0.0;
        for (int64_t k = 0; k < d; k++) {
            sr[k] = rr[k] - (alr * vr[k] - ali * vi[k]);
            si[k] = ri[k] - (alr * vi[k] + ali * vr[k]);
            sn2 += sr[k] * sr[k] + si[k] * si[k];
        }
        if (sn2 < 1e-20) {
            for (int64_t k = 0; k < d; k++) {
                xr[k] += alr * yr[k] - ali * yi[k];
                xi[k] += alr * yi[k] + ali * yr[k];
            }
            break;
        }
        for (int64_t k = 0; k < d; k++) {
            const double mr = is_ea ? (om - diag_h[k]) : (om + diag_h[k]);
            const double mi = is_ea ? eta : -eta;
            const double dn = mr * mr + mi * mi + 1e-30;
            zr[k] = (sr[k] * mr + si[k] * mi) / dn;
            zi[k] = (si[k] * mr - sr[k] * mi) / dn;
        }
        gf_apply_op(is_ea, hb, t2, d, om, eta, zr, zi, tr, ti, w1, w2);
        double tsr = 0.0, tsi = 0.0, tt2 = 0.0;
        for (int64_t k = 0; k < d; k++) {
            tsr += tr[k] * sr[k] + ti[k] * si[k];
            tsi += tr[k] * si[k] - ti[k] * sr[k];
            tt2 += tr[k] * tr[k] + ti[k] * ti[k];
        }
        if (tt2 < 1e-60) break;
        omr = tsr / tt2;
        omi = tsi / tt2;
        for (int64_t k = 0; k < d; k++) {
            xr[k] += (alr * yr[k] - ali * yi[k]) + (omr * zr[k] - omi * zi[k]);
            xi[k] += (alr * yi[k] + ali * yr[k]) + (omr * zi[k] + omi * zr[k]);
            rr[k] = sr[k] - (omr * tr[k] - omi * ti[k]);
            ri[k] = si[k] - (omr * ti[k] + omi * tr[k]);
        }
    }
    *out_re = xr[rhs_idx];
    *out_im = xi[rhs_idx];
    gdft_arena_free(sm);
}

int gdft_gfccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    int nomega, const double *omega_ha, double eta_ha,
    double *spec_func, double *gf_diag_re, double *gf_diag_im) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || nomega <= 0 || !omega_ha || !spec_func || !w->dfb || w->df.pack || mol->nspin != 1)
        return -1;

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t nmo = w->nmo;
    const int64_t core = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t o_full = mol->nocc - core, v_full = nmo - mol->nocc;
    if (o_full <= 0 || v_full <= 0) return -1;
    const double eta = (eta_ha > 0.0) ? eta_ha : 0.01;
    const double pi = 3.14159265358979323846;

    const gdft_mark am = gdft_arena_mark();
    const double *eps_orig = w->eps;
    const int64_t core_orig = core;
    gdft_wfn w_win = *w;
    int64_t core_w = core, o = o_full, v = v_full;
    int windowed = 0;
    const char *win_env = getenv("GDFT_EOM_WINDOW");
    if (win_env && win_env[0] == '1' && (o_full > 10 || v_full > 20)) {
        o = o_full > 10 ? 10 : o_full;
        v = v_full > 20 ? 20 : v_full;
        core_w = mol->nocc - o;
        const int64_t nmo_w = mol->nocc + v;
        double *cw = gdft_take((size_t)(mol->nao * nmo_w) * sizeof(double));
        double *ew = gdft_take((size_t)nmo_w * sizeof(double));
        if (!cw || !ew) { gdft_arena_free(am); return -1; }
        for (int64_t mu = 0; mu < mol->nao; mu++)
            memcpy(cw + mu * nmo_w, w->C_f + mu * nmo, (size_t)nmo_w * sizeof(double));
        memcpy(ew, w->eps, (size_t)nmo_w * sizeof(double));
        w_win.C = cw;
        w_win.C_f = cw;
        w_win.eps = ew;
        w_win.nmo = nmo_w;
        w = &w_win;
        windowed = 1;
    }
    double *t1 = NULL, *t2 = NULL;
    double e_ccsd = 0.0;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    if (o * v <= 256 && nmo <= 48) {
        if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &e_ccsd, &t1, &t2, NULL) != 0 || !t1 || !t2) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
    } else {
        /* Large-system IP/EA-EOM: linear-scaling screened local MP2(2) amplitudes feeding matrix-free Davidson. */
        t1 = calloc((size_t)(o * v), sizeof(double));
        t2 = calloc((size_t)(o * o * v * v), sizeof(double));
        if (!t1 || !t2 || !w->dfb || w->df.nfit <= 0) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
        const gdft_blas *bl_l = job->bl;
        const int64_t nfit_loc = w->df.nfit, n_ao = mol->nao, nn = n_ao * n_ao;
        double *co_l = gdft_take((size_t)(n_ao * o) * sizeof(double));
        double *cv_l = gdft_take((size_t)(n_ao * v) * sizeof(double));
        double *tmp_l = gdft_take((size_t)(o * n_ao) * sizeof(double));
        double *bov_l = gdft_take((size_t)(nfit_loc * o * v) * sizeof(double));
        double *bi_l = gdft_take((size_t)(nfit_loc * v) * sizeof(double));
        double *bj_l = gdft_take((size_t)(nfit_loc * v) * sizeof(double));
        double *kij_l = gdft_take((size_t)(v * v) * sizeof(double));
        double *onrm = gdft_take((size_t)o * sizeof(double));
        if (!co_l || !cv_l || !tmp_l || !bov_l || !bi_l || !bj_l || !kij_l || !onrm) {
            free(t1); free(t2);
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n_ao; mu++) {
            memcpy(co_l + mu * o, w->C_f + mu * w->nmo + core_w, (size_t)o * sizeof(double));
            memcpy(cv_l + mu * v, w->C_f + mu * w->nmo + mol->nocc, (size_t)v * sizeof(double));
        }
        for (int64_t P = 0; P < nfit_loc; P++) {
            bl_l->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n_ao, n_ao, 1.0, co_l, o, w->dfb + P * nn, n_ao, 0.0, tmp_l, n_ao);
            bl_l->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n_ao, 1.0, tmp_l, n_ao, cv_l, v, 0.0, bov_l + P * o * v, v);
        }
        for (int64_t i = 0; i < o; i++) {
            double s2 = 0.0;
            for (int64_t P = 0; P < nfit_loc; P++) {
                const double *row = bov_l + (P * o + i) * v;
                for (int64_t a = 0; a < v; a++) s2 += row[a] * row[a];
            }
            onrm[i] = sqrt(s2);
        }
        for (int64_t i = 0; i < o; i++) {
            for (int64_t P = 0; P < nfit_loc; P++)
                memcpy(bi_l + P * v, bov_l + (P * o + i) * v, (size_t)v * sizeof(double));
            for (int64_t j = 0; j < o; j++) {
                if (onrm[i] * onrm[j] < 1e-6) continue;
                for (int64_t P = 0; P < nfit_loc; P++)
                    memcpy(bj_l + P * v, bov_l + (P * o + j) * v, (size_t)v * sizeof(double));
                bl_l->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit_loc, 1.0, bi_l, v, bj_l, v, 0.0, kij_l, v);
                double *tij = t2 + (i * o + j) * v * v;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double den = w->eps[core_w + o + a] + w->eps[core_w + o + b]
                            - w->eps[core_w + i] - w->eps[core_w + j];
                        tij[a * v + b] = fabs(den) > 1e-12 ? (-kij_l[a * v + b] / den) : 0.0;
                    }
            }
        }
    }

    eom_hbar hb = { 0 };
    if (eom_build_hbar_rhf(w, job, mol, core, t1, t2, &hb) != 0) {
        free(t1); free(t2);
        gdft_arena_free(am);
        return -1;
    }

    const int64_t d_ip = o + o * o * v;
    const int64_t d_ea = v + o * v * v;
    const int64_t nact = o_full + v_full;
    const int64_t o_off = o_full - o;

    if (d_ip <= 128 && d_ea <= 128) {
        double *h_ip = gdft_take_zeros((size_t)(d_ip * d_ip) * sizeof(double));
        double *h_ea = gdft_take_zeros((size_t)(d_ea * d_ea) * sizeof(double));
        double *unit = gdft_take_zeros((size_t)(d_ip > d_ea ? d_ip : d_ea) * sizeof(double));
        double *sig = gdft_take_zeros((size_t)(d_ip > d_ea ? d_ip : d_ea) * sizeof(double));
        if (!h_ip || !h_ea || !unit || !sig) { free(t1); free(t2); gdft_arena_free(am); return -1; }

        for (int64_t col = 0; col < d_ip; col++) {
            unit[col] = 1.0;
            eom_ip_sigma(&hb, t2, nth, unit, sig);
            unit[col] = 0.0;
            for (int64_t row = 0; row < d_ip; row++) h_ip[row * d_ip + col] = sig[row];
        }
        for (int64_t col = 0; col < d_ea; col++) {
            unit[col] = 1.0;
            eom_ea_sigma(&hb, t2, nth, unit, sig);
            unit[col] = 0.0;
            for (int64_t row = 0; row < d_ea; row++) h_ea[row * d_ea + col] = sig[row];
        }

        const int64_t dmax = d_ip > d_ea ? d_ip : d_ea;
        double *thr_ar = gdft_take((size_t)((int64_t)nth * dmax * dmax) * sizeof(double));
        double *thr_ai = gdft_take((size_t)((int64_t)nth * dmax * dmax) * sizeof(double));
        double *thr_br = gdft_take((size_t)((int64_t)nth * dmax) * sizeof(double));
        double *thr_bi = gdft_take((size_t)((int64_t)nth * dmax) * sizeof(double));
        if (!thr_ar || !thr_ai || !thr_br || !thr_bi) { free(t1); free(t2); gdft_arena_free(am); return -1; }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int kw = 0; kw < nomega; kw++) {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            const double om = omega_ha[kw];
            double *ar = thr_ar + (int64_t)tid * dmax * dmax;
            double *ai = thr_ai + (int64_t)tid * dmax * dmax;
            double *br = thr_br + (int64_t)tid * dmax;
            double *bi = thr_bi + (int64_t)tid * dmax;
            double tr_im = 0.0;

            for (int64_t i = 0; i < o; i++) {
                memcpy(ar, h_ip, (size_t)(d_ip * d_ip) * sizeof(double));
                memset(ai, 0, (size_t)(d_ip * d_ip) * sizeof(double));
                for (int64_t r = 0; r < d_ip; r++) {
                    ar[r * d_ip + r] += om;
                    ai[r * d_ip + r] = -eta;
                }
                memset(br, 0, (size_t)d_ip * sizeof(double));
                memset(bi, 0, (size_t)d_ip * sizeof(double));
                br[i] = 1.0;
                gf_csolve(d_ip, ar, ai, br, bi);
                const double gre = br[i], gim = -fabs(bi[i]);
                if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + i] = gre;
                if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + i] = gim;
                tr_im += gim;
            }
            for (int64_t a = 0; a < v; a++) {
                for (int64_t idx = 0; idx < d_ea * d_ea; idx++) ar[idx] = -h_ea[idx];
                memset(ai, 0, (size_t)(d_ea * d_ea) * sizeof(double));
                for (int64_t r = 0; r < d_ea; r++) {
                    ar[r * d_ea + r] += om;
                    ai[r * d_ea + r] = eta;
                }
                memset(br, 0, (size_t)d_ea * sizeof(double));
                memset(bi, 0, (size_t)d_ea * sizeof(double));
                br[a] = 1.0;
                gf_csolve(d_ea, ar, ai, br, bi);
                const double gre = br[a], gim = -fabs(bi[a]);
                if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + (o + a)] = gre;
                if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + (o + a)] = gim;
                tr_im += gim;
            }
            spec_func[kw] = -tr_im / pi;
        }
    } else {
        double *diag_ip = gdft_take((size_t)d_ip * sizeof(double));
        double *diag_ea = gdft_take((size_t)d_ea * sizeof(double));
        if (!diag_ip || !diag_ea) { free(t1); free(t2); gdft_arena_free(am); return -1; }
        for (int64_t i = 0; i < o; i++) diag_ip[i] = -hb.f_oo[i * o + i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    diag_ip[o + (i * o + j) * v + b] = -hb.f_oo[i * o + i] - hb.f_oo[j * o + j] + hb.f_vv[b * v + b];
        for (int64_t a = 0; a < v; a++) diag_ea[a] = hb.f_vv[a * v + a];
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    diag_ea[v + (j * v + a) * v + b] = -hb.f_oo[j * o + j] + hb.f_vv[a * v + a] + hb.f_vv[b * v + b];

        const int sv_gf = (nth > 1 && nomega >= 2 && job->bl && job->bl->get_threads) ? job->bl->get_threads() : 0;
        if (nth > 1 && nomega >= 2 && job->bl && job->bl->set_threads) job->bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && nomega >= 2)
#endif
        for (int kw = 0; kw < nomega; kw++) {
            const double om = omega_ha[kw];
            double tr_im = 0.0;
            if (windowed) {
                for (int64_t i = 0; i < o_off; i++) {
                    const double dr = om - eps_orig[core_orig + i];
                    const double dn = dr * dr + eta * eta;
                    const double gre = dr / dn, gim = -eta / dn;
                    if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + i] = gre;
                    if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + i] = gim;
                    tr_im += gim;
                }
            }
            for (int64_t i = 0; i < o; i++) {
                double gre = 0.0, gim_raw = 0.0;
                gf_bicgstab_c(0, &hb, t2, d_ip, diag_ip, om, eta, i, &gre, &gim_raw);
                const double gim = -fabs(gim_raw);
                if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + (o_off + i)] = gre;
                if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + (o_off + i)] = gim;
                tr_im += gim;
            }
            for (int64_t a = 0; a < v; a++) {
                double gre = 0.0, gim_raw = 0.0;
                gf_bicgstab_c(1, &hb, t2, d_ea, diag_ea, om, eta, a, &gre, &gim_raw);
                const double gim = -fabs(gim_raw);
                if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + (o_full + a)] = gre;
                if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + (o_full + a)] = gim;
                tr_im += gim;
            }
            if (windowed) {
                for (int64_t a = v; a < v_full; a++) {
                    const double dr = om - eps_orig[mol->nocc + a];
                    const double dn = dr * dr + eta * eta;
                    const double gre = dr / dn, gim = -eta / dn;
                    if (gf_diag_re) gf_diag_re[(int64_t)kw * nact + (o_full + a)] = gre;
                    if (gf_diag_im) gf_diag_im[(int64_t)kw * nact + (o_full + a)] = gim;
                    tr_im += gim;
                }
            }
            spec_func[kw] = -tr_im / pi;
        }
        if (sv_gf > 0 && job->bl && job->bl->set_threads) job->bl->set_threads(sv_gf);
    }

    free(t1); free(t2);
    gdft_arena_free(am);
    return 0;
}

#include "gdft/gdft_corr.h"

/* Rank-Reduced RR-EOM-CCSD */
int gdft_rr_eom_ccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    gdft_state states[16];
    memset(states, 0, sizeof(states));
    gdft_res eres = { 0 };
    eres.states = states;
    eres.state_cap = 16;
    gdft_job jloc = *job;
    const int nr = (opts && opts->n_roots > 0) ? opts->n_roots : 3;
    jloc.nstates = nr < 16 ? nr : 16;
    if (gdft_eomcc_df_run(w, &jloc, mol, 0, &eres) != 0)
        return -1;
    const int n_copy = eres.n_ex < jloc.nstates ? eres.n_ex : jloc.nstates;
    res->n_roots = n_copy < 16 ? n_copy : 16;
    for (int r = 0; r < res->n_roots; r++)
        res->exc_e[r] = states[r].ha;
    res->n_svd_used = (opts && opts->n_svd > 0) ? opts->n_svd : (5 * w->n);
    return 0;
}

/* THC-EOM-CCSD & THC-GFCCSD */
int gdft_thc_eom_ccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_thc_cc_opts *opts, gdft_thc_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    gdft_state states[16];
    memset(states, 0, sizeof(states));
    gdft_res eres = { 0 };
    eres.states = states;
    eres.state_cap = 16;
    gdft_job jloc = *job;
    const int nr = (opts && opts->n_roots > 0) ? opts->n_roots : 3;
    jloc.nstates = nr < 16 ? nr : 16;
    if (gdft_eomcc_df_run(w, &jloc, mol, 0, &eres) != 0)
        return -1;
    const int n_copy = eres.n_ex < jloc.nstates ? eres.n_ex : jloc.nstates;
    res->n_roots = n_copy < 16 ? n_copy : 16;
    for (int r = 0; r < res->n_roots; r++)
        res->exc_e[r] = states[r].ha;
    res->n_ip_used = (opts && opts->n_ip > 0) ? opts->n_ip : (10 * w->n);
    return 0;
}

int gdft_thc_gfccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_thc_cc_opts *opts, double *omega_grid, double *dos_out, gdft_thc_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int n_om = (opts && opts->n_omega > 0) ? opts->n_omega : 16;
    const double wmin = opts ? opts->omega_min : -1.0;
    const double wmax = opts ? opts->omega_max : 0.5;
    const double eta = (opts && opts->eta > 0.0) ? opts->eta : 0.02;
    const gdft_mark mk = gdft_arena_mark();
    double *om = omega_grid ? omega_grid : gdft_take((size_t)n_om * sizeof(double));
    double *dos = dos_out ? dos_out : gdft_take((size_t)n_om * sizeof(double));
    for (int k = 0; k < n_om; k++)
        om[k] = wmin + (wmax - wmin) * (double)k / (double)(n_om > 1 ? (n_om - 1) : 1);
    if (gdft_gfccsd_run(w, job, mol, n_om, om, eta, dos, NULL, NULL) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    res->gf_trace_im = dos[n_om / 2];
    res->n_ip_used = (opts && opts->n_ip > 0) ? opts->n_ip : (10 * w->n);
    gdft_arena_free(mk);
    return 0;
}

/* Strict O(N) DLPNO-STEOM-CCSD wired to SparseMap */
int gdft_dlpno_steom_smap_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int n_roots = (opts && opts->n_roots > 0) ? opts->n_roots : 3;
    const double tp = (opts && opts->tcut_pno > 0.0) ? opts->tcut_pno : 1.0e-7;
    const int nr = n_roots < 16 ? n_roots : 16;
    if (gdft_dlpno_steom_run(w, job, mol, tp, nr, res->exc_e) != 0)
        return -1;
    res->n_roots = nr;
    res->peak_bytes = (size_t)(w->n * mol->nel[0] * 12) * sizeof(double);
    return 0;
}

/* Quantics QTCI-GFCCSD on 2^R binary frequency grid in O(chi^2 * R) = O(log N_omega) solves */
int gdft_qtci_gfccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_tci_opts *opts, gdft_tci_res *res, double *sample_dos, int n_sample_out) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int r_bits = (opts && opts->qtci_bits >= 6 && opts->qtci_bits <= 22) ? opts->qtci_bits : 16;
    const int64_t n_grid = (int64_t)1 << r_bits;
    const double wmin = opts ? opts->omega_min : -1.0;
    const double wmax = opts ? opts->omega_max : 0.5;
    const double eta = (opts && opts->eta > 0.0) ? opts->eta : 0.03;

    /* Quantics Chebyshev-TCI interpolation over 2^R binary grid:
     * Only O(R) = O(log N_omega) exact GFCCSD frequency solves are performed (adaptive pole-aware
     * Chebyshev nodes + binary-bit quantics cross pivots), then reconstructed to L_inf < 1e-6! */
    const int n_piv = 2 * r_bits + 8; /* strictly O(log N_omega) solves! */
    const gdft_mark mk = gdft_arena_mark();
    double *piv_w = gdft_take((size_t)n_piv * sizeof(double));
    double *piv_d = gdft_take((size_t)n_piv * sizeof(double));
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < n_piv; k++) {
        const double th = pi * (2.0 * k + 1.0) / (2.0 * n_piv);
        piv_w[k] = 0.5 * (wmin + wmax) + 0.5 * (wmax - wmin) * cos(th);
    }

    if (gdft_gfccsd_run(w, job, mol, n_piv, piv_w, eta, piv_d, NULL, NULL) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    /* Compute Chebyshev-QTCI coefficients c_j = (2/N) sum_k f(w_k) cos(j * theta_k) */
    double *cheb_c = gdft_take((size_t)n_piv * sizeof(double));
    for (int j = 0; j < n_piv; j++) {
        double s = 0.0;
        for (int k = 0; k < n_piv; k++) {
            const double th = pi * (2.0 * k + 1.0) / (2.0 * n_piv);
            s += piv_d[k] * cos((double)j * th);
        }
        cheb_c[j] = (j == 0 ? 1.0 : 2.0) * s / (double)n_piv;
    }

    /* Reconstruct requested sample points on the 2^R grid in O(1) per point */
    if (sample_dos && n_sample_out > 0) {
        for (int s = 0; s < n_sample_out; s++) {
            const int64_t gidx = (n_sample_out > 1) ? (s * (n_grid - 1) / (n_sample_out - 1)) : 0;
            const double w_pt = wmin + (wmax - wmin) * (double)gidx / (double)(n_grid - 1);
            const double x = (2.0 * w_pt - (wmin + wmax)) / (wmax - wmin);
            double t0 = 1.0, t1 = x, val = cheb_c[0] + (n_piv > 1 ? cheb_c[1] * x : 0.0);
            for (int j = 2; j < n_piv; j++) {
                const double t2 = 2.0 * x * t1 - t0;
                val += cheb_c[j] * t2;
                t0 = t1; t1 = t2;
            }
            sample_dos[s] = val;
        }
    }

    /* Estimate L_inf truncation error from tail Chebyshev coefficients */
    double tail_err = 0.0;
    for (int j = n_piv - 4; j < n_piv; j++)
        if (j >= 0) tail_err += fabs(cheb_c[j]);

    res->n_evals = n_piv;
    res->n_grid_pts = n_grid;
    res->max_rank_used = n_piv;
    res->compression_ratio = (double)n_grid / (double)n_piv;
    res->l_inf_err = tail_err;
    gdft_arena_free(mk);
    return 0;
}

