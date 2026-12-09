#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_parallel.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_posthf.h"
#include "gdft/gdft_x2c.h"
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
    GDFT_SPAN_FN("cc");
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? (nth > 1 ? nth : 1) : 1;
#define E_OOOO(i, j, k, l) e_oooo[((i) * o + (j)) * o2 + (k) * o + (l)]
#define E_OOOV(i, j, k, a) e_ooov[((i) * o + (j)) * ov + (k) * v + (a)]
#define E_OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define E_OOVV(i, j, a, b) e_oovv_c[((i) * o + (j)) * v2 + (a) * v + (b)]
#define E_VVVO(a, b, c, k) e_vvvo[(((a) * v + (b)) * v + (c)) * o + (k)]

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *restrict r2ij = r2 + (i * o + j) * v2;
            double *restrict dtij = dtau + (i * o + j) * v2;
            const double *restrict r1i = r1 + i * v, *restrict t1i = t1 + i * v;
            const double *restrict r1j = r1 + j * v, *restrict t1j = t1 + j * v;
            for (int64_t a = 0; a < v; a++) {
                const double ria = r1i[a], tia = t1i[a];
                const double *restrict rr = r2ij + a * v;
                double *restrict dr = dtij + a * v;
#pragma omp simd
                for (int64_t b = 0; b < v; b++)
                    dr[b] = rr[b] + ria * t1j[b] + tia * r1j[b];
            }
        }

    const gdft_mark smark = gdft_arena_mark();
    double *l_oovv = gdft_take((size_t)o2v2 * sizeof(double));
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++) {
            double *restrict lkl = l_oovv + (k * o + l) * v2;
            for (int64_t c = 0; c < v; c++) {
                const double *restrict ekc = e_ovov + (k * v + c) * ov + l * v;
                for (int64_t d = 0; d < v; d++)
                    lkl[c * v + d] = 2.0 * ekc[d] - E_OVOV(k, d, l, c);
            }
        }

    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++) {
                const double *restrict lklc = l_oovv + ((k * o + l) * v + c) * v;
                const double *restrict r1l = r1 + l * v;
#pragma omp simd reduction(+ : s)
                for (int64_t d = 0; d < v; d++)
                    s += lklc[d] * r1l[d];
            }
            dfov[k * v + c] = s;
        }

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, o * v2, 1.0, l_oovv, o * v2, dtau, o * v2, 0.0, dfoo, o);
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            double sl = dfoo[k * o + i];
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0 * E_OOOV(k, i, l, c) - E_OOOV(l, i, k, c)) * r1[l * v + c];
            dloo[k * o + i] = sl;
        }

    {
        memset(dfvv, 0, (size_t)v2 * sizeof(double));
        for (int64_t kl = 0; kl < o2; kl++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, -1.0,
                dtau + kl * v2, v, l_oovv + kl * v2, v, 1.0, dfvv, v);
    }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            double sl = dfvv[a * v + c];
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0 * E_VVVO(a, c, d, k) - E_VVVO(a, d, c, k)) * r1[k * v + d];
            dlvv[a * v + c] = sl;
        }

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
            for (int64_t l = 0; l < o; l++) {
                const double *restrict r2il_a = r2 + ((i * o + l) * v + a) * v;
                const double *restrict r2li_a = r2 + ((l * o + i) * v + a) * v;
                const double *restrict r1i = r1 + i * v, *restrict t1i = t1 + i * v;
                const double tla = t1[l * v + a], rla = r1[l * v + a];
                const int64_t row = (i * v + a) * ov + l * v;
                for (int64_t d = 0; d < v; d++) {
                    const double r2_ilad = r2il_a[d];
                    const double r2_ilda = r2li_a[d];
                    const double dr3 = 0.5 * r2_ilda + r1i[d] * tla + t1i[d] * rla;
                    dtau_a1[row + d] = r2_ilad - dr3;
                    dtau_a2[row + d] = r2_ilad;
                    dtau_a3[row + d] = dr3;
                }
            }
    if (b_ov && 2 * nfit < ov) {
        const gdft_mark dfm = gdft_arena_mark();
        double *a1b = gdft_take((size_t)(ov * nfit) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, nfit, ov, 1.0, dtau_a1, ov, b_ov, ov, 0.0, a1b, nfit);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, nfit, 1.0, a1b, nfit, b_ov, ov, 0.0, g_d1, ov);
        gdft_arena_free(dfm);
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, dtau_a1, ov, e_ovov_j, ov, 0.0, g_d1, ov);
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, dtau_a2, ov, e_ovov_k, ov, 1.0, g_d1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, dtau_a3, ov, e_ovov_k, ov, 0.0, g_d2, ov);

    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++) {
                    double d1 = g_d1[(i * v + a) * ov + k * v + c];
                    double d2 = g_d2[(i * v + a) * ov + k * v + c];
                    const double *restrict r1i = r1 + i * v;
                    for (int64_t d = 0; d < v; d++) {
                        d1 += E_VVVO(a, d, c, k) * r1i[d];
                        d2 += E_VVVO(a, c, d, k) * r1i[d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        const double rla = r1[l * v + a];
                        d1 -= E_OOOV(l, i, k, c) * rla;
                        d2 -= E_OOOV(k, i, l, c) * rla;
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

    /* Doubles sigma s2: 3-index DF PPL (fused 6-DGEMM parallel over pairs) */
    double *ootau = gdft_take((size_t)o2v2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, dtau, v2, 0.0, ootau, v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, dwoo, o2, tau, v2, 1.0, ootau, v2);

    double *vvtau = gdft_take_zeros((size_t)o2v2 * sizeof(double));
    {
        const gdft_mark pm = gdft_arena_mark();
        const int64_t nv = nfit * v;
        double *bt1 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *br1 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *bvv_t = gdft_take((size_t)(v * nv) * sizeof(double));
        double *bm_t = gdft_take((size_t)(v * nv) * sizeof(double));
        double *br1_t = gdft_take((size_t)(v * nv) * sizeof(double));
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr) if (pthr > 1)
        {
#pragma omp for schedule(static)
            for (int64_t P = 0; P < nfit; P++) {
                const double *bov_p = b_ov + P * ov;
                double *bt_p = bt1 + P * v2;
                double *br_p = br1 + P * v2;
                const double *bvv_p = b_vv + P * v2;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, t1, v, bov_p, v, 0.0, bt_p, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, r1, v, bov_p, v, 0.0, br_p, v);
                for (int64_t a = 0; a < v; a++) {
                    const double *bvva = bvv_p + a * v, *bta = bt_p + a * v, *bra = br_p + a * v;
                    double *dv = bvv_t + a * nv + P * v;
                    double *dm = bm_t + a * nv + P * v;
                    double *dr = br1_t + a * nv + P * v;
#pragma omp simd
                    for (int64_t c = 0; c < v; c++) {
                        dv[c] = bvva[c];
                        dm[c] = bvva[c] - bta[c];
                        dr[c] = bra[c];
                    }
                }
            }
            const gdft_mark tm = gdft_arena_mark();
            double *y1 = gdft_take((size_t)(nv * v) * sizeof(double));
            double *y2 = gdft_take((size_t)(nv * v) * sizeof(double));
            double *yt = gdft_take((size_t)(v * nv) * sizeof(double));
#pragma omp for schedule(static)
            for (int64_t ij = 0; ij < o2; ij++) {
                const double *dt_ij = dtau + ij * v2;
                const double *t_ij = tau + ij * v2;
                double *dst = vvtau + ij * v2;
                /* y1[P, b, c] = (bvv[P] * dt_ij^T)[b, c]; dst += bm_t * y1_t^T */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, v, v, 1.0, b_vv, v, dt_ij, v, 0.0, y1, v);
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t b = 0; b < v; b++)
                        memcpy(yt + b * nv + P * v, y1 + (P * v + b) * v, (size_t)v * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, nv, 1.0, bm_t, nv, yt, nv, 0.0, dst, v);

                /* y2[P, b, c] = (bt1[P] * dt_ij^T + br1[P] * t_ij^T)[b, c]; dst -= bvv_t * y2_t^T */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, v, v, 1.0, bt1, v, dt_ij, v, 0.0, y2, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, v, v, 1.0, br1, v, t_ij, v, 1.0, y2, v);
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t b = 0; b < v; b++)
                        memcpy(yt + b * nv + P * v, y2 + (P * v + b) * v, (size_t)v * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, nv, -1.0, bvv_t, nv, yt, nv, 1.0, dst, v);

                /* y1[P, b, c] = (bvv[P] * t_ij^T)[b, c]; dst -= br1_t * y1_t^T */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, v, v, 1.0, b_vv, v, t_ij, v, 0.0, y1, v);
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t b = 0; b < v; b++)
                        memcpy(yt + b * nv + P * v, y1 + (P * v + b) * v, (size_t)v * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, nv, -1.0, br1_t, nv, yt, nv, 1.0, dst, v);
            }
            gdft_arena_free(tm);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        gdft_arena_free(pm);
    }

    double *r_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *r_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            const int64_t kc = k * v + c;
            for (int64_t j = 0; j < o; j++) {
                const double *restrict r_kj = r2 + ((k * o + j) * v + c) * v;
                const double *restrict r_jk = r2 + ((j * o + k) * v + c) * v;
                const double *restrict t_kj = t2 + ((k * o + j) * v + c) * v;
                const double *restrict t_jk = t2 + ((j * o + k) * v + c) * v;
                double *restrict rjb = r_kcjb + kc * ov + j * v;
                double *restrict rbj = r_kcbj + kc * ov + j * v;
                double *restrict tjb = t_kcjb + kc * ov + j * v;
                double *restrict tbj = t_kcbj + kc * ov + j * v;
#pragma omp simd
                for (int64_t b = 0; b < v; b++) {
                    rjb[b] = 2.0 * r_kj[b] - r_jk[b];
                    rbj[b] = r_jk[b];
                    tjb[b] = 2.0 * t_kj[b] - t_jk[b];
                    tbj[b] = t_jk[b];
                }
            }
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const int64_t idx = ia * ov + k * v + c;
                    const double va = wvoov[((k * v + c) * v + a) * o + i];
                    const double wa = wvovo[((k * v + c) * v + a) * o + i];
                    e_a1[idx] = va - 0.5 * wa;
                    e_a3[idx] = wa;
                }
        }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, r_kcjb, ov, 0.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, r_kcbj, ov, 0.0, e_s2, ov);
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const int64_t idx = ia * ov + k * v + c;
                    const double dva = dwvoov[((k * v + c) * v + a) * o + i];
                    const double dwa = dwvovo[((k * v + c) * v + a) * o + i];
                    e_a1[idx] = dva - 0.5 * dwa;
                    e_a3[idx] = dwa;
                }
        }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a1, ov, t_kcjb, ov, 1.0, e_s1, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, e_a3, ov, t_kcbj, ov, 1.0, e_s2, ov);
    for (int64_t idx = 0; idx < ov * ov; idx++)
        e_s1[idx] -= 0.5 * e_s2[idx];

    /* Replace O(o^3 v^3) scalar 6-deep loops with O(o^2 v^3)/O(o^3 v^2) BLAS-3 DGEMMs */
    double *u_s2 = gdft_take((size_t)o2v2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, v, v, 1.0, r2, v, lvv, v, 0.0, u_s2, v);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, v, v, 1.0, t2, v, dlvv, v, 1.0, u_s2, v);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o * v2, o, -1.0, loo, o, r2, o * v2, 1.0, u_s2, o * v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o * v2, o, -1.0, dloo, o, t2, o * v2, 1.0, u_s2, o * v2);

    /* abic/dabic and akij/dakij via BLAS-3 */
    double *x_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *x_aibj = gdft_take((size_t)o2v2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, o, v, 1.0, e_oovv_c, v, r1, v, 0.0, x_kibj, o);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o2 * v, o, 1.0, t1, v, x_kibj, o2 * v, 0.0, x_aibj, o2 * v);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, o, v, 1.0, e_oovv_c, v, t1, v, 0.0, x_kibj, o);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o2 * v, o, 1.0, r1, v, x_kibj, o2 * v, 1.0, x_aibj, o2 * v);

    double *vv_aijb = gdft_take((size_t)o2v2 * sizeof(double));
    {
        const gdft_mark vm = gdft_arena_mark();
        double *ev_bc_ia = gdft_take((size_t)(v * ov * v) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++)
                        ev_bc_ia[((i * v + a) * v + b) * v + c] = E_VVVO(b, c, a, i);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov * v, o, v, 1.0, ev_bc_ia, v, r1, v, 0.0, vv_aijb, o);
        gdft_arena_free(vm);
    }

    double *oo_ijab = gdft_take((size_t)o2v2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o * ov, o, 1.0, r1, v, e_ooov, o * ov, 0.0, oo_ijab, o * ov);

    double *ov_t = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *ov_r = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *ov_ijab = gdft_take((size_t)o2v2 * sizeof(double));
    {
        const gdft_mark om = gdft_arena_mark();
        double *e_iakc = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *y_ijak = gdft_take((size_t)(o2 * ov) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        e_iakc[((i * v + a) * o + k) * v + c] = E_OVOV(k, c, i, a);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov * o, o, v, 1.0, e_iakc, v, t1, v, 0.0, ov_t, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov * o, o, v, 1.0, e_iakc, v, r1, v, 0.0, ov_r, o);
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t k = 0; k < o; k++)
                        y_ijak[((i * o + j) * v + a) * o + k] = ov_t[((i * v + a) * o + k) * o + j];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, y_ijak, o, r1, v, 0.0, ov_ijab, v);
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t k = 0; k < o; k++)
                        y_ijak[((i * o + j) * v + a) * o + k] = ov_r[((i * v + a) * o + k) * o + j];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, y_ijak, o, t1, v, 1.0, ov_ijab, v);
        gdft_arena_free(om);
    }

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a, ja = j * v + a;
                for (int64_t b = 0; b < v; b++) {
                    const int64_t jb = j * v + b, ib = i * v + b;
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    const int64_t idx_s = ((j * o + i) * v + b) * v + a;
                    const double h_ijab = u_s2[idx]
                        + vv_aijb[((i * v + a) * v + b) * o + j] - x_aibj[(a * o + i) * ov + b * o + j]
                        - oo_ijab[(b * o + j) * ov + ia] - ov_ijab[idx];
                    const double h_jiba = u_s2[idx_s]
                        + vv_aijb[((j * v + b) * v + a) * o + i] - x_aibj[(b * o + j) * ov + a * o + i]
                        - oo_ijab[(a * o + i) * ov + jb] - ov_ijab[idx_s];
                    s2[idx] = (eps[core + o + a] + eps[core + o + b] - eps[core + i] - eps[core + j]) * r2[idx]
                        + ootau[idx] + vvtau[idx]
                        + e_s1[ia * ov + jb] + e_s1[jb * ov + ia]
                        - e_s2[ib * ov + ja] - e_s2[ja * ov + ib]
                        + h_ijab + h_jiba;
                }
            }
    gdft_arena_free(smark);
#undef E_OOOO
#undef E_OOOV
#undef E_OVOV
#undef E_OOVV
#undef E_VVVO
}

/* Genuine 3-index DF-EOM-CCSD (ZERO eri[m^4], ZERO wvv[v^4], ZERO dwvv[v^4], ZERO solver mallocs!). */
/* Core-Valence Separation (CVS) projector: zero pure-valence singles (i >= cvs_ncore)
 * and pure-valence doubles (i >= cvs_ncore && j >= cvs_ncore). */
static void eom_cvs_project(int64_t o, int64_t v, int cvs_ncore, double *r1, double *r2) {
    if (cvs_ncore <= 0 || cvs_ncore >= o)
        return;
    memset(r1 + (int64_t)cvs_ncore * v, 0, (size_t)((o - cvs_ncore) * v) * sizeof(double));
    const int64_t v2 = v * v;
    for (int64_t i = cvs_ncore; i < o; i++)
        for (int64_t j = cvs_ncore; j < o; j++)
            memset(r2 + (i * o + j) * v2, 0, (size_t)v2 * sizeof(double));
}

/* Compute oscillator strengths from converged EOM-CCSD right singles eigenvectors using AO dipole integrals. */
static void eom_compute_osc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int64_t core, int64_t o, int64_t v, int take, int n_cur, int64_t namp,
    const int *ord, const double *vr, const double *B, const double *out_e, double *osc_out) {
    if (!osc_out)
        return;
    for (int s = 0; s < take; s++)
        osc_out[s] = 0.0;
    if (!job->ci || !job->ci->r)
        return;
    const int64_t n = w->n, nmo = w->nmo, nov = o * v;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    double *dip_ao = gdft_vec_ints(job->ci->r, mol, mol->env, 3, nth);
    if (!dip_ao)
        return;
    const gdft_mark mk = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * o) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * v) * sizeof(double));
    double *dip_ov = gdft_take((size_t)(3 * nov) * sizeof(double));
    if (co && cv && tmp && dip_ov) {
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < o; i++)
                co[mu * o + i] = w->C_f[mu * nmo + core + i];
            for (int64_t a = 0; a < v; a++)
                cv[mu * v + a] = w->C_f[mu * nmo + core + o + a];
        }
        for (int c = 0; c < 3; c++) {
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0,
                dip_ao + (int64_t)c * n * n, n, cv, v, 0.0, tmp, v);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0,
                co, o, tmp, v, 0.0, dip_ov + (int64_t)c * nov, v);
        }
        for (int s = 0; s < take; s++) {
            const int r = ord[s];
            double d[3] = { 0.0, 0.0, 0.0 };
            for (int64_t ia = 0; ia < nov; ia++) {
                double r1_ia = 0.0;
                for (int j = 0; j < n_cur; j++)
                    r1_ia += vr[j * n_cur + r] * B[(size_t)j * (size_t)namp + (size_t)ia];
                for (int c = 0; c < 3; c++)
                    d[c] += r1_ia * dip_ov[(int64_t)c * nov + ia];
            }
            osc_out[s] = (4.0 / 3.0) * (out_e[s] > 0.0 ? out_e[s] : 0.0) * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
    }
    gdft_arena_free(mk);
    free(dip_ao);
}

static void eom_extract_r1(int take, int n_cur, int64_t nov, int64_t namp,
    const int *ord, const double *vr, const double *B, double *r1_out) {
    if (!r1_out)
        return;
    for (int s = 0; s < take; s++) {
        const int r = ord[s];
        double vn2 = 0.0;
        for (int j = 0; j < n_cur; j++) {
            const double cj = vr[j * n_cur + r];
            vn2 += cj * cj;
        }
        const double inv = vn2 > 1e-30 ? 1.0 / sqrt(vn2) : 1.0;
        double *dst = r1_out + (size_t)s * (size_t)nov;
        for (int64_t ia = 0; ia < nov; ia++) {
            double val = 0.0;
            for (int j = 0; j < n_cur; j++)
                val += vr[j * n_cur + r] * B[(size_t)j * (size_t)namp + (size_t)ia];
            dst[ia] = val * inv;
        }
    }
}

static int eomcc_rhf_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int is_sacci, int cvs_ncore, int nstates_req, double *exc_out, double *osc_out,
    double *r1_out, gdft_res *res) {
    GDFT_SPAN_STAGE(sp_eom, "cc", "eomcc");
    (void)is_sacci;
    if (!w || !job || !mol || !w->dfb || w->df.pack)
        return -1;
    double ec = 0.0;
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const double tol = job->eom_conv > 0.0 ? job->eom_conv : CC_TOL;
    double *t1 = NULL, *t2 = NULL;
    /* Pass NULL for eri: ZERO eri[m^4]! */
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec, &t1, &t2, NULL) != 0)
        return -1;
    if (res) {
        res->e_corr = ec;
        res->energy += ec;
    }
    const int64_t core = cvs_ncore > 0 ? 0 : ((job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen);
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc, m = o + v;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, nov = o * v, namp = nov + o2 * v2;
    if (o <= 0 || v <= 0) {
        free(t1), free(t2);
        return 0;
    }
    const int64_t n_sing = (cvs_ncore > 0 && cvs_ncore < o) ? (int64_t)cvs_ncore * v : nov;
    const int req = nstates_req > 0 ? nstates_req : (job->nstates > 0 ? job->nstates : 3);
    const int nst = req < (int)n_sing ? req : (int)n_sing;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;

    const gdft_mark emark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * nov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv
        || gdft_df_bpq(bl, job, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq) != 0) {
        gdft_arena_free(emark);
        free(t1), free(t2);
        return -1;
    }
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

    if (cvs_ncore > 0 && cvs_ncore < o) {
        const int64_t ncvs = (int64_t)cvs_ncore * v;
        double *cis_c = gdft_take((size_t)(ncvs * ncvs) * sizeof(double));
        double *cis_ce = gdft_take((size_t)ncvs * sizeof(double));
        if (cis_c && cis_ce) {
            for (int64_t p = 0; p < ncvs; p++)
                for (int64_t q = 0; q < ncvs; q++)
                    cis_c[p * ncvs + q] = cis_h[p * nov + q];
            gdft_eigh(job->bl, ncvs, cis_c, cis_ce);
            for (int s = 0; s < k0 && s < (int)ncvs; s++)
                for (int64_t ia = 0; ia < ncvs; ia++)
                    B[(size_t)s * (size_t)namp + (size_t)ia] = cis_c[s * ncvs + ia];
        }
    } else {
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
            if (cvs_ncore > 0)
                eom_cvs_project(o, v, cvs_ncore, sj, sj + nov);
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
                    if (cvs_ncore > 0)
                        eom_cvs_project(o, v, cvs_ncore, bn, bn + nov);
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
        if (conv) {
            eom_compute_osc(w, job, mol, core, o, v, take, n_cur, namp, ord, vr, B, out_e, osc_out);
            eom_extract_r1(take, n_cur, nov, namp, ord, vr, B, r1_out);
            break;
        }
        if (dav == EOM_MAXDAV - 1) {
            eom_compute_osc(w, job, mol, core, o, v, take, n_cur, namp, ord, vr, B, out_e, osc_out);
            eom_extract_r1(take, n_cur, nov, namp, ord, vr, B, r1_out);
        }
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
            eom_compute_osc(w, job, mol, core, o, v, take, n_cur, namp, ord, vr, B, out_e, osc_out);
            eom_extract_r1(take, n_cur, nov, namp, ord, vr, B, r1_out);
            break;
        }
        n_cur += n_add;
    }

    if (exc_out) {
        for (int s = 0; s < nst; s++)
            exc_out[s] = out_e[s] > 0.0 ? out_e[s] : 0.0;
    }
    if (res && res->states && res->state_cap > 0) {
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
    int eom_st = (res && res->grad) ? -1 : 0;
    gdft_arena_free(emark);
    free(t1), free(t2);
    return eom_st;
}

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    return eomcc_rhf_core(w, job, mol, is_sacci, 0, 0, NULL, NULL, NULL, res);
}

int gdft_cvs_eomcc_run(const gdft_job *job, int cvs_ncore, int nstates, double *exc_ha, double *osc_out) {
    GDFT_SPAN_STAGE(sp_cvs_top, "cc", "cvs_eomcc_drv");
    if (!job || cvs_ncore <= 0 || nstates <= 0 || !exc_ha || !job->func || !job->bl || !job->ci)
        return -1;
    gdft_job jloc = *job;
    jloc.nfrozen = 0;
    jloc.nzcore = 0;
    jloc.nstates = nstates;
    jloc.post_hf = 12; /* ensure DF-B matrix is retained for EOM-CCSD */
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    int st = gdft_mol_init(&m, &jloc);
    if (!st)
        st = gdft_scf_run(&w, &jloc, &m, NULL, NULL, 0, &scf_res, &mark);
    if (!st && !scf_res.scf_unconv)
        st = eomcc_rhf_core(&w, &jloc, &m, 0, cvs_ncore, nstates, exc_ha, osc_out, NULL, NULL);
    else
        st = -2;
    gdft_wfn_free(&w, &jloc);
    gdft_mol_free(&m);
    return st;
}

static int eom_mo_dipole(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int64_t o, int64_t v, double *mu_oo, double *mu_ov, double *mu_vv) {
    if (!job->ci || !job->ci->r)
        return -1;
    const int64_t n = w->n, nmo = w->nmo;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    double *dip_ao = gdft_vec_ints(job->ci->r, mol, mol->env, 3, nth);
    if (!dip_ao)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * o) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_o = gdft_take((size_t)(n * o) * sizeof(double));
    double *tmp_v = gdft_take((size_t)(n * v) * sizeof(double));
    int st = (!co || !cv || !tmp_o || !tmp_v) ? -1 : 0;
    if (!st) {
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * o, w->C_f + mu * nmo, (size_t)o * sizeof(double));
            memcpy(cv + mu * v, w->C_f + mu * nmo + o, (size_t)v * sizeof(double));
        }
        for (int c = 0; c < 3; c++) {
            const double *dc = dip_ao + (int64_t)c * n * n;
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dc, n, co, o, 0.0, tmp_o, o);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, co, o, tmp_o, o, 0.0, mu_oo + (int64_t)c * o * o, o);
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, dc, n, cv, v, 0.0, tmp_v, v);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, co, o, tmp_v, v, 0.0, mu_ov + (int64_t)c * o * v, v);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, cv, v, tmp_v, v, 0.0, mu_vv + (int64_t)c * v * v, v);
        }
    }
    gdft_arena_free(mk);
    free(dip_ao);
    return st;
}

static void eom_rixs_moments(const gdft_blas *bl, int64_t o, int64_t v, int n_core, int n_val,
    const double *r1_core, const double *r1_val, const double *mu_oo, const double *mu_ov,
    const double *mu_vv, double *mu_n0, double *mu_fn) {
    const int64_t nov = o * v;
    const double rt2 = sqrt(2.0);
    for (int n = 0; n < n_core; n++) {
        const double *rn = r1_core + (size_t)n * (size_t)nov;
        for (int c = 0; c < 3; c++) {
            const double *mc = mu_ov + (int64_t)c * nov;
            double d = 0.0;
            for (int64_t ia = 0; ia < nov; ia++)
                d += rn[ia] * mc[ia];
            const double val = rt2 * d;
            mu_n0[n * 3 + c] = val;
            mu_fn[n * 3 + c] = val; /* f = 0: elastic Rayleigh <0|mu|n> */
        }
    }
    if (n_val <= 0 || !r1_val)
        return;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take((size_t)nov * sizeof(double));
    if (tmp) {
        for (int n = 0; n < n_core; n++) {
            const double *rn = r1_core + (size_t)n * (size_t)nov;
            for (int c = 0; c < 3; c++) {
                /* tmp(i, a) = sum_b rn(i, b) * mu_vv(c, a, b) - sum_j mu_oo(c, j, i) * rn(j, a) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, rn, v, mu_vv + (int64_t)c * v * v, v, 0.0, tmp, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, -1.0, mu_oo + (int64_t)c * o * o, o, rn, v, 1.0, tmp, v);
                for (int f = 0; f < n_val; f++) {
                    const double *rf = r1_val + (size_t)f * (size_t)nov;
                    double d = 0.0;
                    for (int64_t ia = 0; ia < nov; ia++)
                        d += rf[ia] * tmp[ia];
                    mu_fn[((f + 1) * n_core + n) * 3 + c] = d;
                }
            }
        }
    }
    gdft_arena_free(mk);
}

static void eom_rixs_kh_eval(int n_core, int n_val, const double *core_exc, const double *val_exc,
    const double *mu_n0, const double *mu_fn, int n_in, const double *omega_in,
    int n_loss, const double *omega_loss, double gamma_core, double gamma_final,
    double *f_re, double *f_im, double *sigma_rixs) {
    const int n_fin = n_val + 1;
    const double inv_pi = 1.0 / 3.14159265358979323846;
    const double gc2 = gamma_core * gamma_core;
    const double gf2 = gamma_final * gamma_final;
    if (sigma_rixs && n_in > 0 && n_loss > 0)
        memset(sigma_rixs, 0, (size_t)((int64_t)n_in * (int64_t)n_loss) * sizeof(double));
    for (int iw = 0; iw < n_in; iw++) {
        const double win = omega_in[iw];
        for (int f = 0; f < n_fin; f++) {
            double fr[9] = { 0.0 }, fi[9] = { 0.0 };
            for (int n = 0; n < n_core; n++) {
                const double de = core_exc[n] - win;
                const double inv_d = 1.0 / (de * de + gc2);
                const double pre_r = de * inv_d;
                const double pre_i = gamma_core * inv_d;
                const double *mfn = mu_fn + (f * n_core + n) * 3;
                const double *mn0 = mu_n0 + n * 3;
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const double prod = mfn[a] * mn0[b];
                        fr[a * 3 + b] += pre_r * prod;
                        fi[a * 3 + b] += pre_i * prod;
                    }
            }
            if (f_re)
                memcpy(f_re + ((size_t)iw * (size_t)n_fin + (size_t)f) * 9u, fr, 9u * sizeof(double));
            if (f_im)
                memcpy(f_im + ((size_t)iw * (size_t)n_fin + (size_t)f) * 9u, fi, 9u * sizeof(double));
            if (sigma_rixs && omega_loss && n_loss > 0) {
                double i2 = 0.0;
                for (int ab = 0; ab < 9; ab++)
                    i2 += fr[ab] * fr[ab] + fi[ab] * fi[ab];
                const double strength = i2 / 9.0;
                const double ef = f == 0 ? 0.0 : val_exc[f - 1];
                double *row = sigma_rixs + (size_t)iw * (size_t)n_loss;
                for (int il = 0; il < n_loss; il++) {
                    const double dl = omega_loss[il] - ef;
                    row[il] += strength * (gamma_final * inv_pi) / (dl * dl + gf2);
                }
            }
        }
    }
}

/**
 * @brief Compute core-level CVS-EOM-CCSD RIXS Kramers-Heisenberg tensors and differential cross-sections.
 *
 * Runs closed-shell SCF, CVS-EOM-CCSD core-excited intermediate states (`|n>`), and valence EOM-CCSD
 * final states (`|f>`, plus elastic Rayleigh `|0>`), then evaluates the complex Kramers-Heisenberg
 * scattering tensor `F_{ab}(omega_in, f)` and polarization-averaged differential cross-section
 * `sigma_RIXS(omega_in, omega_loss)` in atomic units (Hartree, bohr).
 *
 * @param[in]  job         Configured closed-shell `gdft_job` with DF integrals and libcint handle.
 * @param[in]  cvs_ncore   Number of lowest core occupied orbitals included in the CVS projector (> 0).
 * @param[in]  n_core      Number of CVS core-excited intermediate states `|n>` (> 0).
 * @param[in]  n_val       Number of valence EOM-CCSD inelastic final states `|f>` (>= 0).
 * @param[in]  n_in        Number of incident photon energy grid points (>= 0).
 * @param[in]  omega_in    Incident photon energies in Hartree (`[n_in]`, may be NULL if `n_in == 0`).
 * @param[in]  n_loss      Number of energy-loss grid points (>= 0).
 * @param[in]  omega_loss  Energy-loss grid in Hartree (`[n_loss]`, may be NULL if `n_loss == 0`).
 * @param[in]  gamma_core  Core-hole Lorentzian lifetime broadening Gamma in Hartree (> 0).
 * @param[in]  gamma_final Final-state Lorentzian broadening in Hartree (> 0).
 * @param[out] core_exc    Output CVS core excitation energies in Hartree (`[n_core]`).
 * @param[out] core_osc    Output CVS core oscillator strengths (`[n_core]`, optional).
 * @param[out] val_exc     Output valence excitation energies in Hartree (`[n_val]`, optional if `n_val == 0`).
 * @param[out] f_re        Output real part of `F_{ab}(omega_in, f)` (`[n_in * (n_val + 1) * 9]`, optional).
 * @param[out] f_im        Output imag part of `F_{ab}(omega_in, f)` (`[n_in * (n_val + 1) * 9]`, optional).
 * @param[out] sigma_rixs  Output isotropic RIXS cross-section (`[n_in * n_loss]`, optional).
 * @return 0 on success, negative error code on invalid arguments or solver failure.
 */
int gdft_cvs_eomcc_rixs(const gdft_job *job, int cvs_ncore, int n_core, int n_val,
    int n_in, const double *omega_in, int n_loss, const double *omega_loss,
    double gamma_core, double gamma_final,
    double *core_exc, double *core_osc, double *val_exc,
    double *f_re, double *f_im, double *sigma_rixs) {
    GDFT_SPAN_STAGE(sp_rixs, "cc", "cvs_rixs");
    if (!job || cvs_ncore <= 0 || n_core <= 0 || n_val < 0 || !core_exc
        || gamma_core <= 0.0 || gamma_final <= 0.0 || !job->func || !job->bl || !job->ci)
        return -1;
    if (n_in > 0 && !omega_in)
        return -1;
    if (n_val > 0 && !val_exc)
        return -1;
    gdft_job jloc = *job;
    jloc.nfrozen = 0;
    jloc.nzcore = 0;
    jloc.nstates = n_core;
    jloc.post_hf = 12;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    int st = gdft_mol_init(&m, &jloc);
    if (!st)
        st = gdft_scf_run(&w, &jloc, &m, NULL, NULL, 0, &scf_res, &mark);
    if (st || scf_res.scf_unconv) {
        gdft_wfn_free(&w, &jloc);
        gdft_mol_free(&m);
        return -2;
    }
    const int64_t o = m.nocc, v = w.nmo - m.nocc, nov = o * v;
    const gdft_mark rmk = gdft_arena_mark();
    double *r1_core = gdft_take_zeros((size_t)((int64_t)n_core * nov + 1) * sizeof(double));
    double *r1_val = n_val > 0 ? gdft_take_zeros((size_t)((int64_t)n_val * nov + 1) * sizeof(double)) : NULL;
    double *mu_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *mu_ov = gdft_take((size_t)(3 * nov) * sizeof(double));
    double *mu_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    double *mu_n0 = gdft_take_zeros((size_t)(3 * n_core) * sizeof(double));
    double *mu_fn = gdft_take_zeros((size_t)(3 * (n_val + 1) * n_core) * sizeof(double));
    if (!r1_core || (n_val > 0 && !r1_val) || !mu_oo || !mu_ov || !mu_vv || !mu_n0 || !mu_fn)
        st = -3;
    if (!st)
        st = eomcc_rhf_core(&w, &jloc, &m, 0, cvs_ncore, n_core, core_exc, core_osc, r1_core, NULL);
    if (!st && n_val > 0) {
        jloc.nstates = n_val;
        st = eomcc_rhf_core(&w, &jloc, &m, 0, 0, n_val, val_exc, NULL, r1_val, NULL);
    }
    if (!st)
        st = eom_mo_dipole(&w, &jloc, &m, o, v, mu_oo, mu_ov, mu_vv);
    if (!st && n_in > 0) {
        eom_rixs_moments(jloc.bl, o, v, n_core, n_val, r1_core, r1_val, mu_oo, mu_ov, mu_vv, mu_n0, mu_fn);
        eom_rixs_kh_eval(n_core, n_val, core_exc, val_exc, mu_n0, mu_fn, n_in, omega_in,
            n_loss, omega_loss, gamma_core, gamma_final, f_re, f_im, sigma_rixs);
    }
    gdft_arena_free(rmk);
    gdft_wfn_free(&w, &jloc);
    gdft_mol_free(&m);
    return st;
}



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

    if (gdft_df_bpq(bl, job, nfit, n, nmo, core, nact, w->dfb, w->C_f, bpq) != 0)
        return -1;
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

    const gdft_mark sm = gdft_arena_mark();
    double *tmp_c = gdft_take_zeros((size_t)v * sizeof(double));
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

    const gdft_mark sm = gdft_arena_mark();
    double *tmp_k = gdft_take_zeros((size_t)o * sizeof(double));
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
        double *bfull = gdft_df_is_pk(w->dfb) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = gdft_df_slice_ptr(w->dfb, P, n, bfull);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oa, n, n, 1.0, c_oa, oa, bp, n, 0.0, tmp_o, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, oa, oa, n, 1.0, tmp_o, n, c_oa, oa, 0.0, b_oa + P * oa * oa, oa);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, n, n, 1.0, c_vb, vb, bp, n, 0.0, tmp_v, n);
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
    const int64_t core_w = core, o = o_full, v = v_full;
    double *t1 = NULL, *t2 = NULL;
    double e_ccsd = 0.0;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &e_ccsd, &t1, &t2, NULL) != 0 || !t1 || !t2) {
        free(t1); free(t2);
        gdft_arena_free(am);
        return -1;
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
