#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_parallel.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_posthf.h"
#include "gdft/gdft_x2c.h"
#include "gdft_boys.h"
#include "gdft_linalg.h"
#include <stdio.h>

/* Hessenberg reduction + Francis QR (EISPACK elmhes/hqr2) for small real non-symmetric matrices (n <= 32).
 * Returns 0 on convergence, writing eigenvalues (wr, wi) and right eigenvectors in columns of z[n*n]. */
static int eom_hqr2_backsub(int n, double *a, const double *wr, const double *wi, double norm, double *z) {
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
                        double r2 = 0.0;
                        for (int j = i + 1; j <= en; j++)
                            r2 += a[(i + 1) * n + j] * a[j * n + en];
                        double t3 = (x * r2 - r * (wr[i] - p));
                        double denom = w * (wr[i] - p) - x * y;
                        a[i * n + en] = (fabs(denom) > 1e-14 * norm) ? t3 / denom : 0.0;
                    }
                }
            }
        }
    }
    const gdft_mark tmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)n * sizeof(double));
    if (!tmp) {
        gdft_arena_free(tmark);
        return -1;
    }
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
    return eom_hqr2_backsub(n, a, wr, wi, norm, z);
}

/* Exact EOM-CCSD (Hbar - E_CC) * R matrix-vector product (analytic linearization of CCSD residual). */

enum { EOM_MSUB = 64, EOM_MAXDAV = 80, _EOM_VVVV_PBLK = 512 };

typedef struct {
    const gdft_blas *bl;
    int nth;
    int64_t o, v, nfit, core;
    const double *eps, *t1, *t2;
    double *b_ov, *b_vv, *b_vv_t;
    double *e_oooo, *e_ooov, *e_ovov, *e_oovv_c;
    double *e_oovv_cd, *e_ovov_k, *e_ovov_m, *e_ooov_i, *e_ooov_kicl;
    double *l_oovv, *l_ovov, *l_ooov, *l_v_oov;
    double *tau, *foo, *fvv, *loo, *lvv, *fov, *woo;
    double *w_a1, *w_a3, *t_kcjb, *t_kcbj;
    double *z_tau_k, *ov_t_ijak, *x_kibj_t1;
} eom_ctx;

static void eom_dgemm_mt(const gdft_blas *bl, int nth, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        if (beta == 0.0) {
            for (int64_t i = 0; i < m; i++) memset(c + i * ldc, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t i = 0; i < m; i++)
                for (int64_t j = 0; j < n; j++) c[i * ldc + j] *= beta;
        }
        return;
    }
    if (nth <= 1 || !gdft_blas_single_thr()) {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if (m >= n && m >= (int64_t)nth * 32) {
#pragma omp parallel num_threads(nth)
        {
            const int tid = gdft_tid();
#ifdef _OPENMP
            const int nt = omp_get_num_threads();
#else
            const int nt = 1;
#endif
            const int64_t r0 = (m * tid) / nt, r1 = (m * (tid + 1)) / nt;
            if (r1 > r0) {
                const double *ap = (ta == NO_TRANS) ? (a + r0 * lda) : (a + r0);
                bl->dgemm(ROW_MAJOR, ta, tb, r1 - r0, n, k, alpha, ap, lda, b, ldb, beta, c + r0 * ldc, ldc);
            }
        }
    } else if (n >= (int64_t)nth * 32) {
#pragma omp parallel num_threads(nth)
        {
            const int tid = gdft_tid();
#ifdef _OPENMP
            const int nt = omp_get_num_threads();
#else
            const int nt = 1;
#endif
            const int64_t c0 = (n * tid) / nt, c1 = (n * (tid + 1)) / nt;
            if (c1 > c0) {
                const double *bp = (tb == NO_TRANS) ? (b + c0) : (b + c0 * ldb);
                bl->dgemm(ROW_MAJOR, ta, tb, m, c1 - c0, k, alpha, a, lda, bp, ldb, beta, c + c0, ldc);
            }
        }
    } else {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

static int eom_df_w1_w2_dlvv(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nf,
    const double *restrict b_ov, const double *restrict b_vv, const double *restrict r1,
    double *restrict w1, double *restrict w2, double *restrict dlvv) {
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
    const gdft_mark wm = gdft_arena_mark();
    double *zb = gdft_take((size_t)(nf * ov) * sizeof(double));
    double *yk = gdft_take((size_t)(nf * o2) * sizeof(double));
    double *qv = dlvv ? gdft_take((size_t)nf * sizeof(double)) : NULL;
    if (!zb || !yk || (dlvv && !qv)) { gdft_arena_free(wm); return -1; }
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf * v, o, v, 1.0, b_vv, v, r1, v, 0.0, zb, o);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, ov, ov, nf, 1.0, zb, ov, b_ov, ov, 0.0, w1, ov);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf * o, o, v, 1.0, b_ov, v, r1, v, 0.0, yk, o);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, o2, nf, 1.0, b_vv, v2, yk, o2, 0.0, w2, o2);
    if (dlvv) {
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, 1, ov, 1.0, b_ov, ov, r1, 1, 0.0, qv, 1);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, 1, nf, 2.0, b_vv, v2, qv, 1, 1.0, dlvv, 1);
    }
    gdft_arena_free(wm);
    return 0;
}

static void eom_vvvv_sym_pack(int nth, int64_t v, int64_t na, int64_t vp, int64_t vm, int64_t np_tot,
    const int64_t *restrict p_ai, const int64_t *restrict p_brel, const int64_t *restrict p_cm,
    const double *restrict va_buf, double *restrict vp_row, double *restrict vm_row) {
    (void)nth;
    const int64_t ld = na * v;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t p = 0; p < np_tot; p++) {
        const int64_t ai = p_ai[p], brel = p_brel[p], cm = p_cm[p];
        const double *restrict vb = va_buf + brel * v * ld + ai * v;
        double *restrict dp = vp_row + p * vp;
        double *restrict dm = (cm >= 0 && vm_row) ? (vm_row + cm * vm) : NULL;
        for (int64_t c0 = 0; c0 < v; c0 += 8) {
            const int64_t c1 = (c0 + 8 < v) ? (c0 + 8) : v;
            for (int64_t ci = c0; ci < c1; ci++) {
                const int64_t cd0_p = ci * v - ci * (ci - 1) / 2;
                const int64_t cd0_m = ci * (v - 1) - ci * (ci - 1) / 2;
                const double *restrict row_c = vb + ci * ld;
                dp[cd0_p] = row_c[ci];
                if (dm) {
                    for (int64_t d = ci + 1; d < c1; d++) {
                        const double x1 = vb[d * ld + ci], x2 = row_c[d];
                        dp[cd0_p + (d - ci)] = 0.5 * (x1 + x2);
                        dm[cd0_m + (d - ci - 1)] = 0.5 * (x1 - x2);
                    }
                } else {
                    for (int64_t d = ci + 1; d < c1; d++)
                        dp[cd0_p + (d - ci)] = 0.5 * (row_c[d] + vb[d * ld + ci]);
                }
            }
            for (int64_t d0 = c1; d0 < v; d0 += 8) {
                const int64_t d1 = (d0 + 8 < v) ? (d0 + 8) : v;
                double tr[8][8];
                for (int64_t d = d0; d < d1; d++) {
                    const double *restrict row_d = vb + d * ld + c0;
                    for (int64_t dc = 0; dc < c1 - c0; dc++) tr[dc][d - d0] = row_d[dc];
                }
                for (int64_t ci = c0; ci < c1; ci++) {
                    const int64_t cd0_p = ci * v - ci * (ci - 1) / 2 + (d0 - ci);
                    const double *restrict row_c = vb + ci * ld + d0;
                    const double *restrict tr_c = tr[ci - c0];
                    double *restrict dp_c = dp + cd0_p;
                    if (dm) {
                        const int64_t cd0_m = ci * (v - 1) - ci * (ci - 1) / 2 + (d0 - ci - 1);
                        double *restrict dm_c = dm + cd0_m;
#pragma omp simd
                        for (int64_t dd = 0; dd < d1 - d0; dd++) {
                            const double x1 = tr_c[dd], x2 = row_c[dd];
                            dp_c[dd] = 0.5 * (x1 + x2);
                            dm_c[dd] = 0.5 * (x1 - x2);
                        }
                    } else {
#pragma omp simd
                        for (int64_t dd = 0; dd < d1 - d0; dd++)
                            dp_c[dd] = 0.5 * (tr_c[dd] + row_c[dd]);
                    }
                }
            }
        }
    }
}

static int eom_vvvv_ladder_batch(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    int nvec, int64_t namp, const double *restrict b_vv, const double *restrict t1,
    const double *restrict b_vecs, double *restrict vvtau_b) {
    GDFT_SPAN_FN("cc");
    const int64_t o2 = o * o, v2 = v * v, nov = o * v;
    const int64_t op = o * (o + 1) / 2, om = o * (o - 1) / 2;
    const int64_t vp = v * (v + 1) / 2, vm = v * (v - 1) / 2;
    const int64_t nop = (int64_t)nvec * op, nom = (int64_t)nvec * om;
    const double inv_s2 = 0.7071067811865475244;
    const gdft_mark pm = gdft_arena_mark();
    double *tau_p = gdft_take((size_t)(nop * vp) * sizeof(double));
    double *tau_m = (nom > 0 && vm > 0) ? gdft_take((size_t)(nom * vm) * sizeof(double)) : NULL;
    double *rp = gdft_take((size_t)(nop * vp) * sizeof(double));
    double *rm = (nom > 0 && vm > 0) ? gdft_take((size_t)(nom * vm) * sizeof(double)) : NULL;
    const int64_t pblk = (v > _EOM_VVVV_PBLK) ? v : _EOM_VVVV_PBLK;
    double *vp_row = gdft_take((size_t)(pblk * vp) * sizeof(double));
    double *vm_row = vm > 0 ? gdft_take((size_t)(pblk * vm) * sizeof(double)) : NULL;
    double *rp_col = gdft_take((size_t)(nop * pblk) * sizeof(double));
    double *rm_col = (nom > 0 && vm > 0) ? gdft_take((size_t)(nom * pblk) * sizeof(double)) : NULL;
    double *va_buf = gdft_take((size_t)(pblk * v2) * sizeof(double));
    int64_t *p_meta = gdft_take((size_t)(3 * pblk) * sizeof(int64_t));
    if (!tau_p || !rp || !vp_row || !rp_col || !va_buf || !p_meta
        || (vm > 0 && !vm_row) || (nom > 0 && vm > 0 && (!tau_m || !rm || !rm_col))) {
        gdft_arena_free(pm);
        return -1;
    }
    int64_t *p_ai = p_meta, *p_brel = p_meta + pblk, *p_cm = p_meta + 2 * pblk;

#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t idx_v = 0; idx_v < (int64_t)nvec * o; idx_v++) {
        const int64_t iv = idx_v / o, i = idx_v % o;
        const double *restrict bv = b_vecs + iv * namp;
        const double *restrict r1 = bv;
        const double *restrict s2 = bv + nov;
        const double *restrict t1i = t1 + i * v, *restrict r1i = r1 + i * v;
        const int64_t row0 = i * o - i * (i - 1) / 2;
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = row0 + (j - i);
            const double scl = (i == j) ? 1.0 : inv_s2;
            const double *restrict sp = s2 + ij_p * v2;
            const double *restrict t1j = t1 + j * v, *restrict r1j = r1 + j * v;
            double *restrict tp = tau_p + (iv * op + ij_p) * vp;
            double *restrict tm = (j > i && tau_m)
                ? (tau_m + (iv * om + i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm)
                : NULL;
            int64_t ab_p = 0, ab_m = 0;
            for (int64_t a = 0; a < v; a++) {
                const double tia = t1i[a], ria = r1i[a], tja = t1j[a], rja = r1j[a];
                tp[ab_p++] = scl * sp[a * v + a] + tia * rja + ria * tja;
                for (int64_t b = a + 1; b < v; b++) {
                    const double d_ab = scl * sp[a * v + b] + tia * r1j[b] + ria * t1j[b];
                    const double d_ba = scl * sp[b * v + a] + t1i[b] * rja + r1i[b] * tja;
                    tp[ab_p++] = d_ab + d_ba;
                    if (tm) tm[ab_m++] = d_ab - d_ba;
                }
            }
        }
    }

    int64_t a0 = 0;
    while (a0 < v) {
        const int64_t nb = v - a0;
        int64_t na = pblk / nb;
        if (na > 12 && nb > 16) na = 12;
        if (na < 1) na = 1;
        if (a0 + na > v) na = v - a0;
        const int64_t ab0_p = a0 * v - a0 * (a0 - 1) / 2;
        const int64_t ab0_m = a0 * (v - 1) - a0 * (a0 - 1) / 2;
        int64_t np_tot = 0, nm_tot = 0;
        for (int64_t ai = 0; ai < na; ai++) {
            const int64_t aa = a0 + ai;
            for (int64_t b = aa; b < v; b++) {
                p_ai[np_tot] = ai;
                p_brel[np_tot] = b - a0;
                p_cm[np_tot] = (b > aa) ? nm_tot++ : -1;
                np_tot++;
            }
        }
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, nb * v, na * v, nfit, 1.0,
            b_vv + a0 * v, v2, b_vv + a0 * v, v2, 0.0, va_buf, na * v);
        eom_vvvv_sym_pack(nth, v, na, vp, vm, np_tot, p_ai, p_brel, p_cm, va_buf, vp_row, vm_row);
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nop, np_tot, vp, 1.0, tau_p, vp, vp_row, vp, 0.0, rp_col, np_tot);
        for (int64_t r = 0; r < nop; r++)
            memcpy(rp + r * vp + ab0_p, rp_col + r * np_tot, (size_t)np_tot * sizeof(double));
        if (nom > 0 && vm > 0 && nm_tot > 0 && rm_col && vm_row) {
            eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nom, nm_tot, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm_col, nm_tot);
            for (int64_t r = 0; r < nom; r++)
                memcpy(rm + r * vm + ab0_m, rm_col + r * nm_tot, (size_t)nm_tot * sizeof(double));
        }
        a0 += na;
    }

#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t idx_v = 0; idx_v < (int64_t)nvec * o; idx_v++) {
        const int64_t iv = idx_v / o, i = idx_v % o;
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *restrict rp_ij = rp + (iv * op + ij_p) * vp;
            const double *restrict rm_ij = (j > i && rm)
                ? (rm + (iv * om + i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm)
                : NULL;
            double *restrict dst_ij = vvtau_b + (iv * o2 + i * o + j) * v2;
            double *restrict dst_ji = vvtau_b + (iv * o2 + j * o + i) * v2;
            int64_t ab_p = 0, ab_m = 0;
            for (int64_t a = 0; a < v; a++) {
                const double d_aa = rp_ij[ab_p++];
                dst_ij[a * v + a] = d_aa;
                dst_ji[a * v + a] = d_aa;
                for (int64_t b = a + 1; b < v; b++) {
                    const double sp_v = rp_ij[ab_p++];
                    const double sm_v = rm_ij ? rm_ij[ab_m++] : 0.0;
                    const double v_ab = sp_v + sm_v, v_ba = sp_v - sm_v;
                    dst_ij[a * v + b] = v_ab;
                    dst_ij[b * v + a] = v_ba;
                    dst_ji[b * v + a] = v_ab;
                    dst_ji[a * v + b] = v_ba;
                }
            }
        }
    }
    gdft_arena_free(pm);
    return 0;
}

static int eom_sigma_s1(const eom_ctx *c, const double *restrict r1, const double *restrict r2,
    const double *restrict dtau, const double *restrict dfoo, const double *restrict dfvv,
    const double *restrict dfov, double *restrict s1) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    (void)nth;
    const int64_t o = c->o, v = c->v, core = c->core, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, v, 1.0, r1, v, c->fvv, v, 0.0, s1, v);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, v, 1.0, c->t1, v, dfvv, v, 1.0, s1, v);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, v, o, -1.0, c->foo, o, r1, v, 1.0, s1, v);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, v, o, -1.0, dfoo, o, c->t1, v, 1.0, s1, v);
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t ia = 0; ia < ov; ia++) {
        const int64_t i = ia / v, a = ia % v;
        double r = (c->eps[core + o + a] - c->eps[core + i]) * r1[ia];
        const double *restrict r1i = r1 + i * v, *restrict t1i = c->t1 + i * v;
        for (int64_t k = 0; k < o; k++) {
            const double *restrict t2_ik_a = c->t2 + ((i * o + k) * v + a) * v;
            const double *restrict t2_ki_a = c->t2 + ((k * o + i) * v + a) * v;
            const double *restrict r2_ik_a = r2 + ((i * o + k) * v + a) * v;
            const double *restrict r2_ki_a = r2 + ((k * o + i) * v + a) * v;
            const double *restrict fov_k = c->fov + k * v, *restrict dfov_k = dfov + k * v;
            const double *restrict r1k = r1 + k * v;
            const double *restrict e_ov_ia = c->e_ovov + ia * ov + k * v;
            const double *restrict e_oo_ki_a = c->e_oovv_c + ((k * o + i) * v + a) * v;
            const double tka = c->t1[k * v + a], rka = r1[k * v + a];
#pragma omp simd reduction(+ : r)
            for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                const double t2e = 2.0 * t2_ik_a[c_idx] - t2_ki_a[c_idx];
                const double r2e = 2.0 * r2_ik_a[c_idx] - r2_ki_a[c_idx];
                const double tt = t1i[c_idx] * tka;
                const double drt = r1i[c_idx] * tka + t1i[c_idx] * rka;
                r += fov_k[c_idx] * (r2e + drt) + dfov_k[c_idx] * (t2e + tt)
                    + (2.0 * e_ov_ia[c_idx] - e_oo_ki_a[c_idx]) * r1k[c_idx];
            }
        }
        s1[ia] += r;
    }
    const gdft_mark s1m = gdft_arena_mark();
    double *dtau_t = gdft_take((size_t)o2v2 * sizeof(double));
    double *z_ovp = gdft_take((size_t)(ov * c->nfit) * sizeof(double));
    double *z_p = gdft_take((size_t)(o * c->nfit * v) * sizeof(double));
    if (!dtau_t || !z_ovp || !z_p) { gdft_arena_free(s1m); return -1; }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t c_idx = 0; c_idx < v; c_idx++)
            for (int64_t k = 0; k < o; k++) {
                const double *restrict d_ki_c = dtau + ((k * o + i) * v + c_idx) * v;
                const double *restrict d_ik_c = dtau + ((i * o + k) * v + c_idx) * v;
                double *restrict dst = dtau_t + ((i * v + c_idx) * o + k) * v;
#pragma omp simd
                for (int64_t d = 0; d < v; d++)
                    dst[d] = 2.0 * d_ik_c[d] - d_ki_c[d];
            }
    /* s1[i,a] += sum_{c,k,d} dtau_e[i,c,k,d] (ac|kd) = sum_{P,c} Z[i,c,P] B_vv[P,a,c] */
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov, c->nfit, ov, 1.0, dtau_t, ov, c->b_ov, ov, 0.0, z_ovp, c->nfit);
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t q = 0; q < c->nfit; q++)
            for (int64_t c_idx = 0; c_idx < v; c_idx++)
                z_p[(i * c->nfit + q) * v + c_idx] = z_ovp[(i * v + c_idx) * c->nfit + q];
    {
        double *bvv_a = gdft_take((size_t)(v * c->nfit * v) * sizeof(double));
        if (!bvv_a) { gdft_arena_free(s1m); return -1; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t a = 0; a < v; a++)
            for (int64_t q = 0; q < c->nfit; q++)
                memcpy(bvv_a + (a * c->nfit + q) * v, c->b_vv + (q * v + a) * v, (size_t)v * sizeof(double));
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, c->nfit * v, 1.0, z_p, c->nfit * v, bvv_a, c->nfit * v, 1.0, s1, v);
    }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t a = 0; a < v; a++)
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++) {
                const double *restrict d_kl = dtau + ((k * o + l) * v + a) * v;
                const double *restrict d_lk = dtau + ((l * o + k) * v + a) * v;
                double *restrict dst = dtau_t + ((a * o + k) * o + l) * v;
#pragma omp simd
                for (int64_t c_idx = 0; c_idx < v; c_idx++)
                    dst[c_idx] = 2.0 * d_kl[c_idx] - d_lk[c_idx];
            }
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, o * ov, -1.0, c->e_ooov_i, o * ov, dtau_t, o * ov, 1.0, s1, v);
    gdft_arena_free(s1m);
    return 0;
}

static int eom_sigma_s2(const eom_ctx *c, const double *restrict r1, const double *restrict r2,
    const double *restrict dtau, const double *restrict vvtau_a,
    const double *restrict dloo, const double *restrict dlvv,
    const double *restrict dwoo, const double *restrict o_dtau,
    const double *restrict da1, const double *restrict da3,
    double *restrict w1, const double *restrict oo_ijab, double *restrict s2) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    (void)nth;
    const int64_t o = c->o, v = c->v, core = c->core, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const gdft_mark s2m = gdft_arena_mark();
    double *buf1 = gdft_take((size_t)o2v2 * sizeof(double));
    double *buf2 = gdft_take((size_t)o2v2 * sizeof(double));
    if (!buf1 || !buf2) { gdft_arena_free(s2m); return -1; }

    /* Initialize s2 with diagonal + vvtau_a (already T1-dressed) + ootau */
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, o2, 1.0, c->woo, o2, dtau, v2, 0.0, buf1, v2);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, o2, 1.0, dwoo, o2, c->tau, v2, 1.0, buf1, v2);
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double eij = c->eps[core + i] + c->eps[core + j];
            const int64_t ij = i * o + j;
            for (int64_t a = 0; a < v; a++) {
                const double ea_ij = c->eps[core + o + a] - eij;
                const int64_t base = (ij * v + a) * v;
                for (int64_t b = 0; b < v; b++)
                    s2[base + b] = (ea_ij + c->eps[core + o + b]) * r2[base + b] + buf1[base + b] + vvtau_a[base + b];
            }
        }

    /* Cancel D*D cross term from T1-dressed B_vv: -sum_{k,l} t1[k,a] t1[l,b] o_dtau[(k*o+l)*o2 + ij] */
    {
        const gdft_mark cm = gdft_arena_mark();
        double *ot1 = gdft_take((size_t)(o * o2 * v) * sizeof(double));
        if (!ot1) { gdft_arena_free(s2m); return -1; }
        /* o_dtau is [k, l, ij]; per-k (o2 x o) * (o x v) -> ot1[k, ij, b] */
        const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
        for (int64_t k = 0; k < o; k++)
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v, o, 1.0, o_dtau + k * o * o2, o2, c->t1, v, 0.0, ot1 + k * o2 * v, v);
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, c->t1, v, ot1, o2 * v, 0.0, buf1, o2 * v);
        gdft_arena_free(cm);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const int64_t ij = i * o + j;
                for (int64_t a = 0; a < v; a++) {
                    const double *restrict b_aij = buf1 + (a * o2 + ij) * v;
                    double *restrict s_ija = s2 + (ij * v + a) * v;
                    for (int64_t b = 0; b < v; b++) s_ija[b] -= b_aij[b];
                }
            }
    }

    /* Remaining xy term: -P(ia,jb) (r1^T * z_tau_k) */
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, r1, v, c->z_tau_k, o2 * v, 0.0, buf1, o2 * v);
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const int64_t ij = i * o + j, ji = j * o + i;
            for (int64_t a = 0; a < v; a++) {
                const double *restrict xy_aij = buf1 + (a * o2 + ij) * v;
                double *restrict s_ija = s2 + (ij * v + a) * v;
                for (int64_t b = 0; b < v; b++)
                    s_ija[b] -= xy_aij[b] + buf1[(b * o2 + ji) * v + a];
            }
        }

    /* Ring terms: e_s1 (in buf1) and e_s2 (in buf2) */
    {
        const gdft_mark em = gdft_arena_mark();
        double *r_kc = gdft_take((size_t)o2v2 * sizeof(double));
        if (!r_kc) { gdft_arena_free(s2m); return -1; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t kc = 0; kc < ov; kc++) {
            const int64_t k = kc / v, c_idx = kc % v;
            for (int64_t j = 0; j < o; j++) {
                const double *restrict r_kj = r2 + ((k * o + j) * v + c_idx) * v;
                const double *restrict r_jk = r2 + ((j * o + k) * v + c_idx) * v;
                double *restrict rjb = r_kc + kc * ov + j * v;
#pragma omp simd
                for (int64_t b = 0; b < v; b++) rjb[b] = 2.0 * r_kj[b] - r_jk[b];
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, c->w_a1, ov, r_kc, ov, 0.0, buf1, ov);
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, da1, ov, c->t_kcjb, ov, 1.0, buf1, ov);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t kc = 0; kc < ov; kc++) {
            const int64_t k = kc / v, c_idx = kc % v;
            for (int64_t j = 0; j < o; j++)
                memcpy(r_kc + kc * ov + j * v, r2 + ((j * o + k) * v + c_idx) * v, (size_t)v * sizeof(double));
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, c->w_a3, ov, r_kc, ov, 0.0, buf2, ov);
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, da3, ov, c->t_kcbj, ov, 1.0, buf2, ov);
        gdft_arena_free(em);
#pragma omp simd
        for (int64_t idx = 0; idx < o2v2; idx++) buf1[idx] -= 0.5 * buf2[idx];
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const int64_t ij = i * o + j;
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a, ja = j * v + a;
                    const double *restrict es1_ia = buf1 + ia * ov + j * v;
                    const double *restrict es2_ja = buf2 + ja * ov + i * v;
                    double *restrict s_ija = s2 + (ij * v + a) * v;
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t jb = j * v + b, ib = i * v + b;
                        s_ija[b] += es1_ia[b] + buf1[jb * ov + ia] - buf2[ib * ov + ja] - es2_ja[b];
                    }
                }
            }
    }

    /* u_s2 -> buf1, plus w1 - oo_ijab */
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, v, v, 1.0, r2, v, c->lvv, v, 0.0, buf1, v);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, v, v, 1.0, c->t2, v, dlvv, v, 1.0, buf1, v);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, o * v2, o, -1.0, c->loo, o, r2, o * v2, 1.0, buf1, o * v2);
    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, o * v2, o, -1.0, dloo, o, c->t2, o * v2, 1.0, buf1, o * v2);
#pragma omp simd
    for (int64_t idx = 0; idx < o2v2; idx++) w1[idx] -= oo_ijab[idx];

    /* ov_ijab -> buf2, subtracted from buf1 */
    {
        const gdft_mark om = gdft_arena_mark();
        double *ov_r = gdft_take((size_t)(o2 * ov) * sizeof(double));
        double *y_ijak = gdft_take((size_t)(o2 * ov) * sizeof(double));
        if (!ov_r || !y_ijak) { gdft_arena_free(s2m); return -1; }
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov * o, o, v, 1.0, c->e_ovov, v, r1, v, 0.0, ov_r, o);
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, c->ov_t_ijak, o, r1, v, 0.0, buf2, v);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t k = 0; k < o; k++)
                        y_ijak[((i * o + j) * v + a) * o + k] = ov_r[((i * v + a) * o + k) * o + j];
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, y_ijak, o, c->t1, v, 1.0, buf2, v);
        gdft_arena_free(om);
    }
#pragma omp simd
    for (int64_t idx = 0; idx < o2v2; idx++) buf1[idx] -= buf2[idx];

    /* x_aibj -> buf2 */
    {
        const gdft_mark xm = gdft_arena_mark();
        double *x_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
        if (!x_kibj) { gdft_arena_free(s2m); return -1; }
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, o, v, 1.0, c->e_oovv_c, v, r1, v, 0.0, x_kibj, o);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, c->t1, v, x_kibj, o2 * v, 0.0, buf2, o2 * v);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, r1, v, c->x_kibj_t1, o2 * v, 1.0, buf2, o2 * v);
        gdft_arena_free(xm);
    }

#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij = i * o + j, ji = j * o + i;
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                const double *restrict w1_ai = w1 + (a * o + i) * ov;
                const double *restrict xa_ai = buf2 + (a * o + i) * ov;
                const int64_t b0 = (i == j) ? a : 0;
                for (int64_t b = b0; b < v; b++) {
                    const int64_t jb = j * v + b;
                    const int64_t idx = (ij * v + a) * v + b;
                    const int64_t idx_s = (ji * v + b) * v + a;
                    const double h_ijab = buf1[idx] + w1[(b * o + j) * ov + ia] - xa_ai[b * o + j];
                    const double h_jiba = buf1[idx_s] + w1_ai[jb] - buf2[(b * o + j) * ov + a * o + i];
                    const double val = s2[idx] + h_ijab + h_jiba;
                    s2[idx] = val;
                    s2[idx_s] = val;
                }
            }
        }
    gdft_arena_free(s2m);
    return 0;
}

static int eom_sigma_df(const eom_ctx *c, const double *restrict r1, const double *restrict r2,
    const double *restrict dtau, const double *restrict vvtau_a, double *restrict s1, double *restrict s2) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    (void)nth;
    const int64_t o = c->o, v = c->v, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const gdft_mark smark = gdft_arena_mark();
    double *dfoo = gdft_take((size_t)o2 * sizeof(double));
    double *dfvv = gdft_take((size_t)v2 * sizeof(double));
    double *dloo = gdft_take((size_t)o2 * sizeof(double));
    double *dlvv = gdft_take((size_t)v2 * sizeof(double));
    double *dfov = gdft_take((size_t)ov * sizeof(double));
    double *dwoo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *o_dtau = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *w1 = gdft_take((size_t)o2v2 * sizeof(double));
    double *oo_ijab = gdft_take((size_t)o2v2 * sizeof(double));
    double *da1 = gdft_take((size_t)o2v2 * sizeof(double));
    double *da3 = gdft_take((size_t)o2v2 * sizeof(double));
    if (!dfoo || !dfvv || !dloo || !dlvv || !dfov || !dwoo || !o_dtau || !tmp_o4 || !w1 || !oo_ijab || !da1 || !da3) {
        gdft_arena_free(smark); return -1;
    }

    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, c->l_ovov, ov, r1, 1, 0.0, dfov, 1);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, o, o * v2, 1.0, c->l_oovv, o * v2, dtau, o * v2, 0.0, dfoo, o);
    memcpy(dloo, dfoo, (size_t)o2 * sizeof(double));
    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, 1, ov, 1.0, c->l_ooov, ov, r1, 1, 1.0, dloo, 1);

    eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, r1, v, c->e_ooov, o * ov, 0.0, oo_ijab, o * ov);

    {
        const gdft_mark fm = gdft_arena_mark();
        double *dtau_v = gdft_take((size_t)o2v2 * sizeof(double));
        if (!dtau_v) { gdft_arena_free(smark); return -1; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t a = 0; a < v; a++) {
            double *restrict dst = dtau_v + a * o2 * v;
            for (int64_t kl = 0; kl < o2; kl++)
                memcpy(dst + kl * v, dtau + (kl * v + a) * v, (size_t)v * sizeof(double));
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, v, v, o2 * v, -1.0, dtau_v, o2 * v, c->l_v_oov, o2 * v, 0.0, dfvv, v);
        gdft_arena_free(fm);
    }
    memcpy(dlvv, dfvv, (size_t)v2 * sizeof(double));

    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2, o2, v2, 1.0, c->e_oovv_cd, v2, dtau, v2, 0.0, o_dtau, o2);
    memcpy(dwoo, o_dtau, (size_t)(o2 * o2) * sizeof(double));
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * o, o, v, 1.0, c->e_ooov, v, r1, v, 0.0, tmp_o4, o);
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    dwoo[((k * o + l) * o + i) * o + j] += tmp_o4[((k * o + i) * o + l) * o + j]
                        + tmp_o4[((l * o + j) * o + k) * o + i];

    /* Build w1, w2 (scoped), dlvv, da1, da3 using only 2 temporary o2v2 buffers */
    {
        const gdft_mark gm = gdft_arena_mark();
        double *w2 = gdft_take((size_t)o2v2 * sizeof(double));
        double *t_in = gdft_take((size_t)o2v2 * sizeof(double));
        if (!w2 || !t_in || eom_df_w1_w2_dlvv(bl, nth, o, v, c->nfit, c->b_ov, c->b_vv, r1, w1, w2, dlvv) != 0) {
            gdft_arena_free(smark); return -1;
        }
        for (int64_t a = 0; a < v; a++)
            for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                double sub = 0.0;
                for (int64_t k = 0; k < o; k++)
                    sub += w1[(a * o + k) * ov + k * v + c_idx];
                dlvv[a * v + c_idx] -= sub;
            }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < ov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            const double *restrict r1i = r1 + i * v, *restrict t1i = c->t1 + i * v;
            for (int64_t l = 0; l < o; l++) {
                const double *restrict r2il_a = r2 + ((i * o + l) * v + a) * v;
                const double *restrict r2li_a = r2 + ((l * o + i) * v + a) * v;
                const double tla = c->t1[l * v + a], rla = r1[l * v + a];
                const int64_t row = ia * ov + l * v;
#pragma omp simd
                for (int64_t d = 0; d < v; d++)
                    t_in[row + d] = r2il_a[d] - (0.5 * r2li_a[d] + r1i[d] * tla + t1i[d] * rla);
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, t_in, ov, c->e_ovov_m, ov, 0.0, da1, ov);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < ov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            const double *restrict r1i = r1 + i * v, *restrict t1i = c->t1 + i * v;
            for (int64_t l = 0; l < o; l++) {
                const double *restrict r2li_a = r2 + ((l * o + i) * v + a) * v;
                const double tla = c->t1[l * v + a], rla = r1[l * v + a];
                const int64_t row = ia * ov + l * v;
#pragma omp simd
                for (int64_t d = 0; d < v; d++)
                    t_in[row + d] = 0.5 * r2li_a[d] + r1i[d] * tla + t1i[d] * rla;
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, t_in, ov, c->e_ovov_k, ov, 0.0, da3, ov);
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, c->e_ooov_kicl, o, r1, v, 0.0, t_in, v);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < ov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            const double *restrict w1_ai = w1 + (a * o + i) * ov;
            const double *restrict oo_ai = oo_ijab + (a * o + i) * ov;
            double *restrict dst1 = da1 + ia * ov;
            double *restrict dst3 = da3 + ia * ov;
            for (int64_t k = 0; k < o; k++) {
                const double *restrict o2_ki = t_in + (k * o + i) * v2;
                for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                    const int64_t kc = k * v + c_idx;
                    const double w2_term = w2[((a * v + c_idx) * o + k) * o + i] - o2_ki[c_idx * v + a];
                    dst3[kc] += w2_term;
                    dst1[kc] += w1_ai[kc] - oo_ai[kc] - 0.5 * w2_term;
                }
            }
        }
        gdft_arena_free(gm);
    }

    int st = eom_sigma_s1(c, r1, r2, dtau, dfoo, dfvv, dfov, s1);
    if (st == 0) st = eom_sigma_s2(c, r1, r2, dtau, vvtau_a, dloo, dlvv, dwoo, o_dtau, da1, da3, w1, oo_ijab, s2);
    gdft_arena_free(smark);
    return st;
}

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

static int eom_ctx_build_ztau(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_ov, const double *b_vv, const double *tau, double *z_tau_k) {
    const int64_t o2 = o * o, v2 = v * v, nov = o * v;
    const gdft_mark zm = gdft_arena_mark();
    double *bk = gdft_take((size_t)(nfit * v) * sizeof(double));
    double *gk_raw = gdft_take((size_t)(v2 * v) * sizeof(double));
    double *gk_tr = gdft_take((size_t)(v2 * v) * sizeof(double));
    if (!bk || !gk_raw || !gk_tr) { gdft_arena_free(zm); return -1; }
    for (int64_t k = 0; k < o; k++) {
        for (int64_t P = 0; P < nfit; P++)
            memcpy(bk + P * v, b_ov + P * nov + k * v, (size_t)v * sizeof(double));
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, v, nfit, 1.0, b_vv, v2, bk, v, 0.0, gk_raw, v);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c_idx = 0; c_idx < v; c_idx++)
                for (int64_t d = 0; d < v; d++)
                    gk_tr[(b * v + c_idx) * v + d] = gk_raw[(b * v + d) * v + c_idx];
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2, v, v2, 1.0, tau, v2, gk_tr, v2, 0.0, z_tau_k + k * o2 * v, v);
    }
    gdft_arena_free(zm);
    return 0;
}

static void eom_ctx_dress_bvv(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_ov, const double *b_vv, const double *t1, double *b_vv_t) {
    const int64_t v2 = v * v, nov = o * v;
    memcpy(b_vv_t, b_vv, (size_t)(nfit * v2) * sizeof(double));
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
    for (int64_t P = 0; P < nfit; P++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, -1.0, t1, v, b_ov + P * nov, v, 1.0, b_vv_t + P * v2, v);
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
}

static int eom_ctx_init(eom_ctx *c, const gdft_wfn *w, const gdft_job *job, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2) {
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit, m = o + v;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, nov = o * v, o2v2 = o2 * v2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    memset(c, 0, sizeof(*c));
    c->bl = bl; c->nth = nth; c->o = o; c->v = v; c->nfit = nfit; c->core = core;
    c->eps = w->eps; c->t1 = t1; c->t2 = t2;

    double *b_ov = gdft_take((size_t)(nfit * nov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *b_vv_t = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_oovv_c = gdft_take((size_t)o2v2 * sizeof(double));
    if (!b_ov || !b_vv || !b_vv_t || !e_oooo || !e_ooov || !e_ovov || !e_oovv_c)
        return -1;
    {
        const gdft_mark bm = gdft_arena_mark();
        double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
        double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
        if (!bpq || !b_oo || gdft_df_bpq(bl, job, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq) != 0) {
            gdft_arena_free(bm);
            return -1;
        }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * m2;
            for (int64_t i = 0; i < o; i++) {
                memcpy(b_oo + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
                memcpy(b_ov + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
            }
            for (int64_t a = 0; a < v; a++)
                memcpy(b_vv + (P * v + a) * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
        }
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, nov, nfit, 1.0, b_oo, o2, b_ov, nov, 0.0, e_ooov, nov);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, nov, nov, nfit, 1.0, b_ov, nov, b_ov, nov, 0.0, e_ovov, nov);
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
        gdft_arena_free(bm);
    }
    eom_ctx_dress_bvv(bl, nth, o, v, nfit, b_ov, b_vv, t1, b_vv_t);

    double *e_oovv_cd = gdft_take((size_t)o2v2 * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)o2v2 * sizeof(double));
    double *e_ovov_m = gdft_take((size_t)o2v2 * sizeof(double));
    double *e_ooov_i = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *e_ooov_kicl = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *l_oovv = gdft_take((size_t)o2v2 * sizeof(double));
    double *l_ovov = gdft_take((size_t)o2v2 * sizeof(double));
    double *l_ooov = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *l_v_oov = gdft_take((size_t)o2v2 * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double));
    double *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *loo = gdft_take((size_t)o2 * sizeof(double));
    double *lvv = gdft_take((size_t)v2 * sizeof(double));
    double *fov = gdft_take((size_t)nov * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *w_a1 = gdft_take((size_t)o2v2 * sizeof(double));
    double *w_a3 = gdft_take((size_t)o2v2 * sizeof(double));
    double *t_kcjb = gdft_take((size_t)o2v2 * sizeof(double));
    double *t_kcbj = gdft_take((size_t)o2v2 * sizeof(double));
    double *z_tau_k = gdft_take((size_t)(o * o2 * v) * sizeof(double));
    double *ov_t_ijak = gdft_take((size_t)(o2 * nov) * sizeof(double));
    double *x_kibj_t1 = gdft_take((size_t)(o2 * nov) * sizeof(double));
    if (!e_oovv_cd || !e_ovov_k || !e_ovov_m || !e_ooov_i || !e_ooov_kicl || !l_oovv || !l_ovov || !l_ooov || !l_v_oov || !tau || !foo || !fvv || !loo || !lvv || !fov || !woo || !w_a1 || !w_a3 || !t_kcjb || !t_kcbj || !z_tau_k || !ov_t_ijak || !x_kibj_t1)
        return -1;

#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                const double *restrict ekc = e_ovov + (k * v + c_idx) * nov + l * v;
                for (int64_t d = 0; d < v; d++) {
                    const double val = ekc[d];
                    const double lv = 2.0 * val - e_ovov[(k * v + d) * nov + l * v + c_idx];
                    e_oovv_cd[((k * o + l) * v + c_idx) * v + d] = val;
                    e_ovov_k[(k * v + d) * nov + l * v + c_idx] = val;
                    l_oovv[((k * o + l) * v + c_idx) * v + d] = lv;
                    l_ovov[(k * v + c_idx) * nov + l * v + d] = lv;
                    l_v_oov[(c_idx * o2 + k * o + l) * v + d] = lv;
                }
            }
    for (int64_t idx = 0; idx < o2v2; idx++)
        e_ovov_m[idx] = e_ovov[idx] - 0.5 * e_ovov_k[idx];
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                    const double v1 = e_ooov[(k * o + i) * nov + l * v + c_idx];
                    const double v2 = e_ooov[(l * o + i) * nov + k * v + c_idx];
                    l_ooov[(k * o + i) * nov + l * v + c_idx] = 2.0 * v1 - v2;
                    e_ooov_i[((i * o + k) * o + l) * v + c_idx] = v1;
                    e_ooov_kicl[((k * o + i) * v + c_idx) * o + l] = v1;
                }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *restrict t2ij = t2 + (i * o + j) * v2;
            double *restrict tij = tau + (i * o + j) * v2;
            const double *restrict t1i = t1 + i * v, *restrict t1j = t1 + j * v;
            for (int64_t a = 0; a < v; a++) {
                const double tia = t1i[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = t2ij[a * v + b] + tia * t1j[b];
            }
        }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t kc = 0; kc < nov; kc++) {
        const int64_t k = kc / v, c_idx = kc % v;
        for (int64_t j = 0; j < o; j++) {
            const double *restrict t_kj = t2 + ((k * o + j) * v + c_idx) * v;
            const double *restrict t_jk = t2 + ((j * o + k) * v + c_idx) * v;
            double *restrict tjb = t_kcjb + kc * nov + j * v;
            double *restrict tbj = t_kcbj + kc * nov + j * v;
#pragma omp simd
            for (int64_t b = 0; b < v; b++) {
                tjb[b] = 2.0 * t_kj[b] - t_jk[b];
                tbj[b] = t_jk[b];
            }
        }
    }

    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, 1, nov, 1.0, l_ovov, nov, t1, 1, 0.0, fov, 1);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, o, o * v2, 1.0, l_oovv, o * v2, tau, o * v2, 0.0, foo, o);
    memcpy(loo, foo, (size_t)o2 * sizeof(double));
    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, 1, nov, 1.0, l_ooov, nov, t1, 1, 1.0, loo, 1);
    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, o, v, 1.0, e_oovv_c, v, t1, v, 0.0, x_kibj_t1, o);

    {
        const gdft_mark wm = gdft_arena_mark();
        double *tau_v = gdft_take((size_t)o2v2 * sizeof(double));
        double *w1_t = gdft_take((size_t)o2v2 * sizeof(double));
        double *w2_t = gdft_take((size_t)o2v2 * sizeof(double));
        double *oo_t = gdft_take((size_t)o2v2 * sizeof(double));
        double *o_tau = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *o_t1 = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *g_a1 = gdft_take((size_t)o2v2 * sizeof(double));
        double *g_s1 = gdft_take((size_t)o2v2 * sizeof(double));
        double *g_s2 = gdft_take((size_t)o2v2 * sizeof(double));
        double *ov_t = gdft_take((size_t)(o2 * nov) * sizeof(double));
        if (!tau_v || !w1_t || !w2_t || !oo_t || !o_tau || !o_t1 || !g_a1 || !g_s1 || !g_s2 || !ov_t) {
            gdft_arena_free(wm); return -1;
        }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t a = 0; a < v; a++) {
            double *restrict dst = tau_v + a * o2 * v;
            for (int64_t kl = 0; kl < o2; kl++)
                memcpy(dst + kl * v, tau + (kl * v + a) * v, (size_t)v * sizeof(double));
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, v, v, o2 * v, -1.0, tau_v, o2 * v, l_v_oov, o2 * v, 0.0, fvv, v);
        memcpy(lvv, fvv, (size_t)v2 * sizeof(double));
        if (eom_df_w1_w2_dlvv(bl, nth, o, v, nfit, b_ov, b_vv, t1, w1_t, w2_t, lvv) != 0) {
            gdft_arena_free(wm); return -1;
        }
        eom_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * nov, o, 1.0, t1, v, e_ooov, o * nov, 0.0, oo_t, o * nov);
        for (int64_t a = 0; a < v; a++)
            for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                double sub = 0.0;
                for (int64_t k = 0; k < o; k++) sub += w1_t[(a * o + k) * nov + k * v + c_idx];
                lvv[a * v + c_idx] -= sub;
            }

        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 0.0, o_tau, o2);
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, o_t1, o);
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        woo[((k * o + l) * o + i) * o + j] = e_oooo[((k * o + i) * o + l) * o + j]
                            + o_tau[((k * o + l) * o + i) * o + j]
                            + o_t1[((k * o + i) * o + l) * o + j] + o_t1[((l * o + j) * o + k) * o + i];

#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < nov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            const double *restrict t1i = t1 + i * v;
            for (int64_t l = 0; l < o; l++) {
                const double *restrict t2il_a = t2 + ((i * o + l) * v + a) * v;
                const double *restrict t2li_a = t2 + ((l * o + i) * v + a) * v;
                const double tla = t1[l * v + a];
                const int64_t row = ia * nov + l * v;
                for (int64_t d = 0; d < v; d++)
                    g_a1[row + d] = t2il_a[d] - (0.5 * t2li_a[d] + t1i[d] * tla);
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, nov, nov, 1.0, g_a1, nov, e_ovov, nov, 0.0, g_s1, nov);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < nov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            for (int64_t l = 0; l < o; l++)
                memcpy(g_a1 + ia * nov + l * v, t2 + ((i * o + l) * v + a) * v, (size_t)v * sizeof(double));
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, nov, nov, -0.5, g_a1, nov, e_ovov_k, nov, 1.0, g_s1, nov);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < nov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            const double *restrict t1i = t1 + i * v;
            for (int64_t l = 0; l < o; l++) {
                const double *restrict t2li_a = t2 + ((l * o + i) * v + a) * v;
                const double tla = t1[l * v + a];
                const int64_t row = ia * nov + l * v;
                for (int64_t d = 0; d < v; d++)
                    g_a1[row + d] = 0.5 * t2li_a[d] + t1i[d] * tla;
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, nov, nov, -1.0, g_a1, nov, e_ovov_k, nov, 0.0, g_s2, nov);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < nov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            for (int64_t k = 0; k < o; k++) {
                const double *restrict e_ki = e_ooov + (k * o + i) * nov;
                for (int64_t c_idx = 0; c_idx < v; c_idx++) {
                    const int64_t kc = k * v + c_idx;
                    double s1 = e_ovov[kc * nov + ia] + g_s1[ia * nov + kc]
                        + w1_t[(a * o + i) * nov + kc] - oo_t[(a * o + i) * nov + kc];
                    double s2 = e_oovv_c[((k * o + i) * v + a) * v + c_idx] + g_s2[ia * nov + kc]
                        + w2_t[((a * v + c_idx) * o + k) * o + i];
                    for (int64_t l = 0; l < o; l++)
                        s2 -= e_ki[l * v + c_idx] * t1[l * v + a];
                    w_a1[ia * nov + kc] = s1 - 0.5 * s2;
                    w_a3[ia * nov + kc] = s2;
                }
            }
        }
        eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nov * o, o, v, 1.0, e_ovov, v, t1, v, 0.0, ov_t, o);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t k = 0; k < o; k++)
                        ov_t_ijak[((i * o + j) * v + a) * o + k] = ov_t[((i * v + a) * o + k) * o + j];
        gdft_arena_free(wm);
    }

    if (eom_ctx_build_ztau(bl, nth, o, v, nfit, b_ov, b_vv, tau, z_tau_k) != 0) return -1;

    c->b_ov = b_ov; c->b_vv = b_vv; c->b_vv_t = b_vv_t;
    c->e_oooo = e_oooo; c->e_ooov = e_ooov; c->e_ovov = e_ovov; c->e_oovv_c = e_oovv_c;
    c->e_oovv_cd = e_oovv_cd; c->e_ovov_k = e_ovov_k; c->e_ovov_m = e_ovov_m; c->e_ooov_i = e_ooov_i; c->e_ooov_kicl = e_ooov_kicl;
    c->l_oovv = l_oovv; c->l_ovov = l_ovov; c->l_ooov = l_ooov; c->l_v_oov = l_v_oov;
    c->tau = tau; c->foo = foo; c->fvv = fvv; c->loo = loo; c->lvv = lvv; c->fov = fov; c->woo = woo;
    c->w_a1 = w_a1; c->w_a3 = w_a3; c->t_kcjb = t_kcjb; c->t_kcbj = t_kcbj;
    c->z_tau_k = z_tau_k; c->ov_t_ijak = ov_t_ijak; c->x_kibj_t1 = x_kibj_t1;
    return 0;
}

static void eom_pack_vec(int nth, int64_t o, int64_t v, const double *restrict r1, const double *restrict r2, double *restrict dst) {
    (void)nth;
    const int64_t nov = o * v, v2 = v * v;
    const double s2 = 1.4142135623730950488;
    memcpy(dst, r1, (size_t)nov * sizeof(double));
    double *restrict d2 = dst + nov;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        const int64_t row0 = i * o - i * (i - 1) / 2;
        const double *restrict src_ii = r2 + (i * o + i) * v2;
        double *restrict dst_ii = d2 + row0 * v2;
        for (int64_t a = 0; a < v; a++) {
            dst_ii[a * v + a] = src_ii[a * v + a];
            for (int64_t b = a + 1; b < v; b++) {
                const double sym = 0.5 * (src_ii[a * v + b] + src_ii[b * v + a]);
                dst_ii[a * v + b] = sym;
                dst_ii[b * v + a] = sym;
            }
        }
        for (int64_t j = i + 1; j < o; j++) {
            const double *restrict src = r2 + (i * o + j) * v2;
            double *restrict dp = d2 + (row0 + (j - i)) * v2;
#pragma omp simd
            for (int64_t k = 0; k < v2; k++) dp[k] = s2 * src[k];
        }
    }
}

static void eom_sym_ii_packed(int nth, int64_t o, int64_t v, double *restrict vec) {
    (void)nth;
    const int64_t v2 = v * v;
    double *restrict d2 = vec + o * v;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        const int64_t row0 = i * o - i * (i - 1) / 2;
        double *restrict blk = d2 + row0 * v2;
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = a + 1; b < v; b++) {
                const double sym = 0.5 * (blk[a * v + b] + blk[b * v + a]);
                blk[a * v + b] = sym;
                blk[b * v + a] = sym;
            }
        }
    }
}

static void eom_unpack_vec(int nth, int64_t o, int64_t v, const double *restrict src, double *restrict r1, double *restrict r2) {
    (void)nth;
    const int64_t nov = o * v, v2 = v * v;
    const double inv_s2 = 0.7071067811865475244;
    memcpy(r1, src, (size_t)nov * sizeof(double));
    const double *restrict s2 = src + nov;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        const int64_t row0 = i * o - i * (i - 1) / 2;
        const double *restrict sp_ii = s2 + row0 * v2;
        double *restrict dst_ii = r2 + (i * o + i) * v2;
        for (int64_t a = 0; a < v; a++) {
            dst_ii[a * v + a] = sp_ii[a * v + a];
            for (int64_t b = a + 1; b < v; b++) {
                const double sym = 0.5 * (sp_ii[a * v + b] + sp_ii[b * v + a]);
                dst_ii[a * v + b] = sym;
                dst_ii[b * v + a] = sym;
            }
        }
        for (int64_t j = i + 1; j < o; j++) {
            const double *restrict sp = s2 + (row0 + (j - i)) * v2;
            double *restrict dij = r2 + (i * o + j) * v2;
            double *restrict dji = r2 + (j * o + i) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double *restrict spa = sp + a * v;
                double *restrict dija = dij + a * v;
                for (int64_t b = 0; b < v; b++) {
                    const double val = inv_s2 * spa[b];
                    dija[b] = val;
                    dji[b * v + a] = val;
                }
            }
        }
    }
}

static void eom_build_dtau_batch(int nth, int64_t o, int64_t v, int nvec, int64_t namp_sym,
    const double *restrict t1, const double *restrict B_in, double *restrict r1_b, double *restrict r2_b, double *restrict dtau_b) {
    (void)nth;
    const int64_t o2 = o * o, v2 = v * v, nov = o * v, o2v2 = o2 * v2;
    for (int iv = 0; iv < nvec; iv++) {
        double *r1 = r1_b + (size_t)iv * (size_t)nov;
        double *r2 = r2_b + (size_t)iv * (size_t)o2v2;
        eom_unpack_vec(nth, o, v, B_in + (size_t)iv * (size_t)namp_sym, r1, r2);
        double *dtau = dtau_b + (size_t)iv * (size_t)o2v2;
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < o2; ij++) {
            const int64_t i = ij / o, j = ij % o;
            const double *restrict r2ij = r2 + ij * v2;
            double *restrict dt = dtau + ij * v2;
            const double *restrict r1i = r1 + i * v, *restrict t1j = t1 + j * v;
            const double *restrict t1i = t1 + i * v, *restrict r1j = r1 + j * v;
            for (int64_t a = 0; a < v; a++) {
                const double r1ia = r1i[a], t1ia = t1i[a];
                for (int64_t b = 0; b < v; b++)
                    dt[a * v + b] = r2ij[a * v + b] + r1ia * t1j[b] + t1ia * r1j[b];
            }
        }
    }
}

static int eom_davidson(const eom_ctx *c, const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int cvs_ncore, int nst, int k0, int max_sub, double tol, const double *diag,
    double *B, double *S, double *out_e, double *osc_out, double *r1_out) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = o * o, v2 = v * v, nov = o * v, o2v2 = o2 * v2;
    const int64_t op = o * (o + 1) / 2, namp = nov + op * v2;
    const gdft_mark dm = gdft_arena_mark();
    const size_t msub2 = (size_t)EOM_MSUB * (size_t)EOM_MSUB * sizeof(double);
    double *gs_h = gdft_take((size_t)EOM_MSUB * sizeof(double));
    double *s1_tmp = gdft_take((size_t)nov * sizeof(double));
    double *s2_tmp = gdft_take((size_t)o2v2 * sizeof(double));
    double *hfull = gdft_take(msub2);
    double *hsub = gdft_take(msub2);
    double *vr = gdft_take(msub2);
    if (!gs_h || !s1_tmp || !s2_tmp || !hfull || !hsub || !vr) { gdft_arena_free(dm); return -1; }
    double wr[EOM_MSUB], wi[EOM_MSUB], vcol[EOM_MSUB];
    int n_cur = k0, n_done = 0;

    for (int dav = 0; dav < EOM_MAXDAV; dav++) {
        const int nvec = n_cur - n_done;
        if (nvec > 0) {
            const gdft_mark bm = gdft_arena_mark();
            double *vvtau_b = gdft_take((size_t)((int64_t)nvec * o2v2) * sizeof(double));
            double *r1_one = gdft_take((size_t)nov * sizeof(double));
            double *r2_one = gdft_take((size_t)o2v2 * sizeof(double));
            double *dtau_one = gdft_take((size_t)o2v2 * sizeof(double));
            if (!vvtau_b || !r1_one || !r2_one || !dtau_one) { gdft_arena_free(dm); return -1; }
            if (eom_vvvv_ladder_batch(bl, nth, o, v, c->nfit, nvec, namp, c->b_vv_t, c->t1,
                    B + (size_t)n_done * (size_t)namp, vvtau_b) != 0) {
                gdft_arena_free(dm); return -1;
            }
            for (int iv = 0; iv < nvec; iv++) {
                const int j = n_done + iv;
                eom_build_dtau_batch(nth, o, v, 1, namp, c->t1, B + (size_t)j * (size_t)namp, r1_one, r2_one, dtau_one);
                if (eom_sigma_df(c, r1_one, r2_one, dtau_one, vvtau_b + (size_t)iv * (size_t)o2v2, s1_tmp, s2_tmp) != 0) {
                    gdft_arena_free(dm); return -1;
                }
                if (cvs_ncore > 0)
                    eom_cvs_project(o, v, cvs_ncore, s1_tmp, s2_tmp);
                eom_pack_vec(nth, o, v, s1_tmp, s2_tmp, S + (size_t)j * (size_t)namp);
            }
            gdft_arena_free(bm);
            eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, n_cur, nvec, namp, 1.0,
                B, namp, S + (size_t)n_done * (size_t)namp, namp, 0.0, hfull + n_done, EOM_MSUB);
            if (n_done > 0)
                eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, nvec, n_done, namp, 1.0,
                    B + (size_t)n_done * (size_t)namp, namp, S, namp, 0.0, hfull + n_done * EOM_MSUB, EOM_MSUB);
        }
        n_done = n_cur;
        for (int i = 0; i < n_cur; i++)
            memcpy(hsub + i * n_cur, hfull + i * EOM_MSUB, (size_t)n_cur * sizeof(double));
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
        int n_add = 0, conv = (take == nst) ? 1 : 0;
        if (take > 0) {
            const gdft_mark rm = gdft_arena_mark();
            const size_t v_bytes = (size_t)take * (size_t)n_cur * sizeof(double);
            double *res_all = gdft_take((size_t)((int64_t)take * namp) * sizeof(double));
            double *v_s = gdft_take(v_bytes);
            double *v_b = gdft_take(v_bytes);
            if (!res_all || !v_s || !v_b) { gdft_arena_free(dm); return -1; }
            for (int s = 0; s < take; s++) {
                const int r = ord[s];
                const double lam = wr[r];
                for (int j = 0; j < n_cur; j++) {
                    const double cj = vr[j * n_cur + r];
                    v_s[s * n_cur + j] = cj;
                    v_b[s * n_cur + j] = -lam * cj;
                }
            }
            eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, take, namp, n_cur, 1.0, v_s, n_cur, S, namp, 0.0, res_all, namp);
            eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, take, namp, n_cur, 1.0, v_b, n_cur, B, namp, 1.0, res_all, namp);
            for (int s = 0; s < take; s++) {
                const double *restrict rv = res_all + (size_t)s * (size_t)namp;
                const double lam = wr[ord[s]];
                double rn2 = 0.0;
#pragma omp simd reduction(+ : rn2)
                for (int64_t k = 0; k < namp; k++) rn2 += rv[k] * rv[k];
                if (sqrt(rn2) > tol) {
                    conv = 0;
                    if (n_cur + n_add < max_sub) {
                        double *restrict bn = B + (size_t)(n_cur + n_add) * (size_t)namp;
#pragma omp simd
                        for (int64_t k = 0; k < namp; k++) {
                            double d = diag[k] - lam;
                            if (fabs(d) < 0.05) d = (d >= 0.0 ? 0.05 : -0.05);
                            bn[k] = -rv[k] / d;
                        }
                        if (cvs_ncore > 0) {
                            eom_unpack_vec(nth, o, v, bn, s1_tmp, s2_tmp);
                            eom_cvs_project(o, v, cvs_ncore, s1_tmp, s2_tmp);
                            eom_pack_vec(nth, o, v, s1_tmp, s2_tmp, bn);
                        } else {
                            eom_sym_ii_packed(nth, o, v, bn);
                        }
                        double pre_nrm = 0.0;
#pragma omp simd reduction(+ : pre_nrm)
                        for (int64_t k = 0; k < namp; k++) pre_nrm += bn[k] * bn[k];
                        pre_nrm = sqrt(pre_nrm);
                        if (pre_nrm > 0.0) {
                            const double pinv = 1.0 / pre_nrm;
#pragma omp simd
                            for (int64_t k = 0; k < namp; k++) bn[k] *= pinv;
                        }
                        const int n_orth = n_cur + n_add;
                        for (int pass = 0; pass < 2; pass++) {
                            eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, n_orth, 1, namp, 1.0, B, namp, bn, 1, 0.0, gs_h, 1);
                            eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, 1, namp, n_orth, -1.0, gs_h, n_orth, B, namp, 1.0, bn, namp);
                        }
                        double nrm = 0.0;
#pragma omp simd reduction(+ : nrm)
                        for (int64_t k = 0; k < namp; k++) nrm += bn[k] * bn[k];
                        nrm = sqrt(nrm);
                        if (nrm > 1e-4) {
                            const double inv = 1.0 / nrm;
#pragma omp simd
                            for (int64_t k = 0; k < namp; k++) bn[k] *= inv;
                            n_add++;
                        }
                    }
                }
            }
            gdft_arena_free(rm);
        }
        if (conv || dav == EOM_MAXDAV - 1) {
            eom_compute_osc(w, job, mol, c->core, o, v, take, n_cur, namp, ord, vr, B, out_e, osc_out);
            eom_extract_r1(take, n_cur, nov, namp, ord, vr, B, r1_out);
            break;
        }
        if (n_add == 0) {
            if (n_cur >= max_sub && take > 0) {
                /* Exact S-preserving thick restart in coefficient space (0 recomputed sigma vectors) */
                const int cap = (take + 4 < max_sub / 2) ? (take + 4) : (max_sub / 2);
                const gdft_mark qm = gdft_arena_mark();
                double *qmat = gdft_take((size_t)cap * (size_t)n_cur * sizeof(double));
                if (!qmat) { gdft_arena_free(dm); return -1; }
                int kept = 0;
                for (int s = 0; s < n_real && kept < cap; s++) {
                    const int r = ord[s];
                    for (int j = 0; j < n_cur; j++) vcol[j] = vr[j * n_cur + r];
                    for (int pass = 0; pass < 2; pass++) {
                        for (int q = 0; q < kept; q++) {
                            double dot = 0.0;
                            for (int j = 0; j < n_cur; j++) dot += qmat[q * n_cur + j] * vcol[j];
                            for (int j = 0; j < n_cur; j++) vcol[j] -= dot * qmat[q * n_cur + j];
                        }
                    }
                    double nrm = 0.0;
                    for (int j = 0; j < n_cur; j++) nrm += vcol[j] * vcol[j];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-10) {
                        const double inv = 1.0 / nrm;
                        for (int j = 0; j < n_cur; j++) qmat[kept * n_cur + j] = vcol[j] * inv;
                        kept++;
                    }
                }
                if (kept > 0) {
                    const gdft_mark cm = gdft_arena_mark();
                    double *Bnew = gdft_take((size_t)((int64_t)kept * namp) * sizeof(double));
                    if (!Bnew) { gdft_arena_free(dm); return -1; }
                    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, kept, namp, n_cur, 1.0, qmat, n_cur, B, namp, 0.0, Bnew, namp);
                    memcpy(B, Bnew, (size_t)((int64_t)kept * namp) * sizeof(double));
                    eom_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, kept, namp, n_cur, 1.0, qmat, n_cur, S, namp, 0.0, Bnew, namp);
                    memcpy(S, Bnew, (size_t)((int64_t)kept * namp) * sizeof(double));
                    gdft_arena_free(cm);
                    gdft_arena_free(qm);
                    eom_dgemm_mt(bl, nth, NO_TRANS, TRANS, kept, kept, namp, 1.0, B, namp, S, namp, 0.0, hfull, EOM_MSUB);
                    n_cur = kept;
                    n_done = kept;
                    continue;
                }
                gdft_arena_free(qm);
            }
            eom_compute_osc(w, job, mol, c->core, o, v, take, n_cur, namp, ord, vr, B, out_e, osc_out);
            eom_extract_r1(take, n_cur, nov, namp, ord, vr, B, r1_out);
            break;
        }
        n_cur += n_add;
    }
    gdft_arena_free(dm);
    return 0;
}

static int eomcc_rhf_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    int cvs_ncore, int nstates_req, double *exc_out, double *osc_out,
    double *r1_out, gdft_res *res) {
    GDFT_SPAN_STAGE(sp_eom, "cc", "eomcc");
    if (!w || !job || !mol || !w->dfb || w->df.pack)
        return -1;
    double ec = 0.0;
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const double tol = job->eom_conv > 0.0 ? job->eom_conv : CC_TOL;
    double *t1 = NULL, *t2 = NULL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec, &t1, &t2, NULL) != 0)
        return -1;
    if (res) {
        res->e_corr = ec;
        res->energy += ec;
    }
    const int64_t core = cvs_ncore > 0 ? 0 : ((job->nzcore > 0 && job->nzcore < mol->nocc) ? job->nzcore : job->nfrozen);
    const int64_t o = mol->nocc - core, v = w->nmo - mol->nocc;
    const int64_t v2 = v * v, nov = o * v, op = o * (o + 1) / 2, namp = nov + op * v2;
    if (o <= 0 || v <= 0) {
        free(t1), free(t2);
        return 0;
    }
    const int64_t n_sing = (cvs_ncore > 0 && cvs_ncore < o) ? (int64_t)cvs_ncore * v : nov;
    const int req = nstates_req > 0 ? nstates_req : (job->nstates > 0 ? job->nstates : 3);
    const int nst = req < (int)n_sing ? req : (int)n_sing;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;

    const gdft_mark emark = gdft_arena_mark();
    eom_ctx ctx;
    if (eom_ctx_init(&ctx, w, job, core, o, v, t1, t2) != 0) {
        gdft_arena_free(emark);
        free(t1), free(t2);
        return -1;
    }

    int max_sub = 4 * nst + 8;
    if (max_sub < 16) max_sub = 16;
    if (max_sub > EOM_MSUB) max_sub = EOM_MSUB;
    int k0 = nst + 2;
    if (k0 > (int)nov) k0 = (int)nov;
    if (k0 > max_sub) k0 = max_sub;
    double *diag = gdft_take((size_t)namp * sizeof(double));
    double *B = gdft_take((size_t)((int64_t)max_sub * namp) * sizeof(double));
    double *S = gdft_take((size_t)((int64_t)max_sub * namp) * sizeof(double));
    if (!diag || !B || !S) { gdft_arena_free(emark); free(t1); free(t2); return -1; }
    memset(B, 0, (size_t)((int64_t)k0 * namp) * sizeof(double));
    {
        const gdft_mark cm = gdft_arena_mark();
        double *cis_h = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *cis_e = gdft_take((size_t)nov * sizeof(double));
        if (!cis_h || !cis_e) { gdft_arena_free(emark); free(t1); free(t2); return -1; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ia = 0; ia < nov; ia++) {
            const int64_t i = ia / v, a = ia % v;
            diag[ia] = w->eps[core + o + a] - w->eps[core + i];
            for (int64_t jb = 0; jb < nov; jb++) {
                const int64_t j = jb / v, b = jb % v;
                double val = (ia == jb) ? diag[ia] : 0.0;
                val += 2.0 * ctx.e_ovov[ia * nov + jb] - ctx.e_oovv_c[((i * o + j) * v + a) * v + b];
                cis_h[ia * nov + jb] = val;
            }
        }
        if (cvs_ncore > 0 && cvs_ncore < o) {
            const int64_t ncvs = (int64_t)cvs_ncore * v;
            double *cis_c = gdft_take((size_t)(ncvs * ncvs) * sizeof(double));
            double *cis_ce = gdft_take((size_t)ncvs * sizeof(double));
            if (cis_c && cis_ce) {
                for (int64_t p = 0; p < ncvs; p++)
                    memcpy(cis_c + p * ncvs, cis_h + p * nov, (size_t)ncvs * sizeof(double));
                gdft_eigh(job->bl, ncvs, cis_c, cis_ce);
                for (int s = 0; s < k0 && s < (int)ncvs; s++)
                    memcpy(B + (size_t)s * (size_t)namp, cis_c + s * ncvs, (size_t)ncvs * sizeof(double));
            }
        } else {
            double *cis_v = gdft_take((size_t)((int64_t)k0 * nov) * sizeof(double));
            if (cis_v && gdft_dav_sym_lowest(job->bl, nov, k0, cis_h, cis_e, cis_v, nth) == 0) {
                for (int s = 0; s < k0; s++)
                    memcpy(B + (size_t)s * (size_t)namp, cis_v + (int64_t)s * nov, (size_t)nov * sizeof(double));
            } else {
                gdft_eigh(job->bl, nov, cis_h, cis_e);
                for (int s = 0; s < k0; s++)
                    memcpy(B + (size_t)s * (size_t)namp, cis_h + s * nov, (size_t)nov * sizeof(double));
            }
        }
        gdft_arena_free(cm);
    }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        const int64_t row0 = i * o - i * (i - 1) / 2;
        for (int64_t j = i; j < o; j++) {
            const double eij = w->eps[core + i] + w->eps[core + j];
            double *restrict dp = diag + nov + (row0 + (j - i)) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double ea = w->eps[core + o + a] - eij;
                for (int64_t b = 0; b < v; b++)
                    dp[a * v + b] = ea + w->eps[core + o + b];
            }
        }
    }

double out_e[EOM_MSUB] = { 0 };
    if (eom_davidson(&ctx, w, job, mol, cvs_ncore, nst, k0, max_sub, tol, diag, B, S, out_e, osc_out, r1_out) != 0) {
        gdft_arena_free(emark);
        return -1;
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
    (void)is_sacci;
    return eomcc_rhf_core(w, job, mol, 0, 0, NULL, NULL, NULL, res);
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
        st = eomcc_rhf_core(&w, &jloc, &m, cvs_ncore, nstates, exc_ha, osc_out, NULL, NULL);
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
        st = eomcc_rhf_core(&w, &jloc, &m, cvs_ncore, n_core, core_exc, core_osc, r1_core, NULL);
    if (!st && n_val > 0) {
        jloc.nstates = n_val;
        st = eomcc_rhf_core(&w, &jloc, &m, 0, n_val, val_exc, NULL, r1_val, NULL);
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
    (void)nth;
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
    if (!tmp_c) { gdft_arena_free(sm); return; }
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
    gdft_arena_free(sm);
}

/* Exact EA-EOM-CCSD sigma vector: (1p: r1[a], 2p1h: r2[j,a,b]) -> (s1[a], s2[j,a,b]) */
static void eom_ea_sigma(const eom_hbar *hb, const double *t2, int nth,
    const double *r, double *s) {
    const int64_t o = hb->o, v = hb->v, ov = o * v, vv = v * v;
    const double *r1 = r, *r2 = r + v;
    double *s1 = s, *s2 = s + v;
    (void)nth;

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
    if (!tmp_k) { gdft_arena_free(sm); return; }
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
    gdft_arena_free(sm);
}

/* IP-EOM-CCSD, EA-EOM-CCSD, and Spin-Flip SF-EOM-CCSD solver */
static int eom_ipea_davidson(const eom_hbar *hb, const double *t2, int mode, int nth, int64_t o, int64_t v,
    int nroots, double *evals_ha, double *r1_out) {
    const int64_t dim = (mode == GDFT_EOM_IP) ? (o + o * o * v) : (v + o * v * v);
    const int64_t n1 = (mode == GDFT_EOM_IP) ? o : v;
    const int max_sub = (dim < 128) ? (int)dim : 128;
    const gdft_mark dm = gdft_arena_mark();
    double *V = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *AV = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    double *Hsub = gdft_take_zeros((size_t)((int64_t)max_sub * max_sub) * sizeof(double));
    double *wr = gdft_take((size_t)max_sub * sizeof(double));
    double *wi = gdft_take((size_t)max_sub * sizeof(double));
    double *vr = gdft_take((size_t)((int64_t)max_sub * max_sub) * sizeof(double));
    double *res_v = gdft_take((size_t)dim * sizeof(double));
    double *raw_r = gdft_take((size_t)dim * sizeof(double));
    int64_t *dord = gdft_take((size_t)dim * sizeof(int64_t));
    int *idx_arr = gdft_take((size_t)max_sub * sizeof(int));
    if (!V || !AV || !diag || !Hsub || !wr || !wi || !vr || !res_v || !raw_r || !dord || !idx_arr) {
        gdft_arena_free(dm);
        return -1;
    }
    if (mode == GDFT_EOM_IP) {
        for (int64_t i = 0; i < o; i++) diag[i] = -hb->f_oo[i * o + i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    diag[o + (i * o + j) * v + b] = hb->f_vv[b * v + b] - hb->f_oo[i * o + i] - hb->f_oo[j * o + j];
    } else {
        for (int64_t a = 0; a < v; a++) diag[a] = hb->f_vv[a * v + a];
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    diag[v + j * v * v + a * v + b] = hb->f_vv[a * v + a] + hb->f_vv[b * v + b] - hb->f_oo[j * o + j];
    }
    int nsub = nroots + 4;
    if (nsub < 4) nsub = 4;
    if (nsub > (int)n1) nsub = (int)n1;
    if (nroots > nsub && nroots <= (int)dim) nsub = nroots;
    if (nsub > max_sub) nsub = max_sub;
    if (nsub < 1) nsub = 1;
    for (int64_t p = 0; p < dim; p++) dord[p] = p;
    for (int64_t a = 0; a < n1; a++)
        for (int64_t b = a + 1; b < n1; b++)
            if (diag[dord[b]] < diag[dord[a]]) { int64_t t = dord[a]; dord[a] = dord[b]; dord[b] = t; }
    if (nsub > (int)n1) {
        for (int64_t a = n1; a < nsub; a++) {
            int64_t best = a;
            for (int64_t b = a + 1; b < dim; b++)
                if (diag[dord[b]] < diag[dord[best]]) best = b;
            int64_t t = dord[a]; dord[a] = dord[best]; dord[best] = t;
        }
    }
    for (int s = 0; s < nsub; s++) {
        V[(int64_t)s * dim + dord[s]] = 1.0;
        if (mode == GDFT_EOM_IP) eom_ip_sigma(hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
        else eom_ea_sigma(hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
    }
    int nr = 0, nsub_last = nsub;
    for (int it = 0; it < 60; it++) {
        nsub_last = nsub;
        for (int p = 0; p < nsub; p++)
            for (int q = 0; q < nsub; q++) {
                double dot = 0.0;
                const double *vp = V + (int64_t)p * dim, *avq = AV + (int64_t)q * dim;
                for (int64_t k = 0; k < dim; k++) dot += vp[k] * avq[k];
                Hsub[p * nsub + q] = dot;
            }
        if (eom_hqr2(nsub, Hsub, wr, wi, vr) != 0) break;
        nr = 0;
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
            memset(raw_r, 0, (size_t)dim * sizeof(double));
            for (int p = 0; p < nsub; p++) {
                const double cp = vr[p * nsub + ri];
                const double *vp = V + (int64_t)p * dim, *avp = AV + (int64_t)p * dim;
                for (int64_t k = 0; k < dim; k++) raw_r[k] += cp * (avp[k] - lam * vp[k]);
            }
            double rnrm = 0.0;
            for (int64_t k = 0; k < dim; k++) rnrm += raw_r[k] * raw_r[k];
            rnrm = sqrt(rnrm);
            if (rnrm > max_res) max_res = rnrm;
            if (rnrm > 1e-7 && nsub + added < max_sub) {
                for (int64_t k = 0; k < dim; k++) {
                    double d = lam - diag[k];
                    if (fabs(d) < 1e-2) d = (d >= 0.0) ? 1e-2 : -1e-2;
                    res_v[k] = raw_r[k] / d;
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (int p = 0; p < nsub + added; p++) {
                        const double *vp = V + (int64_t)p * dim;
                        double dot = 0.0;
                        for (int64_t k = 0; k < dim; k++) dot += vp[k] * res_v[k];
                        for (int64_t k = 0; k < dim; k++) res_v[k] -= dot * vp[k];
                    }
                }
                double nrm = 0.0;
                for (int64_t k = 0; k < dim; k++) nrm += res_v[k] * res_v[k];
                nrm = sqrt(nrm);
                if (nrm <= 1e-8 && nsub + added < (int)dim) {
                    memcpy(res_v, raw_r, (size_t)dim * sizeof(double));
                    for (int pass = 0; pass < 2; pass++) {
                        for (int p = 0; p < nsub + added; p++) {
                            const double *vp = V + (int64_t)p * dim;
                            double dot = 0.0;
                            for (int64_t k = 0; k < dim; k++) dot += vp[k] * res_v[k];
                            for (int64_t k = 0; k < dim; k++) res_v[k] -= dot * vp[k];
                        }
                    }
                    nrm = 0.0;
                    for (int64_t k = 0; k < dim; k++) nrm += res_v[k] * res_v[k];
                    nrm = sqrt(nrm);
                }
                if (nrm > 1e-10) {
                    double *vnew = V + (int64_t)(nsub + added) * dim;
                    const double inv = 1.0 / nrm;
                    for (int64_t k = 0; k < dim; k++) vnew[k] = res_v[k] * inv;
                    if (mode == GDFT_EOM_IP) eom_ip_sigma(hb, t2, nth, vnew, AV + (int64_t)(nsub + added) * dim);
                    else eom_ea_sigma(hb, t2, nth, vnew, AV + (int64_t)(nsub + added) * dim);
                    added++;
                }
            }
        }
        if (max_res <= 1e-7 || (added == 0 && nsub == (int)dim)) break;
        if (nsub + added >= max_sub && max_sub < (int)dim) {
            const int keep_max = (nroots + 4 < nr) ? (nroots + 4) : nr;
            int keep = 0;
            for (int r = 0; r < keep_max; r++) {
                double *dst = AV + (int64_t)keep * dim;
                memset(dst, 0, (size_t)dim * sizeof(double));
                for (int p = 0; p < nsub; p++) {
                    const double cp = vr[p * nsub + idx_arr[r]];
                    const double *vp = V + (int64_t)p * dim;
                    for (int64_t k = 0; k < dim; k++) dst[k] += cp * vp[k];
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (int q = 0; q < keep; q++) {
                        const double *vq = AV + (int64_t)q * dim;
                        double dot = 0.0;
                        for (int64_t k = 0; k < dim; k++) dot += vq[k] * dst[k];
                        for (int64_t k = 0; k < dim; k++) dst[k] -= dot * vq[k];
                    }
                }
                double nrm = 0.0;
                for (int64_t k = 0; k < dim; k++) nrm += dst[k] * dst[k];
                nrm = sqrt(nrm);
                if (nrm > 1e-10) {
                    const double inv = 1.0 / nrm;
                    for (int64_t k = 0; k < dim; k++) dst[k] *= inv;
                    keep++;
                }
            }
            if (keep == 0) break;
            memcpy(V, AV, (size_t)((int64_t)keep * dim) * sizeof(double));
            for (int s = 0; s < keep; s++) {
                if (mode == GDFT_EOM_IP) eom_ip_sigma(hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
                else eom_ea_sigma(hb, t2, nth, V + (int64_t)s * dim, AV + (int64_t)s * dim);
            }
            nsub = keep;
        } else if (added == 0) {
            break;
        } else {
            nsub += added;
        }
    }
    const int take = nroots < nr ? nroots : nr;
    for (int r = 0; r < take; r++) {
        evals_ha[r] = wr[idx_arr[r]];
        if (r1_out) {
            memset(r1_out + (int64_t)r * n1, 0, (size_t)n1 * sizeof(double));
            for (int p = 0; p < nsub_last; p++) {
                const double cp = vr[p * nsub_last + idx_arr[r]];
                for (int64_t k = 0; k < n1; k++)
                    r1_out[(int64_t)r * n1 + k] += cp * V[(int64_t)p * dim + k];
            }
        }
    }
    gdft_arena_free(dm);
    return 0;
}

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
        double *bfull = gdft_df_store_is_pk(w->dfb) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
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

    const int rc = eom_ipea_davidson(&hb, t2, mode, nth, o, v, nroots, evals_ha, r1_out);
    free(t1); free(t2);
    gdft_arena_free(am);
    return rc;
}

/* Complex linear solve (A_re + i A_im) x = b for GFCCSD */
