/* RHF/UHF/ROHF and RKS/UKS SCF driver with DF/COSX integrals and DIIS/ADIIS/EDIIS/QC. */
#include "gdft_linalg.h"
#include "gdft_x2c.h"
#include "priv.h"
#include <stdio.h> /* GDFT_SCF_TRACE lines only; kernels never log */

enum { SCF_DIIS_MAX = 8 };

/* Pulay step-norm cap engaged during recent oscillation; keeps large DIIS steps bounded. */
static const double _SCF_DIIS_CMAX = 10.0;
static const double _SCF_SMEAR_ON = 1.0e-3;
static const double _SCF_SOSC_RATIO = 1.2;
static const int _SCF_SOSC_MIN = 2;
void gdft_scf_ctrl_f(const float *feat, float *out);

/* Guest-Saunders effective Fock matrix in MO basis, transformed back to AO F_a, with MO commutator error. */
static double rohf_fock_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t na, int64_t nb, double *Fa,
    const double *Fb, const double *C, const double *S, const double *X, double *T1, double *T2,
    double *M, double *A, double *eps_a, double *eps_b, double *err) {
    GDFT_SPAN_FN("drv");
    const int64_t nn = n * n, mm = nmo * nmo;
    /* T1 = Fa * C, T2 = C^T * Fa * C */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fa, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, T2, nmo);
    /* T1 = Fb * C, M = C^T * Fb * C */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fb, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, M, nmo);
    double max_err = 0.0;
    for (int64_t p = 0; p < nmo; p++) {
        eps_a[p] = T2[p * nmo + p];
        eps_b[p] = M[p * nmo + p];
        err[p * nmo + p] = 0.0;
        const double vpp = 0.5 * (T2[p * nmo + p] + M[p * nmo + p]);
        T2[p * nmo + p] = vpp;
        for (int64_t q = p + 1; q < nmo; q++) {
            const double fa = T2[p * nmo + q], fb = M[p * nmo + q], fc = 0.5 * (fa + fb);
            double v = fc, e = 0.0;
            if (p < nb && q >= nb && q < na)
                v = fb, e = fb;
            else if (p >= nb && p < na && q >= na)
                v = fa, e = fa;
            else if (p < nb && q >= na)
                v = fc, e = fc;
            T2[p * nmo + q] = T2[q * nmo + p] = v;
            err[p * nmo + q] = e;
            err[q * nmo + p] = -e;
            const double ae = fabs(e);
            if (ae > max_err)
                max_err = ae;
        }
    }
    /* Fa = (S * C) * F_eff * (S * C)^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, T1, nmo, T2, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, M, nmo, T1, nmo, 0.0, Fa, n);
    /* Rotate err from MO basis C into fixed Lowdin basis X: U = X^T * (S * C), err_X = U * err * U^T */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, X, nmo, T1, nmo, 0.0, A, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, A, nmo, err, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, nmo, 1.0, M, nmo, A, nmo, 0.0, err, nmo);
    (void)nn;
    (void)mm;
    return max_err;
}

/* Pulay commutator E = X^T (F D S - S D F) X in double (SCF fixed-point exception). */
static double scf_grad_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t nocc, double occ, int use_occ,
    const double *F, const double *D, const double *C, const double *X, const double *SX,
    double *T1, double *T2, double *M, double *L, double *A, double *B, double *err) {
    GDFT_SPAN_FN("drv");
    if (use_occ && nocc > 0 && 4 * nocc < 3 * n) {
        const double wt = sqrt(occ);
        for (int64_t r = 0; r < n; r++)
            for (int64_t k = 0; k < nocc; k++)
                L[r * nocc + k] = wt * C[r * nmo + k];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, F, n, L, nocc, 0.0, T1, nocc);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nocc, n, 1.0, X, nmo, T1, nocc, 0.0, B, nocc);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nocc, n, 1.0, SX, nmo, L, nocc, 0.0, A, nocc);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, nocc, 1.0, B, nocc, A, nocc, 0.0, M, nmo);
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F, n, X, nmo, 0.0, T1, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, D, n, SX, nmo, 0.0, T2, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, T1, nmo, T2, nmo, 0.0, M, nmo);
    }
    double max_err = 0.0;
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            const double v = M[p * nmo + q] - M[q * nmo + p];
            err[p * nmo + q] = v;
            const double av = fabs(v);
            if (av > max_err)
                max_err = av;
        }
    return max_err;
}

/* Equilibrated double-precision Pulay DIIS solve (SCF fixed-point exception). */
static int scf_diis_d(int cnt, int64_t nf, int64_t ne, double *const *fs, double *const *es, double *F_out,
    int allow_cap) {
    GDFT_SPAN_FN("drv");
    if (cnt <= 1) {
        memcpy(F_out, fs[0], (size_t)nf * sizeof(double));
        return 0;
    }
    double gram[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < cnt; i++) {
        for (int j = 0; j <= i; j++) {
            double tot = 0.0;
            const double *ei = es[i], *ej = es[j];
#pragma omp simd reduction(+ : tot)
            for (int64_t k = 0; k < ne; k++)
                tot += ei[k] * ej[k];
            gram[i][j] = gram[j][i] = tot;
        }
    }
    for (int start = 0; start < cnt - 1; start++) {
        const int m = cnt - start, dim = m + 1;
        double scl = 0.0;
        for (int i = 0; i < m; i++)
            if (gram[start + i][start + i] > scl)
                scl = gram[start + i][start + i];
        if (!(scl > 0.0))
            break;
        double a[SCF_DIIS_MAX + 1][SCF_DIIS_MAX + 1], rhs[SCF_DIIS_MAX + 1];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++)
                a[i][j] = gram[start + i][start + j] / scl;
            a[i][m] = a[m][i] = -1.0;
            rhs[i] = 0.0;
        }
        a[m][m] = 0.0;
        rhs[m] = -1.0;
        int ok = 1;
        for (int k = 0; k < dim; k++) {
            int piv = k;
            double best = fabs(a[k][k]);
            for (int r = k + 1; r < dim; r++)
                if (fabs(a[r][k]) > best) {
                    best = fabs(a[r][k]);
                    piv = r;
                }
            if (!(best > 1e-14)) {
                ok = 0;
                break;
            }
            if (piv != k) {
                for (int c = k; c < dim; c++) {
                    double t = a[k][c];
                    a[k][c] = a[piv][c];
                    a[piv][c] = t;
                }
                double t = rhs[k];
                rhs[k] = rhs[piv];
                rhs[piv] = t;
            }
            const double inv = 1.0 / a[k][k];
            for (int r = k + 1; r < dim; r++) {
                const double f = a[r][k] * inv;
                for (int c = k + 1; c < dim; c++)
                    a[r][c] -= f * a[k][c];
                rhs[r] -= f * rhs[k];
            }
        }
        double c[SCF_DIIS_MAX + 1] = { 0 };
        double cmax = 0.0;
        if (ok) {
            for (int k = dim - 1; k >= 0; k--) {
                double s = rhs[k];
                for (int j = k + 1; j < dim; j++)
                    s -= a[k][j] * c[j];
                c[k] = s / a[k][k];
            }
            for (int i = 0; i < m; i++) {
                const double av = fabs(c[i]);
                if (av > cmax)
                    cmax = av;
            }
        }
        /* Condition-gated Tikhonov ridge regularization when Pulay matrix is ill-conditioned or weights blow up. */
        if (!ok || (allow_cap && cmax > _SCF_DIIS_CMAX)) {
            const double ridges[2] = { 1e-6, 1e-4 };
            for (int ri = 0; ri < 2; ri++) {
                double ar[SCF_DIIS_MAX + 1][SCF_DIIS_MAX + 1], rhsr[SCF_DIIS_MAX + 1];
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < m; j++)
                        ar[i][j] = gram[start + i][start + j] / scl;
                    ar[i][i] += ridges[ri];
                    ar[i][m] = ar[m][i] = -1.0;
                    rhsr[i] = 0.0;
                }
                ar[m][m] = 0.0;
                rhsr[m] = -1.0;
                int rok = 1;
                for (int k = 0; k < dim; k++) {
                    int piv = k;
                    double best = fabs(ar[k][k]);
                    for (int r = k + 1; r < dim; r++)
                        if (fabs(ar[r][k]) > best) {
                            best = fabs(ar[r][k]);
                            piv = r;
                        }
                    if (!(best > 1e-14)) {
                        rok = 0;
                        break;
                    }
                    if (piv != k) {
                        for (int col = k; col < dim; col++) {
                            double t = ar[k][col];
                            ar[k][col] = ar[piv][col];
                            ar[piv][col] = t;
                        }
                        double t = rhsr[k];
                        rhsr[k] = rhsr[piv];
                        rhsr[piv] = t;
                    }
                    const double inv = 1.0 / ar[k][k];
                    for (int r = k + 1; r < dim; r++) {
                        const double f = ar[r][k] * inv;
                        for (int col = k + 1; col < dim; col++)
                            ar[r][col] -= f * ar[k][col];
                        rhsr[r] -= f * rhsr[k];
                    }
                }
                if (rok) {
                    for (int k = dim - 1; k >= 0; k--) {
                        double s = rhsr[k];
                        for (int j = k + 1; j < dim; j++)
                            s -= ar[k][j] * c[j];
                        c[k] = s / ar[k][k];
                    }
                    cmax = 0.0;
                    for (int i = 0; i < m; i++) {
                        const double av = fabs(c[i]);
                        if (av > cmax)
                            cmax = av;
                    }
                    ok = 1;
                    if (!allow_cap || cmax <= _SCF_DIIS_CMAX)
                        break;
                }
            }
        }
        if (!ok)
            continue;
        const double cap_w = (allow_cap && cmax > _SCF_DIIS_CMAX) ? 1.0 - _SCF_DIIS_CMAX / cmax : 0.0;
        for (int64_t e = 0; e < nf; e++) {
            double tot = 0.0;
            for (int i = 0; i < m; i++)
                tot += c[i] * fs[start + i][e];
            F_out[e] = cap_w > 0.0 ? tot + cap_w * (fs[cnt - 1][e] - tot) : tot;
        }
        return cap_w > 0.0;
    }
    memcpy(F_out, fs[cnt - 1], (size_t)nf * sizeof(double));
    return 0;
}

/* Augmented-DIIS (Hu & Yang 2010) on the simplex c_i >= 0, sum c_i = 1. */
static void scf_adiis_d(int cnt, int64_t nf, double *const *fs, float *const *ds, double *F_out) {
    if (cnt <= 1) {
        memcpy(F_out, fs[0], (size_t)nf * sizeof(double));
        return;
    }
    const int n = cnt - 1;
    const double *fn = fs[n];
    const float *dn = ds[n];
    double lin[SCF_DIIS_MAX] = { 0 }, q[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < cnt; i++) {
        double g = 0.0;
        const float *di = ds[i];
        _Pragma("omp simd reduction(+:g)") for (int64_t k = 0; k < nf; k++) g += fn[k] * (double)(di[k] - dn[k]);
        lin[i] = g;
        for (int j = 0; j < cnt; j++) {
            double h = 0.0;
            const double *fi = fs[i];
            const float *dj = ds[j];
            _Pragma("omp simd reduction(+:h)") for (int64_t k = 0; k < nf; k++) h += (fi[k] - fn[k]) * (double)(dj[k] - dn[k]);
            q[i][j] = h;
        }
    }
    double qmax = 1e-6;
    for (int i = 0; i < cnt; i++)
        for (int j = 0; j < cnt; j++) {
            q[i][j] = 0.5 * (q[i][j] + q[j][i]);
            if (fabs(q[i][j]) > qmax)
                qmax = fabs(q[i][j]);
        }
    double c[SCF_DIIS_MAX] = { 0 };
    c[n] = 1.0;
    const double lr = 0.5 / (2.0 * cnt * qmax + 1.0);
    for (int step = 0; step < 120; step++) {
        double g[SCF_DIIS_MAX];
        for (int i = 0; i < cnt; i++) {
            g[i] = lin[i];
            for (int j = 0; j < cnt; j++)
                g[i] += q[i][j] * c[j];
        }
        for (int i = 0; i < cnt; i++)
            c[i] -= lr * g[i];
        double u[SCF_DIIS_MAX];
        for (int i = 0; i < cnt; i++)
            u[i] = c[i];
        for (int i = 0; i < cnt; i++)
            for (int j = i + 1; j < cnt; j++)
                if (u[j] > u[i]) {
                    double t = u[i];
                    u[i] = u[j];
                    u[j] = t;
                }
        double css = 0.0, theta = 0.0;
        for (int i = 0; i < cnt; i++) {
            css += u[i];
            const double t = (css - 1.0) / (double)(i + 1);
            if (i + 1 == cnt || u[i + 1] <= t) {
                theta = t;
                break;
            }
        }
        double dmax = 0.0;
        for (int i = 0; i < cnt; i++) {
            const double cn = c[i] - theta > 0.0 ? c[i] - theta : 0.0;
            if (fabs(cn - c[i]) > dmax)
                dmax = fabs(cn - c[i]);
            c[i] = cn;
        }
        if (dmax < 1e-8)
            break;
    }
    memset(F_out, 0, (size_t)nf * sizeof(double));
    for (int i = 0; i < cnt; i++) {
        const double ci = c[i];
        if (ci <= 1e-12)
            continue;
        const double *restrict fi = fs[i];
        _Pragma("omp simd") for (int64_t k = 0; k < nf; k++) F_out[k] += ci * fi[k];
    }
}

/* Energy-DIIS (Kudin-Scuseria-Cances 2002) on the simplex c_i >= 0, sum c_i = 1. */
static void scf_ediis_d(int cnt, int64_t nf, double *const *fs, float *const *ds, const double *es, double *F_out) {
    if (cnt <= 1) {
        memcpy(F_out, fs[0], (size_t)nf * sizeof(double));
        return;
    }
    double q[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < cnt; i++) {
        q[i][i] = 0.0;
        for (int j = 0; j < i; j++) {
            double tr = 0.0;
            const double *fi = fs[i], *fj = fs[j];
            const float *di = ds[i], *dj = ds[j];
            _Pragma("omp simd reduction(+:tr)") for (int64_t k = 0; k < nf; k++) tr += (fi[k] - fj[k]) * (double)(di[k] - dj[k]);
            q[i][j] = q[j][i] = -0.5 * tr;
        }
    }
    double emin = es[0], qmax = 1e-6;
    for (int i = 1; i < cnt; i++)
        if (es[i] < emin)
            emin = es[i];
    for (int i = 0; i < cnt; i++)
        for (int j = 0; j < cnt; j++)
            if (fabs(q[i][j]) > qmax)
                qmax = fabs(q[i][j]);
    double c[SCF_DIIS_MAX] = { 0 };
    int best = 0;
    for (int i = 1; i < cnt; i++)
        if (es[i] < es[best])
            best = i;
    c[best] = 1.0;
    const double lr = 0.5 / (2.0 * cnt * qmax + 1.0);
    for (int step = 0; step < 120; step++) {
        double g[SCF_DIIS_MAX];
        for (int i = 0; i < cnt; i++) {
            g[i] = es[i] - emin;
            for (int j = 0; j < cnt; j++)
                g[i] += 2.0 * q[i][j] * c[j];
        }
        for (int i = 0; i < cnt; i++)
            c[i] -= lr * g[i];
        double u[SCF_DIIS_MAX];
        for (int i = 0; i < cnt; i++)
            u[i] = c[i];
        for (int i = 0; i < cnt; i++)
            for (int j = i + 1; j < cnt; j++)
                if (u[j] > u[i]) {
                    double t = u[i];
                    u[i] = u[j];
                    u[j] = t;
                }
        double css = 0.0, theta = 0.0;
        for (int i = 0; i < cnt; i++) {
            css += u[i];
            const double t = (css - 1.0) / (double)(i + 1);
            if (i + 1 == cnt || u[i + 1] <= t) {
                theta = t;
                break;
            }
        }
        double dmax = 0.0;
        for (int i = 0; i < cnt; i++) {
            const double cn = c[i] - theta > 0.0 ? c[i] - theta : 0.0;
            if (fabs(cn - c[i]) > dmax)
                dmax = fabs(cn - c[i]);
            c[i] = cn;
        }
        if (dmax < 1e-8)
            break;
    }
    memset(F_out, 0, (size_t)nf * sizeof(double));
    for (int i = 0; i < cnt; i++) {
        const double ci = c[i];
        if (ci <= 1e-12)
            continue;
        const double *restrict fi = fs[i];
        _Pragma("omp simd") for (int64_t k = 0; k < nf; k++) F_out[k] += ci * fi[k];
    }
}

/* Standard spherical/Cartesian GTO normalization factor used by libcint PTR_COEFF. */
static double x2c_gto_norm(int l, double a) {
    double fac = 1.0;
    for (int k = 1; k <= 2 * l + 1; k += 2)
        fac *= (double)k;
    return sqrt(pow(2.0 * a, l + 1.5) * pow(2.0, l + 1.5) / (fac * sqrt(M_PI)));
}

/* Evaluate X2C/DKH2 core Hamiltonian in the decontracted primitive basis and recontract to AO basis. */
static int rel_ham_uncontr(const gdft_mol *m, const gdft_cint *ci, const gdft_blas *bl, int rel,
    const double *S_d, const double *T_d, const double *V_d, double *H_d, int nthreads) {
    const int64_t n = m->nao, nn = n * n;
    int max_u = 0;
    for (int s = 0; s < m->nbas; s++)
        max_u += m->bas[s * 8 + 2];
    int *ubas = malloc((size_t)(max_u * 8) * sizeof(int));
    int64_t *uoffs = malloc((size_t)(max_u + 1) * sizeof(int64_t));
    double *uenv = malloc((size_t)(m->env_len + max_u) * sizeof(double));
    if (!ubas || !uoffs || !uenv) {
        free(ubas), free(uoffs), free(uenv);
        return -1;
    }
    memcpy(uenv, m->env, (size_t)m->env_len * sizeof(double));

    int unbas = 0, env_cur = (int)m->env_len;
    int64_t nu = 0;
    /* First pass: collect unique (atom, l, exp) primitive shells */
    int *prim_map = malloc((size_t)max_u * sizeof(int));
    if (!prim_map) {
        free(ubas), free(uoffs), free(uenv);
        return -1;
    }
    int pidx = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int atm = m->bas[s * 8 + 0], l = m->bas[s * 8 + 1], np = m->bas[s * 8 + 2], pexp = m->bas[s * 8 + 5];
        for (int p = 0; p < np; p++) {
            const double ex = m->env[pexp + p];
            int found = -1;
            for (int u = 0; u < unbas; u++) {
                if (ubas[u * 8 + 0] == atm && ubas[u * 8 + 1] == l && fabs(uenv[ubas[u * 8 + 5]] - ex) <= 1e-10 * (1.0 + fabs(ex))) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = unbas++;
                ubas[found * 8 + 0] = atm;
                ubas[found * 8 + 1] = l;
                ubas[found * 8 + 2] = 1;
                ubas[found * 8 + 3] = 1;
                ubas[found * 8 + 4] = 0;
                ubas[found * 8 + 5] = pexp + p;
                ubas[found * 8 + 6] = env_cur;
                ubas[found * 8 + 7] = 0;
                uenv[env_cur++] = x2c_gto_norm(l, ex);
                uoffs[found] = nu;
                nu += 2 * l + 1;
            }
            prim_map[pidx++] = found;
        }
    }
    uoffs[unbas] = nu;

    /* Build contraction matrix C_u (nu, n) */
    double *C_u = calloc((size_t)(nu * n), sizeof(double));
    double *S_u = calloc((size_t)(nu * nu), sizeof(double));
    double *T_u = calloc((size_t)(nu * nu), sizeof(double));
    double *V_u = calloc((size_t)(nu * nu), sizeof(double));
    double *W_u = calloc((size_t)(nu * nu), sizeof(double));
    double *H_u = calloc((size_t)(nu * nu), sizeof(double));
    double *tmp = malloc((size_t)(nu * n) * sizeof(double));
    if (!C_u || !S_u || !T_u || !V_u || !W_u || !H_u || !tmp) {
        free(ubas), free(uoffs), free(uenv), free(prim_map);
        free(C_u), free(S_u), free(T_u), free(V_u), free(W_u), free(H_u), free(tmp);
        return -1;
    }
    pidx = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int l = m->bas[s * 8 + 1], np = m->bas[s * 8 + 2], nc = m->bas[s * 8 + 3];
        const int pexp = m->bas[s * 8 + 5], pcoeff = m->bas[s * 8 + 6];
        const int64_t nao_sh = 2 * l + 1;
        const int64_t cao0 = m->ao_offs[s];
        for (int p = 0; p < np; p++) {
            const int u = prim_map[pidx++];
            const double gn = x2c_gto_norm(l, m->env[pexp + p]);
            const int64_t uao0 = uoffs[u];
            for (int c = 0; c < nc; c++) {
                const double w = m->env[pcoeff + c * np + p] / gn;
                for (int m_i = 0; m_i < nao_sh; m_i++)
                    C_u[(uao0 + m_i) * n + (cao0 + c * nao_sh + m_i)] += w;
            }
        }
    }

    const int64_t sh_u[2] = { 0, unbas };
    int64_t ws = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t wt = gdft_query_work(ci->kin, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t wv = gdft_query_work(ci->nuc, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t ww = gdft_query_work(ci->pnucp, 2, m->atm, m->natm, ubas, unbas, uenv);
    gdft_int_mat(ci->ovlp, 0, ws, S_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->kin, 0, wt, T_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->nuc, 0, wv, V_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->pnucp, 0, ww, W_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);

    if (rel == 2)
        gdft_dkh2_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);
    else
        gdft_x2c_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);

    /* H_d = C_u^T * H_u * C_u */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nu, n, nu, 1.0, H_u, nu, C_u, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nu, 1.0, C_u, n, tmp, n, 0.0, H_d, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++) {
            const double v = 0.5 * (H_d[i * n + j] + H_d[j * n + i]);
            H_d[i * n + j] = H_d[j * n + i] = v;
        }
    (void)S_d;
    (void)T_d;
    (void)V_d;
    (void)nn;
    free(ubas), free(uoffs), free(uenv), free(prim_map);
    free(C_u), free(S_u), free(T_u), free(V_u), free(W_u), free(H_u), free(tmp);
    return 0;
}

static const double _COSX_DFK_WORK_MIN = 3.0e7;
#ifdef __EMSCRIPTEN__
/* unpacked fitting tensor above which a browser hybrid job uses the packed tensor with COSX exchange */
static const double _WASM_DF_BYTES_MAX = 1.5e9;
#endif


#define SCF_LBFGS_M 6

/* Double-precision skew-symmetric matrix exponential exp(K) via scaling and squaring (8-term Taylor). */
static int scf_skew_exp_d(gdft_blas bl, int64_t n, const double *K, double *R) {
    const int64_t nn = n * n;
    double kmax = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        const double v = fabs(K[i]);
        if (v > kmax)
            kmax = v;
    }
    const double norm_est = kmax * (double)n;
    int sq = 0;
    double scale = 1.0;
    while (norm_est * scale > 0.25 && sq < 16) {
        scale *= 0.5;
        sq++;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *T = gdft_take((size_t)nn * sizeof(double));
    double *U = gdft_take((size_t)nn * sizeof(double));
    if (!S || !T || !U) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < nn; i++)
        S[i] = K[i] * scale;
    memset(R, 0, (size_t)nn * sizeof(double));
    memset(T, 0, (size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        R[i * n + i] = 1.0;
        T[i * n + i] = 1.0;
    }
    for (int term = 1; term <= 10; term++) {
        bl.dgemm(101, 111, 111, n, n, n, 1.0 / (double)term, T, n, S, n, 0.0, U, n);
        memcpy(T, U, (size_t)nn * sizeof(double));
        for (int64_t i = 0; i < nn; i++)
            R[i] += T[i];
    }
    for (int k = 0; k < sq; k++) {
        bl.dgemm(101, 111, 111, n, n, n, 1.0, R, n, R, n, 0.0, U, n);
        memcpy(R, U, (size_t)nn * sizeof(double));
    }
    gdft_arena_free(mark);
    return 0;
}

/* Double precision is used for SCF fixed-point L-BFGS state (documented AGENTS.md exception). */
typedef struct {
    double *s[SCF_LBFGS_M];
    double *y[SCF_LBFGS_M];
    double *g_prev;
    double *s_prev;
    double rho[SCF_LBFGS_M];
    double gp_prev;
    int prev_clipped;
    int cnt;
    int head;
    int has_prev;
    int64_t nov;
    double tr_rad;
} scf_lbfgs_t;

static void scf_lbfgs_free(scf_lbfgs_t *lb) {
    for (int k = 0; k < SCF_LBFGS_M; k++) {
        free(lb->s[k]);
        free(lb->y[k]);
        lb->s[k] = lb->y[k] = NULL;
    }
    free(lb->g_prev);
    free(lb->s_prev);
    lb->g_prev = lb->s_prev = NULL;
    lb->cnt = lb->head = lb->has_prev = lb->prev_clipped = 0;
    lb->gp_prev = 0.0;
    lb->nov = 0;
}

static void scf_lbfgs_reset(scf_lbfgs_t *lb) {
    lb->cnt = 0;
    lb->head = 0;
    lb->has_prev = 0;
    lb->prev_clipped = 0;
    lb->gp_prev = 0.0;
    lb->tr_rad = 0.05;
}

/* Parallel-transport stored no x nv L-BFGS vectors under (Uo, Uv): M <- Uo^T M Uv = Foo * M * Fvv^T. */
static void scf_lbfgs_transport_mat(gdft_blas bl, int64_t no, int64_t nv, const double *Foo, const double *Fvv,
    double *M, double *tmp) {
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, nv, no, 1.0, Foo, no, M, nv, 0.0, tmp, nv);
    bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, nv, 1.0, tmp, nv, Fvv, nv, 0.0, M, nv);
}

static void scf_lbfgs_transport(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nv, const double *Foo,
    const double *Fvv, double *tmp) {
    if (!lb->has_prev || lb->nov != no * nv || no <= 0 || nv <= 0)
        return;
    scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->g_prev, tmp);
    scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->s_prev, tmp);
    for (int k = 0; k < lb->cnt; k++) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        if (lb->s[idx] && lb->y[idx]) {
            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->s[idx], tmp);
            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->y[idx], tmp);
        }
    }
}

/* Preconditioned Fletcher trust-region L-BFGS step in occupied-virtual MO rotation space. */
static void scf_lbfgs_step_d(scf_lbfgs_t *lb, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, float *p_out) {
    const int64_t nv = nmo - no;
    const int64_t nov = no * nv;
    if (nov <= 0)
        return;
    if (lb->nov != nov) {
        scf_lbfgs_free(lb);
        lb->nov = nov;
        lb->tr_rad = 0.05;
        lb->g_prev = malloc((size_t)nov * sizeof(double));
        lb->s_prev = malloc((size_t)nov * sizeof(double));
        for (int k = 0; k < SCF_LBFGS_M; k++) {
            lb->s[k] = malloc((size_t)nov * sizeof(double));
            lb->y[k] = malloc((size_t)nov * sizeof(double));
        }
    }
    const gdft_mark mark = gdft_arena_mark();
    double *g = gdft_take((size_t)nov * sizeof(double));
    double *q = gdft_take((size_t)nov * sizeof(double));
    if (!g || !q || !lb->g_prev || !lb->s_prev) {
        gdft_arena_free(mark);
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax(eps[a] - eps[i], 0.05);
                p_out[i * nv + (a - no)] = (float)fmax(fmin(-F_mo[i * nmo + a] / gap, 0.30), -0.30);
            }
        return;
    }
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double gi = F_mo[i * nmo + a];
            g[i * nv + (a - no)] = gi;
            q[i * nv + (a - no)] = gi;
        }
    if (lb->has_prev) {
        double sy = 0.0, ss = 0.0, yy = 0.0;
        const int slot = lb->head;
        double *sk = lb->s[slot], *yk = lb->y[slot];
        if (sk && yk) {
            for (int64_t idx = 0; idx < nov; idx++) {
                const double sv = lb->s_prev[idx];
                const double yv = g[idx] - lb->g_prev[idx];
                sk[idx] = sv;
                yk[idx] = yv;
                sy += sv * yv;
                ss += sv * sv;
                yy += yv * yv;
            }
            if (sy > 1e-4 * sqrt(ss * yy) && sy > 1e-14) {
                lb->rho[slot] = 1.0 / sy;
                lb->head = (lb->head + 1) % SCF_LBFGS_M;
                if (lb->cnt < SCF_LBFGS_M)
                    lb->cnt++;
            }
        }
    }
    double alpha[SCF_LBFGS_M] = { 0 };
    const int m = lb->cnt;
    for (int k = 0; k < m; k++) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        double sq = 0.0;
        const double *sk = lb->s[idx];
        _Pragma("omp simd reduction(+:sq)") for (int64_t j = 0; j < nov; j++) sq += sk[j] * q[j];
        alpha[k] = lb->rho[idx] * sq;
        const double ak = alpha[k];
        const double *yk = lb->y[idx];
        _Pragma("omp simd") for (int64_t j = 0; j < nov; j++) q[j] -= ak * yk[j];
    }
    double min_gap = 1e30;
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double d = eps[a] - eps[i];
            if (d < min_gap)
                min_gap = d;
        }
    double gss = 0.0;
    for (int64_t j = 0; j < nov; j++)
        gss += g[j] * g[j];
    const double gnorm = sqrt(gss);
    const double lm_floor = (gnorm < 0.05) ? 0.01 : 0.03;
    const double lm_mu = 0.0; /* spectral floor per mode avoids over-damping positive-gap modes when min_gap < 0 */
    double sp_gamma = 1.0;
    if (m > 0) {
        const int last = (lb->head - 1 + SCF_LBFGS_M) % SCF_LBFGS_M;
        const double *yl = lb->y[last];
        double yhy = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
                const double yv = yl[i * nv + (a - no)];
                yhy += (yv * yv) / gap;
            }
        if (yhy > 1e-18 && lb->rho[last] > 0.0) {
            const double sy_last = 1.0 / lb->rho[last];
            sp_gamma = fmax(0.2, fmin(2.5, sy_last / yhy));
        }
    }
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
            q[i * nv + (a - no)] *= sp_gamma / gap;
        }
    for (int k = m - 1; k >= 0; k--) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        double yq = 0.0;
        const double *yk = lb->y[idx];
        _Pragma("omp simd reduction(+:yq)") for (int64_t j = 0; j < nov; j++) yq += yk[j] * q[j];
        const double diff = alpha[k] - lb->rho[idx] * yq;
        const double *sk = lb->s[idx];
        _Pragma("omp simd") for (int64_t j = 0; j < nov; j++) q[j] += diff * sk[j];
    }
    double pg = 0.0;
    double *p_d = gdft_take((size_t)nov * sizeof(double));
    if (!p_d) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t j = 0; j < nov; j++) {
        p_d[j] = -q[j];
        pg += p_d[j] * g[j];
    }
    if (pg >= 0.0) {
        scf_lbfgs_reset(lb);
        pg = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
                const double pv = -g[i * nv + (a - no)] / gap;
                p_d[i * nv + (a - no)] = pv;
                pg += pv * g[i * nv + (a - no)];
            }
    }
    double pss = 0.0;
    for (int64_t j = 0; j < nov; j++)
        pss += p_d[j] * p_d[j];
    if (lb->tr_rad <= 0.0) lb->tr_rad = 0.05;
    if (e_up) {
        lb->tr_rad = fmax(2e-3, lb->tr_rad * 0.5);
    } else if (lb->has_prev && lb->gp_prev < -1e-12) {
        const double rho_tr = de_step / (0.5 * lb->gp_prev);
        if (rho_tr < 0.01)
            lb->tr_rad = fmax(2e-3, lb->tr_rad * 0.5);
        else if (rho_tr > 0.75 && lb->prev_clipped)
            lb->tr_rad = fmin(0.60, lb->tr_rad * 2.0);
        else
            lb->tr_rad = fmin(0.45, lb->tr_rad * 1.25);
    } else {
        lb->tr_rad = fmin(0.45, lb->tr_rad * 1.3);
    }
    /* Scale-invariant Frobenius-norm trust region bounded by the dynamic trust radius lb->tr_rad. */
    const double max_newton_tr = (gnorm < 0.02) ? fmax(1e-3, 2.5 * gnorm / fmax(min_gap, lm_floor)) : lb->tr_rad;
    const double eff_tr = fmin(lb->tr_rad, max_newton_tr);
    const double pnorm = sqrt(pss);
    const double scale = fmin(1.0, eff_tr / fmax(pnorm, 1e-12));
    lb->prev_clipped = (scale < 1.0 - 1e-9);
    lb->gp_prev = gfac * pg * scale;
    for (int64_t j = 0; j < nov; j++) {
        const double ps = p_d[j] * scale;
        p_out[j] = (float)ps;
        lb->g_prev[j] = g[j];
        lb->s_prev[j] = ps;
    }
    lb->has_prev = 1;
    gdft_arena_free(mark);
}

int gdft_scf_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_warm *warm,
    int allow_cosx, gdft_res *res, double *mark) {
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    gdft_grid grid = { 0 };
    if (gp)
        grid = *gp;
    int status = 0;
    const double run0 = *mark;
    int64_t n = m.nao, nn = n * n;
    const int ns = m.nspin, rohf = job->rohf && ns == 2;
    const int ns_fock = rohf ? 1 : ns;
    const double occ = ns == 1 ? 2.0 : 1.0; /* electrons per occupied orbital */
    int64_t w1 = gdft_query_work(ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wkin = gdft_query_work(ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wnuc = gdft_query_work(ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t w2 = gdft_query_work(ci->eri, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t bra_sh[2] = { 0, m.nbas };

    double *S_d = calloc((size_t)nn, sizeof(double));
    double *T_d = calloc((size_t)nn, sizeof(double));
    double *V_d = calloc((size_t)nn, sizeof(double));
    double *H_d = calloc((size_t)nn, sizeof(double));
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->kin, 0, wkin, T_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->nuc, 0, wnuc, V_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    if (job->nchg > 0 && ci->rinv) {
        double *cenv = malloc((size_t)m.env_len * sizeof(double));
        double *cd = malloc((size_t)nn * sizeof(double));
        if (!cenv || !cd)
            status = -1;
        else {
            memcpy(cenv, m.env, (size_t)m.env_len * sizeof(double));
            const int64_t wr = gdft_query_work(ci->rinv, 2, m.atm, m.natm, m.bas, m.nbas, cenv);
            for (int k = 0; k < job->nchg; k++) {
                cenv[4] = job->chg_xyz[3 * k + 0];
                cenv[5] = job->chg_xyz[3 * k + 1];
                cenv[6] = job->chg_xyz[3 * k + 2];
                memset(cd, 0, (size_t)nn * sizeof(double));
                gdft_int_mat(ci->rinv, 0, wr, cd, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n,
                    m.atm, m.natm, m.bas, m.nbas, cenv, nthreads);
                const double qk = job->chg_q[k];
                for (int64_t i = 0; i < nn; i++)
                    V_d[i] -= qk * cd[i];
            }
        }
        free(cenv), free(cd);
    }
    if (job->rel > 0 && ci->pnucp) {
        status |= rel_ham_uncontr(&m, ci, &bl, job->rel, S_d, T_d, V_d, H_d, nthreads);
    } else {
        for (int64_t i = 0; i < nn; i++)
            H_d[i] = T_d[i] + V_d[i];
    }
    if ((job->efield[0] != 0.0 || job->efield[1] != 0.0 || job->efield[2] != 0.0) && ci->r) {
        double *eenv = malloc((size_t)m.env_len * sizeof(double));
        if (eenv) {
            memcpy(eenv, m.env, (size_t)m.env_len * sizeof(double));
            eenv[1] = eenv[2] = eenv[3] = 0.0;
            float *rmat = gdft_vec_ints(ci->r, &m, eenv, 3, nthreads);
            if (rmat) {
                for (int c = 0; c < 3; c++)
                    if (job->efield[c] != 0.0)
                        for (int64_t i = 0; i < nn; i++)
                            H_d[i] += job->efield[c] * (double)rmat[c * nn + i];
                free(rmat);
            }
            free(eenv);
        }
    }
    free(T_d), T_d = NULL;
    free(V_d), V_d = NULL;
    if (m.necp) {
        float *core = calloc((size_t)nn, sizeof(float));
        status = !core || gdft_ecp_add(&m, &bl, nthreads, core, job->int_ecpacc);
        for (int64_t i = 0; !status && i < nn; i++)
            H_d[i] += (double)core[i];
        free(core);
    }

    double enuc = 0.0;
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
            double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
            double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
            enuc += (double)(m.zval[a] * m.zval[b]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
        for (int k = 0; k < job->nchg; k++) {
            double dx = m.xyz_d[3 * a + 0] - job->chg_xyz[3 * k + 0];
            double dy = m.xyz_d[3 * a + 1] - job->chg_xyz[3 * k + 1];
            double dz = m.xyz_d[3 * a + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m.zval[a] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
        enuc -= (double)m.zval[a] * (job->efield[0] * m.xyz_d[3 * a + 0] + job->efield[1] * m.xyz_d[3 * a + 1] + job->efield[2] * m.xyz_d[3 * a + 2]);
    }

    int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    int64_t *sh0 = malloc((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = malloc((size_t)npairs * sizeof(int64_t));
    gdft_sh_pairs(0, m.nbas, sh0, sh1);
    double *schwarz = calloc((size_t)m.nbas * m.nbas, sizeof(double));
    gdft_schwarz(ci->eri, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    free(sh0);
    free(sh1);

    double *X_d = calloc((size_t)nn, sizeof(double));
    double *C_d = calloc((size_t)(ns * nn), sizeof(double));
    double *eps_d = calloc((size_t)(ns * n), sizeof(double));
    double *F_d = calloc((size_t)(ns * nn), sizeof(double));
    double edge[2] = { 0.0, -1.0 };
    /* BasisTransform leg: staged threshold replaces the LINDEP cutoff, 0 keeps the 1e-7 default. */
    const double orth_tol = job->int_basistransform > 0.0 ? job->int_basistransform : 1e-7;
    int64_t nmo = gdft_scf_orth_d(&bl, n, S_d, orth_tol, X_d, edge);

    double *SX_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *T1_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *T2_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *M_d = malloc((size_t)(nmo * nmo) * sizeof(double));
    double *L_d = malloc((size_t)(n * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *A_d = malloc((size_t)(nmo * nmo) * sizeof(double));
    double *B_d = malloc((size_t)(nmo * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S_d, n, X_d, nmo, 0.0, SX_d, nmo);

    float *C_f = calloc((size_t)(ns * n * nmo), sizeof(float));
    float *D_f = calloc((size_t)nn, sizeof(float));
    float *Ds_f = calloc((size_t)(ns * nn), sizeof(float));
    float *vxc_f = calloc((size_t)(ns * nn), sizeof(float));

    int64_t *occ_idx = malloc((size_t)m.nocc * sizeof(int64_t));
    double *occ_wt_d = malloc((size_t)m.nocc * sizeof(double));
    double *fac_d = malloc((size_t)(n * nmo) * sizeof(double));
    float *C_occ = malloc((size_t)(ns * n * m.nocc) * sizeof(float));
    for (int64_t i = 0; i < m.nocc; i++) {
        occ_idx[i] = i;
        occ_wt_d[i] = sqrt(occ);
    }
    const float *occ_ptrs[2] = { C_occ, C_occ + n * m.nocc };
    const int64_t nel[2] = { m.nel[0], m.nel[1] };

    /* the densities of the orbital sets and, for two sets, their sum */
    double *D_d = calloc((size_t)(ns * nn), sizeof(double));
    double *Dt_d = ns == 1 ? D_d : calloc((size_t)nn, sizeof(double));
    double *jk_d = calloc((size_t)((1 + ns) * nn), sizeof(double));

    /* SAD initial guess, or the converged density of the previous geometry */
    const int carried = warm && warm->dens && warm->size == ns * nn;
    const int guessed = !carried && job->guess && job->guess->dens;
    const int cold = !carried && !guessed;
    if (carried) {
        memcpy(D_d, warm->dens, (size_t)(ns * nn) * sizeof(double));
        const double inv_occ = 1.0 / occ;
        double *P1 = jk_d, *P2 = jk_d + nn, *P3 = F_d;
        for (int s = 0; s < ns; s++) {
            double *Ds = D_d + s * nn;
            bl.dgemm(101, 111, 111, n, n, n, inv_occ, Ds, n, S_d, n, 0.0, P1, n);
            bl.dgemm(101, 111, 111, n, n, n, inv_occ, P1, n, Ds, n, 0.0, P2, n);
            bl.dgemm(101, 111, 111, n, n, n, 1.0, P1, n, P2, n, 0.0, P3, n);
            for (int64_t i = 0; i < nn; i++)
                Ds[i] = occ * (3.0 * P2[i] - 2.0 * P3[i]);
        }
        memset(jk_d, 0, (size_t)(2 * nn) * sizeof(double));
        memset(F_d, 0, (size_t)nn * sizeof(double));
    } else if (guessed && job->guess->nao != n)
        status = -1;
    else if (guessed)
        for (int64_t i = 0; i < nn; i++)
            D_d[i] = (double)job->guess->dens[i];
    else if (gdft_sad_guess(&m, job, D_d))
        status = -1;
    if (!carried && ns == 2) {
        /* the guess is a total density; a checkpoint of two spins also holds their difference */
        const float *diff = guessed && !status ? job->guess->spin_dens : NULL;
        for (int64_t i = 0; i < nn; i++) {
            const double total = D_d[i], half = diff ? (double)diff[i] : 0.0;
            D_d[i] = 0.5 * (total + half), D_d[nn + i] = 0.5 * (total - half);
        }
    }
    /* McWeeny purification on fresh closed-shell SAD guesses when idempotency residual > 1e-4. */
    int did_purify = 0;
    if (!status && !carried && ns == 1) {
        did_purify = 1;
        double *q1 = malloc((size_t)nn * sizeof(double)), *q2 = malloc((size_t)nn * sizeof(double));
        double *q3 = malloc((size_t)nn * sizeof(double)), *qn = malloc((size_t)nn * sizeof(double));
        double *qd = malloc((size_t)nn * sizeof(double));
        if (!q1 || !q2 || !q3 || !qn || !qd)
            status = -1;
        else {
            memcpy(qd, D_d, (size_t)nn * sizeof(double));
            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 0.5, qd, n, S_d, n, 0.0, q1, n);
            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q1, n, qd, n, 0.0, q2, n);
            double keep_err = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                const double dd = fabs(2.0 * q2[i] - qd[i]);
                if (dd > keep_err)
                    keep_err = dd;
            }
            for (int ps = 0; ps < 2 && keep_err > 1e-4; ps++) {
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q2, n, q1, n, 0.0, q3, n);
                for (int64_t i = 0; i < nn; i++)
                    qn[i] = 6.0 * q2[i] - 4.0 * q3[i];
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 0.5, qn, n, S_d, n, 0.0, q1, n);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q1, n, qn, n, 0.0, q2, n);
                double err = 0.0;
                for (int64_t i = 0; i < nn; i++) {
                    const double dd = fabs(2.0 * q2[i] - qn[i]);
                    if (dd > err)
                        err = dd;
                }
                /* Fail-open guard: restore previous density if McWeeny produces non-finite or worse residual. */
                if (!(err < keep_err))
                    break;
                keep_err = err;
                double *swap = qd;
                qd = qn;
                qn = swap;
            }
            memcpy(D_d, qd, (size_t)nn * sizeof(double));
        }
        free(q1);
        free(q2);
        free(q3);
        free(qn);
        free(qd);
    }
    GDFT_COUNTER("scf_purify", did_purify ? 1.0 : 0.0);

    /* SCF fixed-point state stays in double (documented float32 exception); D_f/C_f stay float32. */
    double *diis_f[SCF_DIIS_MAX], *diis_e[SCF_DIIS_MAX], diis_etot[SCF_DIIS_MAX] = { 0 };
    float *diis_dh[SCF_DIIS_MAX];
    for (int i = 0; i < SCF_DIIS_MAX; i++) {
        diis_f[i] = malloc((size_t)(ns * nn) * sizeof(double));
        diis_e[i] = malloc((size_t)(ns * nmo * nmo) * sizeof(double));
        diis_dh[i] = malloc((size_t)(ns * nn) * sizeof(float));
    }
    double *err_d = calloc((size_t)(ns * nmo * nmo), sizeof(double));
    int diis_cnt = 0, crs_diis = 0, used_fermi = 0, smear_done = 0, used_damp = 0, was_qc = 0;
    scf_lbfgs_t lbfgs[2] = { { 0 }, { 0 } };

    double e_prev = 0.0, e_tot = 0.0, e_best = 1e30, rmsd = 0.0, e_tol = 0.0, gap_cur = 1.0, dyn_shift = 0.0;
    double *last_d = malloc((size_t)(ns * nn) * sizeof(double));
    double *C_prev = malloc((size_t)(ns * nn) * sizeof(double));
    double *C_best = malloc((size_t)(ns * nn) * sizeof(double));
    double *D_best = malloc((size_t)(ns * nn) * sizeof(double));
    double *F_best = malloc((size_t)(ns_fock * nn) * sizeof(double));
    int has_best = 0;
    int max_it = job->scf_maxit > 0 ? job->scf_maxit : GDFT_SCF_MAXIT, it = 0, done = 0;
    /* the coarse quadrature never outlasts half the default limit, however large the limit is */
    /* Element-agnostic, scale-invariant SCF control driven by variational state. */
    const int crs_last = max_it > 16 ? 4 : max_it / 2;
    const double dfk_work = (double)n * (double)n * (double)(m.nel[0] > 0 ? m.nel[0] : 1);
#ifdef __EMSCRIPTEN__
    /* a browser's 32-bit address space cannot hold a large unpacked fitting tensor: take the packed one then */
    int64_t nfit_aux = 0;
    for (int x = 0; x < m.natm; x++)
        for (int k = 0; k < job->naux; k++)
            if (job->aux[k].z == m.z[x])
                for (int s = 0; s < job->aux[k].nshell; s++)
                    nfit_aux += gdft_nfn(job->aux[k].shs[s].l, 0);
    const int too_big = (double)n * (double)n * (double)nfit_aux * sizeof(float) > _WASM_DF_BYTES_MAX;
#else
    const int too_big = 0;
#endif
    const int use_cosx = (allow_cosx && !job->ref && fs.hyb_x != 0.0 && fs.hyb_lr == 0.0 && (dfk_work >= _COSX_DFK_WORK_MIN || too_big));
    gdft_dfit dctx = { 0 }, dctx_lr = { 0 };
    float *dfb = !job->ref ? (use_cosx ? gdft_dfit_init_pack(&dctx, job, &m, schwarz) : gdft_dfit_init(&dctx, job, &m, schwarz)) : NULL;
    gdft_grid cosx_grid = { 0 };
    gdft_cosx cosx = { 0 };
    if (use_cosx) {
        gdft_grid_cosx_init(&cosx_grid, &m, nthreads);
        if (gdft_cosx_init(&cosx, &bl, ci, &m.xc_basis, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas, m.env,
                m.ao_offs, schwarz, S_d, nthreads, gdft_cosx_pair_tol(job)))
            status = -1;
    }
    float *dfb_lr = (!job->ref && fs.hyb_lr != 0.0 && fs.omega > 0.0)
        ? gdft_dfit_init_omega(&dctx_lr, job, &m, schwarz, fs.omega)
        : NULL;
    const gdft_tbls tbls = { m.natm, m.nbas, n, m.atm, m.bas, m.env, m.ao_offs, m.sh_atm };
    void *ref = job->ref ? job->ref->open(&tbls, ci, schwarz, fs.is_dft, nthreads) : NULL;
    if (!dfb && !ref)
        status = -1;
    struct gdft_solv *solv = NULL;
    double *v_solv = NULL;
    if (!status && job->eps > 1.0) {
        solv = gdft_solv_open(job, &m);
        v_solv = malloc((size_t)nn * sizeof(double));
        if (!solv || !v_solv)
            status = -1;
    }
    /* SCRF external-iteration hookup: refreshes solvation charges each SCF cycle. */
    double *v_prev = solv ? malloc((size_t)nn * sizeof(double)) : NULL;
    double e_prev_s = 0.0;
    int has_prev_s = 0;
    if (solv && !v_prev)
        status = -1;
    const int scf_lim = (solv && job->solv_maxextit > 0 && job->solv_maxextit < max_it) ? job->solv_maxextit
                                                                                        : max_it;
    const int64_t nfit = dctx.nfit, nfit_lr = dctx_lr.nfit;
    double *jk_lr = dfb_lr ? calloc((size_t)(ns * nn), sizeof(double)) : NULL;
    /* occupied factors L_s of the densities, one set after the other */
    float *df_occ = NULL;
    int64_t df_no[2] = { nel[0], nel[1] }, df_at[2] = { 0, n * n };
    if (dfb && !use_cosx && (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0)) {
        /* those of the guess: D_s = L_s L_s^T (only needed when exact exchange runs) */
        double *vec = malloc((size_t)nn * sizeof(double)), *val = malloc((size_t)n * sizeof(double));
        df_occ = malloc((size_t)(ns * nn) * sizeof(float));
        for (int s = 0; s < ns; s++) {
            memcpy(vec, D_d + s * nn, (size_t)nn * sizeof(double));
            gdft_eigh(&bl, n, vec, val);
            df_no[s] = 0;
            for (int64_t k = 0; k < n; k++)
                if (val[k] > 1e-8)
                    df_no[s]++;
            for (int64_t k = 0, c1 = 0; k < n; k++) {
                if (!(val[k] > 1e-8))
                    continue;
                const double sv = sqrt(val[k]);
                for (int64_t r = 0; r < n; r++)
                    df_occ[df_at[s] + r * df_no[s] + c1] = (float)(vec[k * n + r] * sv);
                c1++;
            }
        }
        free(vec);
        free(val);
    }
    lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);
    /* Large-basis cold starts integrate XC on the coarse grid first until err <= cerr or crs_last. */
    const double cerr = 3e-2, dtol = job->scf_err > 0.0 ? job->scf_err : 2e-4;
    gdft_grid cg = { 0 };
    int crs = fs.is_dft && cold && n >= 96;
    if (crs)
        gdft_grid_cinit(&cg, &m, fs.level > 0, nthreads);
    double prev_err = 0.0;
    /* Tail stall detector: triggers level-shift pulse when error stalls under 2x dtol. */
    enum { SCF_STALL_WIN = 10 };
    double stall_win[SCF_STALL_WIN] = { 0 };
    int stall_pos = 0, stall_fill = 0, last_sosc = 0;
    double sosc_base = 0.0;
    int sosc_fails = 0;
    /* Per-iteration trace variables; GDFT_SCF_TRACE=1 logs to stderr. */
    const int trace_it = getenv("GDFT_SCF_TRACE") != NULL;
    int tr_dmix = 0, tr_cap = 0, tr_sosc = 0;
    lap_stage(res->stage_ms, GDFT_ST_GRID, mark);
    if (C_prev) memcpy(C_prev, C_d, (size_t)(ns * nn) * sizeof(double));
    for (it = 0; !status && it < scf_lim; it++) {
        const double iter0 = *mark;
        int64_t nk_need = (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0) ? 1 : 0;
        if (ns == 2)
            for (int64_t i = 0; i < nn; i++)
                Dt_d[i] = D_d[i] + D_d[nn + i];
        if (dfb) {
            gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, Dt_d, 1, NULL, jk_d, nthreads);
            for (int s = 0; nk_need && s < ns; s++) {
                if (use_cosx && fs.hyb_x != 0.0) {
                    for (int64_t i = 0; i < nn; i++)
                        Ds_f[i] = (float)D_d[s * nn + i];
                    status |= gdft_cosx_ex(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                        m.env, m.env_len, Ds_f, nthreads, jk_d + (1 + s) * nn);
                    continue;
                }
                if (it > 0 && !used_damp && !used_fermi) {
                    df_no[s] = nel[s];
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t k = 0; k < nel[s]; k++)
                            df_occ[df_at[s] + r * nel[s] + k] = (float)(sqrt(occ) * C_d[s * nn + r * nmo + k]);
                } else if (it > 0) {
                    const gdft_mark dmark = gdft_arena_mark();
                    double *vec = gdft_take((size_t)nn * sizeof(double)), *val = gdft_take((size_t)n * sizeof(double));
                    if (vec && val) {
                        memcpy(vec, D_d + s * nn, (size_t)nn * sizeof(double));
                        gdft_eigh(&bl, n, vec, val);
                        df_no[s] = 0;
                        for (int64_t k = 0; k < n; k++)
                            if (val[k] > 1e-8)
                                df_no[s]++;
                        for (int64_t k = 0, c1 = 0; k < n; k++) {
                            if (!(val[k] > 1e-8))
                                continue;
                            const double sv = sqrt(val[k]);
                            for (int64_t r = 0; r < n; r++)
                                df_occ[df_at[s] + r * df_no[s] + c1] = (float)(vec[k * n + r] * sv);
                            c1++;
                        }
                    }
                    gdft_arena_free(dmark);
                }
                double *ex = jk_d + (1 + s) * nn;
                if (df_no[s] && fs.hyb_x != 0.0)
                    status |= gdft_df_ex_f(&bl, nfit, n, df_no[s], dfb, df_occ + df_at[s], 32, nthreads, ex);
                else
                    memset(ex, 0, (size_t)nn * sizeof(double));
                if (jk_lr && dfb_lr) {
                    double *exl = jk_lr + s * nn;
                    if (df_no[s])
                        status |= gdft_df_ex_f(&bl, nfit_lr, n, df_no[s], dfb_lr, df_occ + df_at[s], 32, nthreads, exl);
                    else
                        memset(exl, 0, (size_t)nn * sizeof(double));
                }
            }
        } else {
            job->ref->fock(ref, it, (int)nk_need, D_d, jk_d);
        }
        lap_stage(res->stage_ms, GDFT_ST_JK, mark);
        double exc_val = 0.0;
        for (int64_t i = 0; i < ns * nn; i++)
            Ds_f[i] = (float)D_d[i];
        memset(vxc_f, 0, (size_t)(ns * nn) * sizeof(float));
        if (fs.is_dft) {
            for (int s = 0; s < ns; s++)
                for (int64_t r = 0; r < n; r++)
                    for (int64_t col = 0; col < nel[s]; col++)
                        C_occ[s * n * m.nocc + r * nel[s] + col] = (float)(sqrt(occ) * C_d[s * nn + r * nmo + col]);
            /* a spin without electrons has no orbitals to evaluate the density from */
            const int by_occ = it > 0 && nel[ns - 1] > 0 && !used_fermi && !used_damp;
            float tot[2] = { 0, 0 };
            status |= gdft_xc_vpot(&m.xc_basis, crs ? &cg.xc_grid : &grid.xc_grid, &fs.xc, &bl, ns, fs.level, Ds_f,
                by_occ ? occ_ptrs : NULL, nel, nthreads, vxc_f, tot);
            exc_val = (double)tot[0];
        }

        lap_stage(res->stage_ms, GDFT_ST_XC, mark);
        double e_solv = 0.0;
        if (solv) {
            status |= gdft_solv_fock(solv, &m, Dt_d, v_solv, &e_solv);
            double dq = 1.0, dp = 1.0;
            if (has_prev_s) {
                dq = 0.0;
                for (int64_t i = 0; i < nn; i++) {
                    const double d = fabs(v_solv[i] - v_prev[i]);
                    if (d > dq)
                        dq = d;
                }
                dp = fabs(e_solv - e_prev_s);
            }
            const int ext_done = gdft_solv_extit_done(it, job->solv_maxextit, dq, job->solv_qconv, dp,
                job->solv_pdens);
            GDFT_COUNTER("scf_extit", ext_done ? 1.0 : 0.0);
            memcpy(v_prev, v_solv, (size_t)nn * sizeof(double));
            e_prev_s = e_solv;
            has_prev_s = 1;
        }
        /* K[D] of a restricted job is the exchange of both spins, so half of it acts on each */
        const double kfac = (ns == 1 ? 0.5 : 1.0) * fs.hyb_x;
        const double kfac_lr = (ns == 1 ? 0.5 : 1.0) * fs.hyb_lr;
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0, tr_klr = 0.0;
        for (int s = 0; s < ns; s++) {
            double *restrict Fs = F_d + s * nn;
            const double *restrict Ds = D_d + s * nn;
            const double *restrict Ks = jk_d + (1 + s) * nn;
            const double *restrict Kls = jk_lr ? jk_lr + s * nn : NULL;
            const float *restrict Vs = vxc_f + s * nn;
            _Pragma("omp simd reduction(+ : tr_h, tr_j, tr_k, tr_klr)") for (int64_t i = 0; i < nn; i++) {
                const double jv = jk_d[i], kv = Ks[i], klv = Kls ? Kls[i] : 0.0;
                const double dv = Ds[i], hv = H_d[i];
                Fs[i] = hv + jv - kfac * kv - kfac_lr * klv + (double)Vs[i] + (solv ? v_solv[i] : 0.0);
                tr_h += dv * hv;
                tr_j += dv * jv;
                tr_k += dv * kv;
                tr_klr += dv * klv;
            }
        }
        e_tot = tr_h + 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc_val + enuc + e_solv;

        double max_err = 0.0;
        if (rohf) {
            if (it == 0) {
                for (int64_t i = 0; i < nn; i++)
                    F_d[i] = 0.5 * (F_d[i] + F_d[nn + i]);
                max_err = 2.0 * scf_grad_d(&bl, n, nmo, nel[0], 1.0, 0, F_d, D_d, C_d, X_d, SX_d, T1_d, T2_d, M_d, L_d, A_d, B_d, err_d);
            } else {
                max_err = 2.0 * rohf_fock_d(&bl, n, nmo, nel[0], nel[1], F_d, F_d + nn, C_d, S_d, X_d, T1_d, T2_d, M_d, A_d, eps_d, eps_d + n, err_d);
            }
        } else {
            for (int s = 0; s < ns; s++) {
                /* the commutator of one spin is half that of a closed shell, which the criterion is set for */
                const double one = (double)ns * scf_grad_d(&bl, n, nmo, nel[s], occ, it > 0 && !used_fermi && !used_damp, F_d + s * nn, D_d + s * nn, C_d + s * nn, X_d, SX_d, T1_d, T2_d, M_d, L_d, A_d, B_d, err_d + s * nmo * nmo);
                max_err = one > max_err ? one : max_err;
            }
        }
        GDFT_COUNTER("scf_e", e_tot);
        GDFT_COUNTER("scf_err", max_err);
        if (it > 0 && !crs)
            GDFT_COUNTER("scf_de", e_tot - e_prev);
        if (solv)
            GDFT_COUNTER("scf_esolv", e_solv);
        if (job->on_scf)
            job->on_scf(job->scf_ctx, it + 1, e_tot, max_err);
        const double e_scale = fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0;
        e_tol = ((fs.is_dft && max_err < 0.25 * dtol) ? 3e-6 : 1e-6) * e_scale;
        const int conv_err = max_err < dtol || (it >= 10 && fabs(e_tot - e_prev) < 0.1 * e_tol && rmsd < 1e-5 && max_err < 2.0 * dtol);
        if (it >= (carried ? 1 : 2) && !crs && fabs(e_tot - e_prev) < e_tol && conv_err) {
            /* Refresh C_d/eps_d with an unshifted diag of converged F[D] before exiting. */
            if (!rohf) {
                for (int s = 0; s < ns; s++)
                    gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
            }
            lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
            GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
            it++, done = 1;
            break;
        }
        /* energies of the two quadratures are not comparable */
        double e_last = e_prev;
        e_prev = crs ? 0.0 : e_tot;
        const int swc = crs && (max_err <= cerr || it >= crs_last);

        if (rohf && it == 1 && diis_cnt == 1)
            diis_cnt = 0;
        if (diis_cnt == SCF_DIIS_MAX) {
            double *tf = diis_f[0], *te = diis_e[0];
            float *td = diis_dh[0];
            for (int s = 0; s < SCF_DIIS_MAX - 1; s++) {
                diis_f[s] = diis_f[s + 1];
                diis_e[s] = diis_e[s + 1];
                diis_dh[s] = diis_dh[s + 1];
                diis_etot[s] = diis_etot[s + 1];
            }
            diis_f[SCF_DIIS_MAX - 1] = tf;
            diis_e[SCF_DIIS_MAX - 1] = te;
            diis_dh[SCF_DIIS_MAX - 1] = td;
            if (crs_diis > 0)
                crs_diis--;
        } else {
            diis_cnt++;
        }
        const int slot = diis_cnt - 1;
        memcpy(diis_f[slot], F_d, (size_t)(ns_fock * nn) * sizeof(double));
        memcpy(diis_e[slot], err_d, (size_t)(ns_fock * nmo * nmo) * sizeof(double));
        for (int64_t k = 0; k < ns_fock * nn; k++)
            diis_dh[slot][k] = (float)D_d[k];
        diis_etot[slot] = e_tot;
        if (crs)
            crs_diis = diis_cnt;
        if (!crs && crs_diis > 0 && diis_cnt - crs_diis >= 2) {
            /* once two fine-grid vectors exist, evict the coarse history without dropping to a Roothaan step */
            const int drop = crs_diis;
            double *sf[SCF_DIIS_MAX], *se[SCF_DIIS_MAX], sv[SCF_DIIS_MAX];
            float *sd[SCF_DIIS_MAX];
            for (int s = 0; s < SCF_DIIS_MAX; s++) {
                sf[s] = diis_f[s];
                se[s] = diis_e[s];
                sd[s] = diis_dh[s];
                sv[s] = diis_etot[s];
            }
            for (int s = 0; s < SCF_DIIS_MAX; s++) {
                const int idx = (s + drop) % SCF_DIIS_MAX;
                diis_f[s] = sf[idx];
                diis_e[s] = se[idx];
                diis_dh[s] = sd[idx];
                diis_etot[s] = sv[idx];
            }
            diis_cnt -= drop;
            crs_diis = 0;
        }
        if (it >= 3 && !crs && !used_damp && !used_fermi && max_err < 0.5 && e_tot < e_best) {
            e_best = e_tot;
            if (C_best && D_best && F_best && C_prev) {
                memcpy(C_best, C_prev, (size_t)(ns * nn) * sizeof(double));
                memcpy(D_best, D_d, (size_t)(ns * nn) * sizeof(double));
                memcpy(F_best, F_d, (size_t)(ns_fock * nn) * sizeof(double));
                has_best = 1;
            }
        }
        const int e_jump = (it >= 1 && !crs && e_last != 0.0 && e_tot > e_last + 0.1);
        const int osc = (it >= 3 && ((max_err > 2.0 && max_err > 1.5 * prev_err) || (!crs && e_tot > e_best + 2.0)));
        const int big_stall = (max_err > 0.5 && it >= 2 && !crs && (e_tot > e_best + 1e-3 || max_err > 1.05 * prev_err));
        const double prev_e_it = prev_err;
        prev_err = max_err;
        if (!crs) {
            stall_win[stall_pos] = max_err;
            stall_pos = (stall_pos + 1) % SCF_STALL_WIN;
            if (stall_fill < SCF_STALL_WIN)
                stall_fill++;
        }
        /* Mild-oscillation detector: counts error resurgences over SCF_STALL_WIN iterations. */
        int ups = 0;
        if (!crs && stall_fill >= 2) {
            for (int k = 0; k + 1 < stall_fill; k++) {
                const double newer = stall_win[(stall_pos - 1 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                const double older = stall_win[(stall_pos - 2 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                if (newer > _SCF_SOSC_RATIO * older)
                    ups++;
            }
        }
        const int stall_oldest = (stall_pos - stall_fill + SCF_STALL_WIN) % SCF_STALL_WIN;
        const int stalled = (!crs && stall_fill == SCF_STALL_WIN && max_err > 2.0 * dtol && max_err > 0.5 * stall_win[stall_oldest]);
        const int sosc = (!crs && stall_fill == SCF_STALL_WIN && max_err > 10.0 * dtol && ups >= _SCF_SOSC_MIN);
        float ctrl_out[4] = { 0 };
        if (it >= 1 && !rohf) {
            const float err_f = max_err > 1e-12 ? (float)max_err : 1e-12f;
            const float prev_f = (it > 0 && prev_e_it > 1e-12) ? (float)prev_e_it : err_f;
            const float ratio = log10f(err_f / prev_f);
            const float de_f = (e_last != 0.0 && !crs) ? (float)(e_tot - e_last) : 0.0f;
            const float exc_f = (e_best < 1e20 && !crs && e_tot > e_best) ? (float)(e_tot - e_best) : 0.0f;
            const float gap_f = (float)gap_cur * 10.0f;
            const float feat[12] = {
                log10f(err_f) * 0.25f,
                log10f(prev_f) * 0.25f,
                ratio > 2.0f ? 2.0f : (ratio < -2.0f ? -2.0f : ratio),
                de_f > 2.0f ? 2.0f : (de_f < -2.0f ? -2.0f : de_f),
                (exc_f > 5.0f ? 5.0f : exc_f) * 0.2f,
                gap_f > 3.0f ? 3.0f : (gap_f < -1.0f ? -1.0f : gap_f),
                0.0f,
                ns > 1 ? 1.0f : 0.0f,
                (float)diis_cnt * 0.125f,
                (ups > 4 ? 4.0f : (float)ups) * 0.25f,
                crs ? 1.0f : 0.0f,
                (it > 60 ? 60.0f : (float)it) / 30.0f,
            };
            gdft_scf_ctrl_f(feat, ctrl_out);
        }
        GDFT_COUNTER("scf_sosc", sosc ? 1.0 : 0.0);
        /* SOSC diversion acceptance gate and veto latch until grid switch. */
        const int vetoed = sosc && last_sosc && e_tot > sosc_base;
        if (vetoed)
            sosc_fails++;
        tr_dmix = 0;
        tr_cap = 0;
        tr_sosc = 0;
        double tr_alpha = 0.0, tr_lam = 1.0, tr_sig = 0.0;
        const int sosc_ok = (!crs && gap_cur >= 0.03 && (max_err >= 0.05 || e_tot > e_best + 1e-3) && !(prev_e_it > 0.0 && max_err < 0.6 * prev_e_it)) ? gdft_sosc_accept(sosc, last_sosc, e_tot, sosc_base, sosc_fails) : 0;
        GDFT_COUNTER("scf_sosc_veto", vetoed ? 1.0 : 0.0);
        GDFT_COUNTER("scf_sosc_dead", sosc_fails >= 2 ? 1.0 : 0.0);
        int took_sosc = 0;
        const int qc_spike = (was_qc && !crs && e_last != 0.0 && e_tot > e_last + 0.05);
        const int e_spike = (it >= 2 && !crs && e_last != 0.0 && e_tot > e_last + 0.05);
        if (qc_spike) {
            memcpy(D_d, last_d, (size_t)(ns * nn) * sizeof(double));
            if (diis_cnt > 0)
                diis_cnt--;
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
            was_qc = 0;
        }
        const int qc_safe = (!crs && !qc_spike && !used_damp);
        const int need_qc = !rohf && !crs && !used_fermi && it > 0 && qc_safe && ((was_qc && (gap_cur <= 0.001 || max_err > ((gap_cur > 0.005 && diis_cnt >= 6) ? 2e-3 : ((gap_cur > 0.001 && diis_cnt >= 6) ? 1e-3 : dtol)))) || ((stalled || (it >= 6 && e_tot > e_best + 0.5 && max_err > 0.1)) && max_err > (gap_cur <= 0.005 ? 2.0 * dtol : 1e-2)) || (!was_qc && it >= (3 * max_it) / 4 && max_err > 1e-2));
        const int use_qc_it = !rohf && it > 0 && (job->scf_qc == 2 || (job->scf_qc == 1 && it >= max_it / 2 && max_err > 1e-3) || need_qc);
        int restored_best = 0;
        if (use_qc_it && !was_qc && has_best && e_tot > e_best + 0.05) {
            memcpy(C_d, C_best, (size_t)(ns * nn) * sizeof(double));
            memcpy(D_d, D_best, (size_t)(ns * nn) * sizeof(double));
            memcpy(F_d, F_best, (size_t)(ns_fock * nn) * sizeof(double));
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
            e_tot = e_best;
            e_last = e_best;
            restored_best = 1;
        }
        const int frozen_e = (it >= 2 && !crs && e_last != 0.0 && fabs(e_tot - e_last) < 1e-10);
        const int e_settling = (it < 2 || (!crs && e_last != 0.0 && e_tot < e_last - 0.05));
        if (use_qc_it) {
            last_sosc = 0;
        } else if (!frozen_e && max_err > 0.25 && (osc || e_jump || big_stall || ctrl_out[0] > 0.5f)) {
            GDFT_COUNTER("scf_dmix", 2.0);
            scf_adiis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, F_d);
            last_sosc = 0;
            tr_dmix = 2;
        } else {
            const int force_ediis = (osc || e_jump || big_stall || e_spike || sosc_ok);
            const double blend_alpha = force_ediis ? 1.0 : (diis_cnt >= 2 && !e_settling && (stalled || sosc) ? fmin(0.6, fmax(0.0, (max_err - 0.02) / 0.25)) : 0.0);
            tr_alpha = blend_alpha;
            if (blend_alpha >= 1.0 - 1e-6) {
                GDFT_COUNTER("scf_dmix", 1.0);
                scf_ediis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, diis_etot, F_d);
                took_sosc = sosc_ok && !osc && !e_jump && !big_stall;
                if (took_sosc)
                    sosc_base = e_tot;
                last_sosc = took_sosc;
                tr_dmix = 1;
                tr_sosc = took_sosc;
            } else {
                GDFT_COUNTER("scf_dmix", 0.0);
                tr_cap = scf_diis_d(diis_cnt, ns_fock * nn, ns_fock * nmo * nmo, diis_f, diis_e, F_d,
                    osc || e_jump || big_stall || sosc || stalled);
                GDFT_COUNTER("scf_cap", tr_cap ? 1.0 : 0.0);
                if (blend_alpha > 1e-6) {
                    const gdft_mark bmark = gdft_arena_mark();
                    double *F_ed = gdft_take((size_t)(ns_fock * nn) * sizeof(double));
                    if (F_ed) {
                        scf_ediis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, diis_etot, F_ed);
                        const double oma = 1.0 - blend_alpha;
                        for (int64_t i = 0; i < ns_fock * nn; i++)
                            F_d[i] = oma * F_d[i] + blend_alpha * F_ed[i];
                    }
                    gdft_arena_free(bmark);
                }
                last_sosc = 0;
            }
        }
        if (e_spike && !qc_spike && diis_cnt > 1)
            diis_cnt--;

        if (swc) {
            crs = 0;
            e_best = 1e30;
            has_best = 0;
            last_sosc = 0;
            sosc_fails = 0;
            smear_done = 0;
            was_qc = 0;
            dyn_shift = 0.0;
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
        }

        const int tr_e_up = (it >= 2 && !crs && e_last != 0.0 && e_tot > e_last + 1e-3);
        if (was_qc && !use_qc_it && !rohf && gap_cur < 0.03)
            dyn_shift = fmax(dyn_shift, 0.03 - gap_cur);
        const int want_shift_now = (!rohf && !use_qc_it && !e_settling &&
            ((max_err < 0.25 && (osc || (stalled && gap_cur < 0.08) || (!crs && gap_cur < 0.08 && !conv_err && (ctrl_out[2] > 0.5f || gap_cur < 0.025)))) ||
             (tr_e_up && gap_cur < 0.15)));
        if (want_shift_now) {
            const double floor_e = (gap_cur <= 0.0) ? 0.03 : 0.0;
            const double req_s = fmin(0.60, fmax(0.0, fmax(max_err, floor_e) - gap_cur));
            if (tr_e_up)
                dyn_shift = fmin(0.60, fmax(req_s, dyn_shift > 0.0 ? dyn_shift * 1.5 : 0.15));
            else if (dyn_shift <= 0.0)
                dyn_shift = req_s;
            else if (max_err > 0.95 * prev_e_it)
                dyn_shift = fmin(0.60, fmax(req_s, dyn_shift * 1.1));
            else
                dyn_shift = fmax(req_s, dyn_shift * 0.75);
        } else if (dyn_shift > 0.0) {
            if (use_qc_it || rohf)
                dyn_shift = 0.0;
            else
                dyn_shift *= 0.5;
            if (dyn_shift < 1e-2)
                dyn_shift = 0.0;
        }
        const double shift = (!rohf && !use_qc_it && tr_dmix != 2) ? dyn_shift : 0.0;
        const int damp_d = !use_qc_it && ((it >= 1 && !frozen_e && max_err > 0.25 && (big_stall || ctrl_out[1] > 0.5f)) || (it >= 2 && (e_jump || osc || (!rohf && shift == 0.0 && (gap_cur < 0.015 || ctrl_out[1] > 0.65f) && max_err > 1e-2))));
        memcpy(last_d, D_d, (size_t)(ns * nn) * sizeof(double));
        if (rohf) {
            if (shift > 0.0 && nel[0] > 0) {
                bl.dgemm(101, 111, 111, n, n, n, 1.0, S_d, n, D_d, n, 0.0, T1_d, n);
                bl.dgemm(101, 111, 111, n, n, n, -shift, T1_d, n, S_d, n, 1.0, F_d, n);
                for (int64_t i = 0; i < nn; i++)
                    F_d[i] += shift * S_d[i];
            }
            gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
            memcpy(C_d + nn, C_d, (size_t)nn * sizeof(double));
            memcpy(eps_d + n, eps_d, (size_t)n * sizeof(double));
            for (int s = 0; s < 2; s++)
                gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        } else {
            for (int s = 0; s < ns; s++) {
                if (shift > 0.0 && nel[s] > 0) {
                    bl.dgemm(101, 111, 111, n, n, n, 1.0, S_d, n, D_d + s * nn, n, 0.0, T1_d, n);
                    bl.dgemm(101, 111, 111, n, n, n, -shift / occ, T1_d, n, S_d, n, 1.0, F_d + s * nn, n);
                    for (int64_t i = 0; i < nn; i++)
                        F_d[s * nn + i] += shift * S_d[i];
                }
                const int use_qc = use_qc_it;
                if (s == 0 && was_qc && !use_qc) {
                    if (diis_cnt > 3) {
                        const int keep = 3, drop = diis_cnt - keep;
                        for (int k = 0; k < keep; k++) {
                            double *tf = diis_f[k], *te = diis_e[k];
                            float *td = diis_dh[k];
                            diis_f[k] = diis_f[k + drop];
                            diis_e[k] = diis_e[k + drop];
                            diis_dh[k] = diis_dh[k + drop];
                            diis_etot[k] = diis_etot[k + drop];
                            diis_f[k + drop] = tf;
                            diis_e[k + drop] = te;
                            diis_dh[k + drop] = td;
                        }
                        diis_cnt = keep;
                    }
                    scf_lbfgs_reset(&lbfgs[0]);
                    scf_lbfgs_reset(&lbfgs[1]);
                }
                if (s == 0)
                    was_qc = use_qc;
                if (use_qc) {
                    const double *F_cur = (!restored_best && diis_cnt > 0) ? diis_f[diis_cnt - 1] + s * nn : F_d + s * nn;
                    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_cur, n, C_d + s * nn, nmo, 0.0, T1_d, nmo);
                    bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C_d + s * nn, nmo, T1_d, nmo, 0.0, T2_d, nmo);
                    const int64_t no = nel[s], nv = nmo - no;
                    const gdft_mark qmark = gdft_arena_mark();
                    double *kd = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                    double *rotd = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                    double *Foo = (no > 0) ? gdft_take((size_t)(no * no) * sizeof(double)) : NULL;
                    double *Fvv = (nv > 0) ? gdft_take((size_t)(nv * nv) * sizeof(double)) : NULL;
                    double *Fov = (no > 0 && nv > 0) ? gdft_take((size_t)(no * nv) * sizeof(double)) : NULL;
                    double *qtmp = (no > 0 && nv > 0) ? gdft_take((size_t)(no * nv) * sizeof(double)) : NULL;
                    float *pvec = gdft_take((size_t)(no * nv > 0 ? no * nv : 1) * sizeof(float));
                    if (kd && rotd && pvec && no > 0 && nv > 0 && Foo && Fvv && Fov && qtmp) {
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t j = 0; j <= i; j++) {
                                const double v = 0.5 * (T2_d[i * nmo + j] + T2_d[j * nmo + i]);
                                Foo[i * no + j] = Foo[j * no + i] = v;
                            }
                        for (int64_t a = 0; a < nv; a++)
                            for (int64_t b = 0; b <= a; b++) {
                                const double v = 0.5 * (T2_d[(no + a) * nmo + (no + b)] + T2_d[(no + b) * nmo + (no + a)]);
                                Fvv[a * nv + b] = Fvv[b * nv + a] = v;
                            }
                        if (gdft_eigh(&bl, no, Foo, eps_d + s * n) == 0 && gdft_eigh(&bl, nv, Fvv, eps_d + s * n + no) == 0) {
                            double *Cs = C_d + s * nn;
                            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, no, no, 1.0, Cs, nmo, Foo, no, 0.0, T1_d, no);
                            for (int64_t r = 0; r < n; r++)
                                memcpy(Cs + r * nmo, T1_d + r * no, (size_t)no * sizeof(double));
                            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, nv, nv, 1.0, Cs + no, nmo, Fvv, nv, 0.0, T1_d, nv);
                            for (int64_t r = 0; r < n; r++)
                                memcpy(Cs + r * nmo + no, T1_d + r * nv, (size_t)nv * sizeof(double));
                            for (int64_t i = 0; i < no; i++)
                                for (int64_t a = 0; a < nv; a++)
                                    Fov[i * nv + a] = T2_d[i * nmo + no + a];
                            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, Fov, qtmp);
                            for (int64_t i = 0; i < no; i++)
                                for (int64_t a = 0; a < nv; a++)
                                    T2_d[i * nmo + no + a] = T2_d[(no + a) * nmo + i] = Fov[i * nv + a];
                            scf_lbfgs_transport(&lbfgs[s], bl, no, nv, Foo, Fvv, qtmp);
                        } else {
                            for (int64_t p = 0; p < nmo; p++)
                                eps_d[s * n + p] = T2_d[p * nmo + p];
                        }
                        scf_lbfgs_step_d(&lbfgs[s], no, nmo, T2_d, eps_d + s * n, !crs && e_last != 0.0 && e_tot > e_last, (!crs && e_last != 0.0) ? (e_tot - e_last) : 0.0, 2.0 * occ, pvec);
                        memset(kd, 0, (size_t)(nmo * nmo) * sizeof(double));
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t a = no; a < nmo; a++) {
                                const double step = (double)pvec[i * nv + (a - no)];
                                kd[i * nmo + a] = -step;
                                kd[a * nmo + i] = step;
                            }
                        if (!scf_skew_exp_d(bl, nmo, kd, rotd)) {
                            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C_d + s * nn, nmo, rotd, nmo, 0.0, T1_d, nmo);
                            memcpy(C_d + s * nn, T1_d, (size_t)(n * nmo) * sizeof(double));
                        }
                    }
                    gdft_arena_free(qmark);
                } else {
                    gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
                }
                const double g_s = (nel[s] > 0 && nel[s] < nmo) ? (eps_d[s * n + nel[s]] - eps_d[s * n + nel[s] - 1] - shift) : 1.0;
                if (s == 0 || g_s < gap_cur)
                    gap_cur = g_s;
                const int want_smear = !rohf && !use_qc && !smear_done && shift == 0.0 && ((used_fermi && max_err > 0.01 && gap_cur < 0.015 && it < (2 * max_it) / 3) || (!used_fermi && stalled && max_err > 0.02 && gap_cur < 0.012 && it < max_it / 2));
                if (used_fermi && !want_smear && job->scf_fermi <= 0.0) {
                    smear_done = 1;
                    diis_cnt = 0;
                    stall_fill = 0;
                }
                const double sig = job->scf_fermi > 0.0 ? job->scf_fermi : want_smear ? fmin(0.02, fmax(0.002, 0.25 * max_err)) : 0.0;
                if (sig > tr_sig) tr_sig = sig;
                if (sig > 0.0 && nel[s] > 0) {
                    used_fermi = 1;
                    double lo = eps_d[s * n] - 10.0 * sig, hi = eps_d[s * n + nmo - 1] + 10.0 * sig, mu = 0.0;
                    for (int bi = 0; bi < 50; bi++) {
                        mu = 0.5 * (lo + hi);
                        double sum = 0.0;
                        for (int64_t k = 0; k < nmo; k++)
                            sum += 1.0 / (1.0 + exp((eps_d[s * n + k] - mu) / sig));
                        if (sum < (double)nel[s])
                            lo = mu;
                        else
                            hi = mu;
                    }
                    const gdft_mark fmark = gdft_arena_mark();
                    double *focc = gdft_take((size_t)nmo * sizeof(double));
                    int64_t *all_idx = gdft_take((size_t)nmo * sizeof(int64_t));
                    if (focc)
                        memset(focc, 0, (size_t)nmo * sizeof(double));
                    if (focc && all_idx) {
                        for (int64_t k = 0; k < nmo; k++) {
                            all_idx[k] = k;
                            focc[k] = sqrt(occ / (1.0 + exp((eps_d[s * n + k] - mu) / sig)));
                        }
                        gdft_scf_dens_d(&bl, n, nmo, nmo, C_d + s * nn, all_idx, focc, fac_d, D_d + s * nn);
                    }
                    gdft_arena_free(fmark);
                } else {
                    used_fermi = 0;
                    gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
                }
            }
        }
        if (it == 0 && !carried && (job->n_alter > 0 || job->guess_mix)) {
            int dirty[2] = { 0, 0 };
            for (int k = 0; k < job->n_alter && job->guess_alter; k++) {
                const int s = job->guess_alter[3 * k], a = job->guess_alter[3 * k + 1], b = job->guess_alter[3 * k + 2];
                if (s >= 0 && s < ns && a >= 0 && a < nmo && b >= 0 && b < nmo && a != b) {
                    double *Cs = C_d + s * nn, *es = eps_d + s * n;
                    for (int64_t r = 0; r < n; r++) {
                        double t = Cs[r * nmo + a];
                        Cs[r * nmo + a] = Cs[r * nmo + b];
                        Cs[r * nmo + b] = t;
                    }
                    double te = es[a];
                    es[a] = es[b];
                    es[b] = te;
                    dirty[s] = 1;
                }
            }
            if (job->guess_mix && ns == 2 && nel[0] > 0 && nel[0] < nmo && nel[1] > 0 && nel[1] < nmo) {
                const double c = 0.70710678118654752440;
                for (int s = 0; s < 2; s++) {
                    const int64_t h = nel[s] - 1, l = nel[s];
                    const double st = s == 0 ? c : -c;
                    double *Cs = C_d + s * nn;
                    for (int64_t r = 0; r < n; r++) {
                        double ch = Cs[r * nmo + h], cl = Cs[r * nmo + l];
                        Cs[r * nmo + h] = c * ch + st * cl;
                        Cs[r * nmo + l] = -st * ch + c * cl;
                    }
                    dirty[s] = 1;
                }
            }
            for (int s = 0; s < ns; s++)
                if (dirty[s])
                    gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
            if (dirty[0] || dirty[1])
                diis_cnt = 0;
        }
        GDFT_COUNTER("scf_damp", damp_d ? 1.0 : 0.0);
        GDFT_COUNTER("scf_osc", (osc || e_jump) ? 1.0 : 0.0);
        const int e_up_damp = (it >= 2 && !crs && !use_qc_it && e_last != 0.0 && e_tot > e_last + 1e-3);
        if ((damp_d || e_up_damp) && !job->guess_mix && !job->n_alter) {
            double lam = 0.5;
            if (e_up_damp && diis_cnt >= 1) {
                const double *F_cur = diis_f[diis_cnt - 1];
                double slope = 0.0;
                for (int s = 0; s < ns; s++) {
                    const double *Fs = F_cur + (s < ns_fock ? s : 0) * nn;
                    const double *Dn = D_d + s * nn, *Do = last_d + s * nn;
                    for (int64_t i = 0; i < nn; i++)
                        slope += Fs[i] * (Dn[i] - Do[i]);
                }
                const double dE = e_tot - e_last;
                if (slope < -1e-12 && dE > 0.0)
                    lam = fmax(0.15, fmin(0.85, -slope / (2.0 * (dE - slope))));
            }
            tr_lam = lam;
            const double oml = 1.0 - lam;
            for (int64_t i = 0; i < ns * nn; i++)
                D_d[i] = lam * D_d[i] + oml * last_d[i];
            used_damp = 1;
        } else {
            used_damp = 0;
        }
        double moved = 0.0;
#pragma omp simd reduction(+ : moved)
        for (int64_t i = 0; i < ns * nn; i++)
            moved += (D_d[i] - last_d[i]) * (D_d[i] - last_d[i]);
        rmsd = sqrt(moved / (double)(ns * nn));
        if (C_prev) memcpy(C_prev, C_d, (size_t)(ns * nn) * sizeof(double));
        GDFT_COUNTER("scf_dp", rmsd);
        GDFT_COUNTER("scf_shf", shift);
        if (nel[0] > 0 && nel[0] < nmo)
            GDFT_COUNTER("scf_gap", eps_d[nel[0]] - eps_d[nel[0] - 1]);
        gdft_prop *prop = res->prop;
        for (int s = 0; it == 0 && !status && s < ns; s++) {
            int *guess = prop ? s ? prop->guess_b : prop->guess : NULL;
            if (!guess || job->nosymm)
                continue;
            for (int64_t i = 0; i < n * nmo; i++)
                C_f[i] = (float)C_d[s * nn + i];
            gdft_prop first = *prop;
            first.irr = guess, first.nirr = 0;
            status = gdft_sym_orbs(&m, job->bl, C_f, nmo, nmo < prop->cap ? nmo : prop->cap, nthreads, &first);
            if (!first.nirr)
                guess[0] = -1;
        }
        if (trace_it)
            fprintf(stderr,
                "[scf-it] it=%d e=%.10f err=%.3e qc=%d dmix=%d alpha=%.2f cap=%d sosc=%d veto=%d dead=%d damp=%d lam=%.2f shift=%.2f sig=%.4f gap=%.3e dim=%d tr=%.3f crs=%d purify=%d\n",
                it + 1, e_tot, max_err, use_qc_it ? 1 : 0, tr_dmix, tr_alpha, tr_cap, tr_sosc, vetoed, sosc_fails >= 2, used_damp,
                tr_lam, shift, tr_sig, gap_cur, diis_cnt, lbfgs[0].tr_rad, crs ? 1 : 0, did_purify);
        lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
        GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
        gdft_trc_flush();
    }
    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
    if (ns == 2)
        for (int64_t i = 0; i < nn; i++)
            Dt_d[i] = D_d[i] + D_d[nn + i];
    for (int64_t i = 0; i < nn; i++)
        D_f[i] = (float)Dt_d[i];
    for (int64_t i = 0; i < ns * nn; i++)
        Ds_f[i] = (float)D_d[i];
    /* orbitals (nspin, n, nmo): the sets of C_d start nn apart, those of C_f follow each other */
    for (int s = 0; s < ns; s++)
        for (int64_t i = 0; i < n * nmo; i++)
            C_f[s * n * nmo + i] = (float)C_d[s * nn + i];
    res->s2 = res->s2a = 0.0;
    if (!status && ns == 2) {
        float *ovlp = malloc((size_t)nn * sizeof(float));
        for (int64_t i = 0; ovlp && i < nn; i++)
            ovlp[i] = (float)S_d[i];
        status = !ovlp || gdft_spin_sqr(&bl, ovlp, n, nmo, C_f, C_f + n * nmo, nel[0], nel[1], &res->s2, &res->s2a);
        free(ovlp);
    }
    if (!status && ns == 2)
        GDFT_COUNTER("scf_s2", res->s2);
    res->energy = e_tot;
    res->iters = it;
    res->scf_unconv = !status && !done;
    res->nmo = nmo, res->s_kept = edge[0], res->s_dropped = edge[1];
    res->scf_rmsd = rmsd, res->scf_etol = e_tol;
    if (warm) {
        if (warm->size != ns * nn) {
            free(warm->dens);
            warm->dens = malloc((size_t)(ns * nn) * sizeof(double));
            warm->size = ns * nn;
        }
        memcpy(warm->dens, D_d, (size_t)(ns * nn) * sizeof(double));
    }

    scf_lbfgs_free(&lbfgs[0]);
    scf_lbfgs_free(&lbfgs[1]);
    for (int i = 0; i < SCF_DIIS_MAX; i++) {
        free(diis_f[i]);
        free(diis_e[i]);
        free(diis_dh[i]);
    }
    free(err_d), free(last_d), free(C_prev), free(C_best), free(D_best), free(F_best);
    free(SX_d);
    free(T1_d);
    free(T2_d);
    free(M_d);
    free(L_d);
    free(A_d);
    free(B_d);
    if (use_cosx) {
        gdft_cosx_free(&cosx);
        gdft_grid_free(&cosx_grid);
    }
    if (cg.pts)
        gdft_grid_free(&cg);
    free(S_d);
    free(T_d);
    free(V_d);
    free(H_d);
    free(X_d);
    free(F_d);
    free(vxc_f);
    free(occ_idx);
    free(occ_wt_d);
    free(fac_d);
    /* the charges of the final density, which the gradient differentiates */
    if (!status && solv) {
        double e_solv = 0.0;
        status = gdft_solv_fock(solv, &m, Dt_d, v_solv, &e_solv);
    }
    free(v_solv);
    free(v_prev);
    free(jk_d);
    free(jk_lr);
    free(df_occ);
    *w = (gdft_wfn) { n, nmo, C_d, eps_d, Dt_d, schwarz, C_f, D_f, C_occ, dfb, D_d, Ds_f, ref, solv, tbls, dctx, dctx_lr };
    /* spans the stage laps, which the clock of this function does not enclose */
    GDFT_INTERVAL("drv", "gdft_scf_run", run0, *mark);
    return status;
}

void gdft_wfn_free(gdft_wfn *w, const gdft_job *job) {
    if (w->Ds != w->D)
        free(w->Ds);
    free(w->C);
    free(w->eps);
    free(w->D);
    free(w->schwarz);
    free(w->C_f);
    free(w->D_f);
    free(w->Ds_f);
    free(w->C_occ);
    gdft_dfit_free(&w->df);
    gdft_dfit_free(&w->df_lr);
    gdft_solv_close(w->solv);
    if (w->ref)
        job->ref->close(w->ref);
}
