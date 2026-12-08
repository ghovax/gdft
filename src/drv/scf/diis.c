#include "gdft_bcsr.h"
#include "priv.h"

static const double _SCF_DIIS_CMAX = 10.0;

int scf_diis_d(int cnt, int64_t nf, int64_t ne, double *const *fs, double *const *es, double *F_out,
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
        const int tight_cap = allow_cap || gram[cnt - 1][cnt - 1] < 1e-6;
        const double clim = tight_cap ? 2.5 : _SCF_DIIS_CMAX;
        if (ok && cmax > clim && m > 2)
            continue;
        if (!ok || (tight_cap && cmax > clim)) {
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
                    if (!tight_cap || cmax <= clim)
                        break;
                }
            }
        }
        if (!ok)
            continue;
        const double cap_w = (tight_cap && cmax > clim) ? 1.0 - clim / cmax : 0.0;
        const double *restrict f0 = fs[start];
        const double c0 = c[0];
#pragma omp simd
        for (int64_t e = 0; e < nf; e++)
            F_out[e] = c0 * f0[e];
        for (int i = 1; i < m; i++) {
            const double ci = c[i];
            const double *restrict fi = fs[start + i];
#pragma omp simd
            for (int64_t e = 0; e < nf; e++)
                F_out[e] += ci * fi[e];
        }
        if (cap_w > 0.0) {
            const double *restrict fl = fs[cnt - 1];
            const double omw = 1.0 - cap_w;
#pragma omp simd
            for (int64_t e = 0; e < nf; e++)
                F_out[e] = omw * F_out[e] + cap_w * fl[e];
        }
        return cap_w > 0.0;
    }
    memcpy(F_out, fs[cnt - 1], (size_t)nf * sizeof(double));
    return 0;
}

/* Augmented-DIIS (Hu & Yang 2010) on the simplex c_i >= 0, sum c_i = 1. */
void scf_adiis_d(int cnt, int64_t nf, double *const *fs, double *const *ds, double *F_out) {
    if (cnt <= 1) {
        memcpy(F_out, fs[0], (size_t)nf * sizeof(double));
        return;
    }
    const int n = cnt - 1;
    const double *fn = fs[n];
    const double *dn = ds[n];
    double lin[SCF_DIIS_MAX] = { 0 }, q[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < cnt; i++) {
        double g = 0.0;
        const double *di = ds[i];
        _Pragma("omp simd reduction(+:g)") for (int64_t k = 0; k < nf; k++) g += fn[k] * (double)(di[k] - dn[k]);
        lin[i] = g;
        for (int j = 0; j < cnt; j++) {
            double h = 0.0;
            const double *fi = fs[i];
            const double *dj = ds[j];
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
void scf_ediis_d(int cnt, int64_t nf, double *const *fs, double *const *ds, const double *es, double *F_out) {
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
            const double *di = ds[i], *dj = ds[j];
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

/* Linear-scaling BCSR commutator error E = F*D*S - S*D*F for DIIS. */
int scf_diis_err_bcsr(const gdft_blas *bl, int64_t n, const double *F, const double *D, const double *S,
    double tau_blk, double *E_out, int nthreads) {
    if (!bl || !F || !D || !S || !E_out || n <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    gdft_bcsr Fb, Db, Sb, Eb;
    if (gdft_bcsr_from_dense(n, 16, F, tau_blk, &Fb) != 0 || gdft_bcsr_from_dense(n, 16, D, tau_blk, &Db) != 0
        || gdft_bcsr_from_dense(n, 16, S, tau_blk, &Sb) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int rc = gdft_bcsr_commutator(bl, &Fb, &Db, &Sb, tau_blk, &Eb, nthreads);
    if (rc == 0)
        gdft_bcsr_to_dense(&Eb, E_out);
    gdft_arena_free(mark);
    return rc;
}
