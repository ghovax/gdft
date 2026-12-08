#include "priv.h"

static const double _SCF_DIIS_CMAX = 10.0;

void scf_diis_init(scf_diis_t *st, int cap, int64_t nf, int64_t ne, double *slab) {
    st->cap = (cap >= 2 && cap <= SCF_DIIS_MAX) ? cap : SCF_DIIS_MAX;
    st->cnt = 0;
    st->nf = nf;
    st->ne = ne;
    for (int i = 0; i < SCF_DIIS_MAX; i++) {
        st->f[i] = slab + (size_t)i * (size_t)nf;
        st->d[i] = slab + (size_t)SCF_DIIS_MAX * (size_t)nf + (size_t)i * (size_t)nf;
        st->e[i] = slab + 2u * (size_t)SCF_DIIS_MAX * (size_t)nf + (size_t)i * (size_t)ne;
        st->etot[i] = 0.0;
    }
    memset(st->gram, 0, sizeof(st->gram));
    memset(st->qmat, 0, sizeof(st->qmat));
}

void scf_diis_reset(scf_diis_t *st) {
    st->cnt = 0;
}

void scf_diis_push(scf_diis_t *st, const double *F, const double *E, const double *D, double etot) {
    GDFT_SPAN_FN("drv");
    const int64_t nf = st->nf, ne = st->ne;
    int slot = st->cnt;
    if (st->cnt == st->cap) {
        double *tf = st->f[0], *te = st->e[0], *td = st->d[0];
        for (int i = 0; i < st->cap - 1; i++) {
            st->f[i] = st->f[i + 1];
            st->e[i] = st->e[i + 1];
            st->d[i] = st->d[i + 1];
            st->etot[i] = st->etot[i + 1];
            for (int j = 0; j < st->cap - 1; j++) {
                st->gram[i][j] = st->gram[i + 1][j + 1];
                st->qmat[i][j] = st->qmat[i + 1][j + 1];
            }
        }
        slot = st->cap - 1;
        st->f[slot] = tf;
        st->e[slot] = te;
        st->d[slot] = td;
    } else {
        st->cnt++;
    }
    memcpy(st->f[slot], F, (size_t)nf * sizeof(double));
    memcpy(st->e[slot], E, (size_t)ne * sizeof(double));
    memcpy(st->d[slot], D, (size_t)nf * sizeof(double));
    st->etot[slot] = etot;

    const double *restrict es = st->e[slot];
    const double *restrict fs = st->f[slot];
    const double *restrict ds = st->d[slot];
    for (int i = 0; i <= slot; i++) {
        const double *restrict ei = st->e[i];
        double g = 0.0;
#pragma omp simd reduction(+ : g)
        for (int64_t k = 0; k < ne; k++)
            g += es[k] * ei[k];
        st->gram[slot][i] = st->gram[i][slot] = g;
    }
    st->qmat[slot][slot] = 0.0;
    for (int i = 0; i < slot; i++) {
        const double *restrict fi = st->f[i];
        const double *restrict di = st->d[i];
        double tr = 0.0;
#pragma omp simd reduction(+ : tr)
        for (int64_t k = 0; k < nf; k++)
            tr += (fs[k] - fi[k]) * (ds[k] - di[k]);
        st->qmat[slot][i] = st->qmat[i][slot] = -0.5 * tr;
    }
}

static void lincomb(int cnt, int start, int64_t nf, double *const *fs, const double *c, double *F_out) {
    memset(F_out, 0, (size_t)nf * sizeof(double));
    for (int i = 0; i < cnt; i++) {
        const double ci = c[i];
        if (fabs(ci) <= 1e-14)
            continue;
        const double *restrict fi = fs[start + i];
#pragma omp simd
        for (int64_t k = 0; k < nf; k++)
            F_out[k] += ci * fi[k];
    }
}

int scf_diis_pulay(const scf_diis_t *st, double *F_out) {
    GDFT_SPAN_FN("drv");
    const int cnt = st->cnt;
    if (cnt <= 1) {
        if (cnt == 1)
            memcpy(F_out, st->f[0], (size_t)st->nf * sizeof(double));
        return 0;
    }
    for (int start = 0; start < cnt - 1; start++) {
        const int m = cnt - start, dim = m + 1;
        double scl = 0.0;
        for (int i = 0; i < m; i++)
            if (st->gram[start + i][start + i] > scl)
                scl = st->gram[start + i][start + i];
        if (!(scl > 0.0))
            break;
        double a[SCF_DIIS_MAX + 1][SCF_DIIS_MAX + 1], rhs[SCF_DIIS_MAX + 1];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++)
                a[i][j] = st->gram[start + i][start + j] / scl;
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
        if (!ok)
            continue;
        double x[SCF_DIIS_MAX + 1];
        for (int k = dim - 1; k >= 0; k--) {
            double s = rhs[k];
            for (int c = k + 1; c < dim; c++)
                s -= a[k][c] * x[c];
            x[k] = s / a[k][k];
        }
        double cmax = 0.0;
        for (int i = 0; i < m; i++) {
            if (!isfinite(x[i])) {
                ok = 0;
                break;
            }
            if (fabs(x[i]) > cmax)
                cmax = fabs(x[i]);
        }
        if (!ok || cmax > _SCF_DIIS_CMAX)
            continue;
        lincomb(m, start, st->nf, st->f, x, F_out);
        return 0;
    }
    return -1;
}

/* Energy-DIIS (Kudin-Scuseria-Cances 2002) on the probability simplex c_i >= 0, sum c_i = 1. */
void scf_diis_ediis(const scf_diis_t *st, double *F_out) {
    GDFT_SPAN_FN("drv");
    const int cnt = st->cnt;
    if (cnt <= 1) {
        if (cnt == 1)
            memcpy(F_out, st->f[0], (size_t)st->nf * sizeof(double));
        return;
    }
    double emin = st->etot[0], qmax = 1e-6;
    int best = 0;
    for (int i = 1; i < cnt; i++) {
        if (st->etot[i] < emin) {
            emin = st->etot[i];
            best = i;
        }
    }
    for (int i = 0; i < cnt; i++)
        for (int j = 0; j < cnt; j++)
            if (fabs(st->qmat[i][j]) > qmax)
                qmax = fabs(st->qmat[i][j]);
    double c[SCF_DIIS_MAX] = { 0 };
    c[best] = 1.0;
    const double lr = 0.5 / (2.0 * (double)cnt * qmax + 1.0);
    for (int step = 0; step < 120; step++) {
        double g[SCF_DIIS_MAX], u[SCF_DIIS_MAX];
        for (int i = 0; i < cnt; i++) {
            double gi = st->etot[i] - emin;
            for (int j = 0; j < cnt; j++)
                gi += 2.0 * st->qmat[i][j] * c[j];
            g[i] = gi;
            c[i] -= lr * gi;
            u[i] = c[i];
        }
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
    lincomb(cnt, 0, st->nf, st->f, c, F_out);
}
