#include "priv.h"
#include "gdft_linalg.h"

static const double _SCF_DIIS_CMAX = 10.0;
static const double _SCF_ADIIS_LO = 0.05;
static const double _SCF_ADIIS_HI = 0.20;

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
    memset(st->dfmat, 0, sizeof(st->dfmat));
}

void scf_diis_reset(scf_diis_t *st) {
    st->cnt = 0;
}

void scf_diis_trim(scf_diis_t *st, int keep) {
    if (keep <= 0) {
        st->cnt = 0;
        return;
    }
    if (st->cnt <= keep)
        return;
    const int drop = st->cnt - keep;
    double *tf[SCF_DIIS_MAX], *te[SCF_DIIS_MAX], *td[SCF_DIIS_MAX];
    for (int i = 0; i < drop; i++) {
        tf[i] = st->f[i];
        te[i] = st->e[i];
        td[i] = st->d[i];
    }
    for (int i = 0; i < keep; i++) {
        st->f[i] = st->f[i + drop];
        st->e[i] = st->e[i + drop];
        st->d[i] = st->d[i + drop];
        st->etot[i] = st->etot[i + drop];
        for (int j = 0; j < keep; j++) {
            st->gram[i][j] = st->gram[i + drop][j + drop];
            st->dfmat[i][j] = st->dfmat[i + drop][j + drop];
        }
    }
    for (int i = 0; i < drop; i++) {
        st->f[keep + i] = tf[i];
        st->e[keep + i] = te[i];
        st->d[keep + i] = td[i];
    }
    st->cnt = keep;
}

static double vec_dot(const double *restrict a, const double *restrict b, int64_t n) {
    double s = 0.0;
#pragma omp simd reduction(+ : s)
    for (int64_t k = 0; k < n; k++)
        s += a[k] * b[k];
    return s;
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
                st->dfmat[i][j] = st->dfmat[i + 1][j + 1];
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

    const double *es = st->e[slot];
    const double *fs = st->f[slot];
    const double *ds = st->d[slot];
    for (int i = 0; i <= slot; i++)
        st->gram[slot][i] = st->gram[i][slot] = vec_dot(es, st->e[i], ne);
    st->dfmat[slot][slot] = vec_dot(ds, fs, nf);
    for (int i = 0; i < slot; i++) {
        st->dfmat[slot][i] = vec_dot(ds, st->f[i], nf);
        st->dfmat[i][slot] = vec_dot(st->d[i], fs, nf);
    }
}

static void lincomb(int cnt, int start, int64_t nf, double *const *fs, const double *c, double *F_out) {
    memset(F_out, 0, (size_t)nf * sizeof(double));
    for (int i = 0; i < cnt; i++) {
        const double ci = c[i];
        if (fabs(ci) <= 1e-15)
            continue;
        const double *restrict fi = fs[start + i];
#pragma omp simd
        for (int64_t k = 0; k < nf; k++)
            F_out[k] += ci * fi[k];
    }
}

/* Solve Pulay CDIIS weights c[0..cnt-1] via shared gdft_diis_extrap over the Gram eigenspace (leading zeros if truncated). */
static int pulay_weights(const scf_diis_t *st, double c_out[SCF_DIIS_MAX]) {
    const int cnt = st->cnt;
    memset(c_out, 0, (size_t)cnt * sizeof(double));
    if (cnt <= 1) {
        if (cnt == 1)
            c_out[0] = 1.0;
        return 0;
    }
    double gmat[SCF_DIIS_MAX * SCF_DIIS_MAX];
    double evecs[SCF_DIIS_MAX * SCF_DIIS_MAX];
    double evals[SCF_DIIS_MAX];
    double e_syn[SCF_DIIS_MAX * SCF_DIIS_MAX];
    double eye[SCF_DIIS_MAX * SCF_DIIS_MAX];
    double c_sub[SCF_DIIS_MAX];
    const double *x_ptrs[SCF_DIIS_MAX];
    const double *e_ptrs[SCF_DIIS_MAX];
    for (int start = 0; start < cnt - 1; start++) {
        const int m = cnt - start;
        int ok = 1;
        for (int i = 0; i < m; i++) {
            const double d = st->gram[start + i][start + i];
            if (!(d > 0.0) || !isfinite(d)) {
                ok = 0;
                break;
            }
            for (int j = 0; j < m; j++)
                gmat[i * m + j] = st->gram[start + i][start + j];
        }
        if (!ok || gdft_eigh_cols(NULL, m, gmat, evals, evecs) != 0)
            continue;
        memset(eye, 0, (size_t)(m * m) * sizeof(double));
        for (int i = 0; i < m; i++) {
            eye[i * m + i] = 1.0;
            x_ptrs[i] = eye + i * m;
            e_ptrs[i] = e_syn + i * m;
            for (int k = 0; k < m; k++) {
                const double s = (evals[k] > 0.0) ? sqrt(evals[k]) : 0.0;
                e_syn[i * m + k] = s * evecs[i * m + k];
            }
        }
        if (gdft_diis_extrap(NULL, m, m, x_ptrs, NULL, e_ptrs, NULL, 0.0, 0.0, c_sub, NULL) != 0)
            continue;
        double cmax = 0.0;
        for (int i = 0; i < m; i++) {
            if (!isfinite(c_sub[i])) {
                ok = 0;
                break;
            }
            if (fabs(c_sub[i]) > cmax)
                cmax = fabs(c_sub[i]);
        }
        if (!ok || cmax > _SCF_DIIS_CMAX)
            continue;
        memset(c_out, 0, (size_t)cnt * sizeof(double));
        for (int i = 0; i < m; i++)
            c_out[start + i] = c_sub[i];
        return 0;
    }
    return -1;
}

int scf_diis_pulay(const scf_diis_t *st, double *F_out) {
    GDFT_SPAN_FN("drv");
    if (st->cnt <= 1) {
        if (st->cnt == 1)
            memcpy(F_out, st->f[0], (size_t)st->nf * sizeof(double));
        return 0;
    }
    double c[SCF_DIIS_MAX];
    if (pulay_weights(st, c) != 0)
        return -1;
    lincomb(st->cnt, 0, st->nf, st->f, c, F_out);
    return 0;
}

/* Exact Euclidean projection onto the probability simplex {c_i >= 0, sum c_i = 1}. */
static void simplex_project(int m, const double *v, double *out) {
    double u[SCF_DIIS_MAX];
    for (int i = 0; i < m; i++)
        u[i] = v[i];
    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++)
            if (u[j] > u[i]) {
                const double t = u[i];
                u[i] = u[j];
                u[j] = t;
            }
    double css = 0.0, theta = 0.0;
    for (int i = 0; i < m; i++) {
        css += u[i];
        const double t = (css - 1.0) / (double)(i + 1);
        if (i + 1 == m || u[i + 1] <= t) {
            theta = t;
            break;
        }
    }
    for (int i = 0; i < m; i++)
        out[i] = v[i] > theta ? v[i] - theta : 0.0;
}

static double adiis_obj(int m, const double *d, const double H[SCF_DIIS_MAX][SCF_DIIS_MAX], const double *c) {
    double val = 0.0;
    for (int i = 0; i < m; i++) {
        double hc = 0.0;
        for (int j = 0; j < m; j++)
            hc += H[i][j] * c[j];
        val += c[i] * (d[i] + 0.5 * hc);
    }
    return val;
}

/* Barzilai-Borwein Spectral Projected Gradient with exact 1D quadratic line search on the simplex. */
static double adiis_spg(int m, const double *d, const double H[SCF_DIIS_MAX][SCF_DIIS_MAX], double *c) {
    double g[SCF_DIIS_MAX], c_try[SCF_DIIS_MAX], v[SCF_DIIS_MAX], p[SCF_DIIS_MAX], hp[SCF_DIIS_MAX];
    double hnorm = 0.0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            hnorm += H[i][j] * H[i][j];
    double alpha = 1.0 / fmax(sqrt(hnorm), 1e-6);

    for (int i = 0; i < m; i++) {
        double gi = d[i];
        for (int j = 0; j < m; j++)
            gi += H[i][j] * c[j];
        g[i] = gi;
    }

    for (int iter = 0; iter < 200; iter++) {
        for (int i = 0; i < m; i++)
            v[i] = c[i] - alpha * g[i];
        simplex_project(m, v, c_try);
        double gp = 0.0, pmax = 0.0;
        for (int i = 0; i < m; i++) {
            p[i] = c_try[i] - c[i];
            gp += g[i] * p[i];
            if (fabs(p[i]) > pmax)
                pmax = fabs(p[i]);
        }
        if (pmax < 1e-13 || gp >= -1e-15 * (1.0 + fabs(adiis_obj(m, d, H, c))))
            break;
        double php = 0.0;
        for (int i = 0; i < m; i++) {
            double hpi = 0.0;
            for (int j = 0; j < m; j++)
                hpi += H[i][j] * p[j];
            hp[i] = hpi;
            php += p[i] * hpi;
        }
        const double step = (php > 1e-15) ? fmin(1.0, -gp / php) : 1.0;
        double ss = 0.0, sy = 0.0;
        for (int i = 0; i < m; i++) {
            const double si = step * p[i], yi = step * hp[i];
            c[i] += si;
            g[i] += yi;
            ss += si * si;
            sy += si * yi;
        }
        if (sy > 1e-15 * ss)
            alpha = fmin(fmax(ss / sy, 1e-8), 1e8);
        else
            alpha = fmin(alpha * 2.0, 1e8);
    }
    return adiis_obj(m, d, H, c);
}

/* Solve simplex QP from three seeds (uniform, lowest-energy vertex, latest vertex). */
static void simplex_qp_best(int m, int best_idx, const double *d,
    const double H[SCF_DIIS_MAX][SCF_DIIS_MAX], double c_out[SCF_DIIS_MAX]) {
    double c1[SCF_DIIS_MAX], c2[SCF_DIIS_MAX], c3[SCF_DIIS_MAX];
    for (int i = 0; i < m; i++) {
        c1[i] = 1.0 / (double)m;
        c2[i] = (i == best_idx) ? 1.0 : 0.0;
        c3[i] = (i == m - 1) ? 1.0 : 0.0;
    }
    const double f1 = adiis_spg(m, d, H, c1);
    const double f2 = adiis_spg(m, d, H, c2);
    const double f3 = (best_idx == m - 1) ? f2 : adiis_spg(m, d, H, c3);
    const double *win = (f1 <= f2 && f1 <= f3) ? c1 : (f2 <= f3 ? c2 : c3);
    memcpy(c_out, win, (size_t)m * sizeof(double));
}

/* Energy-based DIIS (Kudin-Scuseria-Cances 2002): min sum c_i E_i - 1/2 sum c_i c_j Tr[(D_i-D_j)(F_i-F_j)]. */
static int ediis_weights(const scf_diis_t *st, double c_out[SCF_DIIS_MAX]) {
    const int m = st->cnt;
    if (m <= 1) {
        if (m == 1)
            c_out[0] = 1.0;
        return 0;
    }
    int has_e = 0, best = m - 1;
    double emin = st->etot[m - 1];
    for (int i = 0; i < m; i++) {
        if (!isfinite(st->etot[i]))
            return -1;
        if (st->etot[i] != 0.0)
            has_e = 1;
        if (st->etot[i] < emin) {
            emin = st->etot[i];
            best = i;
        }
    }
    if (!has_e)
        return -1;
    double d[SCF_DIIS_MAX];
    double H[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < m; i++) {
        d[i] = st->etot[i] - emin;
        for (int j = 0; j < m; j++)
            H[i][j] = 0.5 * (st->dfmat[i][j] + st->dfmat[j][i] - st->dfmat[i][i] - st->dfmat[j][j]);
    }
    simplex_qp_best(m, best, d, H, c_out);
    return 0;
}

/* Augmented DIIS (Hu-Yang 2010) energy-descent weights on the probability simplex around the lowest-energy iterate. */
static void adiis_weights(const scf_diis_t *st, double c_out[SCF_DIIS_MAX]) {
    const int m = st->cnt;
    if (m <= 1) {
        if (m == 1)
            c_out[0] = 1.0;
        return;
    }
    int ref = m - 1;
    for (int i = 0; i < m - 1; i++)
        if (st->etot[i] != 0.0 && st->etot[i] < st->etot[ref])
            ref = i;
    const double pref = st->dfmat[ref][ref];
    double d[SCF_DIIS_MAX];
    double H[SCF_DIIS_MAX][SCF_DIIS_MAX];
    for (int i = 0; i < m; i++) {
        d[i] = st->dfmat[i][ref] - pref;
        for (int j = 0; j < m; j++)
            H[i][j] = 0.5 * (st->dfmat[i][j] + st->dfmat[j][i] - st->dfmat[i][ref] - st->dfmat[ref][i]
                          - st->dfmat[j][ref] - st->dfmat[ref][j])
                + pref;
    }
    simplex_qp_best(m, ref, d, H, c_out);
}

static void energy_diis_weights(const scf_diis_t *st, double c_out[SCF_DIIS_MAX]) {
    if (ediis_weights(st, c_out) != 0)
        adiis_weights(st, c_out);
}

void scf_diis_adiis(const scf_diis_t *st, double *F_out) {
    GDFT_SPAN_FN("drv");
    if (st->cnt <= 1) {
        if (st->cnt == 1)
            memcpy(F_out, st->f[0], (size_t)st->nf * sizeof(double));
        return;
    }
    double c[SCF_DIIS_MAX];
    adiis_weights(st, c);
    lincomb(st->cnt, 0, st->nf, st->f, c, F_out);
}

/* Smooth EDIIS/ADIIS + CDIIS extrapolation: pure CDIIS at small error, smooth blend in transition, EDIIS on uphill/large error. */
int scf_diis_extrap(const scf_diis_t *st, int diis_mode, double max_err, int e_up, double *F_out) {
    GDFT_SPAN_FN("drv");
    const int cnt = st->cnt;
    if (cnt <= 1) {
        if (cnt == 1)
            memcpy(F_out, st->f[0], (size_t)st->nf * sizeof(double));
        return 0;
    }
    double cp[SCF_DIIS_MAX], ca[SCF_DIIS_MAX], cm[SCF_DIIS_MAX];
    if (diis_mode == 2) {
        if (pulay_weights(st, cp) == 0)
            lincomb(cnt, 0, st->nf, st->f, cp, F_out);
        else
            memcpy(F_out, st->f[cnt - 1], (size_t)st->nf * sizeof(double));
        return 0;
    }
    if (!e_up && max_err <= _SCF_ADIIS_LO) {
        if (pulay_weights(st, cp) == 0) {
            lincomb(cnt, 0, st->nf, st->f, cp, F_out);
            return 0;
        }
        energy_diis_weights(st, ca);
        lincomb(cnt, 0, st->nf, st->f, ca, F_out);
        return 1;
    }
    if (e_up || max_err >= _SCF_ADIIS_HI) {
        energy_diis_weights(st, ca);
        lincomb(cnt, 0, st->nf, st->f, ca, F_out);
        return 1;
    }
    energy_diis_weights(st, ca);
    if (pulay_weights(st, cp) != 0) {
        lincomb(cnt, 0, st->nf, st->f, ca, F_out);
        return 1;
    }
    const double beta = (max_err - _SCF_ADIIS_LO) / (_SCF_ADIIS_HI - _SCF_ADIIS_LO);
    for (int i = 0; i < cnt; i++)
        cm[i] = (1.0 - beta) * cp[i] + beta * ca[i];
    lincomb(cnt, 0, st->nf, st->f, cm, F_out);
    return 1;
}
