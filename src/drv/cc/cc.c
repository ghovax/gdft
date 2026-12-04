#include "priv.h"

void cc_diis(int cnt, int64_t n, double *const *restrict xs, double *const *restrict es, double *restrict x_out) {
    if (cnt <= 1) {
        memcpy(x_out, xs[0], (size_t)n * sizeof(double));
        return;
    }
    double b[CC_DIIS + 1][CC_DIIS + 1], rhs[CC_DIIS + 1];
    for (int i = 0; i < cnt; i++) {
        for (int j = 0; j <= i; j++) {
            double d = 0.0;
            const double *restrict ei = es[i], *restrict ej = es[j];
            CC_VEC_REDUCE
            for (int64_t k = 0; k < n; k++)
                d += (double)ei[k] * (double)ej[k];
            b[i][j] = b[j][i] = d;
        }
        b[i][cnt] = b[cnt][i] = -1.0;
        rhs[i] = 0.0;
    }
    b[cnt][cnt] = 0.0;
    rhs[cnt] = -1.0;
    const int dim = cnt + 1;
    for (int k = 0; k < dim; k++) {
        int piv = k;
        for (int r = k + 1; r < dim; r++)
            if (fabs(b[r][k]) > fabs(b[piv][k]))
                piv = r;
        if (fabs(b[piv][k]) < 1e-14) {
            memcpy(x_out, xs[cnt - 1], (size_t)n * sizeof(double));
            return;
        }
        if (piv != k) {
            for (int c = k; c < dim; c++) {
                double t = b[k][c];
                b[k][c] = b[piv][c];
                b[piv][c] = t;
            }
            double t = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = t;
        }
        for (int r = k + 1; r < dim; r++) {
            const double f = b[r][k] / b[k][k];
            for (int c = k + 1; c < dim; c++)
                b[r][c] -= f * b[k][c];
            rhs[r] -= f * rhs[k];
        }
    }
    double c[CC_DIIS + 1];
    for (int k = dim - 1; k >= 0; k--) {
        double s = rhs[k];
        for (int j = k + 1; j < dim; j++)
            s -= b[k][j] * c[j];
        c[k] = s / b[k][k];
    }
    memset(x_out, 0, (size_t)n * sizeof(double));
    for (int i = 0; i < cnt; i++)
        for (int64_t k = 0; k < n; k++)
            x_out[k] += (double)c[i] * xs[i][k];
}

int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    double tol, double *e_corr, double **out_t1, double **out_t2, double **out_eri) {
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    if (!w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    if (m > 128)
        return -1;

    const int64_t m2 = m * m, m4 = m2 * m2, o2 = o * o, v2 = v * v, namp = o * v + o2 * v2;
    const gdft_mark amark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *eri = malloc((size_t)m4 * sizeof(double));
    double *t1 = calloc((size_t)(o * v), sizeof(double));
    double *t2 = calloc((size_t)(o2 * v2), sizeof(double));
    double *r1 = calloc((size_t)(o * v), sizeof(double));
    double *r2 = calloc((size_t)(o2 * v2), sizeof(double));
    double *tau = malloc((size_t)(o2 * v2) * sizeof(double));
    double *tau_t = malloc((size_t)(o2 * v2) * sizeof(double));
    double *foo = malloc((size_t)o2 * sizeof(double)), *fvv = malloc((size_t)v2 * sizeof(double));
    double *loo = malloc((size_t)o2 * sizeof(double)), *lvv = malloc((size_t)v2 * sizeof(double));
    double *fov = malloc((size_t)(o * v) * sizeof(double));
    double *woo = malloc((size_t)(o2 * o2) * sizeof(double)), *wvv = malloc((size_t)(v2 * v2) * sizeof(double));
    double *wvoov = malloc((size_t)(v * o * o * v) * sizeof(double));
    double *wvovo = malloc((size_t)(v * o * v * o) * sizeof(double));
    double *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
    for (int i = 0; i < CC_DIIS; i++) {
        d_x[i] = malloc((size_t)namp * sizeof(double));
        d_e[i] = malloc((size_t)namp * sizeof(double));
    }
    if (!eri || !t1 || !t2 || !r1 || !r2 || !tau || !tau_t || !foo || !fvv || !loo || !lvv || !fov || !woo || !wvv || !wvoov || !wvovo) {
        gdft_arena_free(amark);
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    if (bl->dsyrk) {
        bl->dsyrk(ROW_MAJOR, UPPER, TRANS, m2, nfit, 1.0, bpq, m2, 0.0, eri, m2);
#pragma omp parallel for num_threads(nth) schedule(dynamic, 16) if (nth > 1 && m2 > 64)
        for (int64_t i = 0; i < m2; i++) {
            for (int64_t j = 0; j < i; j++)
                eri[i * m2 + j] = eri[j * m2 + i];
        }
    } else {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m2, nfit, 1.0, bpq, m2, bpq, m2, 0.0, eri, m2);
    }
    gdft_arena_free(amark);

#define ERI(p, q, r, s) eri[((int64_t)(p) * m + (q)) * m2 + (int64_t)(r) * m + (s)]
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double den = (double)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
                    t2[((i * o + j) * v + a) * v + b] = ERI(i, o + a, j, o + b) / den;
                }

    int diis_cnt = 0;
    double prev_r = 1e9;
    double ec = 0.0;
    /* fixed-count MP3/MP4 legs need no residual check; kinds 0-4 must meet tol */
    int conv = (kind == 5 || kind == 6 || kind == 7);
    const int maxit = (kind == 5) ? 2 : (kind == 6 || kind == 7) ? 3
                                                                 : maxit_cap;
    const int linear = (kind >= 2); /* QCISD, CISD, MP3, MP4 omit quadratic/cubic T1^2 terms */
    const int cisd = (kind == 4);
    if (cisd) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        ec += (double)((2.0 * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a))
                            * t2[((i * o + j) * v + a) * v + b]);
    }
    /* Pre-pack ERI slices for BLAS-3 contractions once outside the CC iteration loop */
    const int64_t ov = o * v;
    const gdft_mark pmark = gdft_arena_mark();
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * o * v) * sizeof(double));
    double *e_vvvo = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_ovov_j = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *cc_tmp_v4 = gdft_take((size_t)(v2 * v2) * sizeof(double));
    if (!e_oovv_cd || !e_ooov || !e_vvvo || !e_ovov_j || !e_ovov_k || !cc_a1 || !cc_a2 || !cc_a3
        || !cc_s1 || !cc_s2 || !cc_tmp_o4 || !cc_tmp_v4) {
        gdft_arena_free(pmark);
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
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
                        e_ovov_j[(k * v + c) * ov + l * v + d] = val;
                        e_ovov_k[(k * v + d) * ov + l * v + c] = val;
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
    for (int it = 0; it < maxit; it++) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const double tv = t2[idx] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                        tau[idx] = tv;
                        tau_t[((a * v + b) * o + i) * o + j] = tv;
                    }

        /* F_ov(k,c) = sum_{l,d} (2(kc|ld) - (kd|lc)) t1[l,d] */
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++) {
                double s = 0.0;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s += (2.0 * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * t1[l * v + d];
                fov[k * v + c] = s;
            }
        /* F_oo(k,i) (off-diagonal / correlation part; canonical Fock is diagonal eps_i) */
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
        /* F_vv(a,c) (correlation part) */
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

        /* W_oooo[k,l,i,j] via BLAS-3 */
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, cc_tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * o2 >= 4096)
        for (int64_t k = 0; k < o; k++) {
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++) {
                        double s = ERI(k, i, l, j);
                        if (!cisd)
                            s += cc_tmp_o4[((k * o + i) * o + l) * o + j] + cc_tmp_o4[((l * o + j) * o + k) * o + i];
                        woo[((k * o + l) * o + i) * o + j] = s;
                    }
        }
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 1.0, woo, o2);

        /* W_vvvv[a,b,c,d] via BLAS-3 */
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2 * v, v, o, 1.0, e_vvvo, o, t1, v, 0.0, cc_tmp_v4, v);
#pragma omp parallel num_threads(nth) if (nth > 1 && (v2 * v2 >= 4096 || (!cisd && ov * ov >= 4096)))
        {
#pragma omp for collapse(2) schedule(static) nowait
            for (int64_t a = 0; a < v; a++) {
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++) {
                            double s = ERI(o + a, o + c, o + b, o + d);
                            if (!cisd)
                                s -= cc_tmp_v4[((a * v + c) * v + d) * v + b] + cc_tmp_v4[((b * v + d) * v + c) * v + a];
                            wvv[((a * v + b) * v + c) * v + d] = s;
                        }
            }
            if (!cisd) {
#pragma omp for collapse(2) schedule(static) nowait
                for (int64_t i = 0; i < o; i++) {
                    for (int64_t a = 0; a < v; a++) {
                        const int64_t row = (i * v + a) * ov;
                        for (int64_t l = 0; l < o; l++) {
                            const double tla = t1[l * v + a];
                            for (int64_t d = 0; d < v; d++) {
                                const double t_ilda = t2[((i * o + l) * v + d) * v + a];
                                const double t_ilad = t2[((i * o + l) * v + a) * v + d];
                                const double t3 = 0.5 * t_ilda + t1[i * v + d] * tla;
                                cc_a1[row + l * v + d] = t_ilad - t3;
                                cc_a2[row + l * v + d] = t_ilad;
                                cc_a3[row + l * v + d] = t3;
                            }
                        }
                    }
                }
            }
        }

        /* W_voov[a,k,i,c] and W_vovo[a,k,c,i] via BLAS-3 */
        if (!cisd) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a1, ov, e_ovov_j, ov, 0.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, cc_a2, ov, e_ovov_k, ov, 1.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, cc_a3, ov, e_ovov_k, ov, 0.0, cc_s2, ov);
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t c = 0; c < v; c++) {
                        double s1 = ERI(k, o + c, o + a, i);
                        double s2 = ERI(k, i, o + a, o + c);
                        if (!cisd) {
                            for (int64_t d = 0; d < v; d++) {
                                s1 += ERI(k, o + c, o + a, o + d) * t1[i * v + d];
                                s2 += ERI(k, o + d, o + a, o + c) * t1[i * v + d];
                            }
                            for (int64_t l = 0; l < o; l++) {
                                s1 -= ERI(k, o + c, l, i) * t1[l * v + a];
                                s2 -= ERI(l, o + c, k, i) * t1[l * v + a];
                            }
                            s1 += cc_s1[(i * v + a) * ov + k * v + c];
                            s2 += cc_s2[(i * v + a) * ov + k * v + c];
                        }
                        wvoov[((a * o + k) * o + i) * v + c] = s1;
                        wvovo[((a * o + k) * v + c) * o + i] = s2;
                    }
        }

        /* T1 RHS: t1new[i,a] * (eps_i - eps_a) */
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double r = 0.0;
                if (!cisd) {
                    for (int64_t c = 0; c < v; c++)
                        r += fvv[a * v + c] * t1[i * v + c];
                    for (int64_t k = 0; k < o; k++)
                        r -= foo[k * o + i] * t1[k * v + a];
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            r += fov[k * v + c] * (2.0 * t2[((k * o + i) * v + c) * v + a] - t2[((i * o + k) * v + c) * v + a] + t1[i * v + c] * t1[k * v + a]);
                }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        r += (2.0 * ERI(k, o + c, o + a, i) - ERI(k, i, o + a, o + c)) * t1[k * v + c];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++) {
                            const double e_kdac = ERI(k, o + d, o + a, o + c);
                            const double e_kcad = ERI(k, o + c, o + a, o + d);
                            const double tv = t2[((i * o + k) * v + c) * v + d] + (cisd ? 0.0 : t1[k * v + d] * t1[i * v + c]);
                            r += (2.0 * e_kdac - e_kcad) * tv;
                        }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++) {
                            const double e_lcki = ERI(l, o + c, k, i);
                            const double e_kcli = ERI(k, o + c, l, i);
                            const double tv = t2[((k * o + l) * v + a) * v + c] + (cisd ? 0.0 : t1[l * v + c] * t1[k * v + a]);
                            r -= (2.0 * e_lcki - e_kcli) * tv;
                        }
                r1[i * v + a] = r;
            }

        /* T2 RHS: t2new[i,j,a,b] * (eps_i + eps_j - eps_a - eps_b) */
        /* Woooo * tau + Wvvvv * tau via sgemm: tau is [o2 x v2], tau_t is [v2 x o2] */
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *vvtau = gdft_take((size_t)(v2 * o2) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0, wvv, v2, tau_t, o2, 0.0, vvtau, o2);
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            r2[((i * o + j) * v + a) * v + b] += vvtau[((a * v + b) * o + i) * o + j];
            gdft_arena_free(tmark);
        }
        /* W_voov/W_vovo * T2 contractions via 3 BLAS-3 sgemm(ov, ov, ov) calls */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t a = 0; a < v; a++) {
                const int64_t row = (i * v + a) * ov;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        const double va = wvoov[((a * o + k) * o + i) * v + c];
                        const double wa = wvovo[((a * o + k) * v + c) * o + i];
                        cc_a1[row + k * v + c] = 2.0 * va - wa;
                        cc_a2[row + k * v + c] = va;
                        cc_a3[row + k * v + c] = wa;
                    }
            }
        }
        {
            const gdft_mark wmark = gdft_arena_mark();
            double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
            for (int64_t k = 0; k < o; k++) {
                for (int64_t c = 0; c < v; c++) {
                    const int64_t row = (k * v + c) * ov;
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++) {
                            t_kcjb[row + j * v + b] = t2[((k * o + j) * v + c) * v + b];
                            t_kcbj[row + j * v + b] = t2[((k * o + j) * v + b) * v + c];
                        }
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a1, ov, t_kcjb, ov, 0.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, cc_a2, ov, t_kcbj, ov, 1.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a3, ov, t_kcbj, ov, 0.0, cc_s2, ov);
            gdft_arena_free(wmark);
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * v2 >= 4096)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double r = r2[((i * o + j) * v + a) * v + b] + ERI(i, o + a, j, o + b);
                        /* tmp2(a,b,i,c) * t1(j,c) + symm, and -tmp2(a,k,i,j)*t1(k,b) + symm */
                        for (int64_t c = 0; c < v; c++) {
                            double abic = ERI(o + a, o + c, i, o + b);
                            double bajc = ERI(o + b, o + c, j, o + a);
                            if (!cisd) {
                                for (int64_t k = 0; k < o; k++) {
                                    abic -= ERI(k, i, o + b, o + c) * t1[k * v + a];
                                    bajc -= ERI(k, j, o + a, o + c) * t1[k * v + b];
                                }
                                r += lvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[b * v + c] * t2[((j * o + i) * v + c) * v + a];
                            }
                            r += abic * t1[j * v + c] + bajc * t1[i * v + c];
                        }
                        for (int64_t k = 0; k < o; k++) {
                            double akij = ERI(k, i, o + a, j);
                            double bkji = ERI(k, j, o + b, i);
                            if (!cisd) {
                                for (int64_t c = 0; c < v; c++) {
                                    akij += ERI(k, o + c, o + a, i) * t1[j * v + c];
                                    bkji += ERI(k, o + c, o + b, j) * t1[i * v + c];
                                }
                                r -= loo[k * o + i] * t2[((k * o + j) * v + a) * v + b] + loo[k * o + j] * t2[((k * o + i) * v + b) * v + a];
                            }
                            r -= akij * t1[k * v + b] + bkji * t1[k * v + a];
                        }
                        r += cc_s1[(i * v + a) * ov + j * v + b] + cc_s1[(j * v + b) * ov + i * v + a]
                            - cc_s2[(i * v + b) * ov + j * v + a] - cc_s2[(j * v + a) * ov + i * v + b];
                        r2[((i * o + j) * v + a) * v + b] = r;
                    }
        }

        double max_r = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const double e_shift = cisd ? (double)ec : 0.0;
                const double d = (double)(w->eps[core + i] - w->eps[core + o + a]) + e_shift;
                const double t1n = r1[i * v + a] / d;
                const double diff = t1n - t1[i * v + a];
                r1[i * v + a] = diff;
                t1[i * v + a] = t1n;
                /* NaN-aware maximum: a NaN residual must poison max_r (fail loudly at the cap) rather than
                 * compare-false through a 0.0 maximum into false convergence below. */
                if (!(fabs(diff) <= max_r))
                    max_r = fabs(diff);
            }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const double d = (double)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]) + (cisd ? (double)ec : 0.0);
                        const double t2n = r2[idx] / d;
                        const double diff = t2n - t2[idx];
                        r2[idx] = diff;
                        t2[idx] = t2n;
                        if (!(fabs(diff) <= max_r))
                            max_r = fabs(diff);
                    }

        /* Fail fast on a hopeless iterate: a non-finite update norm means the Jacobi map has overflowed
         * (near-degenerate denominators under the MP2-guess start feed quadratic blow-up, DIIS then
         * extrapolates into inf and NaN poisons every later residual). float32 inf/NaN cannot recover
         * here (inf - inf is NaN, NaN comparisons are false), so the cap below would return the same -1
         * after burning the remaining iterations; exit now with the identical verdict. Healthy solves
         * never trigger this: the H2/HeH+ legs peak at max_r ~ 1e-1 and decrease monotonically. */
        if (!isfinite(max_r)) {
            free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }

        if (diis_cnt == CC_DIIS) {
            double *tx = d_x[0], *te = d_e[0];
            for (int s = 0; s < CC_DIIS - 1; s++)
                d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
            d_x[CC_DIIS - 1] = tx, d_e[CC_DIIS - 1] = te;
        } else {
            diis_cnt++;
        }
        const int slot = diis_cnt - 1;
        memcpy(d_x[slot], t1, (size_t)(o * v) * sizeof(double));
        memcpy(d_x[slot] + o * v, t2, (size_t)(o2 * v2) * sizeof(double));
        memcpy(d_e[slot], r1, (size_t)(o * v) * sizeof(double));
        memcpy(d_e[slot] + o * v, r2, (size_t)(o2 * v2) * sizeof(double));
        if (it >= 2 && max_r > 2.5 * prev_r) {
            diis_cnt = 1;
            memcpy(d_x[0], t1, (size_t)(o * v) * sizeof(double));
            memcpy(d_x[0] + o * v, t2, (size_t)(o2 * v2) * sizeof(double));
            memcpy(d_e[0], r1, (size_t)(o * v) * sizeof(double));
            memcpy(d_e[0] + o * v, r2, (size_t)(o2 * v2) * sizeof(double));
            for (int64_t k = 0; k < o * v; k++)
                t1[k] -= 0.5 * r1[k];
            for (int64_t k = 0; k < o2 * v2; k++)
                t2[k] -= 0.5 * r2[k];
        } else if (diis_cnt >= 2) {
            const gdft_mark dmark = gdft_arena_mark();
            double *tmp_x = gdft_take((size_t)namp * sizeof(double));
            cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
            memcpy(t1, tmp_x, (size_t)(o * v) * sizeof(double));
            memcpy(t2, tmp_x + o * v, (size_t)(o2 * v2) * sizeof(double));
            gdft_arena_free(dmark);
        }
        prev_r = max_r;

        ec = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double tt = t2[((i * o + j) * v + a) * v + b] + (linear ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                        ec += (double)((2.0 * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a)) * tt);
                    }
        /* Variational CISD solves (H - E0 - Ec)|Psi> = 0 directly; no norm2 renormalization. */
        if (max_r < tol) {
            conv = 1;
            break;
        }
    }
    if (!conv) {
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    if (triples) {
        const int64_t v3 = v2 * v;
        const gdft_mark tmark = gdft_arena_mark();
        double *w3 = gdft_take((size_t)v3 * sizeof(double)), *v3b = gdft_take((size_t)v3 * sizeof(double));
        double et = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i; j < o; j++) {
                for (int64_t k = j; k < o; k++) {
                    const double eijk = (double)(w->eps[core + i] + w->eps[core + j] + w->eps[core + k]);
                    const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5
                                                                                             : 1.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                double val = 0.0;
                                for (int64_t d = 0; d < v; d++) {
                                    val += t2[((i * o + j) * v + a) * v + d] * ERI(o + b, o + d, k, o + c);
                                    val += t2[((i * o + k) * v + a) * v + d] * ERI(o + c, o + d, j, o + b);
                                    val += t2[((j * o + i) * v + b) * v + d] * ERI(o + a, o + d, k, o + c);
                                    val += t2[((j * o + k) * v + b) * v + d] * ERI(o + c, o + d, i, o + a);
                                    val += t2[((k * o + i) * v + c) * v + d] * ERI(o + a, o + d, j, o + b);
                                    val += t2[((k * o + j) * v + c) * v + d] * ERI(o + b, o + d, i, o + a);
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    val -= t2[((i * o + m1) * v + a) * v + b] * ERI(m1, j, k, o + c);
                                    val -= t2[((i * o + m1) * v + a) * v + c] * ERI(m1, k, j, o + b);
                                    val -= t2[((j * o + m1) * v + b) * v + a] * ERI(m1, i, k, o + c);
                                    val -= t2[((j * o + m1) * v + b) * v + c] * ERI(m1, k, i, o + a);
                                    val -= t2[((k * o + m1) * v + c) * v + a] * ERI(m1, i, j, o + b);
                                    val -= t2[((k * o + m1) * v + c) * v + b] * ERI(m1, j, i, o + a);
                                }
                                w3[(a * v + b) * v + c] = val;
                                v3b[(a * v + b) * v + c] = val + t1[i * v + a] * ERI(j, o + b, k, o + c) + t1[j * v + b] * ERI(i, o + a, k, o + c) + t1[k * v + c] * ERI(i, o + a, j, o + b);
                            }
                    double sum_abc = 0.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const double wabc = w3[(a * v + b) * v + c], wbca = w3[(b * v + c) * v + a],
                                            wcab = w3[(c * v + a) * v + b], wacb = w3[(a * v + c) * v + b],
                                            wbac = w3[(b * v + a) * v + c], wcba = w3[(c * v + b) * v + a];
                                const double num = (4.0 * wabc + wbca + wcab - 2.0 * wacb - 2.0 * wbac - 2.0 * wcba) * v3b[(a * v + b) * v + c];
                                const double den = eijk - (double)(w->eps[core + o + a] + w->eps[core + o + b] + w->eps[core + o + c]);
                                sum_abc += (double)(num / den);
                            }
                    et += 2.0 * sym * sum_abc;
                }
            }
        }
        ec += et;
        gdft_arena_free(tmark);
    }

    /* no non-finite correlation energy leaves with st==0, from any leg or the (T) correction above */
    if (!isfinite(ec)) {
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    gdft_arena_free(pmark);
#undef ERI
    *e_corr = ec;
    if (out_t1)
        *out_t1 = t1;
    else
        free(t1);
    if (out_t2)
        *out_t2 = t2;
    else
        free(t2);
    if (out_eri)
        *out_eri = eri;
    else
        free(eri);
    free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
        free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
    for (int i = 0; i < CC_DIIS; i++)
        free(d_x[i]), free(d_e[i]);
    return 0;
}

int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr) {
    return gdft_posthf_cc(w, job, mol, triples ? 1 : 0, e_corr);
}

int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr) {
    /* CC/QCI/CI MaxCyc and Convergence override the defaults; non-positive keeps CC_MAXIT/CC_TOL */
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, NULL, NULL, NULL);
}
