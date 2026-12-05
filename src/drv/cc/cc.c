#include "gdft_boys.h"
#include "gdft_scratch.h"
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

static int cc_df_solve(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv, const double *eps_o, const double *eps_v,
    int kind, int maxit_cap, double tol, int64_t thc_rank, const double *thc_xv, const double *thc_z,
    double *e_corr, double **out_t1, double **out_t2) {
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int use_thc = (thc_rank > 0 && thc_xv != NULL && thc_z != NULL);
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, namp = ov + o2 * v2;

    const gdft_mark amark = gdft_arena_mark();
    double *b_vv_a = use_thc ? NULL : gdft_take((size_t)(v * nfit * v) * sizeof(double));
    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_oovv_c = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_vvvo = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_vvvo_t = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *cc_x_ijak = gdft_take((size_t)(o2 * v * o) * sizeof(double));
    double *cc_y_ijab = gdft_take((size_t)(o2 * v2) * sizeof(double));

    double *t1 = calloc((size_t)ov, sizeof(double));
    double *t2 = calloc((size_t)(o2 * v2), sizeof(double));
    double *r1 = calloc((size_t)ov, sizeof(double));
    double *r2 = calloc((size_t)(o2 * v2), sizeof(double));
    double *tau = malloc((size_t)(o2 * v2) * sizeof(double));
    double *foo = malloc((size_t)o2 * sizeof(double)), *fvv = malloc((size_t)v2 * sizeof(double));
    double *loo = malloc((size_t)o2 * sizeof(double)), *lvv = malloc((size_t)v2 * sizeof(double));
    double *fov = malloc((size_t)ov * sizeof(double));
    double *woo = malloc((size_t)(o2 * o2) * sizeof(double));
    double *wvoov = malloc((size_t)(v * o * o * v) * sizeof(double));
    double *wvovo = malloc((size_t)(v * o * v * o) * sizeof(double));
    double *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
    int alloc_bad = (!use_thc && !b_vv_a) || !e_oooo || !e_ooov || !e_ovov || !e_oovv_c
        || !e_vvvo || !e_vvvo_t || !e_oovv_cd || !e_ovov_k || !cc_a1 || !cc_a2 || !cc_a3 || !cc_s1 || !cc_s2
        || !cc_tmp_o4 || !cc_x_ijak || !cc_y_ijab || !t1 || !t2 || !r1 || !r2 || !tau || !foo || !fvv
        || !loo || !lvv || !fov || !woo || !wvoov || !wvovo;
    for (int i = 0; i < CC_DIIS; i++) {
        d_x[i] = malloc((size_t)namp * sizeof(double));
        d_e[i] = malloc((size_t)namp * sizeof(double));
        if (!d_x[i] || !d_e[i])
            alloc_bad = 1;
    }
    if (alloc_bad) {
        gdft_arena_free(amark);
        free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    if (!use_thc) {
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nfit >= 16)
        for (int64_t p = 0; p < nfit; p++) {
            const double *vv_p = b_vv + p * v2;
            for (int64_t a = 0; a < v; a++)
                memcpy(b_vv_a + (a * nfit + p) * v, vv_p + a * v, (size_t)v * sizeof(double));
        }
    }

    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
    {
        const gdft_mark vmark = gdft_arena_mark();
        double *vvov_raw = gdft_take((size_t)(v2 * ov) * sizeof(double));
        if (!vvov_raw) {
            gdft_arena_free(amark);
            free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, ov, nfit, 1.0, b_vv, v2, b_ov, ov, 0.0, vvov_raw, ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && v2 * ov >= 4096)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t c = 0; c < v; c++) {
                const double *src = vvov_raw + (a * v + c) * ov;
                for (int64_t k = 0; k < o; k++) {
                    for (int64_t d = 0; d < v; d++) {
                        const double val = src[k * v + d];
                        e_vvvo[((a * v + c) * v + d) * o + k] = val;
                        e_vvvo_t[(c * v + d) * (v * o) + a * o + k] = val;
                    }
                }
            }
        }
        gdft_arena_free(vmark);
    }

#define OOOO(k, i, l, j) e_oooo[((k) * o + (i)) * o2 + (l) * o + (j)]
#define OOOV(l, c, k, i) e_ooov[((k) * o + (i)) * ov + (l) * v + (c)]
#define OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define OOVV(k, i, a, c) e_oovv_c[((k) * o + (i)) * v2 + (a) * v + (c)]
#define VVVO(a, c, k, d) e_vvvo[(((a) * v + (c)) * v + (d)) * o + (k)]

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double den = eps_o[i] + eps_o[j] - eps_v[a] - eps_v[b];
                    t2[((i * o + j) * v + a) * v + b] = OVOV(i, a, j, b) / den;
                }

    int diis_cnt = 0;
    double prev_r = 1e9;
    double ec = 0.0;
    int conv = (kind == 5 || kind == 6 || kind == 7);
    const int maxit = (kind == 5) ? 2 : (kind == 6 || kind == 7) ? 3
                                                                 : maxit_cap;
    const int linear = (kind >= 2);
    const int cisd = (kind == 4);
    if (cisd) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        ec += (2.0 * OVOV(i, a, j, b) - OVOV(i, b, j, a)) * t2[((i * o + j) * v + a) * v + b];
    }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * v2 >= 4096)
    for (int64_t k = 0; k < o; k++) {
        for (int64_t l = 0; l < o; l++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    const double val = OVOV(k, c, l, d);
                    e_oovv_cd[(k * o + l) * v2 + c * v + d] = val;
                    e_ovov_k[(k * v + d) * ov + l * v + c] = val;
                }
    }

    for (int it = 0; it < maxit; it++) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        tau[idx] = t2[idx] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                    }

        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++) {
                double s = 0.0;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s += (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * t1[l * v + d];
                fov[k * v + c] = s;
            }
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++) {
                double s = 0.0;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++)
                            s += (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * tau[((i * o + l) * v + c) * v + d];
                foo[k * o + i] = s;
                double sl = s;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        sl += (2.0 * OOOV(l, c, k, i) - OOOV(k, c, l, i)) * t1[l * v + c];
                loo[k * o + i] = sl;
                if (!linear)
                    for (int64_t c = 0; c < v; c++)
                        foo[k * o + i] += fov[k * v + c] * t1[i * v + c];
            }
        for (int64_t a = 0; a < v; a++)
            for (int64_t c = 0; c < v; c++) {
                double s = 0.0;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++)
                            s -= (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * tau[((k * o + l) * v + a) * v + d];
                fvv[a * v + c] = s;
                double sl = s;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t d = 0; d < v; d++)
                        sl += (2.0 * VVVO(a, c, k, d) - VVVO(a, d, k, c)) * t1[k * v + d];
                lvv[a * v + c] = sl;
                if (!linear)
                    for (int64_t k = 0; k < o; k++)
                        fvv[a * v + c] -= fov[k * v + c] * t1[k * v + a];
            }

        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, cc_tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * o2 >= 4096)
        for (int64_t k = 0; k < o; k++) {
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++) {
                        double s = OOOO(k, i, l, j);
                        if (!cisd)
                            s += cc_tmp_o4[((k * o + i) * o + l) * o + j] + cc_tmp_o4[((l * o + j) * o + k) * o + i];
                        woo[((k * o + l) * o + i) * o + j] = s;
                    }
        }
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 1.0, woo, o2);

        if (!cisd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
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
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a1, ov, e_ovov, ov, 0.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, cc_a2, ov, e_ovov_k, ov, 1.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, cc_a3, ov, e_ovov_k, ov, 0.0, cc_s2, ov);
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t c = 0; c < v; c++) {
                        double s1 = OVOV(k, c, i, a);
                        double s2 = OOVV(k, i, a, c);
                        if (!cisd) {
                            for (int64_t d = 0; d < v; d++) {
                                s1 += VVVO(a, d, k, c) * t1[i * v + d];
                                s2 += VVVO(a, c, k, d) * t1[i * v + d];
                            }
                            for (int64_t l = 0; l < o; l++) {
                                s1 -= OOOV(k, c, l, i) * t1[l * v + a];
                                s2 -= OOOV(l, c, k, i) * t1[l * v + a];
                            }
                            s1 += cc_s1[(i * v + a) * ov + k * v + c];
                            s2 += cc_s2[(i * v + a) * ov + k * v + c];
                        }
                        wvoov[((a * o + k) * o + i) * v + c] = s1;
                        wvovo[((a * o + k) * v + c) * o + i] = s2;
                    }
        }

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
                        r += (2.0 * OVOV(k, c, i, a) - OOVV(k, i, a, c)) * t1[k * v + c];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++) {
                            const double e_kdac = VVVO(a, c, k, d);
                            const double e_kcad = VVVO(a, d, k, c);
                            const double tv = t2[((i * o + k) * v + c) * v + d] + (cisd ? 0.0 : t1[k * v + d] * t1[i * v + c]);
                            r += (2.0 * e_kdac - e_kcad) * tv;
                        }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++) {
                            const double e_lcki = OOOV(l, c, k, i);
                            const double e_kcli = OOOV(k, c, l, i);
                            const double tv = t2[((k * o + l) * v + a) * v + c] + (cisd ? 0.0 : t1[l * v + c] * t1[k * v + a]);
                            r -= (2.0 * e_lcki - e_kcli) * tv;
                        }
                r1[i * v + a] = r;
            }

        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);

        if (use_thc) {
            /* O(N^4) THC particle-particle ladder: X_v * (Z o (X_v^T * tau_ij * X_v)) * X_v^T */
            const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
            const int64_t npair = o * (o + 1) / 2;
            if (bl->set_threads && nth > 1 && npair >= 4)
                bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && npair >= 4)
            {
                double *tmp1 = gdft_scr(0, (size_t)(v * thc_rank) * sizeof(double));
                double *t_thc = gdft_scr(1, (size_t)(thc_rank * thc_rank) * sizeof(double));
                double *ppl = gdft_scr(2, (size_t)v2 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < npair; p++) {
                    int64_t i = 0, j = 0, acc = p;
                    while (acc >= o - i) {
                        acc -= (o - i);
                        i++;
                    }
                    j = i + acc;
                    const double *tij = tau + (i * o + j) * v2;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, thc_rank, v, 1.0, tij, v, thc_xv, thc_rank, 0.0, tmp1, thc_rank);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, thc_rank, thc_rank, v, 1.0, thc_xv, thc_rank, tmp1, thc_rank, 0.0, t_thc, thc_rank);
                    const int64_t rr = thc_rank * thc_rank;
                    for (int64_t k = 0; k < rr; k++)
                        t_thc[k] *= thc_z[k];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, thc_rank, thc_rank, 1.0, thc_xv, thc_rank, t_thc, thc_rank, 0.0, tmp1, thc_rank);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, thc_rank, 1.0, tmp1, thc_rank, thc_xv, thc_rank, 0.0, ppl, v);
                    double *rij = r2 + (i * o + j) * v2;
                    for (int64_t ab = 0; ab < v2; ab++)
                        rij[ab] += ppl[ab];
                    if (i != j) {
                        double *rji = r2 + (j * o + i) * v2;
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                rji[b * v + a] += ppl[a * v + b];
                    }
                }
            }
            if (bl->set_threads && nth > 1 && npair >= 4)
                bl->set_threads(saved_bl);
        } else {
            /* Direct DF particle-particle ladder: zero v^4 allocation */
            const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth > 1 && v >= 8)
                bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && v >= 8)
            {
                double *vab = gdft_scr(0, (size_t)v2 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                for (int64_t a = 0; a < v; a++) {
                    const double *ba = b_vv_a + a * nfit * v;
                    for (int64_t b = a; b < v; b++) {
                        const double *bb = b_vv_a + b * nfit * v;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, ba, v, bb, v, 0.0, vab, v);
                        for (int64_t i = 0; i < o; i++) {
                            for (int64_t j = 0; j < o; j++) {
                                const double *restrict tij = tau + (i * o + j) * v2;
                                double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                                for (int64_t cd = 0; cd < v2; cd++)
                                    acc += tij[cd] * vab[cd];
                                r2[((i * o + j) * v + a) * v + b] += acc;
                                if (a != b)
                                    r2[((j * o + i) * v + b) * v + a] += acc;
                            }
                        }
                    }
                }
            }
            if (bl->set_threads && nth > 1 && v >= 8)
                bl->set_threads(saved_bl);
        }

        if (!cisd) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, v * o, v2, 1.0, tau, v2, e_vvvo_t, v * o, 0.0, cc_x_ijak, v * o);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, cc_x_ijak, o, t1, v, 0.0, cc_y_ijab, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * v2 >= 4096)
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            r2[((i * o + j) * v + a) * v + b] -= cc_y_ijab[((i * o + j) * v + a) * v + b]
                                + cc_y_ijab[((j * o + i) * v + b) * v + a];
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
                        double r = r2[((i * o + j) * v + a) * v + b] + OVOV(i, a, j, b);
                        for (int64_t c = 0; c < v; c++) {
                            double abic = VVVO(a, c, i, b);
                            double bajc = VVVO(b, c, j, a);
                            if (!cisd) {
                                for (int64_t k = 0; k < o; k++) {
                                    abic -= OOVV(k, i, b, c) * t1[k * v + a];
                                    bajc -= OOVV(k, j, a, c) * t1[k * v + b];
                                }
                                r += lvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[b * v + c] * t2[((j * o + i) * v + c) * v + a];
                            }
                            r += abic * t1[j * v + c] + bajc * t1[i * v + c];
                        }
                        for (int64_t k = 0; k < o; k++) {
                            double akij = OOOV(j, a, k, i);
                            double bkji = OOOV(i, b, k, j);
                            if (!cisd) {
                                for (int64_t c = 0; c < v; c++) {
                                    akij += OVOV(k, c, i, a) * t1[j * v + c];
                                    bkji += OVOV(k, c, j, b) * t1[i * v + c];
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
                const double e_shift = cisd ? ec : 0.0;
                const double d = (eps_o[i] - eps_v[a]) + e_shift;
                const double t1n = r1[i * v + a] / d;
                const double diff = t1n - t1[i * v + a];
                r1[i * v + a] = diff;
                t1[i * v + a] = t1n;
                if (!(fabs(diff) <= max_r))
                    max_r = fabs(diff);
            }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const double d = (eps_o[i] + eps_o[j] - eps_v[a] - eps_v[b]) + (cisd ? ec : 0.0);
                        const double t2n = r2[idx] / d;
                        const double diff = t2n - t2[idx];
                        r2[idx] = diff;
                        t2[idx] = t2n;
                        if (!(fabs(diff) <= max_r))
                            max_r = fabs(diff);
                    }

        if (!isfinite(max_r)) {
            gdft_arena_free(amark);
            free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }
        if (it > 0 && max_r > 2.0 * prev_r)
            diis_cnt = 0;
        if (diis_cnt < CC_DIIS) {
            memcpy(d_x[diis_cnt], t1, (size_t)ov * sizeof(double));
            memcpy(d_x[diis_cnt] + ov, t2, (size_t)(o2 * v2) * sizeof(double));
            memcpy(d_e[diis_cnt], r1, (size_t)ov * sizeof(double));
            memcpy(d_e[diis_cnt] + ov, r2, (size_t)(o2 * v2) * sizeof(double));
            diis_cnt++;
        } else {
            double *sx = d_x[0], *se = d_e[0];
            for (int i = 0; i < CC_DIIS - 1; i++)
                d_x[i] = d_x[i + 1], d_e[i] = d_e[i + 1];
            d_x[CC_DIIS - 1] = sx, d_e[CC_DIIS - 1] = se;
            memcpy(sx, t1, (size_t)ov * sizeof(double));
            memcpy(sx + ov, t2, (size_t)(o2 * v2) * sizeof(double));
            memcpy(se, r1, (size_t)ov * sizeof(double));
            memcpy(se + ov, r2, (size_t)(o2 * v2) * sizeof(double));
        }
        if (diis_cnt >= 2) {
            const gdft_mark dmark = gdft_arena_mark();
            double *tmp_x = gdft_take((size_t)namp * sizeof(double));
            cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
            memcpy(t1, tmp_x, (size_t)ov * sizeof(double));
            memcpy(t2, tmp_x + ov, (size_t)(o2 * v2) * sizeof(double));
            gdft_arena_free(dmark);
        }
        ec = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double ta = t2[((i * o + j) * v + a) * v + b] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                        ec += (2.0 * OVOV(i, a, j, b) - OVOV(i, b, j, a)) * ta;
                    }
        prev_r = max_r;
        if (max_r < tol) {
            conv = 1;
            break;
        }
    }

    if (!conv) {
        gdft_arena_free(amark);
        free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    if (triples) {
        const gdft_mark tmark = gdft_arena_mark();
        const int64_t v3 = v2 * v;
        const int64_t ntrip = o * (o + 1) * (o + 2) / 6;
        double *ek_dbc = gdft_take((size_t)(o * v3) * sizeof(double));
        int64_t *trip_ijk = gdft_take((size_t)(3 * ntrip) * sizeof(int64_t));
        if (!ek_dbc || !trip_ijk) {
            gdft_arena_free(amark);
            free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }
        int64_t ti = 0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++)
                for (int64_t k = j; k < o; k++) {
                    trip_ijk[3 * ti + 0] = i;
                    trip_ijk[3 * ti + 1] = j;
                    trip_ijk[3 * ti + 2] = k;
                    ti++;
                }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && o * v3 >= 4096)
        for (int64_t k = 0; k < o; k++) {
            double *dst = ek_dbc + k * v3;
            for (int64_t d = 0; d < v; d++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++)
                        dst[(d * v + b) * v + c] = VVVO(b, d, k, c);
        }
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth > 1 && ntrip >= 2)
            bl->set_threads(1);
        double et = 0.0;
#pragma omp parallel num_threads(nth) reduction(+ : et) if (nth > 1 && ntrip >= 2)
        {
            double *w3 = gdft_scr(0, (size_t)v3 * sizeof(double));
            double *v3b = gdft_scr(1, (size_t)v3 * sizeof(double));
            double *tmp_abc = gdft_scr(2, (size_t)v3 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < ntrip; idx++) {
                const int64_t i = trip_ijk[3 * idx + 0];
                const int64_t j = trip_ijk[3 * idx + 1];
                const int64_t k = trip_ijk[3 * idx + 2];
                const double eijk = eps_o[i] + eps_o[j] + eps_o[k];
                const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5 : 1.0;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + j) * v2, v, ek_dbc + k * v3, v2, 0.0, w3, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + k) * v2, v, ek_dbc + j * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(a * v + c) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + i) * v2, v, ek_dbc + k * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(b * v + a) * v + c];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + k) * v2, v, ek_dbc + i * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(b * v + c) * v + a];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + i) * v2, v, ek_dbc + j * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(c * v + a) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + j) * v2, v, ek_dbc + i * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(c * v + b) * v + a];
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++) {
                            double val = w3[(a * v + b) * v + c];
                            for (int64_t m1 = 0; m1 < o; m1++) {
                                val -= t2[((i * o + m1) * v + a) * v + b] * OOOV(k, c, m1, j);
                                val -= t2[((i * o + m1) * v + a) * v + c] * OOOV(j, b, m1, k);
                                val -= t2[((j * o + m1) * v + b) * v + a] * OOOV(k, c, m1, i);
                                val -= t2[((j * o + m1) * v + b) * v + c] * OOOV(i, a, m1, k);
                                val -= t2[((k * o + m1) * v + c) * v + a] * OOOV(j, b, m1, i);
                                val -= t2[((k * o + m1) * v + c) * v + b] * OOOV(i, a, m1, j);
                            }
                            w3[(a * v + b) * v + c] = val;
                            v3b[(a * v + b) * v + c] = val + t1[i * v + a] * OVOV(j, b, k, c)
                                + t1[j * v + b] * OVOV(i, a, k, c) + t1[k * v + c] * OVOV(i, a, j, b);
                        }
                double sum_abc = 0.0;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++) {
                            const double wabc = w3[(a * v + b) * v + c], wbca = w3[(b * v + c) * v + a],
                                         wcab = w3[(c * v + a) * v + b], wacb = w3[(a * v + c) * v + b],
                                         wbac = w3[(b * v + a) * v + c], wcba = w3[(c * v + b) * v + a];
                            const double num = (4.0 * wabc + wbca + wcab - 2.0 * wacb - 2.0 * wbac - 2.0 * wcba) * v3b[(a * v + b) * v + c];
                            const double den = eijk - (eps_v[a] + eps_v[b] + eps_v[c]);
                            sum_abc += num / den;
                        }
                et += 2.0 * sym * sum_abc;
            }
        }
        if (bl->set_threads && nth > 1 && ntrip >= 2)
            bl->set_threads(saved_bl);
        ec += et;
        gdft_arena_free(tmark);
    }

#undef OOOO
#undef OOOV
#undef OVOV
#undef OOVV
#undef VVVO

    gdft_arena_free(amark);
    if (!isfinite(ec)) {
        free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    *e_corr = ec;
    if (out_t1)
        *out_t1 = t1;
    else
        free(t1);
    if (out_t2)
        *out_t2 = t2;
    else
        free(t2);
    free(r1), free(r2), free(tau), free(foo), free(fvv),
        free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
    for (int i = 0; i < CC_DIIS; i++)
        free(d_x[i]), free(d_e[i]);
    return 0;
}

static void cc_slice_bpq(int nth, int64_t nfit, int64_t o, int64_t v, const double *bpq,
    double *b_oo, double *b_ov, double *b_vv) {
    const int64_t m = o + v, m2 = m * m, o2 = o * o, ov = o * v, v2 = v * v;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nfit >= 16)
    for (int64_t p = 0; p < nfit; p++) {
        const double *bp = bpq + p * m2;
        double *oo_p = b_oo + p * o2;
        double *ov_p = b_ov + p * ov;
        double *vv_p = b_vv + p * v2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(oo_p + i * o, bp + i * m, (size_t)o * sizeof(double));
            memcpy(ov_p + i * v, bp + i * m + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(vv_p + a * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
    }
}

int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    double tol, double *e_corr, double **out_t1, double **out_t2, double **out_eri) {
    if (!w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    if (out_eri && m > 128)
        return -1;
    if (m > 512)
        return -1;

    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark amark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(amark);
        return -1;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo, b_ov, b_vv);

    const int st = cc_df_solve(bl, nth, o, v, nfit, b_oo, b_ov, b_vv, w->eps + core, w->eps + core + o,
        kind, maxit_cap, tol, 0, NULL, NULL, e_corr, out_t1, out_t2);
    if (st != 0) {
        gdft_arena_free(amark);
        return st;
    }

    if (out_eri) {
        const int64_t m4 = m2 * m2;
        double *eri_out = malloc((size_t)m4 * sizeof(double));
        if (!eri_out) {
            if (out_t1 && *out_t1) {
                free(*out_t1);
                *out_t1 = NULL;
            }
            if (out_t2 && *out_t2) {
                free(*out_t2);
                *out_t2 = NULL;
            }
            gdft_arena_free(amark);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m2, nfit, 1.0, bpq, m2, bpq, m2, 0.0, eri_out, m2);
        *out_eri = eri_out;
    }

    gdft_arena_free(amark);
    return 0;
}

/* Compute MP2 energy and optional virtual-virtual 1-RDM directly from 3-index b_ov (zero O(N^4) ERI tensor) */
static double cc_mp2_dvv_from_bov(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_ov, const double *eps_o, const double *eps_v, double *d_vv_out) {
    const int64_t v2 = v * v, ov = o * v;
    const gdft_mark mark = gdft_arena_mark();
    double *b_ov_i = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    if (!b_ov_i) {
        gdft_arena_free(mark);
        return NAN;
    }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nfit >= 16)
    for (int64_t p = 0; p < nfit; p++) {
        const double *src = b_ov + p * ov;
        for (int64_t i = 0; i < o; i++)
            memcpy(b_ov_i + (i * nfit + p) * v, src + i * v, (size_t)v * sizeof(double));
    }
    if (d_vv_out)
        memset(d_vv_out, 0, (size_t)v2 * sizeof(double));

    double e_mp2 = 0.0;
    const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
    const int64_t npair = o * (o + 1) / 2;
    if (bl->set_threads && nth > 1 && npair >= 4)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(+ : e_mp2) if (nth > 1 && npair >= 4)
    {
        double *kij = gdft_scr(0, (size_t)v2 * sizeof(double));
        double *tij = gdft_scr(1, (size_t)v2 * sizeof(double));
        double *ttij = gdft_scr(2, (size_t)v2 * sizeof(double));
        double *d_loc = d_vv_out ? gdft_scr(3, (size_t)v2 * sizeof(double)) : NULL;
        if (d_loc)
            memset(d_loc, 0, (size_t)v2 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t p = 0; p < npair; p++) {
            int64_t i = 0, j = 0, acc = p;
            while (acc >= o - i) {
                acc -= (o - i);
                i++;
            }
            j = i + acc;
            const double wgt = (i == j) ? 1.0 : 2.0;
            const double eij = eps_o[i] + eps_o[j];
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, b_ov_i + i * nfit * v, v,
                b_ov_i + j * nfit * v, v, 0.0, kij, v);
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = kij[a * v + b] / (eija - eps_v[b]);
            }
            double ep = 0.0;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double tt = 2.0 * tij[a * v + b] - tij[b * v + a];
                    ttij[a * v + b] = tt;
                    ep += tt * kij[a * v + b];
                }
            e_mp2 += wgt * ep;
            if (d_loc) {
                /* D_ab += 2 * sum_{c} (ttij[a,c] * tij[b,c] + (i != j ? ttij[c,a] * tij[c,b] : 0)) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 2.0, ttij, v, tij, v, 1.0, d_loc, v);
                if (i != j)
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 2.0, ttij, v, tij, v, 1.0, d_loc, v);
            }
        }
        if (d_loc) {
#pragma omp critical
            {
                for (int64_t ab = 0; ab < v2; ab++)
                    d_vv_out[ab] += d_loc[ab];
            }
        }
    }
    if (bl->set_threads && nth > 1 && npair >= 4)
        bl->set_threads(saved_bl);
    if (d_vv_out) {
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = a + 1; b < v; b++) {
                const double sym = 0.5 * (d_vv_out[a * v + b] + d_vv_out[b * v + a]);
                d_vv_out[a * v + b] = d_vv_out[b * v + a] = sym;
            }
    }
    gdft_arena_free(mark);
    return e_mp2;
}

/* Semicanonicalize a virtual subspace U_keep(v, nk) with diagonal virtual Fock eps_v -> V_out(v, nk), eps_out(nk) */
static int cc_semicanon_virt(const gdft_blas *bl, int64_t v, int64_t nk, const double *u_keep,
    const double *eps_v, double *v_out, double *eps_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *eu = gdft_take((size_t)(v * nk) * sizeof(double));
    double *fsub = gdft_take((size_t)(nk * nk) * sizeof(double));
    if (!eu || !fsub) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t a = 0; a < v; a++) {
        const double ea = eps_v[a];
        for (int64_t p = 0; p < nk; p++)
            eu[a * nk + p] = ea * u_keep[a * nk + p];
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nk, nk, v, 1.0, u_keep, nk, eu, nk, 0.0, fsub, nk);
    for (int64_t p = 0; p < nk; p++)
        for (int64_t q = p + 1; q < nk; q++) {
            const double sym = 0.5 * (fsub[p * nk + q] + fsub[q * nk + p]);
            fsub[p * nk + q] = fsub[q * nk + p] = sym;
        }
    if (gdft_eigh(bl, nk, fsub, eps_out) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* gdft_eigh stores eigenvectors as rows of fsub, so V = U_keep * fsub^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, nk, nk, 1.0, u_keep, nk, fsub, nk, 0.0, v_out, nk);
    gdft_arena_free(mark);
    return 0;
}

int gdft_cc_fno_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double tau_fno,
    double *e_corr, int64_t *v_kept_out) {
    if (!w || !job || !mol || !e_corr || !w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0) {
        if (v_kept_out)
            *v_kept_out = v > 0 ? v : 0;
        *e_corr = 0.0;
        return 0;
    }
    if (tau_fno <= 0.0) {
        if (v_kept_out)
            *v_kept_out = v;
        return gdft_cc_run(w, job, mol, triples, e_corr);
    }
    if (m > 512)
        return -1;

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;
    const double *eps_o = w->eps + core;
    const double *eps_v = w->eps + core + o;

    const gdft_mark amark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *d_vv = gdft_take((size_t)v2 * sizeof(double));
    double *occ_v = gdft_take((size_t)v * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv || !d_vv || !occ_v) {
        gdft_arena_free(amark);
        return -1;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo, b_ov, b_vv);

    const double e_mp2_full = cc_mp2_dvv_from_bov(bl, nth, o, v, nfit, b_ov, eps_o, eps_v, d_vv);
    if (!isfinite(e_mp2_full) || gdft_eigh(bl, v, d_vv, occ_v) != 0) {
        gdft_arena_free(amark);
        return -1;
    }

    int64_t v_kept = 0;
    for (int64_t k = 0; k < v; k++)
        if (occ_v[k] >= tau_fno)
            v_kept++;
    if (v_kept < 1)
        v_kept = 1;
    if (v_kept_out)
        *v_kept_out = v_kept;

    if (v_kept == v) {
        const int st = cc_df_solve(bl, nth, o, v, nfit, b_oo, b_ov, b_vv, eps_o, eps_v,
            triples ? 1 : 0, maxit, tol, 0, NULL, NULL, e_corr, NULL, NULL);
        gdft_arena_free(amark);
        return st;
    }

    const int64_t vk2 = v_kept * v_kept, ovk = o * v_kept;
    double *u_keep = gdft_take((size_t)(v * v_kept) * sizeof(double));
    double *v_trafo = gdft_take((size_t)(v * v_kept) * sizeof(double));
    double *eps_vf = gdft_take((size_t)v_kept * sizeof(double));
    double *b_ov_f = gdft_take((size_t)(nfit * ovk) * sizeof(double));
    double *b_vv_f = gdft_take((size_t)(nfit * vk2) * sizeof(double));
    if (!u_keep || !v_trafo || !eps_vf || !b_ov_f || !b_vv_f) {
        gdft_arena_free(amark);
        return -1;
    }

    /* Copy top v_kept eigenvectors (stored as rows of d_vv in ascending eigenvalue order) into columns of u_keep */
    const int64_t k0 = v - v_kept;
    for (int64_t c = 0; c < v_kept; c++) {
        const double *eig = d_vv + (k0 + c) * v;
        for (int64_t a = 0; a < v; a++)
            u_keep[a * v_kept + c] = eig[a];
    }

    if (cc_semicanon_virt(bl, v, v_kept, u_keep, eps_v, v_trafo, eps_vf) != 0) {
        gdft_arena_free(amark);
        return -1;
    }

    /* Transform b_ov(nfit * o, v) -> b_ov_f(nfit * o, v_kept) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * o, v_kept, v, 1.0, b_ov, v, v_trafo, v_kept, 0.0, b_ov_f, v_kept);

    /* Transform b_vv(nfit, v, v) -> b_vv_f(nfit, v_kept, v_kept) */
    const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nth > 1 && nfit >= 16)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 16)
    {
        double *tmp = gdft_scr(0, (size_t)(v * v_kept) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v_kept, v, 1.0, b_vv + p * v2, v, v_trafo, v_kept, 0.0, tmp, v_kept);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v_kept, v_kept, v, 1.0, v_trafo, v_kept, tmp, v_kept, 0.0, b_vv_f + p * vk2, v_kept);
        }
    }
    if (bl->set_threads && nth > 1 && nfit >= 16)
        bl->set_threads(saved_bl);

    const double e_mp2_fno = cc_mp2_dvv_from_bov(bl, nth, o, v_kept, nfit, b_ov_f, eps_o, eps_vf, NULL);
    double e_cc_fno = 0.0;
    const int st = cc_df_solve(bl, nth, o, v_kept, nfit, b_oo, b_ov_f, b_vv_f, eps_o, eps_vf,
        triples ? 1 : 0, maxit, tol, 0, NULL, NULL, &e_cc_fno, NULL, NULL);
    gdft_arena_free(amark);
    if (st != 0 || !isfinite(e_mp2_fno))
        return -1;
    *e_corr = e_cc_fno + (e_mp2_full - e_mp2_fno);
    return 0;
}

int gdft_cc_isdf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, int64_t thc_rank,
    double qrcp_tol, double *e_corr, int64_t *n_thc_out) {
    if (!w || !job || !mol || !e_corr || !w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0) {
        if (n_thc_out)
            *n_thc_out = 0;
        *e_corr = 0.0;
        return 0;
    }
    if (m > 512)
        return -1;

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const double qtol = qrcp_tol > 0.0 ? qrcp_tol : 1e-10;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;

    gdft_grid grid = { 0 };
    gdft_grid_init_lvl(&grid, mol, 1, 0, nth);
    const int64_t npt = grid.npt;
    if (npt <= 0) {
        gdft_grid_free(&grid);
        return -1;
    }

    int64_t max_rank = thc_rank > 0 ? thc_rank : 16 * v;
    const int64_t sym_pair_cap = v * (v + 1) / 2;
    if (max_rank > sym_pair_cap)
        max_rank = sym_pair_cap;
    if (max_rank > npt)
        max_rank = npt;
    if (max_rank < 1)
        max_rank = 1;

    const gdft_mark amark = gdft_arena_mark();
    int64_t *all_sh = gdft_take((size_t)mol->nbas * sizeof(int64_t));
    double *ao = gdft_take((size_t)(n * npt) * sizeof(double));
    double *c_act = gdft_take((size_t)(n * m) * sizeof(double));
    double *phi = gdft_take((size_t)(m * npt) * sizeof(double));
    double *phi_w = gdft_take((size_t)(m * npt) * sizeof(double));
    double *diag = gdft_take((size_t)npt * sizeof(double));
    double *svec = gdft_take((size_t)npt * sizeof(double));
    double *chol = gdft_take((size_t)(max_rank * npt) * sizeof(double));
    int64_t *pivs = gdft_take((size_t)max_rank * sizeof(int64_t));
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!all_sh || !ao || !c_act || !phi || !phi_w || !diag || !svec || !chol || !pivs
        || !bpq || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(amark);
        gdft_grid_free(&grid);
        return -1;
    }

    for (int64_t sh = 0; sh < mol->nbas; sh++)
        all_sh[sh] = sh;
    if (gdft_xc_bas_eval(&mol->xc_basis, grid.pts, npt, 64, 0, all_sh, mol->nbas, n, nth, ao) != 0) {
        gdft_arena_free(amark);
        gdft_grid_free(&grid);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_act + mu * m, w->C_f + mu * nmo + core, (size_t)m * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, npt, n, 1.0, c_act, m, ao, npt, 0.0, phi, npt);

    /* Normalized virtual orbital rows for scale-balanced pivoted QRCP on pair products phi_a(r) * phi_b(r) */
    const double *phi_v = phi + o * npt;
    for (int64_t a = 0; a < v; a++) {
        const double *src = phi_v + a * npt;
        double *dst = phi_w + a * npt;
        double max_a = 0.0;
        for (int64_t g = 0; g < npt; g++) {
            const double av = fabs(src[g]);
            if (av > max_a)
                max_a = av;
        }
        const double inv = max_a > 1e-15 ? 1.0 / max_a : 1.0;
        for (int64_t g = 0; g < npt; g++)
            dst[g] = src[g] * inv;
    }
    for (int64_t g = 0; g < npt; g++) {
        double norm2 = 0.0;
        for (int64_t a = 0; a < v; a++) {
            const double val = phi_w[a * npt + g];
            norm2 += val * val;
        }
        diag[g] = norm2 * norm2;
    }

    /* Exact pivoted Cholesky on G = (Phi_v^T Phi_v)^o2 (identical to column-pivoted QR on virtual pair products) */
    int64_t n_thc = 0;
    double d0 = 0.0;
    for (int64_t k = 0; k < max_rank; k++) {
        int64_t piv = 0;
        double dmax = -1.0;
        for (int64_t g = 0; g < npt; g++)
            if (diag[g] > dmax) {
                dmax = diag[g];
                piv = g;
            }
        if (k == 0)
            d0 = dmax;
        if (dmax <= 0.0 || (k > 0 && dmax <= qtol * d0))
            break;
        pivs[k] = piv;
        memset(svec, 0, (size_t)npt * sizeof(double));
        for (int64_t a = 0; a < v; a++) {
            const double vp = phi_w[a * npt + piv];
            const double *row = phi_w + a * npt;
            for (int64_t g = 0; g < npt; g++)
                svec[g] += vp * row[g];
        }
        double *lk = chol + k * npt;
        for (int64_t g = 0; g < npt; g++)
            lk[g] = svec[g] * svec[g];
        for (int64_t j = 0; j < k; j++) {
            const double *lj = chol + j * npt;
            const double ljp = lj[piv];
            for (int64_t g = 0; g < npt; g++)
                lk[g] -= ljp * lj[g];
        }
        const double inv_l = 1.0 / sqrt(dmax);
        for (int64_t g = 0; g < npt; g++) {
            const double val = lk[g] * inv_l;
            lk[g] = val;
            diag[g] -= val * val;
            if (diag[g] < 0.0)
                diag[g] = 0.0;
        }
        diag[piv] = 0.0;
        n_thc = k + 1;
    }
    gdft_grid_free(&grid);
    if (n_thc < 1) {
        gdft_arena_free(amark);
        return -1;
    }
    if (n_thc_out)
        *n_thc_out = n_thc;

    /* Build column-normalized THC collocation matrix X(m, n_thc) and least-squares core Z(n_thc, n_thc) */
    double *x_mat = gdft_take((size_t)(m * n_thc) * sizeof(double));
    double *s_met = gdft_take((size_t)(n_thc * n_thc) * sizeof(double));
    double *s_eval = gdft_take((size_t)n_thc * sizeof(double));
    double *rhs = gdft_take((size_t)(nfit * n_thc) * sizeof(double));
    double *e_tmp = gdft_take((size_t)(nfit * n_thc) * sizeof(double));
    double *e_fac = gdft_take((size_t)(nfit * n_thc) * sizeof(double));
    double *z_mat = gdft_take((size_t)(n_thc * n_thc) * sizeof(double));
    if (!x_mat || !s_met || !s_eval || !rhs || !e_tmp || !e_fac || !z_mat) {
        gdft_arena_free(amark);
        return -1;
    }

    for (int64_t mu = 0; mu < n_thc; mu++) {
        const int64_t g = pivs[mu];
        double n2 = 0.0;
        for (int64_t a = 0; a < v; a++) {
            const double val = phi_v[a * npt + g];
            n2 += val * val;
        }
        const double inv_n = n2 > 1e-30 ? 1.0 / sqrt(n2) : 1.0;
        for (int64_t p = 0; p < m; p++)
            x_mat[p * n_thc + mu] = phi[p * npt + g] * inv_n;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo, b_ov, b_vv);

    const double *x_v = x_mat + o * n_thc;
    /* Metric S_munu = [(X_v^T X_v)_munu]^2 for exact least-squares fit of B_vv */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_thc, n_thc, v, 1.0, x_v, n_thc, x_v, n_thc, 0.0, s_met, n_thc);
    for (int64_t i = 0; i < n_thc * n_thc; i++)
        s_met[i] *= s_met[i];

    /* RHS R[P, mu] = sum_{a,b} X_v[a, mu] * b_vv[P, a, b] * X_v[b, mu] */
    const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nth > 1 && nfit >= 16)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 16)
    {
        double *tmp = gdft_scr(0, (size_t)(v * n_thc) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, n_thc, v, 1.0, b_vv + p * v2, v, x_v, n_thc, 0.0, tmp, n_thc);
            double *rp = rhs + p * n_thc;
            memset(rp, 0, (size_t)n_thc * sizeof(double));
            for (int64_t a = 0; a < v; a++) {
                const double *xa = x_v + a * n_thc;
                const double *ta = tmp + a * n_thc;
                for (int64_t mu = 0; mu < n_thc; mu++)
                    rp[mu] += xa[mu] * ta[mu];
            }
        }
    }
    if (bl->set_threads && nth > 1 && nfit >= 16)
        bl->set_threads(saved_bl);

    if (gdft_eigh(bl, n_thc, s_met, s_eval) != 0) {
        gdft_arena_free(amark);
        return -1;
    }
    const double s_cut = 1e-13 * (s_eval[n_thc - 1] > 0.0 ? s_eval[n_thc - 1] : 1.0);
    /* E = R * S^{-1} = (R * V^T) * diag(1/lambda) * V, where rows of s_met are eigenvectors V */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, n_thc, n_thc, 1.0, rhs, n_thc, s_met, n_thc, 0.0, e_tmp, n_thc);
    for (int64_t k = 0; k < n_thc; k++) {
        const double inv_lam = s_eval[k] > s_cut ? 1.0 / s_eval[k] : 0.0;
        for (int64_t p = 0; p < nfit; p++)
            e_tmp[p * n_thc + k] *= inv_lam;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, n_thc, n_thc, 1.0, e_tmp, n_thc, s_met, n_thc, 0.0, e_fac, n_thc);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_thc, n_thc, nfit, 1.0, e_fac, n_thc, e_fac, n_thc, 0.0, z_mat, n_thc);

    const int st = cc_df_solve(bl, nth, o, v, nfit, b_oo, b_ov, b_vv, w->eps + core, w->eps + core + o,
        triples ? 1 : 0, maxit, tol, n_thc, x_v, z_mat, e_corr, NULL, NULL);
    gdft_arena_free(amark);
    return st;
}

static inline int64_t dlpno_pair_idx(int64_t o, int64_t i, int64_t j) {
    if (i > j) {
        int64_t t = i;
        i = j;
        j = t;
    }
    return i * o - i * (i - 1) / 2 + (j - i);
}

int gdft_cc_dlpno_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    const gdft_dlpno_opts *opts, double *e_corr, gdft_dlpno_stats *stats_out) {
    if (!w || !job || !mol || !e_corr || !w->dfb || w->df.pack || mol->nspin != 1 || !job->ci || !job->ci->r)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0) {
        *e_corr = 0.0;
        if (stats_out)
            memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }
    if (m > 512)
        return -1;

    const double tcut_pno = opts ? opts->tcut_pno : 3.33e-7;
    const double tcut_pairs = opts ? opts->tcut_pairs : 1e-4;
    const double tcut_tno = (opts && opts->tcut_tno >= 0.0) ? opts->tcut_tno : (tcut_pno > 0.0 ? 1e-9 : 0.0);
    const double tcut_do = (opts && opts->tcut_do >= 0.0) ? opts->tcut_do : 1e-10;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v;
    const int64_t npair = o * (o + 1) / 2;
    const double *eps_o_can = w->eps + core;
    const double *eps_v = w->eps + core + o;

    /* 1. Foster-Boys occupied orbital localization */
    const gdft_mark amark = gdft_arena_mark();
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *lmo_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)o2 * sizeof(double));
    double *f_oo = gdft_take((size_t)o2 * sizeof(double));
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo_can = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov_can = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_ov_i = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    if (!c_occ || !lmo_occ || !u_occ || !f_oo || !bpq || !b_oo_can || !b_ov_can || !b_vv
        || !b_oo || !b_ov || !b_ov_i) {
        gdft_arena_free(amark);
        return -1;
    }

    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
    if (o == 1) {
        u_occ[0] = 1.0;
    } else {
        double *dip = gdft_vec_ints(job->ci->r, mol, mol->env, 3, nth);
        if (!dip) {
            gdft_arena_free(amark);
            return -1;
        }
        double spread = 0.0;
        int b_iters = 0;
        const int bst = gdft_boys_localize(bl, n, o, c_occ, dip, 200, 1e-8, lmo_occ, u_occ, &spread, &b_iters);
        free(dip);
        if (bst < 0) {
            gdft_arena_free(amark);
            return -1;
        }
    }

    /* LMO occupied Fock matrix F_oo = U^T diag(eps_o_can) U */
    memset(f_oo, 0, (size_t)o2 * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < o; p++)
                s += u_occ[p * o + i] * eps_o_can[p] * u_occ[p * o + j];
            f_oo[i * o + j] = s;
        }

    /* Build 3-index integrals and rotate occupied index to LMO basis */
    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo_can, b_ov_can, b_vv);
    {
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth > 1 && nfit >= 16)
            bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 16)
        {
            double *tmp_oo = gdft_scr(0, (size_t)o2 * sizeof(double));
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nfit; p++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, o, 1.0, b_oo_can + p * o2, o, u_occ, o, 0.0, tmp_oo, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, o, 1.0, u_occ, o, tmp_oo, o, 0.0, b_oo + p * o2, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, 1.0, u_occ, o, b_ov_can + p * ov, v, 0.0, b_ov + p * ov, v);
                const double *ov_p = b_ov + p * ov;
                for (int64_t i = 0; i < o; i++)
                    memcpy(b_ov_i + (i * nfit + p) * v, ov_p + i * v, (size_t)v * sizeof(double));
            }
        }
        if (bl->set_threads && nth > 1 && nfit >= 16)
            bl->set_threads(saved_bl);
    }

    /* 2. Pair prescreening and per-pair PNO construction */
    int *pair_strong = calloc((size_t)npair, sizeof(int));
    int64_t *pair_i = malloc((size_t)npair * sizeof(int64_t));
    int64_t *pair_j = malloc((size_t)npair * sizeof(int64_t));
    int64_t *n_pno = calloc((size_t)npair, sizeof(int64_t));
    double **d_pno = calloc((size_t)npair, sizeof(double *));
    double **eps_pno = calloc((size_t)npair, sizeof(double *));
    double **t2_pno = calloc((size_t)npair, sizeof(double *));
    double **r2_pno = calloc((size_t)npair, sizeof(double *));
    double **k_pno = calloc((size_t)npair, sizeof(double *));
    double **bvv_pno = calloc((size_t)npair, sizeof(double *));
    double **dens_pair = triples ? calloc((size_t)npair, sizeof(double *)) : NULL;
    double **t1_pno = calloc((size_t)o, sizeof(double *));
    double **r1_pno = calloc((size_t)o, sizeof(double *));
    int64_t *t2_off = calloc((size_t)npair, sizeof(int64_t));
    int64_t *t1_off = calloc((size_t)o, sizeof(int64_t));

    int alloc_bad = !pair_strong || !pair_i || !pair_j || !n_pno || !d_pno || !eps_pno || !t2_pno
        || !r2_pno || !k_pno || !bvv_pno || (triples && !dens_pair) || !t1_pno || !r1_pno || !t2_off || !t1_off;
    double *kij = gdft_take((size_t)v2 * sizeof(double));
    double *tij = gdft_take((size_t)v2 * sizeof(double));
    double *ttij = gdft_take((size_t)v2 * sizeof(double));
    double *dij = gdft_take((size_t)v2 * sizeof(double));
    double *occ_p = gdft_take((size_t)v * sizeof(double));
    double *u_tmp = gdft_take((size_t)v2 * sizeof(double));
    if (!kij || !tij || !ttij || !dij || !occ_p || !u_tmp)
        alloc_bad = 1;

    int64_t n_strong = 0, n_weak = 0, sum_pno = 0;
    double e_mp2_weak = 0.0, e_pno_corr = 0.0;

    if (!alloc_bad) {
        int64_t p = 0;
        for (int64_t i = 0; i < o && !alloc_bad; i++) {
            for (int64_t j = i; j < o && !alloc_bad; j++, p++) {
                pair_i[p] = i;
                pair_j[p] = j;
                const double wgt = (i == j) ? 1.0 : 2.0;
                const double fii_fjj = f_oo[i * o + i] + f_oo[j * o + j];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, b_ov_i + i * nfit * v, v,
                    b_ov_i + j * nfit * v, v, 0.0, kij, v);
                for (int64_t a = 0; a < v; a++) {
                    const double da = fii_fjj - eps_v[a];
                    for (int64_t b = 0; b < v; b++)
                        tij[a * v + b] = kij[a * v + b] / (da - eps_v[b]);
                }
                double ep_full = 0.0;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double tt = 2.0 * tij[a * v + b] - tij[b * v + a];
                        ttij[a * v + b] = tt;
                        ep_full += tt * kij[a * v + b];
                    }
                ep_full *= wgt;

                if (i != j && tcut_pairs > 0.0 && fabs(ep_full) < tcut_pairs) {
                    pair_strong[p] = 0;
                    n_weak++;
                    if (fabs(ep_full) >= tcut_do)
                        e_mp2_weak += ep_full;
                    continue;
                }

                pair_strong[p] = 1;
                n_strong++;

                /* Pair density D^ij = (1 / (1 + delta_ij)) * (T~ T^T + T~^T T) */
                const double scale_d = (i == j) ? 0.5 : 1.0;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, scale_d, ttij, v, tij, v, 0.0, dij, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, scale_d, ttij, v, tij, v, 1.0, dij, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = a + 1; b < v; b++) {
                        const double sym = 0.5 * (dij[a * v + b] + dij[b * v + a]);
                        dij[a * v + b] = dij[b * v + a] = sym;
                    }
                if (triples) {
                    dens_pair[p] = malloc((size_t)v2 * sizeof(double));
                    if (!dens_pair[p]) {
                        alloc_bad = 1;
                        break;
                    }
                    memcpy(dens_pair[p], dij, (size_t)v2 * sizeof(double));
                }

                if (gdft_eigh(bl, v, dij, occ_p) != 0) {
                    alloc_bad = 1;
                    break;
                }
                int64_t np = 0;
                if (tcut_pno <= 0.0) {
                    np = v;
                } else {
                    for (int64_t k = 0; k < v; k++)
                        if (occ_p[k] >= tcut_pno)
                            np++;
                    if (np < 1)
                        np = 1;
                }
                n_pno[p] = np;
                sum_pno += np;

                d_pno[p] = malloc((size_t)(v * np) * sizeof(double));
                eps_pno[p] = malloc((size_t)np * sizeof(double));
                t2_pno[p] = calloc((size_t)(np * np), sizeof(double));
                r2_pno[p] = calloc((size_t)(np * np), sizeof(double));
                k_pno[p] = malloc((size_t)(np * np) * sizeof(double));
                bvv_pno[p] = malloc((size_t)(nfit * np * np) * sizeof(double));
                if (!d_pno[p] || !eps_pno[p] || !t2_pno[p] || !r2_pno[p] || !k_pno[p] || !bvv_pno[p]) {
                    alloc_bad = 1;
                    break;
                }

                const int64_t k0 = v - np;
                for (int64_t c = 0; c < np; c++) {
                    const double *eig = dij + (k0 + c) * v;
                    for (int64_t a = 0; a < v; a++)
                        u_tmp[a * np + c] = eig[a];
                }
                if (cc_semicanon_virt(bl, v, np, u_tmp, eps_v, d_pno[p], eps_pno[p]) != 0) {
                    alloc_bad = 1;
                    break;
                }

                /* K_pno = d_pno^T * K_ij * d_pno and initial SC-MP2 amplitudes in PNO space */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, v, 1.0, kij, v, d_pno[p], np, 0.0, u_tmp, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, d_pno[p], np, u_tmp, np, 0.0, k_pno[p], np);
                double ep_pno = 0.0;
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++)
                        t2_pno[p][a * np + b] = k_pno[p][a * np + b] / (fii_fjj - eps_pno[p][a] - eps_pno[p][b]);
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++)
                        ep_pno += (2.0 * t2_pno[p][a * np + b] - t2_pno[p][b * np + a]) * k_pno[p][a * np + b];
                ep_pno *= wgt;
                e_pno_corr += (ep_full - ep_pno);

                /* Precompute compressed 3-index virtual integrals B_pno(np, nfit, np) for BLAS-3 O(np^4) PPL */
                const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads && nth > 1 && nfit >= 16)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 16)
                {
                    double *tmp = gdft_scr(0, (size_t)(v * np) * sizeof(double));
                    double *blk = gdft_scr(1, (size_t)(np * np) * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t q = 0; q < nfit; q++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, v, 1.0, b_vv + q * v2, v, d_pno[p], np, 0.0, tmp, np);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, d_pno[p], np, tmp, np, 0.0, blk, np);
                        for (int64_t a = 0; a < np; a++)
                            memcpy(bvv_pno[p] + (a * nfit + q) * np, blk + a * np, (size_t)np * sizeof(double));
                    }
                }
                if (bl->set_threads && nth > 1 && nfit >= 16)
                    bl->set_threads(saved_bl);
            }
        }
    }

    int64_t namp_pno = 0;
    for (int64_t i = 0; i < o && !alloc_bad; i++) {
        const int64_t pii = dlpno_pair_idx(o, i, i);
        const int64_t nii = n_pno[pii];
        t1_off[i] = namp_pno;
        namp_pno += nii;
        t1_pno[i] = calloc((size_t)nii, sizeof(double));
        r1_pno[i] = calloc((size_t)nii, sizeof(double));
        if (!t1_pno[i] || !r1_pno[i])
            alloc_bad = 1;
    }
    for (int64_t p = 0; p < npair && !alloc_bad; p++) {
        if (!pair_strong[p])
            continue;
        t2_off[p] = namp_pno;
        namp_pno += n_pno[p] * n_pno[p];
    }

    /* 3. Build LMO-basis compact integral blocks (zero v^4!) */
    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_oovv_c = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_vvvo = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_vvvo_t = gdft_take((size_t)(v2 * v * o) * sizeof(double));
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *cc_tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *cc_x_ijak = gdft_take((size_t)(o2 * v * o) * sizeof(double));
    double *cc_y_ijab = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *t1_can = calloc((size_t)ov, sizeof(double));
    double *t2_can = calloc((size_t)(o2 * v2), sizeof(double));
    double *tau_can = malloc((size_t)(o2 * v2) * sizeof(double));
    double *r1_can = calloc((size_t)ov, sizeof(double));
    double *r2_can = calloc((size_t)(o2 * v2), sizeof(double));
    double *foo = malloc((size_t)o2 * sizeof(double)), *fvv = malloc((size_t)v2 * sizeof(double));
    double *loo = malloc((size_t)o2 * sizeof(double)), *lvv = malloc((size_t)v2 * sizeof(double));
    double *fov = malloc((size_t)ov * sizeof(double));
    double *woo = malloc((size_t)(o2 * o2) * sizeof(double));
    double *wvoov = malloc((size_t)(v * o * o * v) * sizeof(double));
    double *wvovo = malloc((size_t)(v * o * v * o) * sizeof(double));
    double *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
    if (!e_oooo || !e_ooov || !e_ovov || !e_oovv_c || !e_vvvo || !e_vvvo_t || !e_oovv_cd || !e_ovov_k
        || !cc_a1 || !cc_a2 || !cc_a3 || !cc_s1 || !cc_s2 || !cc_tmp_o4 || !cc_x_ijak || !cc_y_ijab
        || !t1_can || !t2_can || !tau_can || !r1_can || !r2_can || !foo || !fvv || !loo || !lvv
        || !fov || !woo || !wvoov || !wvovo)
        alloc_bad = 1;
    for (int i = 0; i < CC_DIIS && !alloc_bad; i++) {
        d_x[i] = malloc((size_t)namp_pno * sizeof(double));
        d_e[i] = malloc((size_t)namp_pno * sizeof(double));
        if (!d_x[i] || !d_e[i])
            alloc_bad = 1;
    }

    int ret = -1;
    double e_ccsd_pno = 0.0, e_t0 = 0.0;
    if (!alloc_bad) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
        {
            const gdft_mark vmark = gdft_arena_mark();
            double *vvov_raw = gdft_take((size_t)(v2 * ov) * sizeof(double));
            if (!vvov_raw) {
                gdft_arena_free(vmark);
                goto dlpno_cleanup;
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, ov, nfit, 1.0, b_vv, v2, b_ov, ov, 0.0, vvov_raw, ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && v2 * ov >= 4096)
            for (int64_t a = 0; a < v; a++)
                for (int64_t c = 0; c < v; c++) {
                    const double *src = vvov_raw + (a * v + c) * ov;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t d = 0; d < v; d++) {
                            const double val = src[k * v + d];
                            e_vvvo[((a * v + c) * v + d) * o + k] = val;
                            e_vvvo_t[(c * v + d) * (v * o) + a * o + k] = val;
                        }
                }
            gdft_arena_free(vmark);
        }

#define OOOO(k, i, l, j) e_oooo[((k) * o + (i)) * o2 + (l) * o + (j)]
#define OOOV(l, c, k, i) e_ooov[((k) * o + (i)) * ov + (l) * v + (c)]
#define OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define OOVV(k, i, a, c) e_oovv_c[((k) * o + (i)) * v2 + (a) * v + (c)]
#define VVVO(a, c, k, d) e_vvvo[(((a) * v + (c)) * v + (d)) * o + (k)]

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * v2 >= 4096)
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        const double val = OVOV(k, c, l, d);
                        e_oovv_cd[(k * o + l) * v2 + c * v + d] = val;
                        e_ovov_k[(k * v + d) * ov + l * v + c] = val;
                    }

        /* 4. PNO-CCSD iteration loop */
        int diis_cnt = 0, conv = 0;
        double prev_r = 1e9;
        for (int it = 0; it < maxit; it++) {
            /* Expand sparse PNO amplitudes into shared virtual basis for <= O(o^2 v^3) couplings */
            memset(t1_can, 0, (size_t)ov * sizeof(double));
            memset(t2_can, 0, (size_t)(o2 * v2) * sizeof(double));
            for (int64_t i = 0; i < o; i++) {
                const int64_t pii = dlpno_pair_idx(o, i, i);
                const int64_t nii = n_pno[pii];
                const double *di = d_pno[pii];
                const double *t1i = t1_pno[i];
                double *dst = t1_can + i * v;
                for (int64_t a = 0; a < v; a++) {
                    double s = 0.0;
                    for (int64_t p = 0; p < nii; p++)
                        s += di[a * nii + p] * t1i[p];
                    dst[a] = s;
                }
            }
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p])
                    continue;
                const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, np, 1.0, d_pno[p], np, t2_pno[p], np, 0.0, u_tmp, np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, np, 1.0, u_tmp, np, d_pno[p], np, 0.0, t2_can + (i * o + j) * v2, v);
                if (i != j) {
                    const double *src = t2_can + (i * o + j) * v2;
                    double *dst = t2_can + (j * o + i) * v2;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            dst[b * v + a] = src[a * v + b];
                }
            }

            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t idx = ((i * o + j) * v + a) * v + b;
                            tau_can[idx] = t2_can[idx] + t1_can[i * v + a] * t1_can[j * v + b];
                        }

            /* LMO-basis CCSD intermediates (include off-diagonal F_oo[k, i] in foo and loo) */
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    double s = 0.0;
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++)
                            s += (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * t1_can[l * v + d];
                    fov[k * v + c] = s;
                }
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++) {
                    double s = (k != i) ? f_oo[k * o + i] : 0.0;
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++)
                            for (int64_t d = 0; d < v; d++)
                                s += (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * tau_can[((i * o + l) * v + c) * v + d];
                    foo[k * o + i] = s;
                    double sl = s;
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++)
                            sl += (2.0 * OOOV(l, c, k, i) - OOOV(k, c, l, i)) * t1_can[l * v + c];
                    loo[k * o + i] = sl;
                    for (int64_t c = 0; c < v; c++)
                        foo[k * o + i] += fov[k * v + c] * t1_can[i * v + c];
                }
            for (int64_t a = 0; a < v; a++)
                for (int64_t c = 0; c < v; c++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t l = 0; l < o; l++)
                            for (int64_t d = 0; d < v; d++)
                                s -= (2.0 * OVOV(k, c, l, d) - OVOV(k, d, l, c)) * tau_can[((k * o + l) * v + a) * v + d];
                    fvv[a * v + c] = s;
                    double sl = s;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t d = 0; d < v; d++)
                            sl += (2.0 * VVVO(a, c, k, d) - VVVO(a, d, k, c)) * t1_can[k * v + d];
                    lvv[a * v + c] = sl;
                    for (int64_t k = 0; k < o; k++)
                        fvv[a * v + c] -= fov[k * v + c] * t1_can[k * v + a];
                }

            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1_can, v, 0.0, cc_tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 * o2 >= 4096)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            woo[((k * o + l) * o + i) * o + j] = OOOO(k, i, l, j)
                                + cc_tmp_o4[((k * o + i) * o + l) * o + j] + cc_tmp_o4[((l * o + j) * o + k) * o + i];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau_can, v2, 1.0, woo, o2);

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t row = (i * v + a) * ov;
                    for (int64_t l = 0; l < o; l++) {
                        const double tla = t1_can[l * v + a];
                        for (int64_t d = 0; d < v; d++) {
                            const double t_ilda = t2_can[((i * o + l) * v + d) * v + a];
                            const double t_ilad = t2_can[((i * o + l) * v + a) * v + d];
                            const double t3 = 0.5 * t_ilda + t1_can[i * v + d] * tla;
                            cc_a1[row + l * v + d] = t_ilad - t3;
                            cc_a2[row + l * v + d] = t_ilad;
                            cc_a3[row + l * v + d] = t3;
                        }
                    }
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a1, ov, e_ovov, ov, 0.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, cc_a2, ov, e_ovov_k, ov, 1.0, cc_s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, cc_a3, ov, e_ovov_k, ov, 0.0, cc_s2, ov);

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
            for (int64_t a = 0; a < v; a++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t c = 0; c < v; c++) {
                            double s1 = OVOV(k, c, i, a);
                            double s2 = OOVV(k, i, a, c);
                            for (int64_t d = 0; d < v; d++) {
                                s1 += VVVO(a, d, k, c) * t1_can[i * v + d];
                                s2 += VVVO(a, c, k, d) * t1_can[i * v + d];
                            }
                            for (int64_t l = 0; l < o; l++) {
                                s1 -= OOOV(k, c, l, i) * t1_can[l * v + a];
                                s2 -= OOOV(l, c, k, i) * t1_can[l * v + a];
                            }
                            wvoov[((a * o + k) * o + i) * v + c] = s1 + cc_s1[(i * v + a) * ov + k * v + c];
                            wvovo[((a * o + k) * v + c) * o + i] = s2 + cc_s2[(i * v + a) * ov + k * v + c];
                        }

            /* Singles residual r1_can -> projected to PNO basis d_ii */
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    double r = 0.0;
                    for (int64_t c = 0; c < v; c++)
                        r += fvv[a * v + c] * t1_can[i * v + c];
                    for (int64_t k = 0; k < o; k++)
                        r -= foo[k * o + i] * t1_can[k * v + a];
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            r += fov[k * v + c] * (2.0 * t2_can[((k * o + i) * v + c) * v + a] - t2_can[((i * o + k) * v + c) * v + a]
                                + t1_can[i * v + c] * t1_can[k * v + a]);
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            r += (2.0 * OVOV(k, c, i, a) - OOVV(k, i, a, c)) * t1_can[k * v + c];
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            for (int64_t d = 0; d < v; d++) {
                                const double tv = t2_can[((i * o + k) * v + c) * v + d] + t1_can[k * v + d] * t1_can[i * v + c];
                                r += (2.0 * VVVO(a, c, k, d) - VVVO(a, d, k, c)) * tv;
                            }
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t l = 0; l < o; l++)
                            for (int64_t c = 0; c < v; c++) {
                                const double tv = t2_can[((k * o + l) * v + a) * v + c] + t1_can[l * v + c] * t1_can[k * v + a];
                                r -= (2.0 * OOOV(l, c, k, i) - OOOV(k, c, l, i)) * tv;
                            }
                    r1_can[i * v + a] = r;
                }

            /* Non-PPL doubles residual (W_oooo, T1-ladder, W_voov/W_vovo, L_oo/L_vv) */
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau_can, v2, 0.0, r2_can, v2);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, v * o, v2, 1.0, tau_can, v2, e_vvvo_t, v * o, 0.0, cc_x_ijak, v * o);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, cc_x_ijak, o, t1_can, v, 0.0, cc_y_ijab, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
            for (int64_t i = 0; i < o; i++)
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
            {
                const gdft_mark wmark = gdft_arena_mark();
                double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
                double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov * ov >= 4096)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        const int64_t row = (k * v + c) * ov;
                        for (int64_t j = 0; j < o; j++)
                            for (int64_t b = 0; b < v; b++) {
                                t_kcjb[row + j * v + b] = t2_can[((k * o + j) * v + c) * v + b];
                                t_kcbj[row + j * v + b] = t2_can[((k * o + j) * v + b) * v + c];
                            }
                    }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a1, ov, t_kcjb, ov, 0.0, cc_s1, ov);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, cc_a2, ov, t_kcbj, ov, 1.0, cc_s1, ov);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, cc_a3, ov, t_kcbj, ov, 0.0, cc_s2, ov);
                gdft_arena_free(wmark);
            }

            /* Assemble non-PPL doubles residual only for strong pairs p = (i <= j) */
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && n_strong >= 4)
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p])
                    continue;
                const int64_t i = pair_i[p], j = pair_j[p];
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double r = r2_can[((i * o + j) * v + a) * v + b] + OVOV(i, a, j, b)
                            - cc_y_ijab[((i * o + j) * v + a) * v + b] - cc_y_ijab[((j * o + i) * v + b) * v + a];
                        for (int64_t c = 0; c < v; c++) {
                            double abic = VVVO(a, c, i, b);
                            double bajc = VVVO(b, c, j, a);
                            for (int64_t k = 0; k < o; k++) {
                                abic -= OOVV(k, i, b, c) * t1_can[k * v + a];
                                bajc -= OOVV(k, j, a, c) * t1_can[k * v + b];
                            }
                            r += lvv[a * v + c] * t2_can[((i * o + j) * v + c) * v + b]
                                + lvv[b * v + c] * t2_can[((j * o + i) * v + c) * v + a]
                                + abic * t1_can[j * v + c] + bajc * t1_can[i * v + c];
                        }
                        for (int64_t k = 0; k < o; k++) {
                            double akij = OOOV(j, a, k, i);
                            double bkji = OOOV(i, b, k, j);
                            for (int64_t c = 0; c < v; c++) {
                                akij += OVOV(k, c, i, a) * t1_can[j * v + c];
                                bkji += OVOV(k, c, j, b) * t1_can[i * v + c];
                            }
                            r -= loo[k * o + i] * t2_can[((k * o + j) * v + a) * v + b]
                                + loo[k * o + j] * t2_can[((k * o + i) * v + b) * v + a]
                                + akij * t1_can[k * v + b] + bkji * t1_can[k * v + a];
                        }
                        r += cc_s1[(i * v + a) * ov + j * v + b] + cc_s1[(j * v + b) * ov + i * v + a]
                            - cc_s2[(i * v + b) * ov + j * v + a] - cc_s2[(j * v + a) * ov + i * v + b];
                        r2_can[((i * o + j) * v + a) * v + b] = r;
                    }
            }

            /* Project residuals to PNO space and add O(n_p^4) PNO-space PPL contraction */
            const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth > 1 && n_strong >= 4)
                bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && n_strong >= 4)
            {
                double *tmp_vp = gdft_scr(0, (size_t)v2 * sizeof(double));
                double *tau_p = gdft_scr(1, (size_t)v2 * sizeof(double));
                double *vab = gdft_scr(2, (size_t)v2 * sizeof(double));
                double *t1_pi = gdft_scr(3, (size_t)v * sizeof(double));
                double *t1_pj = gdft_scr(4, (size_t)v * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p])
                        continue;
                    const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p], np2 = np * np;
                    const double *dp = d_pno[p];
                    /* Project non-PPL residual into pair p's PNO space: d_p^T * R2_ij * d_p */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, v, 1.0, r2_can + (i * o + j) * v2, v, dp, np, 0.0, tmp_vp, np);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, dp, np, tmp_vp, np, 0.0, r2_pno[p], np);

                    /* Form tau^p in PNO basis using pair-singles overlap d_p^T * t1_can[i/j] */
                    for (int64_t a = 0; a < np; a++) {
                        double si = 0.0, sj = 0.0;
                        for (int64_t mu = 0; mu < v; mu++) {
                            const double dval = dp[mu * np + a];
                            si += dval * t1_can[i * v + mu];
                            sj += dval * t1_can[j * v + mu];
                        }
                        t1_pi[a] = si;
                        t1_pj[a] = sj;
                    }
                    for (int64_t a = 0; a < np; a++)
                        for (int64_t b = 0; b < np; b++)
                            tau_p[a * np + b] = t2_pno[p][a * np + b] + t1_pi[a] * t1_pj[b];

                    /* Direct DF PPL strictly in compressed PNO basis via BLAS-3: O(nfit * np^3 + np^4) */
                    const double *bp = bvv_pno[p];
                    for (int64_t a = 0; a < np; a++) {
                        const double *ba = bp + a * nfit * np;
                        for (int64_t b = a; b < np; b++) {
                            const double *bb = bp + b * nfit * np;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nfit, 1.0, ba, np, bb, np, 0.0, vab, np);
                            double acc1 = 0.0, acc2 = 0.0;
                            for (int64_t c = 0; c < np; c++) {
                                const double *tc = tau_p + c * np;
                                const double *vc = vab + c * np;
                                for (int64_t d = 0; d < np; d++)
                                    acc1 += tc[d] * vc[d];
                            }
                            r2_pno[p][a * np + b] += acc1;
                            if (a != b) {
                                for (int64_t c = 0; c < np; c++)
                                    for (int64_t d = 0; d < np; d++)
                                        acc2 += tau_p[d * np + c] * vab[c * np + d];
                                r2_pno[p][b * np + a] += acc2;
                            }
                        }
                    }
                }
            }
            if (bl->set_threads && nth > 1 && n_strong >= 4)
                bl->set_threads(saved_bl);

            /* Denominator update in semicanonical PNO basis + compressed DIIS */
            double max_r = 0.0;
            for (int64_t i = 0; i < o; i++) {
                const int64_t pii = dlpno_pair_idx(o, i, i);
                const int64_t nii = n_pno[pii];
                const double *di = d_pno[pii];
                const double *ei = eps_pno[pii];
                const double fii = f_oo[i * o + i];
                for (int64_t a = 0; a < nii; a++) {
                    double r = 0.0;
                    for (int64_t mu = 0; mu < v; mu++)
                        r += di[mu * nii + a] * r1_can[i * v + mu];
                    const double t1n = r / (fii - ei[a]);
                    const double diff = t1n - t1_pno[i][a];
                    r1_pno[i][a] = diff;
                    t1_pno[i][a] = t1n;
                    if (!(fabs(diff) <= max_r))
                        max_r = fabs(diff);
                }
            }
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p])
                    continue;
                const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
                const double fii_fjj = f_oo[i * o + i] + f_oo[j * o + j];
                const double *ep = eps_pno[p];
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++) {
                        const int64_t idx = a * np + b;
                        const double t2n = r2_pno[p][idx] / (fii_fjj - ep[a] - ep[b]);
                        const double diff = t2n - t2_pno[p][idx];
                        r2_pno[p][idx] = diff;
                        t2_pno[p][idx] = t2n;
                        if (!(fabs(diff) <= max_r))
                            max_r = fabs(diff);
                    }
            }
            if (!isfinite(max_r))
                goto dlpno_cleanup;

            if (it > 0 && max_r > 2.0 * prev_r)
                diis_cnt = 0;
            int slot = diis_cnt;
            if (diis_cnt < CC_DIIS) {
                diis_cnt++;
            } else {
                double *sx = d_x[0], *se = d_e[0];
                for (int s = 0; s < CC_DIIS - 1; s++)
                    d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                d_x[CC_DIIS - 1] = sx, d_e[CC_DIIS - 1] = se;
                slot = CC_DIIS - 1;
            }
            for (int64_t i = 0; i < o; i++) {
                const int64_t nii = n_pno[dlpno_pair_idx(o, i, i)];
                memcpy(d_x[slot] + t1_off[i], t1_pno[i], (size_t)nii * sizeof(double));
                memcpy(d_e[slot] + t1_off[i], r1_pno[i], (size_t)nii * sizeof(double));
            }
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p])
                    continue;
                const int64_t np2 = n_pno[p] * n_pno[p];
                memcpy(d_x[slot] + t2_off[p], t2_pno[p], (size_t)np2 * sizeof(double));
                memcpy(d_e[slot] + t2_off[p], r2_pno[p], (size_t)np2 * sizeof(double));
            }
            if (diis_cnt >= 2) {
                const gdft_mark dmark = gdft_arena_mark();
                double *tmp_x = gdft_take((size_t)namp_pno * sizeof(double));
                cc_diis(diis_cnt, namp_pno, d_x, d_e, tmp_x);
                for (int64_t i = 0; i < o; i++) {
                    const int64_t nii = n_pno[dlpno_pair_idx(o, i, i)];
                    memcpy(t1_pno[i], tmp_x + t1_off[i], (size_t)nii * sizeof(double));
                }
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p])
                        continue;
                    const int64_t np2 = n_pno[p] * n_pno[p];
                    memcpy(t2_pno[p], tmp_x + t2_off[p], (size_t)np2 * sizeof(double));
                }
                gdft_arena_free(dmark);
            }
            prev_r = max_r;
            if (max_r < tol) {
                conv = 1;
                break;
            }
        }
        if (!conv)
            goto dlpno_cleanup;

        /* Evaluate converged PNO-CCSD energy */
        memset(t1_can, 0, (size_t)ov * sizeof(double));
        for (int64_t i = 0; i < o; i++) {
            const int64_t pii = dlpno_pair_idx(o, i, i);
            const int64_t nii = n_pno[pii];
            for (int64_t a = 0; a < v; a++) {
                double s = 0.0;
                for (int64_t p = 0; p < nii; p++)
                    s += d_pno[pii][a * nii + p] * t1_pno[i][p];
                t1_can[i * v + a] = s;
            }
        }
        e_ccsd_pno = 0.0;
        for (int64_t p = 0; p < npair; p++) {
            if (!pair_strong[p])
                continue;
            const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
            const double wgt = (i == j) ? 1.0 : 2.0;
            double *t1_pi = occ_p;
            double *t1_pj = u_tmp;
            for (int64_t a = 0; a < np; a++) {
                double si = 0.0, sj = 0.0;
                for (int64_t mu = 0; mu < v; mu++) {
                    const double dval = d_pno[p][mu * np + a];
                    si += dval * t1_can[i * v + mu];
                    sj += dval * t1_can[j * v + mu];
                }
                t1_pi[a] = si;
                t1_pj[a] = sj;
            }
            double ep = 0.0;
            for (int64_t a = 0; a < np; a++)
                for (int64_t b = 0; b < np; b++) {
                    const double ta = t2_pno[p][a * np + b] + t1_pi[a] * t1_pj[b];
                    ep += (2.0 * k_pno[p][a * np + b] - k_pno[p][b * np + a]) * ta;
                }
            e_ccsd_pno += wgt * ep;
        }

        /* 5. Semicanonical (T0) triples in compressed TNO spaces */
        if (triples) {
            /* Refresh t2_can for strong pairs to project cleanly into each triplet's TNO basis */
            memset(t2_can, 0, (size_t)(o2 * v2) * sizeof(double));
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p])
                    continue;
                const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, np, 1.0, d_pno[p], np, t2_pno[p], np, 0.0, u_tmp, np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, np, 1.0, u_tmp, np, d_pno[p], np, 0.0, t2_can + (i * o + j) * v2, v);
                if (i != j) {
                    const double *src = t2_can + (i * o + j) * v2;
                    double *dst = t2_can + (j * o + i) * v2;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            dst[b * v + a] = src[a * v + b];
                }
            }

            const gdft_mark tmark = gdft_arena_mark();
            double *d_ijk = gdft_take((size_t)v2 * sizeof(double));
            double *occ_t = gdft_take((size_t)v * sizeof(double));
            double *u_tno = gdft_take((size_t)v2 * sizeof(double));
            double *d_tno = gdft_take((size_t)v2 * sizeof(double));
            double *eps_tno = gdft_take((size_t)v * sizeof(double));
            double *bvv_tno = gdft_take((size_t)(nfit * v2) * sizeof(double));
            double *bov_tno = gdft_take((size_t)(3 * nfit * v) * sizeof(double));
            double *ek_tno = gdft_take((size_t)(3 * v2 * v) * sizeof(double));
            double *t2_tno = gdft_take((size_t)(o * 3 * v2) * sizeof(double));
            double *ooov_tno = gdft_take((size_t)(3 * o * 3 * v) * sizeof(double));
            double *ovov_tno = gdft_take((size_t)(3 * 3 * v2) * sizeof(double));
            double *t1_tno = gdft_take((size_t)(3 * v) * sizeof(double));
            double *w3 = gdft_take((size_t)(v2 * v) * sizeof(double));
            double *v3b = gdft_take((size_t)(v2 * v) * sizeof(double));
            double *tmp_abc = gdft_take((size_t)(v2 * v) * sizeof(double));
            double *tmp_vp = gdft_take((size_t)v2 * sizeof(double));
            if (!d_ijk || !occ_t || !u_tno || !d_tno || !eps_tno || !bvv_tno || !bov_tno || !ek_tno
                || !t2_tno || !ooov_tno || !ovov_tno || !t1_tno || !w3 || !v3b || !tmp_abc || !tmp_vp) {
                gdft_arena_free(tmark);
                goto dlpno_cleanup;
            }

            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = i; j < o; j++) {
                    const int64_t pij = dlpno_pair_idx(o, i, j);
                    if (!pair_strong[pij])
                        continue;
                    for (int64_t k = j; k < o; k++) {
                        const int64_t pik = dlpno_pair_idx(o, i, k);
                        const int64_t pjk = dlpno_pair_idx(o, j, k);
                        if (!pair_strong[pik] || !pair_strong[pjk])
                            continue;
                        const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5 : 1.0;
                        const double fijk = f_oo[i * o + i] + f_oo[j * o + j] + f_oo[k * o + k];

                        /* Triple density D^ijk = (D^ij + D^ik + D^jk) / 3 */
                        for (int64_t ab = 0; ab < v2; ab++)
                            d_ijk[ab] = (dens_pair[pij][ab] + dens_pair[pik][ab] + dens_pair[pjk][ab]) / 3.0;
                        if (gdft_eigh(bl, v, d_ijk, occ_t) != 0) {
                            gdft_arena_free(tmark);
                            goto dlpno_cleanup;
                        }
                        int64_t nt = 0;
                        if (tcut_tno <= 0.0) {
                            nt = v;
                        } else {
                            for (int64_t c = 0; c < v; c++)
                                if (occ_t[c] >= tcut_tno)
                                    nt++;
                            if (nt < 1)
                                nt = 1;
                        }
                        const int64_t k0 = v - nt;
                        for (int64_t c = 0; c < nt; c++) {
                            const double *eig = d_ijk + (k0 + c) * v;
                            for (int64_t a = 0; a < v; a++)
                                u_tno[a * nt + c] = eig[a];
                        }
                        if (cc_semicanon_virt(bl, v, nt, u_tno, eps_v, d_tno, eps_tno) != 0) {
                            gdft_arena_free(tmark);
                            goto dlpno_cleanup;
                        }

                        const int64_t nt2 = nt * nt, nt3 = nt2 * nt;
                        const int64_t idx3[3] = { i, j, k };

                        /* Project b_vv -> bvv_tno(nfit, nt, nt) and b_ov[i/j/k] -> bov_tno(3, nfit, nt) */
                        for (int64_t q = 0; q < nfit; q++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, nt, v, 1.0, b_vv + q * v2, v, d_tno, nt, 0.0, tmp_vp, nt);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, v, 1.0, d_tno, nt, tmp_vp, nt, 0.0, bvv_tno + q * nt2, nt);
                        }
                        for (int s = 0; s < 3; s++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, v, 1.0, b_ov_i + idx3[s] * nfit * v, v,
                                d_tno, nt, 0.0, bov_tno + s * nfit * nt, nt);
                            /* ek_tno[s, d, b, c] = (b d | idx3[s] c) = sum_P bvv_tno[P, d, b] * bov_tno[s, P, c] */
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nfit, 1.0, bvv_tno, nt2,
                                bov_tno + s * nfit * nt, nt, 0.0, ek_tno + s * nt3, nt);
                        }
                        /* Project T1[i,j,k] and T2[idx3[s], m1] into TNO basis */
                        for (int s = 0; s < 3; s++) {
                            for (int64_t a = 0; a < nt; a++) {
                                double sum = 0.0;
                                for (int64_t mu = 0; mu < v; mu++)
                                    sum += d_tno[mu * nt + a] * t1_can[idx3[s] * v + mu];
                                t1_tno[s * nt + a] = sum;
                            }
                            for (int64_t m1 = 0; m1 < o; m1++) {
                                const int64_t pm = dlpno_pair_idx(o, idx3[s], m1);
                                double *dst = t2_tno + (s * o + m1) * nt2;
                                if (!pair_strong[pm]) {
                                    memset(dst, 0, (size_t)nt2 * sizeof(double));
                                } else {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, nt, v, 1.0,
                                        t2_can + (idx3[s] * o + m1) * v2, v, d_tno, nt, 0.0, tmp_vp, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, v, 1.0, d_tno, nt, tmp_vp, nt, 0.0, dst, nt);
                                }
                            }
                        }
                        /* Project OOOV(idx3[s], c, m1, idx3[r]) and OVOV(idx3[s], b, idx3[r], c) */
                        for (int s = 0; s < 3; s++) {
                            for (int r = 0; r < 3; r++) {
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nfit, 1.0,
                                    bov_tno + s * nfit * nt, nt, bov_tno + r * nfit * nt, nt, 0.0,
                                    ovov_tno + (s * 3 + r) * nt2, nt);
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    double *dst = ooov_tno + ((s * o + m1) * 3 + r) * nt;
                                    const double *src = e_ooov + (m1 * o + idx3[r]) * ov + idx3[s] * v;
                                    for (int64_t c = 0; c < nt; c++) {
                                        double sum = 0.0;
                                        for (int64_t mu = 0; mu < v; mu++)
                                            sum += src[mu] * d_tno[mu * nt + c];
                                        dst[c] = sum;
                                    }
                                }
                            }
                        }

                        /* 6 particle contractions in compact nt^3 space */
                        const double *t_ij = t2_tno + (0 * o + j) * nt2;
                        const double *t_ik = t2_tno + (0 * o + k) * nt2;
                        const double *t_ji = t2_tno + (1 * o + i) * nt2;
                        const double *t_jk = t2_tno + (1 * o + k) * nt2;
                        const double *t_ki = t2_tno + (2 * o + i) * nt2;
                        const double *t_kj = t2_tno + (2 * o + j) * nt2;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ij, nt, ek_tno + 2 * nt3, nt2, 0.0, w3, nt2);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ik, nt, ek_tno + 1 * nt3, nt2, 0.0, tmp_abc, nt2);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(a * nt + c) * nt + b];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ji, nt, ek_tno + 2 * nt3, nt2, 0.0, tmp_abc, nt2);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + a) * nt + c];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_jk, nt, ek_tno + 0 * nt3, nt2, 0.0, tmp_abc, nt2);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + c) * nt + a];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ki, nt, ek_tno + 1 * nt3, nt2, 0.0, tmp_abc, nt2);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + a) * nt + b];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_kj, nt, ek_tno + 0 * nt3, nt2, 0.0, tmp_abc, nt2);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + b) * nt + a];

                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++) {
                                    double val = w3[(a * nt + b) * nt + c];
                                    for (int64_t m1 = 0; m1 < o; m1++) {
                                        val -= t2_tno[(0 * o + m1) * nt2 + a * nt + b] * ooov_tno[((2 * o + m1) * 3 + 1) * nt + c];
                                        val -= t2_tno[(0 * o + m1) * nt2 + a * nt + c] * ooov_tno[((1 * o + m1) * 3 + 2) * nt + b];
                                        val -= t2_tno[(1 * o + m1) * nt2 + b * nt + a] * ooov_tno[((2 * o + m1) * 3 + 0) * nt + c];
                                        val -= t2_tno[(1 * o + m1) * nt2 + b * nt + c] * ooov_tno[((0 * o + m1) * 3 + 2) * nt + a];
                                        val -= t2_tno[(2 * o + m1) * nt2 + c * nt + a] * ooov_tno[((1 * o + m1) * 3 + 0) * nt + b];
                                        val -= t2_tno[(2 * o + m1) * nt2 + c * nt + b] * ooov_tno[((0 * o + m1) * 3 + 1) * nt + a];
                                    }
                                    w3[(a * nt + b) * nt + c] = val;
                                    v3b[(a * nt + b) * nt + c] = val
                                        + t1_tno[0 * nt + a] * ovov_tno[(1 * 3 + 2) * nt2 + b * nt + c]
                                        + t1_tno[1 * nt + b] * ovov_tno[(0 * 3 + 2) * nt2 + a * nt + c]
                                        + t1_tno[2 * nt + c] * ovov_tno[(0 * 3 + 1) * nt2 + a * nt + b];
                                }
                        double sum_abc = 0.0;
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++) {
                                    const double wabc = w3[(a * nt + b) * nt + c], wbca = w3[(b * nt + c) * nt + a],
                                                 wcab = w3[(c * nt + a) * nt + b], wacb = w3[(a * nt + c) * nt + b],
                                                 wbac = w3[(b * nt + a) * nt + c], wcba = w3[(c * nt + b) * nt + a];
                                    const double num = (4.0 * wabc + wbca + wcab - 2.0 * wacb - 2.0 * wbac - 2.0 * wcba) * v3b[(a * nt + b) * nt + c];
                                    const double den = fijk - (eps_tno[a] + eps_tno[b] + eps_tno[c]);
                                    sum_abc += num / den;
                                }
                        e_t0 += 2.0 * sym * sum_abc;
                    }
                }
            }
            gdft_arena_free(tmark);
        }

#undef OOOO
#undef OOOV
#undef OVOV
#undef OOVV
#undef VVVO

        const double total_ec = e_ccsd_pno + e_pno_corr + e_mp2_weak + e_t0;
        if (isfinite(total_ec)) {
            *e_corr = total_ec;
            if (stats_out) {
                stats_out->n_pairs_total = npair;
                stats_out->n_pairs_strong = n_strong;
                stats_out->n_pairs_weak = n_weak;
                stats_out->avg_pno = n_strong > 0 ? (double)sum_pno / (double)n_strong : 0.0;
                stats_out->e_mp2_weak = e_mp2_weak;
                stats_out->e_pno_corr = e_pno_corr;
                stats_out->e_ccsd_pno = e_ccsd_pno;
                stats_out->e_t0 = e_t0;
            }
            ret = 0;
        }
    }

dlpno_cleanup:
    gdft_arena_free(amark);
    if (d_pno)
        for (int64_t p = 0; p < npair; p++) {
            free(d_pno[p]);
            free(eps_pno[p]);
            free(t2_pno[p]);
            free(r2_pno[p]);
            free(k_pno[p]);
            free(bvv_pno[p]);
            if (dens_pair)
                free(dens_pair[p]);
        }
    if (t1_pno)
        for (int64_t i = 0; i < o; i++) {
            free(t1_pno[i]);
            free(r1_pno[i]);
        }
    free(pair_strong), free(pair_i), free(pair_j), free(n_pno), free(d_pno), free(eps_pno),
        free(t2_pno), free(r2_pno), free(k_pno), free(bvv_pno), free(dens_pair),
        free(t1_pno), free(r1_pno), free(t2_off), free(t1_off);
    free(t1_can), free(t2_can), free(tau_can), free(r1_can), free(r2_can),
        free(foo), free(fvv), free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
    for (int i = 0; i < CC_DIIS; i++)
        free(d_x[i]), free(d_e[i]);
    return ret;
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
