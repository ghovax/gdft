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
    if (out_eri && m > 128)
        return -1;
    if (m > 512)
        return -1;

    const int64_t m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v, namp = ov + o2 * v2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark amark = gdft_arena_mark();
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *b_vv_a = gdft_take((size_t)(v * nfit * v) * sizeof(double));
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
    int alloc_bad = !bpq || !b_oo || !b_ov || !b_vv || !b_vv_a || !e_oooo || !e_ooov || !e_ovov || !e_oovv_c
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

    /* Build 3-index MO DF tensor bpq(nfit, m, m) and slice into compact O(nfit * N^2) blocks */
    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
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
        for (int64_t a = 0; a < v; a++) {
            const double *src = bp + (o + a) * m + o;
            memcpy(vv_p + a * v, src, (size_t)v * sizeof(double));
            memcpy(b_vv_a + (a * nfit + p) * v, src, (size_t)v * sizeof(double));
        }
    }

    /* Compact <= O(o v^3) MO ERI blocks built directly from 3-index DF factors (zero m^4 or v^4 tensors) */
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

    /* Compact block lookup macros (exact chemical notation (pq|rs)):
     * OOOO(k,i,l,j) = (k i | l j)
     * OOOV(l,c,k,i) = (l c | k i) = (k i | l c)
     * OVOV(i,a,j,b) = (i a | j b)
     * OOVV(k,i,a,c) = (k i | a c)
     * VVVO(a,c,k,d) = (a c | k d) = (k d | a c) */
#define OOOO(k, i, l, j) e_oooo[((k) * o + (i)) * o2 + (l) * o + (j)]
#define OOOV(l, c, k, i) e_ooov[((k) * o + (i)) * ov + (l) * v + (c)]
#define OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define OOVV(k, i, a, c) e_oovv_c[((k) * o + (i)) * v2 + (a) * v + (c)]
#define VVVO(a, c, k, d) e_vvvo[(((a) * v + (c)) * v + (d)) * o + (k)]

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double den = (double)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
                    t2[((i * o + j) * v + a) * v + b] = OVOV(i, a, j, b) / den;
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

        /* Intermediates F_ov, F_oo, F_vv, L_oo, L_vv */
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
                for (int64_t c = 0; c < v; c++)
                    sl += fov[k * v + c] * t1[i * v + c];
                loo[k * o + i] = sl;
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
                for (int64_t k = 0; k < o; k++)
                    sl -= fov[k * v + c] * t1[k * v + a];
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
            /* W_voov[a,k,i,c] and W_vovo[a,k,c,i] via BLAS-3 */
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

        /* T2 RHS: W_oooo * tau */
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);

        /* Direct DF Particle-Particle Ladder (DePrince-Sherrill 2013): zero v^4 allocation!
         * Pure (ac|bd) * tau[i,j,c,d] contracted per (a <= b) tile via O(v^2) thread-private scratch. */
        {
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
        /* Factorized O(o^3 v^3) T1-ladder: -sum_{c,d,k} [(ac|kd) t1[k,b] + (bd|kc) t1[k,a]] tau[i,j,c,d] */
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

        /* W_voov/W_vovo * T2 contractions via 3 BLAS-3 dgemm(ov, ov, ov) calls */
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
                const double d = (double)(w->eps[core + i] - w->eps[core + o + a]) + e_shift;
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
                        const double d = (double)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]) + (cisd ? ec : 0.0);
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
        prev_r = max_r;

        ec = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double tt = t2[((i * o + j) * v + a) * v + b] + (linear ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                        ec += (2.0 * OVOV(i, a, j, b) - OVOV(i, b, j, a)) * tt;
                    }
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

    /* OpenMP-parallel BLAS-3 perturbative (T) triples correction */
    if (triples) {
        const int64_t v3 = v2 * v;
        const int64_t ntrip = o * (o + 1) * (o + 2) / 6;
        const gdft_mark tmark = gdft_arena_mark();
        int64_t *trip_ijk = gdft_take((size_t)(3 * ntrip) * sizeof(int64_t));
        /* Pack e_k_db_c[k, d, b, c] = VVVO(b, d, k, c) for contiguous BLAS-3 dgemm(v, v^2, v) */
        double *ek_dbc = gdft_take((size_t)(o * v3) * sizeof(double));
        if (!trip_ijk || !ek_dbc) {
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
                const double eijk = (double)(w->eps[core + i] + w->eps[core + j] + w->eps[core + k]);
                const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5 : 1.0;
                /* 1. t2[i,j,a,d] * ek[k,d,b,c] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + j) * v2, v, ek_dbc + k * v3, v2, 0.0, w3, v2);
                /* 2. t2[i,k,a,d] * ek[j,d,c,b] -> tmp[a,c,b] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + k) * v2, v, ek_dbc + j * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(a * v + c) * v + b];
                /* 3. t2[j,i,b,d] * ek[k,d,a,c] -> tmp[b,a,c] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + i) * v2, v, ek_dbc + k * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(b * v + a) * v + c];
                /* 4. t2[j,k,b,d] * ek[i,d,c,a] -> tmp[b,c,a] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + k) * v2, v, ek_dbc + i * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(b * v + c) * v + a];
                /* 5. t2[k,i,c,d] * ek[j,d,a,b] -> tmp[c,a,b] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + i) * v2, v, ek_dbc + j * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(c * v + a) * v + b];
                /* 6. t2[k,j,c,d] * ek[i,d,b,a] -> tmp[c,b,a] -> w3[a,b,c] */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + j) * v2, v, ek_dbc + i * v3, v2, 0.0, tmp_abc, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            w3[(a * v + b) * v + c] += tmp_abc[(c * v + b) * v + a];
                /* Hole contractions + disconnected T1 terms */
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
                            const double den = eijk - (double)(w->eps[core + o + a] + w->eps[core + o + b] + w->eps[core + o + c]);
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

    if (!isfinite(ec)) {
        gdft_arena_free(amark);
        free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    /* Materialize full ERI only if an EOM/CC-gradient caller explicitly requests out_eri */
    double *eri_out = NULL;
    if (out_eri) {
        const int64_t m4 = m2 * m2;
        eri_out = malloc((size_t)m4 * sizeof(double));
        if (!eri_out) {
            gdft_arena_free(amark);
            free(t1), free(t2), free(r1), free(r2), free(tau), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m2, nfit, 1.0, bpq, m2, bpq, m2, 0.0, eri_out, m2);
        *out_eri = eri_out;
    }

#undef OOOO
#undef OOOV
#undef OVOV
#undef OOVV
#undef VVVO
    gdft_arena_free(amark);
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

int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr) {
    return gdft_posthf_cc(w, job, mol, triples ? 1 : 0, e_corr);
}

int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr) {
    /* CC/QCI/CI MaxCyc and Convergence override the defaults; non-positive keeps CC_MAXIT/CC_TOL */
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, NULL, NULL, NULL);
}
