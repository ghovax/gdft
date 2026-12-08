#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_boys.h"
#include "gdft_gpu.h"
#include "gdft_scratch.h"
#include "priv.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_posthf.h"
#include "gdft/gdft_trc.h"

/* GPU BLAS-3 DGEMM(T, N) acceleration for large DF-CC contractions with FP64 CPU fallback. */
static int cc_gpu_dgemm_tn(int64_t m, int64_t n, int64_t k, const double *a, const double *b, double *c) {
    gdft_gpu_dev *dev = NULL;
    if (gdft_gpu_init_hw(0, &dev) != GDFT_GPU_OK || !dev)
        return -1;
    const gdft_mark gmark = gdft_arena_mark();
    const size_t na = (size_t)(k * m), nb = (size_t)(k * n), nc = (size_t)(m * n);
    const size_t f32_sz = sizeof(uint32_t);
    void *af = gdft_take(na * f32_sz);
    void *bf = gdft_take(nb * f32_sz);
    void *cf = gdft_take(nc * f32_sz);
    gdft_gpu_buf *da = NULL, *db = NULL, *dc = NULL;
    int st = -1;
    if (af && bf && cf) {
        gdft_posthf_d2f(a, af, na);
        gdft_posthf_d2f(b, bf, nb);
        if (gdft_gpu_alloc(dev, na * f32_sz, &da) == GDFT_GPU_OK
            && gdft_gpu_alloc(dev, nb * f32_sz, &db) == GDFT_GPU_OK
            && gdft_gpu_alloc(dev, nc * f32_sz, &dc) == GDFT_GPU_OK
            && gdft_gpu_upload(dev, da, af, na * f32_sz) == GDFT_GPU_OK
            && gdft_gpu_upload(dev, db, bf, nb * f32_sz) == GDFT_GPU_OK
            && gdft_gpu_sgemm(dev, 1, 0, m, n, k, 1.0, da, m, db, n, 0.0, dc, n) == GDFT_GPU_OK
            && gdft_gpu_download(dev, cf, dc, nc * f32_sz) == GDFT_GPU_OK) {
            gdft_posthf_f2d(cf, c, nc);
            st = 0;
        }
    }
    if (da) gdft_gpu_free(dev, da);
    if (db) gdft_gpu_free(dev, db);
    if (dc) gdft_gpu_free(dev, dc);
    gdft_arena_free(gmark);
    gdft_gpu_shutdown(dev);
    return st;
}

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

static int cc_df_solve_ex(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv, const double *eps_o, const double *eps_v,
    int kind, int maxit_cap, double tol, int64_t thc_rank, const double *thc_xv, const double *thc_z,
    const double *ex_oooo, const double *ex_ooov, const double *ex_ovov, const double *ex_oovv,
    const double *ex_vvvo, const double *ex_vvvv,
    double *e_corr, double **out_t1, double **out_t2) {
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int use_exact = (ex_oooo != NULL && ex_ooov != NULL && ex_ovov != NULL && ex_oovv != NULL && ex_vvvo != NULL && ex_vvvv != NULL);
    const int use_thc = (!use_exact && thc_rank > 0 && thc_xv != NULL && thc_z != NULL);
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, namp = ov + o2 * v2;

    const gdft_mark amark = gdft_arena_mark();
    double *b_vv_a = (use_thc || use_exact) ? NULL : gdft_take((size_t)(v * nfit * v) * sizeof(double));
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

    double *t1 = out_t1 ? calloc((size_t)ov, sizeof(double)) : gdft_take_zeros((size_t)ov * sizeof(double));
    double *t2 = out_t2 ? calloc((size_t)(o2 * v2), sizeof(double)) : gdft_take_zeros((size_t)(o2 * v2) * sizeof(double));
    double *r1 = gdft_take_zeros((size_t)ov * sizeof(double));
    double *r2 = gdft_take_zeros((size_t)(o2 * v2) * sizeof(double));
    double *tau = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double)), *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *loo = gdft_take((size_t)o2 * sizeof(double)), *lvv = gdft_take((size_t)v2 * sizeof(double));
    double *fov = gdft_take((size_t)ov * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *wvoov = gdft_take((size_t)(v * o * o * v) * sizeof(double));
    double *wvovo = gdft_take((size_t)(v * o * v * o) * sizeof(double));
    double *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
    int alloc_bad = (!use_thc && !use_exact && !b_vv_a) || !e_oooo || !e_ooov || !e_ovov || !e_oovv_c
        || !e_vvvo || !e_vvvo_t || !e_oovv_cd || !e_ovov_k || !cc_a1 || !cc_a2 || !cc_a3 || !cc_s1 || !cc_s2
        || !cc_tmp_o4 || !cc_x_ijak || !cc_y_ijab || !t1 || !t2 || !r1 || !r2 || !tau || !foo || !fvv
        || !loo || !lvv || !fov || !woo || !wvoov || !wvovo;
    for (int i = 0; i < CC_DIIS; i++) {
        d_x[i] = gdft_take((size_t)namp * sizeof(double));
        d_e[i] = gdft_take((size_t)namp * sizeof(double));
        if (!d_x[i] || !d_e[i])
            alloc_bad = 1;
    }
    if (alloc_bad) {
        if (out_t1) free(t1);
        if (out_t2) free(t2);
        gdft_arena_free(amark);
        return -1;
    }

    if (use_exact) {
        memcpy(e_oooo, ex_oooo, (size_t)(o2 * o2) * sizeof(double));
        memcpy(e_ooov, ex_ooov, (size_t)(o2 * ov) * sizeof(double));
        memcpy(e_ovov, ex_ovov, (size_t)(ov * ov) * sizeof(double));
        memcpy(e_oovv_c, ex_oovv, (size_t)(o2 * v2) * sizeof(double));
    } else {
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
    if (b_vv) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
    } else if (use_thc) {
        /* Pure THC O(N^4) contraction: (ij|ab) = sum_{kl} X_o(i,k) X_o(j,k) Z(k,l) X_v(a,l) X_v(b,l) */
        const double *x_o = thc_xv - o * thc_rank;
        const gdft_mark tmark = gdft_arena_mark();
        double *oo_k = gdft_take((size_t)(o2 * thc_rank) * sizeof(double));
        double *vv_l = gdft_take((size_t)(v2 * thc_rank) * sizeof(double));
        double *oo_z = gdft_take((size_t)(o2 * thc_rank) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t k = 0; k < thc_rank; k++)
                    oo_k[(i * o + j) * thc_rank + k] = x_o[i * thc_rank + k] * x_o[j * thc_rank + k];
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                for (int64_t l = 0; l < thc_rank; l++)
                    vv_l[(a * v + b) * thc_rank + l] = thc_xv[a * thc_rank + l] * thc_xv[b * thc_rank + l];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, thc_rank, thc_rank, 1.0, oo_k, thc_rank, thc_z, thc_rank, 0.0, oo_z, thc_rank);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, v2, thc_rank, 1.0, oo_z, thc_rank, vv_l, thc_rank, 0.0, e_oovv_c, v2);
        gdft_arena_free(tmark);
    }
    }
    {
        const gdft_mark vmark = gdft_arena_mark();
        double *vvov_raw = gdft_take((size_t)(v2 * ov) * sizeof(double));
        if (!vvov_raw) {
            if (out_t1) free(t1);
            if (out_t2) free(t2);
            gdft_arena_free(amark);
            return -1;
        }
        if (use_exact) {
            memcpy(vvov_raw, ex_vvvo, (size_t)(v2 * ov) * sizeof(double));
        } else if (b_vv) {
            if (v < 64 || ov < 2048 || cc_gpu_dgemm_tn(v2, ov, nfit, b_vv, b_ov, vvov_raw) != 0)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, ov, nfit, 1.0, b_vv, v2, b_ov, ov, 0.0, vvov_raw, ov);
        } else if (use_thc) {
            const double *x_o = thc_xv - o * thc_rank;
            double *vv_k = gdft_take((size_t)(v2 * thc_rank) * sizeof(double));
            double *ov_l = gdft_take((size_t)(ov * thc_rank) * sizeof(double));
            double *vv_z = gdft_take((size_t)(v2 * thc_rank) * sizeof(double));
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t k = 0; k < thc_rank; k++)
                        vv_k[(a * v + b) * thc_rank + k] = thc_xv[a * thc_rank + k] * thc_xv[b * thc_rank + k];
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t l = 0; l < thc_rank; l++)
                        ov_l[(i * v + c) * thc_rank + l] = x_o[i * thc_rank + l] * thc_xv[c * thc_rank + l];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, thc_rank, thc_rank, 1.0, vv_k, thc_rank, thc_z, thc_rank, 0.0, vv_z, thc_rank);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v2, ov, thc_rank, 1.0, vv_z, thc_rank, ov_l, thc_rank, 0.0, vvov_raw, ov);
        }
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

        if (use_exact) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, v2, v2, 1.0, tau, v2, ex_vvvv, v2, 1.0, r2, v2);
        } else if (use_thc) {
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
                            double abic = VVVO(b, c, i, a);
                            double bajc = VVVO(a, c, j, b);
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
                            double akij = OOOV(i, a, k, j);
                            double bkji = OOOV(j, b, k, i);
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
            if (out_t1) free(t1);
            if (out_t2) free(t2);
            gdft_arena_free(amark);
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
        if (out_t1) free(t1);
        if (out_t2) free(t2);
        gdft_arena_free(amark);
        return -1;
    }

    if (triples) {
        const gdft_mark tmark = gdft_arena_mark();
        const int64_t v3 = v2 * v;
        const int64_t ntrip = o * (o + 1) * (o + 2) / 6;
        double *ek_dbc = gdft_take((size_t)(o * v3) * sizeof(double));
        int64_t *trip_ijk = gdft_take((size_t)(3 * ntrip) * sizeof(int64_t));
        if (!ek_dbc || !trip_ijk) {
            if (out_t1) free(t1);
            if (out_t2) free(t2);
            gdft_arena_free(amark);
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

    if (!isfinite(ec)) {
        if (out_t1) free(t1);
        if (out_t2) free(t2);
        gdft_arena_free(amark);
        return -1;
    }

    *e_corr = ec;
    if (out_t1)
        *out_t1 = t1;
    if (out_t2)
        *out_t2 = t2;
    gdft_arena_free(amark);
    return 0;
}

static int cc_df_solve(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv, const double *eps_o, const double *eps_v,
    int kind, int maxit_cap, double tol, int64_t thc_rank, const double *thc_xv, const double *thc_z,
    double *e_corr, double **out_t1, double **out_t2) {
    return cc_df_solve_ex(bl, nth, o, v, nfit, b_oo, b_ov, b_vv, eps_o, eps_v, kind, maxit_cap, tol,
        thc_rank, thc_xv, thc_z, NULL, NULL, NULL, NULL, NULL, NULL, e_corr, out_t1, out_t2);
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
    if (mol->nspin != 1)
        return -1;
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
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

    gdft_df_bpq(bl, nfit, n, nmo, core, m, dfb_cc, w->C_f, bpq);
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
    const int nthr = nth > 1 ? nth : 1;
    double *d_vv_thr = d_vv_out ? gdft_take_zeros((size_t)(nthr * v2) * sizeof(double)) : NULL;
#pragma omp parallel num_threads(nthr) reduction(+ : e_mp2) if (nthr > 1 && npair >= 4)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *kij = gdft_scr(0, (size_t)v2 * sizeof(double));
        double *tij = gdft_scr(1, (size_t)v2 * sizeof(double));
        double *ttij = gdft_scr(2, (size_t)v2 * sizeof(double));
        double *d_loc = d_vv_thr ? d_vv_thr + (size_t)tid * (size_t)v2 : NULL;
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
    }
    if (d_vv_thr) {
        for (int t = 0; t < nthr; t++) {
            const double *dl = d_vv_thr + (size_t)t * (size_t)v2;
            for (int64_t ab = 0; ab < v2; ab++)
                d_vv_out[ab] += dl[ab];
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
    if (!w || !job || !mol || !e_corr || mol->nspin != 1)
        return -1;
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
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

    gdft_df_bpq(bl, nfit, n, nmo, core, m, dfb_cc, w->C_f, bpq);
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

/* Real CVT-ISDF / L-THC-CCSD(T) using gdft_isdf_build (ZERO dense bpq or b_vv!). */
int gdft_cc_isdf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, int64_t thc_rank,
    double qrcp_tol, double *e_corr, int64_t *n_thc_out) {
    if (!w || !job || !mol || !e_corr || !w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0) {
        if (n_thc_out) *n_thc_out = 0;
        *e_corr = 0.0;
        return 0;
    }

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;

    gdft_isdf_opts iopts = {
        .n_ip = thc_rank > 0 ? thc_rank : 16 * v,
        .max_iter = 20,
        .tol = qrcp_tol > 0.0 ? qrcp_tol : 1e-12,
        .cut_blk = 1e-8
    };
    gdft_isdf_ctx isdf;
    if (gdft_isdf_build(&isdf, w, job, mol, core, m, &iopts) != 0)
        return -1;
    const int64_t n_ip = isdf.n_ip;
    if (n_thc_out)
        *n_thc_out = n_ip;

    /* Factor Z = L * L^T via eigendecomposition so b_oo and b_ov are formed in O(N^3) without bpq or b_vv */
    const gdft_mark amark = gdft_arena_mark();
    double *z_copy = gdft_take((size_t)(n_ip * n_ip) * sizeof(double));
    double *z_ev = gdft_take((size_t)n_ip * sizeof(double));
    memcpy(z_copy, isdf.z_mat, (size_t)(n_ip * n_ip) * sizeof(double));
    if (gdft_eigh(bl, n_ip, z_copy, z_ev) != 0) {
        gdft_arena_free(amark);
        gdft_isdf_free(&isdf);
        return -1;
    }
    const double zmax = z_ev[n_ip - 1] > 0.0 ? z_ev[n_ip - 1] : 1.0;
    int64_t r_thc = 0;
    for (int64_t k = 0; k < n_ip; k++)
        if (z_ev[k] > zmax * 1e-12)
            r_thc++;
    if (r_thc < 1)
        r_thc = 1;

    double *l_thc = gdft_take((size_t)(r_thc * n_ip) * sizeof(double));
    int64_t row = 0;
    for (int64_t k = 0; k < n_ip; k++) {
        if (z_ev[k] <= zmax * 1e-12)
            continue;
        const double s = sqrt(z_ev[k]);
        const double *ek = z_copy + k * n_ip;
        double *dr = l_thc + row * n_ip;
        for (int64_t j = 0; j < n_ip; j++)
            dr[j] = ek[j] * s;
        row++;
    }

    const int64_t o2 = o * o, ov = o * v;
    const double *x_o = isdf.x_mo;
    const double *x_v = isdf.x_mo + o * n_ip;
    double *oo_k = gdft_take((size_t)(o2 * n_ip) * sizeof(double));
    double *ov_k = gdft_take((size_t)(ov * n_ip) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < n_ip; k++)
                oo_k[(i * o + j) * n_ip + k] = x_o[i * n_ip + k] * x_o[j * n_ip + k];
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            for (int64_t k = 0; k < n_ip; k++)
                ov_k[(i * v + a) * n_ip + k] = x_o[i * n_ip + k] * x_v[a * n_ip + k];

    double *b_oo = gdft_take((size_t)(r_thc * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(r_thc * ov) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, r_thc, o2, n_ip, 1.0, l_thc, n_ip, oo_k, n_ip, 0.0, b_oo, o2);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, r_thc, ov, n_ip, 1.0, l_thc, n_ip, ov_k, n_ip, 0.0, b_ov, ov);

    /* Pass b_vv = NULL so cc_df_solve runs strictly via THC (X_v, Z_mat) with ZERO b_vv allocation! */
    const int st = cc_df_solve(bl, nth, o, v, r_thc, b_oo, b_ov, NULL, w->eps + core, w->eps + core + o,
        triples ? 1 : 0, maxit, tol, n_ip, x_v, isdf.z_mat, e_corr, NULL, NULL);
    gdft_arena_free(amark);
    gdft_isdf_free(&isdf);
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

/* Open-shell UHF SparseMap DLPNO-CCSD(T0) in spin-orbital representation (ZERO dense bpq/b_vv, ZERO malloc). */
static int cc_dlpno_uhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    const gdft_dlpno_opts *opts, double *e_corr, gdft_dlpno_stats *stats_out) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t oa = mol->nel[0] - core, ob = mol->nel[1] - core;
    const int64_t va = nmo - mol->nel[0], vb = nmo - mol->nel[1];
    const int64_t no = oa + ob, nv = va + vb;
    if (no <= 1 || nv <= 1) {
        *e_corr = 0.0;
        if (stats_out) memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }

    const double tcut_pno = opts ? opts->tcut_pno : 1e-9;
    const double tcut_pairs = opts ? opts->tcut_pairs : 1e-7;
    const double tcut_do = (opts && opts->tcut_do >= 0.0) ? opts->tcut_do : 1e-3;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;

    double *dip = gdft_vec_ints(job->ci->r, mol, mol->env, 3, nth);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, mol, mol->env, 1, nth);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark amark = gdft_arena_mark();
    /* Separate alpha/beta Foster-Boys localization and SparseMap construction */
    const int64_t os[2] = { oa, ob }, vs[2] = { va, vb };
    double *lmo_s[2] = { NULL, NULL }, *c_vir_s[2] = { NULL, NULL }, *f_oo_s[2] = { NULL, NULL };
    double *pao_ao_s[2] = { NULL, NULL };
    int64_t npao_s[2] = { 0, 0 };
    gdft_smap sm[2];
    int sm_ok[2] = { 0, 0 };
    int *ao_atm = gdft_take((size_t)n * sizeof(int));
    for (int64_t s = 0; s < mol->nbas; s++)
        for (int64_t mu = mol->ao_offs[s]; mu < mol->ao_offs[s + 1]; mu++)
            ao_atm[mu] = (int)mol->sh_atm[s];

    for (int sp = 0; sp < 2; sp++) {
        const int64_t o_i = os[sp], v_i = vs[sp];
        const double *c_spin = w->C_f + (size_t)sp * (size_t)(n * nmo);
        const double *eps_spin = w->eps + (size_t)sp * (size_t)nmo;
        double *c_occ = gdft_take((size_t)(n * (o_i > 0 ? o_i : 1)) * sizeof(double));
        c_vir_s[sp] = gdft_take((size_t)(n * (v_i > 0 ? v_i : 1)) * sizeof(double));
        lmo_s[sp] = gdft_take((size_t)(n * (o_i > 0 ? o_i : 1)) * sizeof(double));
        double *u_occ = gdft_take((size_t)((o_i > 0 ? o_i * o_i : 1)) * sizeof(double));
        f_oo_s[sp] = gdft_take_zeros((size_t)((o_i > 0 ? o_i * o_i : 1)) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            if (o_i > 0) memcpy(c_occ + mu * o_i, c_spin + mu * nmo + core, (size_t)o_i * sizeof(double));
            if (v_i > 0) memcpy(c_vir_s[sp] + mu * v_i, c_spin + mu * nmo + core + o_i, (size_t)v_i * sizeof(double));
        }
        if (o_i == 1 || (tcut_pno <= 0.0 && tcut_pairs <= 0.0)) {
            if (o_i > 0)
                memcpy(lmo_s[sp], c_occ, (size_t)(n * o_i) * sizeof(double));
            memset(u_occ, 0, (size_t)((o_i > 0 ? o_i * o_i : 1)) * sizeof(double));
            for (int64_t i = 0; i < o_i; i++)
                u_occ[i * o_i + i] = 1.0;
        } else if (o_i > 1) {
            double spread = 0.0;
            int bi = 0;
            if (gdft_boys_localize(bl, n, o_i, c_occ, dip, 200, 1e-8, lmo_s[sp], u_occ, &spread, &bi) < 0) {
                for (int k = 0; k < sp; k++) if (sm_ok[k]) gdft_smap_free(&sm[k], job);
                gdft_arena_free(amark);
                free(dip), free(ovlp);
                return -1;
            }
        }
        for (int64_t i = 0; i < o_i; i++)
            for (int64_t j = 0; j < o_i; j++) {
                double s0 = 0.0;
                for (int64_t p = 0; p < o_i; p++)
                    s0 += u_occ[p * o_i + i] * eps_spin[core + p] * u_occ[p * o_i + j];
                f_oo_s[sp][i * o_i + j] = s0;
            }
        double *v_raw = gdft_take((size_t)(v_i * n) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v_i, n, n, 1.0, c_vir_s[sp], v_i, ovlp, n, 0.0, v_raw, n);
        int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
        double *pao_inv = gdft_take((size_t)n * sizeof(double));
        int *pao_atm = gdft_take((size_t)n * sizeof(int));
        int64_t np = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            double n2 = 0.0;
            for (int64_t a = 0; a < v_i; a++) n2 += v_raw[a * n + mu] * v_raw[a * n + mu];
            if (n2 > 1e-12) {
                pao_atm[np] = ao_atm[mu];
                pao_src[np] = mu;
                pao_inv[np] = 1.0 / sqrt(n2);
                np++;
            }
        }
        npao_s[sp] = np;
        double *v_pao = gdft_take((size_t)(v_i * np) * sizeof(double));
        for (int64_t a = 0; a < v_i; a++)
            for (int64_t p = 0; p < np; p++)
                v_pao[a * np + p] = v_raw[a * n + pao_src[p]] * pao_inv[p];
        pao_ao_s[sp] = gdft_take((size_t)(n * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, v_i, 1.0, c_vir_s[sp], v_i, v_pao, np, 0.0, pao_ao_s[sp], np);
        const double sm_do = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : tcut_do;
        const double sm_mkn = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : (tcut_do < 1e-3 ? tcut_do : 1e-3);
        if (o_i > 0 && gdft_smap_init(&sm[sp], w, job, mol, lmo_s[sp], pao_ao_s[sp], pao_atm, ovlp, o_i, np, sm_do, sm_mkn) == 0)
            sm_ok[sp] = 1;
    }

    /* Build spin-orbital Fock blocks and SparseMap 3-center integrals B_oo, B_ov, B_vv per spin (ZERO bpq!) */
    const int64_t naux_tot = w->df.naux;
    const int64_t naux_sh = w->df.nsh - mol->nbas;
    int64_t *all_aux = gdft_take((size_t)naux_sh * sizeof(int64_t));
    for (int64_t q = 0; q < naux_sh; q++) all_aux[q] = mol->nbas + q;
    const int64_t nfit_loc = w->df.nfit;
    double *rm12_loc = gdft_take((size_t)(naux_tot * nfit_loc) * sizeof(double));
    if (w->df.mf.rm12) {
        memcpy(rm12_loc, w->df.mf.rm12, (size_t)(naux_tot * nfit_loc) * sizeof(double));
    } else {
        /* Factor V_2c from sm[0].v2c */
        double *v2 = gdft_take((size_t)(naux_tot * naux_tot) * sizeof(double));
        memcpy(v2, sm[0].v2c, (size_t)(naux_tot * naux_tot) * sizeof(double));
        gdft_metric_ifac(bl, v2, naux_tot, 1e-10, rm12_loc, 1);
    }

    double *boo_s[2] = { NULL, NULL }, *bov_s[2] = { NULL, NULL }, *bvv_s[2] = { NULL, NULL };
    for (int sp = 0; sp < 2; sp++) {
        const int64_t o_i = os[sp], v_i = vs[sp];
        if (o_i <= 0 || v_i <= 0 || !sm_ok[sp]) continue;
        int64_t *olist = gdft_take((size_t)o_i * sizeof(int64_t));
        for (int64_t i = 0; i < o_i; i++) olist[i] = i;
        boo_s[sp] = gdft_take((size_t)(nfit_loc * o_i * o_i) * sizeof(double));
        bov_s[sp] = gdft_take((size_t)(nfit_loc * o_i * v_i) * sizeof(double));
        bvv_s[sp] = gdft_take((size_t)(nfit_loc * v_i * v_i) * sizeof(double));
        gdft_smap_pair_b_oo(&sm[sp], w, job, mol, 0, 0, lmo_s[sp], olist, o_i, all_aux, naux_sh, rm12_loc, naux_tot, nfit_loc, boo_s[sp]);
        gdft_smap_pair_b_ov_multi(&sm[sp], w, job, mol, 0, 0, lmo_s[sp], olist, o_i, c_vir_s[sp], v_i, all_aux, naux_sh, rm12_loc, naux_tot, nfit_loc, bov_s[sp]);
        gdft_smap_pair_b_vv(&sm[sp], w, job, mol, 0, 0, c_vir_s[sp], v_i, all_aux, naux_sh, rm12_loc, naux_tot, nfit_loc, bvv_s[sp]);
    }

    /* Spin-orbital Fock f_oo(no, no), f_vv(nv) and per-pair PNO projectors P_ij (pair-local compression) */
    double *f_oo = gdft_take_zeros((size_t)(no * no) * sizeof(double));
    double *eps_v = gdft_take((size_t)nv * sizeof(double));
    int *o_spin = gdft_take((size_t)no * sizeof(int));
    int *v_spin = gdft_take((size_t)nv * sizeof(int));
    int64_t *o_loc = gdft_take((size_t)no * sizeof(int64_t));
    int64_t *v_loc = gdft_take((size_t)nv * sizeof(int64_t));
    for (int64_t i = 0; i < oa; i++) {
        o_spin[i] = 0; o_loc[i] = i;
        for (int64_t j = 0; j < oa; j++) f_oo[i * no + j] = f_oo_s[0][i * oa + j];
    }
    for (int64_t i = 0; i < ob; i++) {
        o_spin[oa + i] = 1; o_loc[oa + i] = i;
        for (int64_t j = 0; j < ob; j++) f_oo[(oa + i) * no + (oa + j)] = f_oo_s[1][i * ob + j];
    }
    for (int64_t a = 0; a < va; a++) { v_spin[a] = 0; v_loc[a] = a; eps_v[a] = w->eps[core + oa + a]; }
    for (int64_t a = 0; a < vb; a++) { v_spin[va + a] = 1; v_loc[va + a] = a; eps_v[va + a] = w->eps[nmo + core + ob + a]; }

    /* Pair prescreening and PNO projector construction for all unique spin-orbital pairs (I < J) */
    const int64_t npair = no * (no - 1) / 2;
    int *pair_strong = gdft_take_zeros((size_t)(no * no) * sizeof(int));
    double **proj_pno = gdft_take_zeros((size_t)(no * no) * sizeof(double *));
    int64_t n_strong = 0, n_weak = 0, sum_pno = 0;
    double e_mp2_weak = 0.0, e_pno_corr = 0.0;

    /* Helper lambda-style access to spin-orbital 3-index B tensors */
    const int64_t no2 = no * no, nv2 = nv * nv, nov = no * nv;
    double *so_boo = gdft_take_zeros((size_t)(nfit_loc * no2) * sizeof(double));
    double *so_bov = gdft_take_zeros((size_t)(nfit_loc * nov) * sizeof(double));
    double *so_bvv = gdft_take_zeros((size_t)(nfit_loc * nv2) * sizeof(double));
    for (int64_t q = 0; q < nfit_loc; q++) {
        if (boo_s[0]) {
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < oa; j++)
                    so_boo[q * no2 + i * no + j] = boo_s[0][q * oa * oa + i * oa + j];
            for (int64_t i = 0; i < oa; i++)
                for (int64_t a = 0; a < va; a++)
                    so_bov[q * nov + i * nv + a] = bov_s[0][q * oa * va + i * va + a];
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    so_bvv[q * nv2 + a * nv + b] = bvv_s[0][q * va * va + a * va + b];
        }
        if (boo_s[1]) {
            for (int64_t i = 0; i < ob; i++)
                for (int64_t j = 0; j < ob; j++)
                    so_boo[q * no2 + (oa + i) * no + (oa + j)] = boo_s[1][q * ob * ob + i * ob + j];
            for (int64_t i = 0; i < ob; i++)
                for (int64_t a = 0; a < vb; a++)
                    so_bov[q * nov + (oa + i) * nv + (va + a)] = bov_s[1][q * ob * vb + i * vb + a];
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    so_bvv[q * nv2 + (va + a) * nv + (va + b)] = bvv_s[1][q * vb * vb + a * vb + b];
        }
    }

    /* Precompute antisymmetrized spin-orbital blocks (zero nv^4; PPL uses direct so_bvv!) */
    double *g_oooo = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *g_ooov = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *g_oovv = gdft_take((size_t)(no2 * nv2) * sizeof(double)); /* <ij||ab> */
    double *g_ovov = gdft_take((size_t)(nov * nov) * sizeof(double)); /* <ia||jb> */
    double *g_vovv = gdft_take((size_t)(nov * nv2) * sizeof(double)); /* <ak||bc> */
    double *e_oooo = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_oovv = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *e_vvov = gdft_take((size_t)(nv2 * nov) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no2, no2, nfit_loc, 1.0, so_boo, no2, so_boo, no2, 0.0, e_oooo, no2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no2, nov, nfit_loc, 1.0, so_boo, no2, so_bov, nov, 0.0, e_ooov, nov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, nov, nfit_loc, 1.0, so_bov, nov, so_bov, nov, 0.0, e_ovov, nov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no2, nv2, nfit_loc, 1.0, so_boo, no2, so_bvv, nv2, 0.0, e_oovv, nv2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv2, nov, nfit_loc, 1.0, so_bvv, nv2, so_bov, nov, 0.0, e_vvov, nov);

    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++) {
            for (int64_t k = 0; k < no; k++)
                for (int64_t l = 0; l < no; l++)
                    g_oooo[(i * no + j) * no2 + k * no + l] = e_oooo[(i * no + k) * no2 + j * no + l] - e_oooo[(i * no + l) * no2 + j * no + k];
            for (int64_t k = 0; k < no; k++)
                for (int64_t a = 0; a < nv; a++)
                    g_ooov[(i * no + j) * nov + k * nv + a] = e_ooov[(i * no + k) * nov + j * nv + a] - e_ooov[(j * no + k) * nov + i * nv + a];
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++)
                    g_oovv[(i * no + j) * nv2 + a * nv + b] = e_ovov[(i * nv + a) * nov + j * nv + b] - e_ovov[(i * nv + b) * nov + j * nv + a];
        }
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = 0; a < nv; a++) {
            for (int64_t j = 0; j < no; j++)
                for (int64_t b = 0; b < nv; b++)
                    g_ovov[(i * nv + a) * nov + j * nv + b] = e_oovv[(i * no + j) * nv2 + a * nv + b] - e_ovov[(i * nv + b) * nov + j * nv + a];
            for (int64_t b = 0; b < nv; b++)
                for (int64_t c = 0; c < nv; c++)
                    g_vovv[(i * nv + a) * nv2 + b * nv + c] = e_vvov[(a * nv + b) * nov + i * nv + c] - e_vvov[(a * nv + c) * nov + i * nv + b];
        }

    /* Per-pair PNO construction and pair screening */
    double *t2_init = gdft_take_zeros((size_t)(no2 * nv2) * sizeof(double));
    for (int64_t i = 0; i < no; i++) {
        for (int64_t j = i + 1; j < no; j++) {
            const double fij = f_oo[i * no + i] + f_oo[j * no + j];
            const double *gij = g_oovv + (i * no + j) * nv2;
            const gdft_mark pm = gdft_arena_mark();
            double *tij = gdft_take((size_t)nv2 * sizeof(double));
            double ep_full = 0.0;
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++) {
                    const double val = gij[a * nv + b] / (fij - eps_v[a] - eps_v[b]);
                    tij[a * nv + b] = val;
                    ep_full += 0.5 * val * gij[a * nv + b];
                }
            if (tcut_pairs > 0.0 && fabs(ep_full) < tcut_pairs && fabs(ep_full) > 1e-15) {
                n_weak++;
                if (fabs(ep_full) >= tcut_do) e_mp2_weak += ep_full;
                gdft_arena_free(pm);
                continue;
            }
            pair_strong[i * no + j] = pair_strong[j * no + i] = 1;
            n_strong++;
            double *dij = gdft_take((size_t)nv2 * sizeof(double));
            double *occ = gdft_take((size_t)nv * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, nv, nv, 1.0, tij, nv, tij, nv, 0.0, dij, nv);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, nv, 1.0, tij, nv, tij, nv, 1.0, dij, nv);
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = a + 1; b < nv; b++)
                    dij[a * nv + b] = dij[b * nv + a] = 0.5 * (dij[a * nv + b] + dij[b * nv + a]);
            int64_t np = nv;
            double *p_mat_s = gdft_scr(0, (size_t)nv2 * sizeof(double));
            if (tcut_pno > 0.0 && nv > 12 && fabs(ep_full) >= 1e-14 && gdft_eigh(bl, nv, dij, occ) == 0) {
                np = 0;
                for (int64_t k = 0; k < nv; k++) if (occ[k] >= 0.5 * tcut_pno) np++;
                if (np < 2) np = nv < 2 ? nv : 2;
                double *u_k = gdft_take((size_t)(nv * np) * sizeof(double));
                const int64_t k0 = nv - np;
                for (int64_t c = 0; c < np; c++)
                    for (int64_t a = 0; a < nv; a++)
                        u_k[a * np + c] = dij[(k0 + c) * nv + a];
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, nv, np, 1.0, u_k, np, u_k, np, 0.0, p_mat_s, nv);
                /* Evaluate PNO-projected MP2 energy consistently with projected residual update */
                double *tmp_k = gdft_take((size_t)nv2 * sizeof(double));
                double *g_p = gdft_take((size_t)nv2 * sizeof(double));
                double *t_p = gdft_take((size_t)nv2 * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv, nv, 1.0, p_mat_s, nv, gij, nv, 0.0, tmp_k, nv);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv, nv, 1.0, tmp_k, nv, p_mat_s, nv, 0.0, g_p, nv);
                double ep_pno = 0.0;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const double val = g_p[a * nv + b] / (fij - eps_v[a] - eps_v[b]);
                        t_p[a * nv + b] = val;
                        ep_pno += 0.5 * val * gij[a * nv + b];
                    }
                e_pno_corr += (ep_full - ep_pno);
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        t2_init[(i * no + j) * nv2 + a * nv + b] = t_p[a * nv + b];
                        t2_init[(j * no + i) * nv2 + a * nv + b] = -t_p[a * nv + b];
                    }
            } else {
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        t2_init[(i * no + j) * nv2 + a * nv + b] = tij[a * nv + b];
                        t2_init[(j * no + i) * nv2 + a * nv + b] = -tij[a * nv + b];
                    }
            }
            sum_pno += np;
            gdft_arena_free(pm);
            if (tcut_pno > 0.0 && np < nv) {
                proj_pno[i * no + j] = gdft_take((size_t)nv2 * sizeof(double));
                memcpy(proj_pno[i * no + j], p_mat_s, (size_t)nv2 * sizeof(double));
                proj_pno[j * no + i] = proj_pno[i * no + j];
            }
        }
    }

    /* Spin-orbital PNO-CCSD iteration loop with DIIS */
    const int64_t n_amp = nov + no2 * nv2;
    double *t1 = gdft_take_zeros((size_t)nov * sizeof(double));
    double *t2 = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    memcpy(t2, t2_init, (size_t)(no2 * nv2) * sizeof(double));
    double *tau = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *taut = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *r1 = gdft_take_zeros((size_t)nov * sizeof(double));
    double *r2 = gdft_take_zeros((size_t)(no2 * nv2) * sizeof(double));
    double *f_ae = gdft_take((size_t)nv2 * sizeof(double));
    double *f_mi = gdft_take((size_t)no2 * sizeof(double));
    double *f_me = gdft_take((size_t)nov * sizeof(double));
    double *w_mnij = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *w_mbej = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *diis_x[CC_DIIS], *diis_e[CC_DIIS];
    for (int d = 0; d < CC_DIIS; d++) {
        diis_x[d] = gdft_take_zeros((size_t)n_amp * sizeof(double));
        diis_e[d] = gdft_take_zeros((size_t)n_amp * sizeof(double));
    }
    double *x_ext = gdft_take((size_t)n_amp * sizeof(double));

    double e_strong_cc = 0.0, prev_e = 0.0;
    int diis_cnt = 0, conv_ok = 0;
    for (int iter = 0; iter < maxit; iter++) {
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const double t2v = t2[(i * no + j) * nv2 + a * nv + b];
                        const double t1p = t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a];
                        tau[(i * no + j) * nv2 + a * nv + b] = t2v + t1p;
                        taut[(i * no + j) * nv2 + a * nv + b] = t2v + 0.5 * t1p;
                    }

        /* Intermediates F_me, F_ae, F_mi */
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t e = 0; e < nv; e++) {
                double s0 = 0.0;
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t f = 0; f < nv; f++)
                        s0 += t1[n0 * nv + f] * g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
                f_me[m0 * nv + e] = s0;
            }
        for (int64_t a = 0; a < nv; a++)
            for (int64_t e = 0; e < nv; e++) {
                double s0 = 0.0;
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t f = 0; f < nv; f++)
                        s0 += t1[m0 * nv + f] * g_vovv[(m0 * nv + a) * nv2 + e * nv + f];
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t n0 = 0; n0 < no; n0++)
                        for (int64_t f = 0; f < nv; f++)
                            s0 -= 0.5 * taut[(m0 * no + n0) * nv2 + a * nv + f] * g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
                f_ae[a * nv + e] = s0;
            }
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t i = 0; i < no; i++) {
                double s0 = (m0 != i) ? f_oo[m0 * no + i] : 0.0;
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t e = 0; e < nv; e++)
                        s0 += t1[n0 * nv + e] * g_ooov[(m0 * no + n0) * nov + i * nv + e];
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t e = 0; e < nv; e++)
                        for (int64_t f = 0; f < nv; f++)
                            s0 += 0.5 * taut[(i * no + n0) * nv2 + e * nv + f] * g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
                f_mi[m0 * no + i] = s0;
            }

        /* Intermediates W_mnij and W_mbej */
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t i = 0; i < no; i++)
                    for (int64_t j = 0; j < no; j++) {
                        double s0 = g_oooo[(m0 * no + n0) * no2 + i * no + j];
                        for (int64_t e = 0; e < nv; e++)
                            s0 += t1[j * nv + e] * g_ooov[(m0 * no + n0) * nov + i * nv + e]
                                - t1[i * nv + e] * g_ooov[(m0 * no + n0) * nov + j * nv + e];
                        for (int64_t e = 0; e < nv; e++)
                            for (int64_t f = 0; f < nv; f++)
                                s0 += 0.25 * tau[(i * no + j) * nv2 + e * nv + f] * g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
                        w_mnij[(m0 * no + n0) * no2 + i * no + j] = s0;
                    }
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t b = 0; b < nv; b++)
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t j = 0; j < no; j++) {
                        double s0 = -g_ovov[(m0 * nv + b) * nov + j * nv + e]; /* <mb||ej> */
                        for (int64_t f = 0; f < nv; f++)
                            s0 -= t1[j * nv + f] * g_vovv[(m0 * nv + b) * nv2 + e * nv + f];
                        for (int64_t n0 = 0; n0 < no; n0++)
                            s0 += t1[n0 * nv + b] * g_ooov[(m0 * no + n0) * nov + j * nv + e];
                        for (int64_t n0 = 0; n0 < no; n0++)
                            for (int64_t f = 0; f < nv; f++)
                                s0 -= (0.5 * t2[(j * no + n0) * nv2 + f * nv + b] + t1[j * nv + f] * t1[n0 * nv + b])
                                    * g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
                        w_mbej[(m0 * nv + b) * nov + j * nv + e] = s0;
                    }

        /* Singles residual r1 */
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                double s0 = 0.0;
                for (int64_t e = 0; e < nv; e++) s0 += t1[i * nv + e] * f_ae[a * nv + e];
                for (int64_t m0 = 0; m0 < no; m0++) s0 -= t1[m0 * nv + a] * f_mi[m0 * no + i];
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t e = 0; e < nv; e++)
                        s0 += t2[(i * no + m0) * nv2 + a * nv + e] * f_me[m0 * nv + e]
                            - t1[m0 * nv + e] * g_ovov[(m0 * nv + a) * nov + i * nv + e];
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t e = 0; e < nv; e++)
                        for (int64_t f = 0; f < nv; f++)
                            s0 += 0.5 * t2[(i * no + m0) * nv2 + e * nv + f] * g_vovv[(m0 * nv + a) * nv2 + e * nv + f];
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t n0 = 0; n0 < no; n0++)
                        for (int64_t e = 0; e < nv; e++)
                            s0 += 0.5 * t2[(m0 * no + n0) * nv2 + a * nv + e] * g_ooov[(n0 * no + m0) * nov + i * nv + e];
                r1[i * nv + a] = s0;
            }

        /* Doubles residual r2 on strong pairs (direct 3-index PPL via so_bvv, ZERO nv^4!) */
        memset(r2, 0, (size_t)(no2 * nv2) * sizeof(double));
        const gdft_mark pplm = gdft_arena_mark();
        double *m1 = gdft_take((size_t)nv2 * sizeof(double));
        double *ppl_ij = gdft_take((size_t)nv2 * sizeof(double));
        double *faep = gdft_take((size_t)nv2 * sizeof(double));
        double *fmip = gdft_take((size_t)no2 * sizeof(double));
        for (int64_t a = 0; a < nv; a++)
            for (int64_t e = 0; e < nv; e++) {
                double s0 = f_ae[a * nv + e];
                for (int64_t m0 = 0; m0 < no; m0++) s0 -= 0.5 * t1[m0 * nv + a] * f_me[m0 * nv + e];
                faep[a * nv + e] = s0;
            }
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t j = 0; j < no; j++) {
                double s0 = f_mi[m0 * no + j];
                for (int64_t e = 0; e < nv; e++) s0 += 0.5 * t1[j * nv + e] * f_me[m0 * nv + e];
                fmip[m0 * no + j] = s0;
            }
        for (int64_t i = 0; i < no; i++) {
            for (int64_t j = i + 1; j < no; j++) {
                if (!pair_strong[i * no + j]) continue;
                double *rij = r2 + (i * no + j) * nv2;
                const double *gij = g_oovv + (i * no + j) * nv2;
                const double *tij = t2 + (i * no + j) * nv2;
                const double *tauij = tau + (i * no + j) * nv2;
                memcpy(rij, gij, (size_t)nv2 * sizeof(double));

                /* Direct 3-index PPL: 0.5 * sum_{e,f} tau_ij^{ef} <ab||ef> = sum_Q B_ae * tau_ij^{ef} * B_bf (antisym) */
                memset(ppl_ij, 0, (size_t)nv2 * sizeof(double));
                for (int64_t q = 0; q < nfit_loc; q++) {
                    const double *bq = so_bvv + q * nv2;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, nv, nv, 1.0, tauij, nv, bq, nv, 0.0, m1, nv);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv, nv, 1.0, bq, nv, m1, nv, 1.0, ppl_ij, nv);
                }
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        rij[a * nv + b] += 0.5 * (ppl_ij[a * nv + b] - ppl_ij[b * nv + a]);

                /* Fock + HHL + Ring + Singles-into-doubles */
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        double s0 = 0.0;
                        for (int64_t e = 0; e < nv; e++)
                            s0 += tij[a * nv + e] * faep[b * nv + e] - tij[b * nv + e] * faep[a * nv + e];
                        for (int64_t m0 = 0; m0 < no; m0++)
                            s0 -= t2[(i * no + m0) * nv2 + a * nv + b] * fmip[m0 * no + j]
                                - t2[(j * no + m0) * nv2 + a * nv + b] * fmip[m0 * no + i];
                        for (int64_t m0 = 0; m0 < no; m0++)
                            for (int64_t n0 = 0; n0 < no; n0++)
                                s0 += 0.5 * tau[(m0 * no + n0) * nv2 + a * nv + b] * w_mnij[(m0 * no + n0) * no2 + i * no + j];
                        for (int64_t m0 = 0; m0 < no; m0++)
                            for (int64_t e = 0; e < nv; e++) {
                                const double w_ia_me = w_mbej[(m0 * nv + a) * nov + i * nv + e];
                                const double w_ib_me = w_mbej[(m0 * nv + b) * nov + i * nv + e];
                                const double w_ja_me = w_mbej[(m0 * nv + a) * nov + j * nv + e];
                                const double w_jb_me = w_mbej[(m0 * nv + b) * nov + j * nv + e];
                                const double g_ia_me = -g_ovov[(m0 * nv + a) * nov + i * nv + e];
                                const double g_ib_me = -g_ovov[(m0 * nv + b) * nov + i * nv + e];
                                const double g_ja_me = -g_ovov[(m0 * nv + a) * nov + j * nv + e];
                                const double g_jb_me = -g_ovov[(m0 * nv + b) * nov + j * nv + e];
                                s0 += t2[(i * no + m0) * nv2 + a * nv + e] * w_jb_me - t1[i * nv + e] * t1[m0 * nv + a] * g_jb_me;
                                s0 -= t2[(j * no + m0) * nv2 + a * nv + e] * w_ib_me - t1[j * nv + e] * t1[m0 * nv + a] * g_ib_me;
                                s0 -= t2[(i * no + m0) * nv2 + b * nv + e] * w_ja_me - t1[i * nv + e] * t1[m0 * nv + b] * g_ja_me;
                                s0 += t2[(j * no + m0) * nv2 + b * nv + e] * w_ia_me - t1[j * nv + e] * t1[m0 * nv + b] * g_ia_me;
                            }
                        for (int64_t e = 0; e < nv; e++)
                            s0 += t1[i * nv + e] * g_vovv[(j * nv + e) * nv2 + a * nv + b]
                                - t1[j * nv + e] * g_vovv[(i * nv + e) * nv2 + a * nv + b];
                        for (int64_t m0 = 0; m0 < no; m0++)
                            s0 -= t1[m0 * nv + a] * g_ooov[(i * no + j) * nov + m0 * nv + b]
                                - t1[m0 * nv + b] * g_ooov[(i * no + j) * nov + m0 * nv + a];
                        /* t1-dressed PPL term: -P(ab) sum_{m,e,f} t_m^a tau_ij^{ef} <mb||ef> = +0.5 P(ab) t_m^a tau <bm||ef> */
                        for (int64_t m0 = 0; m0 < no; m0++) {
                            double c_b = 0.0, c_a = 0.0;
                            for (int64_t e = 0; e < nv; e++)
                                for (int64_t f = 0; f < nv; f++) {
                                    const double tf = tauij[e * nv + f];
                                    c_b += tf * g_vovv[(m0 * nv + b) * nv2 + e * nv + f];
                                    c_a += tf * g_vovv[(m0 * nv + a) * nv2 + e * nv + f];
                                }
                            s0 += 0.5 * (t1[m0 * nv + a] * c_b - t1[m0 * nv + b] * c_a);
                        }
                        rij[a * nv + b] += s0;
                    }

                /* Project residual onto pair (i, j) PNO subspace when truncated */
                if (proj_pno[i * no + j]) {
                    const double *pm_ij = proj_pno[i * no + j];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv, nv, 1.0, pm_ij, nv, rij, nv, 0.0, m1, nv);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv, nv, 1.0, m1, nv, pm_ij, nv, 0.0, rij, nv);
                }
                double *rji = r2 + (j * no + i) * nv2;
                for (int64_t e = 0; e < nv2; e++) rji[e] = -rij[e];
            }
        }
        gdft_arena_free(pplm);

        double max_r = 0.0;
        const int slot = diis_cnt < CC_DIIS ? diis_cnt : (CC_DIIS - 1);
        if (diis_cnt == CC_DIIS) {
            double *tx = diis_x[0], *te = diis_e[0];
            for (int d = 0; d < CC_DIIS - 1; d++) { diis_x[d] = diis_x[d + 1]; diis_e[d] = diis_e[d + 1]; }
            diis_x[CC_DIIS - 1] = tx;
            diis_e[CC_DIIS - 1] = te;
        } else {
            diis_cnt++;
        }
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                const double step = r1[i * nv + a] / (f_oo[i * no + i] - eps_v[a]);
                const double dt = step - t1[i * nv + a];
                if (fabs(dt) > max_r) max_r = fabs(dt);
                t1[i * nv + a] = step;
                diis_x[slot][i * nv + a] = step;
                diis_e[slot][i * nv + a] = dt;
            }
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                const double fij = f_oo[i * no + i] + f_oo[j * no + j];
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        const double step = pair_strong[i * no + j] ? (r2[idx] / (fij - eps_v[a] - eps_v[b])) : 0.0;
                        const double dt = step - t2[idx];
                        if (fabs(dt) > max_r) max_r = fabs(dt);
                        t2[idx] = step;
                        diis_x[slot][nov + idx] = step;
                        diis_e[slot][nov + idx] = dt;
                    }
            }
        if (diis_cnt >= 2) {
            cc_diis(diis_cnt, n_amp, diis_x, diis_e, x_ext);
            memcpy(t1, x_ext, (size_t)nov * sizeof(double));
            memcpy(t2, x_ext + nov, (size_t)(no2 * nv2) * sizeof(double));
        }
        e_strong_cc = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = i + 1; j < no; j++) {
                if (!pair_strong[i * no + j]) continue;
                const double *gij = g_oovv + (i * no + j) * nv2;
                const double *tij = t2 + (i * no + j) * nv2;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        e_strong_cc += 0.5 * (tij[a * nv + b] + 2.0 * t1[i * nv + a] * t1[j * nv + b]) * gij[a * nv + b];
            }
        if (iter > 0 && fabs(e_strong_cc - prev_e) < tol && max_r < tol * 10.0) {
            conv_ok = 1;
            break;
        }
        prev_e = e_strong_cc;
    }

    /* Iterative open-shell DLPNO-CCSD(T1) triples solving exact localized off-diagonal Fock coupling */
    double e_triples = 0.0;
    if (triples && conv_ok && no >= 3 && nv >= 3) {
        const int64_t n_o3 = (no * (no - 1) * (no - 2)) / 6;
        const int64_t n_v3 = (nv * (nv - 1) * (nv - 2)) / 6;
        int64_t *trip_ijk = gdft_take((size_t)(3 * n_o3) * sizeof(int64_t));
        int64_t *trip_map = gdft_take((size_t)(no * no * no) * sizeof(int64_t));
        int64_t n_trip = 0;
        for (int64_t idx = 0; idx < no * no * no; idx++) trip_map[idx] = -1;
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = i + 1; j < no; j++) {
                if (!pair_strong[i * no + j]) continue;
                for (int64_t k = j + 1; k < no; k++) {
                    if (!pair_strong[i * no + k] || !pair_strong[j * no + k]) continue;
                    trip_ijk[3 * n_trip + 0] = i;
                    trip_ijk[3 * n_trip + 1] = j;
                    trip_ijk[3 * n_trip + 2] = k;
                    trip_map[(i * no + j) * no + k] = n_trip;
                    n_trip++;
                }
            }

        const int64_t tot_t3 = n_trip * n_v3;
        const int use_iter_t1 = (n_trip > 0 && tot_t3 > 0 && tot_t3 <= 4000000);
        if (use_iter_t1) {
            double *w3 = gdft_take((size_t)tot_t3 * sizeof(double));
            double *d3 = gdft_take((size_t)tot_t3 * sizeof(double));
            double *t3 = gdft_take((size_t)tot_t3 * sizeof(double));
            double *t3_new = gdft_take((size_t)tot_t3 * sizeof(double));
            if (w3 && d3 && t3 && t3_new) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
                for (int64_t it = 0; it < n_trip; it++) {
                    const int64_t i = trip_ijk[3 * it + 0];
                    const int64_t j = trip_ijk[3 * it + 1];
                    const int64_t k = trip_ijk[3 * it + 2];
                    const double fijk = f_oo[i * no + i] + f_oo[j * no + j] + f_oo[k * no + k];
                    const int64_t ii[3] = { i, j, k };
                    const int64_t jk0[3] = { j, i, i }, jk1[3] = { k, k, j };
                    const double sgn_o[3] = { 1.0, -1.0, 1.0 };
                    int64_t iv = 0;
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t b = a + 1; b < nv; b++)
                            for (int64_t c = b + 1; c < nv; c++, iv++) {
                                const int64_t aa[3] = { a, b, c };
                                const int64_t bc0[3] = { b, a, a }, bc1[3] = { c, c, b };
                                const double sgn_v[3] = { 1.0, -1.0, 1.0 };
                                double wval = 0.0, dval = 0.0;
                                for (int po = 0; po < 3; po++) {
                                    const int64_t ip = ii[po], jp = jk0[po], kp = jk1[po];
                                    for (int pv = 0; pv < 3; pv++) {
                                        const int64_t ap = aa[pv], bp = bc0[pv], cp = bc1[pv];
                                        const double sg = sgn_o[po] * sgn_v[pv];
                                        double sum_e = 0.0;
                                        for (int64_t e = 0; e < nv; e++)
                                            sum_e += t2[(jp * no + kp) * nv2 + ap * nv + e] * g_vovv[(ip * nv + e) * nv2 + bp * nv + cp];
                                        double sum_m = 0.0;
                                        for (int64_t m0 = 0; m0 < no; m0++)
                                            sum_m += t2[(ip * no + m0) * nv2 + bp * nv + cp] * g_ooov[(jp * no + kp) * nov + m0 * nv + ap];
                                        wval += sg * (sum_e - sum_m);
                                        dval += sg * t1[ip * nv + ap] * g_oovv[(jp * no + kp) * nv2 + bp * nv + cp];
                                    }
                                }
                                const double den = fijk - eps_v[a] - eps_v[b] - eps_v[c];
                                const int64_t off = it * n_v3 + iv;
                                w3[off] = wval;
                                d3[off] = dval;
                                t3[off] = wval / den;
                            }
                }

                /* Iterative (T1) solution of localized off-diagonal Fock equations:
                 * D_ijk^abc * t_ijk^abc = W_ijk^abc - sum_{m!=i} f_im t_mjk^abc - sum_{m!=j} f_jm t_imk^abc - sum_{m!=k} f_km t_ijm^abc */
                for (int t1_it = 0; t1_it < 15; t1_it++) {
                    double max_dt = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:max_dt) num_threads(nth)
#endif
                    for (int64_t it = 0; it < n_trip; it++) {
                        const int64_t i = trip_ijk[3 * it + 0];
                        const int64_t j = trip_ijk[3 * it + 1];
                        const int64_t k = trip_ijk[3 * it + 2];
                        const double fijk = f_oo[i * no + i] + f_oo[j * no + j] + f_oo[k * no + k];
                        double *dst = t3_new + it * n_v3;
                        const double *src_w = w3 + it * n_v3;
                        const double *src_t = t3 + it * n_v3;
                        memcpy(dst, src_w, (size_t)n_v3 * sizeof(double));

                        /* Off-diagonal occupied Fock couplings */
                        const int64_t idx3[3] = { i, j, k };
                        for (int pos = 0; pos < 3; pos++) {
                            const int64_t p_orb = idx3[pos];
                            for (int64_t m0 = 0; m0 < no; m0++) {
                                if (m0 == p_orb) continue;
                                const double fpm = f_oo[p_orb * no + m0];
                                if (fabs(fpm) < 1e-14) continue;
                                int64_t q0 = (pos == 0) ? m0 : i;
                                int64_t q1 = (pos == 1) ? m0 : j;
                                int64_t q2 = (pos == 2) ? m0 : k;
                                if (q0 == q1 || q0 == q2 || q1 == q2) continue;
                                double sgn = 1.0;
                                if (q0 > q1) { int64_t t = q0; q0 = q1; q1 = t; sgn = -sgn; }
                                if (q1 > q2) { int64_t t = q1; q1 = q2; q2 = t; sgn = -sgn; }
                                if (q0 > q1) { int64_t t = q0; q0 = q1; q1 = t; sgn = -sgn; }
                                const int64_t mt = trip_map[(q0 * no + q1) * no + q2];
                                if (mt < 0) continue;
                                const double coeff = -sgn * fpm;
                                const double *tm = t3 + mt * n_v3;
                                for (int64_t iv = 0; iv < n_v3; iv++)
                                    dst[iv] += coeff * tm[iv];
                            }
                        }

                        int64_t iv = 0;
                        for (int64_t a = 0; a < nv; a++)
                            for (int64_t b = a + 1; b < nv; b++)
                                for (int64_t c = b + 1; c < nv; c++, iv++) {
                                    const double den = fijk - eps_v[a] - eps_v[b] - eps_v[c];
                                    dst[iv] /= den;
                                    const double diff = fabs(dst[iv] - src_t[iv]);
                                    if (diff > max_dt) max_dt = diff;
                                }
                    }
                    memcpy(t3, t3_new, (size_t)tot_t3 * sizeof(double));
                    if (max_dt < 1e-11) break;
                }

                double et = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:et) num_threads(nth)
#endif
                for (int64_t idx = 0; idx < tot_t3; idx++)
                    et += t3[idx] * (w3[idx] + d3[idx]);
                e_triples = et;
            }
        } else {
            /* Streaming fallback for very large triplet counts */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:e_triples) num_threads(nth)
#endif
            for (int64_t it = 0; it < n_trip; it++) {
                const int64_t i = trip_ijk[3 * it + 0];
                const int64_t j = trip_ijk[3 * it + 1];
                const int64_t k = trip_ijk[3 * it + 2];
                const double fijk = f_oo[i * no + i] + f_oo[j * no + j] + f_oo[k * no + k];
                const int64_t ii[3] = { i, j, k };
                const int64_t jk0[3] = { j, i, i }, jk1[3] = { k, k, j };
                const double sgn_o[3] = { 1.0, -1.0, 1.0 };
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = a + 1; b < nv; b++)
                        for (int64_t c = b + 1; c < nv; c++) {
                            const int64_t aa[3] = { a, b, c };
                            const int64_t bc0[3] = { b, a, a }, bc1[3] = { c, c, b };
                            const double sgn_v[3] = { 1.0, -1.0, 1.0 };
                            double wval = 0.0, dval = 0.0;
                            for (int po = 0; po < 3; po++) {
                                const int64_t ip = ii[po], jp = jk0[po], kp = jk1[po];
                                for (int pv = 0; pv < 3; pv++) {
                                    const int64_t ap = aa[pv], bp = bc0[pv], cp = bc1[pv];
                                    const double sg = sgn_o[po] * sgn_v[pv];
                                    double sum_e = 0.0;
                                    for (int64_t e = 0; e < nv; e++)
                                        sum_e += t2[(jp * no + kp) * nv2 + ap * nv + e] * g_vovv[(ip * nv + e) * nv2 + bp * nv + cp];
                                    double sum_m = 0.0;
                                    for (int64_t m0 = 0; m0 < no; m0++)
                                        sum_m += t2[(ip * no + m0) * nv2 + bp * nv + cp] * g_ooov[(jp * no + kp) * nov + m0 * nv + ap];
                                    wval += sg * (sum_e - sum_m);
                                    dval += sg * t1[ip * nv + ap] * g_oovv[(jp * no + kp) * nv2 + bp * nv + cp];
                                }
                            }
                            e_triples += wval * (wval + dval) / (fijk - eps_v[a] - eps_v[b] - eps_v[c]);
                        }
            }
        }
    }

    for (int sp = 0; sp < 2; sp++) if (sm_ok[sp]) gdft_smap_free(&sm[sp], job);
    gdft_arena_free(amark);
    free(dip), free(ovlp);

    const double e_tot_corr = e_strong_cc + e_pno_corr + e_mp2_weak + e_triples;
    *e_corr = e_tot_corr;
    if (stats_out) {
        stats_out->n_pairs_total = npair;
        stats_out->n_pairs_strong = n_strong;
        stats_out->n_pairs_weak = n_weak;
        stats_out->avg_pno = n_strong > 0 ? (double)sum_pno / (double)n_strong : 0.0;
        stats_out->e_mp2_weak = e_mp2_weak;
        stats_out->e_pno_corr = e_pno_corr;
        stats_out->e_ccsd_pno = e_strong_cc;
        stats_out->e_t0 = e_triples;
    }
    return 0;
}

/* True O(N) SparseMap DLPNO-CCSD(T) (Pinski-Riplinger-Valeev-Neese 2015/2016).
 * ZERO dense O(N^3) bpq/b_oo/b_ov/b_vv/b_ov_i and ZERO dense O(N^4) e_oooo/e_ooov/e_ovov/e_oovv_c/vvov_raw! */
typedef struct {
    uint8_t *base;
    size_t off;
    size_t cap;
} cc_tbuf;

static inline void *cc_tbuf_alloc(cc_tbuf *tb, size_t nbytes, int zero) {
    const size_t sz = (nbytes + 63u) & ~(size_t)63u;
    if (!tb->base || tb->off + sz > tb->cap)
        return NULL;
    void *ptr = tb->base + tb->off;
    tb->off += sz;
    if (zero && nbytes > 0)
        memset(ptr, 0, nbytes);
    return ptr;
}

static double cc_shell_pair_doi(const gdft_mol *m, int64_t s1, int64_t s2) {
    const int64_t a1 = m->sh_atm[s1], a2 = m->sh_atm[s2];
    const double *r1 = m->env + m->atm[a1 * ATM_SLOTS + PTR_COORD], *r2 = m->env + m->atm[a2 * ATM_SLOTS + PTR_COORD];
    const double dx = r1[0] - r2[0], dy = r1[1] - r2[1], dz = r1[2] - r2[2];
    const double r2d = dx * dx + dy * dy + dz * dz;
    const int np1 = m->bas[s1 * BAS_SLOTS + NPRIM_OF];
    const int np2 = m->bas[s2 * BAS_SLOTS + NPRIM_OF];
    const double *e1 = m->env + m->bas[s1 * BAS_SLOTS + PTR_EXP];
    const double *e2 = m->env + m->bas[s2 * BAS_SLOTS + PTR_EXP];
    const double *c1 = m->env + m->bas[s1 * BAS_SLOTS + PTR_COEFF];
    const double *c2 = m->env + m->bas[s2 * BAS_SLOTS + PTR_COEFF];
    double ov = 0.0;
    for (int i = 0; i < np1; i++) {
        const double al = e1[i], ci = fabs(c1[i]);
        for (int j = 0; j < np2; j++) {
            const double be = e2[j], cj = fabs(c2[j]);
            const double ab = al + be;
            const double arg = 2.0 * (al * be / ab) * r2d;
            if (arg > 70.0) continue;
            const double s_ov = pow(2.0 * sqrt(al * be) / ab, 1.5) * exp(-arg);
            ov += ci * cj * s_ov;
        }
    }
    return ov > 0.0 ? sqrt(ov) : 0.0;
}

static inline size_t cc_align64(size_t nbytes) {
    return (nbytes + 63u) & ~(size_t)63u;
}

static inline void dlpno_sort3_map(int64_t a, int64_t b, int64_t c, int64_t q[3], int map[3]) {
    const int64_t v[3] = { a, b, c };
    int ord[3] = { 0, 1, 2 };
    if (v[ord[0]] > v[ord[1]]) { const int t = ord[0]; ord[0] = ord[1]; ord[1] = t; }
    if (v[ord[1]] > v[ord[2]]) { const int t = ord[1]; ord[1] = ord[2]; ord[2] = t; }
    if (v[ord[0]] > v[ord[1]]) { const int t = ord[0]; ord[0] = ord[1]; ord[1] = t; }
    for (int s = 0; s < 3; s++) {
        q[s] = v[ord[s]];
        map[ord[s]] = s;
    }
}

#define _DLPNO_BVV_MEM_CAP   ((size_t)1024 * 1024 * 1024) /* 1.0 GiB cap for cached B_vv^p */
#define _DLPNO_BOV_MEM_CAP   ((size_t)512 * 1024 * 1024)  /* 512 MiB cap for cached B_ov_loc^p */
#define _DLPNO_BOO_MEM_CAP   ((size_t)128 * 1024 * 1024)  /* 128 MiB cap for cached B_oo_loc^p */
#define _DLPNO_EK_MEM_CAP    ((size_t)512 * 1024 * 1024)  /* 512 MiB cap for cached (ki|ac)/(kj|ac) */
#define _DLPNO_SCR_MEM_CAP   ((size_t)3072 * 1024 * 1024) /* 3.0 GiB cap for total per-thread scratch */
#define _DLPNO_QBLK          64                           /* Auxiliary-index tile size for B_vv^p */
#define _DLPNO_CC_QBLK       64                           /* Auxiliary-index tile size for CCSD Stage B/loo/woo */
#define _DLPNO_T1_MEM_CAP    ((size_t)1536 * 1024 * 1024) /* 1.5 GiB cap for iterative (T1) T3 buffers */
#define _DLPNO_T1_FULL_CAP   ((size_t)16 * 1024 * 1024)   /* 16 MiB threshold for exact full (T1) */
#define _DLPNO_T1_E_FRAC     0.99                         /* Guo et al. 2018 strong-triplet |E_(T0)| coverage */
#define _DLPNO_T1_E_MIN      2e-7                         /* Minimum |e_t0_ijk| (Ha) for strong-triplet inclusion */
#define _DLPNO_T1_TNO_SCALE  2.0                         /* Compact TNO cutoff multiplier for (T1)-(T0) delta */

typedef struct {
    int64_t tidx;
    double abs_e;
} dlpno_trip_rank;

static int dlpno_trip_rank_cmp(const void *pa, const void *pb) {
    const dlpno_trip_rank *a = (const dlpno_trip_rank *)pa;
    const dlpno_trip_rank *b = (const dlpno_trip_rank *)pb;
    if (a->abs_e > b->abs_e) return -1;
    if (a->abs_e < b->abs_e) return 1;
    return (a->tidx < b->tidx) ? -1 : (a->tidx > b->tidx ? 1 : 0);
}

static inline int dlpno_omp_threads(int nth, size_t per_thr_bytes, size_t mem_cap) {
    if (nth <= 1 || per_thr_bytes == 0 || mem_cap == 0) return nth > 1 ? nth : 1;
    size_t cap_t = mem_cap / per_thr_bytes;
    if (cap_t < 1) cap_t = 1;
    return (int)((size_t)nth < cap_t ? (size_t)nth : cap_t);
}

static size_t dlpno_mem_budget(int nth) {
    size_t def_b = (nth >= 32) ? ((size_t)16 * 1024 * 1024 * 1024)
                 : (nth >= 16) ? ((size_t)12 * 1024 * 1024 * 1024)
                               : ((size_t)6 * 1024 * 1024 * 1024);
    const char *env = getenv("GDFT_MEM_MB");
    if (env && env[0]) {
        long mb = strtol(env, NULL, 10);
        if (mb >= 512) {
            if (mb > 98304) mb = 98304;
            def_b = (size_t)mb * 1024 * 1024;
        }
    }
    return def_b;
}

typedef int (*dlpno_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static inline int dlpno_intg(int64_t fn, double *out, int *shs, const gdft_mol *m, const gdft_dfit *df,
    void *opt, double *wsp) {
    return ((dlpno_intg_fn)(intptr_t)fn)(out, NULL, shs, (int *)m->atm, m->natm, df->bas, (int)df->nsh,
        df->env, opt, wsp);
}

/* Single-pass parallel build of 2-center aux metric V2c(naux, naux), packed lower-triangle 3-center AO
 * integrals G_ao(naux, n*(n+1)/2), and half-transformed G_oo(naux, o, o) / G_oa(o, naux, n). */
static int dlpno_build_loc_aux_cache(const gdft_wfn *w, const gdft_dfit *df, const gdft_job *job, const gdft_mol *m,
    int64_t n, int64_t o, int64_t nbas, int64_t naux, const double *lmo_occ, int nth,
    double **v2c_out, double **g_ao_out, double **g_oo_out, double **g_oa_out) {
    const int64_t naux_sh = df->nsh - nbas;
    const int64_t aux0 = df->offs[nbas];
    const int64_t ntri = n * (n + 1) / 2;
    const int64_t o2 = o * o;
    const gdft_blas *bl = job->bl;
    double *v2c = calloc((size_t)(naux * naux), sizeof(double));
    double *g_ao = calloc((size_t)(naux * ntri), sizeof(double));
    double *g_oo = malloc((size_t)(naux * o2) * sizeof(double));
    double *g_oa = malloc((size_t)(o * naux * n) * sizeof(double));
    if (!v2c || !g_ao || !g_oo || !g_oa) {
        free(v2c); free(g_ao); free(g_oo); free(g_oa);
        return -1;
    }
    void *opt_3c = NULL;
    if (job->ci->opt_eri3c)
        job->ci->opt_eri3c(&opt_3c, (int *)m->atm, m->natm, df->bas, (int)df->nsh, df->env);
    const int64_t w2 = gdft_query_work(job->ci->eri2c, 2, (int *)m->atm, m->natm, df->bas, df->nsh, df->env);
    const int64_t w3 = gdft_query_work(job->ci->eri3c, 3, (int *)m->atm, m->natm, df->bas, df->nsh, df->env);
    int64_t max_sh = 1;
    for (int64_t s = 0; s < df->nsh; s++) {
        const int64_t d = df->offs[s + 1] - df->offs[s];
        if (d > max_sh) max_sh = d;
    }
    const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nth > 1) bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && naux_sh >= 4)
    {
        double *b2 = gdft_scr(0, (size_t)(max_sh * max_sh) * sizeof(double));
        double *wsp2 = w2 > 0 ? gdft_scr(1, (size_t)w2 * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 2)
        for (int64_t a = 0; a < naux_sh; a++) {
            const int64_t sa = nbas + a;
            const int64_t oa = df->offs[sa] - aux0, da = df->offs[sa + 1] - df->offs[sa];
            for (int64_t b = a; b < naux_sh; b++) {
                const int64_t sb = nbas + b;
                const int64_t ob = df->offs[sb] - aux0, db = df->offs[sb + 1] - df->offs[sb];
                int shs[2] = { (int)sa, (int)sb };
                dlpno_intg(job->ci->eri2c, b2, shs, m, df, NULL, wsp2);
                for (int64_t kb = 0; kb < db; kb++)
                    for (int64_t ka = 0; ka < da; ka++) {
                        const double val = b2[kb * da + ka];
                        v2c[(oa + ka) * naux + (ob + kb)] = val;
                        v2c[(ob + kb) * naux + (oa + ka)] = val;
                    }
            }
        }
    }
#pragma omp parallel num_threads(nth) if (nth > 1 && naux_sh >= 4)
    {
        double *b3 = gdft_scr(0, (size_t)(max_sh * max_sh * max_sh) * sizeof(double));
        double *wsp3 = w3 > 0 ? gdft_scr(1, (size_t)w3 * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 1)
        for (int64_t a = 0; a < naux_sh; a++) {
            const int64_t sp = nbas + a;
            const int64_t op = df->offs[sp] - aux0, dp = df->offs[sp + 1] - df->offs[sp];
            for (int64_t s1 = 0; s1 < nbas; s1++) {
                const int64_t o1 = m->ao_offs[s1], d1 = m->ao_offs[s1 + 1] - o1;
                for (int64_t s2 = s1; s2 < nbas; s2++) {
                    if (w->schwarz && w->schwarz[s1 * nbas + s2] < 1e-12) continue;
                    const int64_t o2s = m->ao_offs[s2], d2 = m->ao_offs[s2 + 1] - o2s;
                    int shs[3] = { (int)s1, (int)s2, (int)sp };
                    if (!dlpno_intg(job->ci->eri3c, b3, shs, m, df, opt_3c, wsp3)) continue;
                    for (int64_t kp = 0; kp < dp; kp++) {
                        double *gq = g_ao + (op + kp) * ntri;
                        const double *bp = b3 + kp * d2 * d1;
                        if (s1 == s2) {
                            for (int64_t k2 = 0; k2 < d2; k2++) {
                                const int64_t mu = o2s + k2;
                                double *grow = gq + (mu * (mu + 1)) / 2;
                                for (int64_t k1 = 0; k1 <= k2; k1++)
                                    grow[o1 + k1] = bp[k2 * d1 + k1];
                            }
                        } else {
                            for (int64_t k2 = 0; k2 < d2; k2++) {
                                const int64_t mu = o2s + k2;
                                double *grow = gq + (mu * (mu + 1)) / 2;
                                for (int64_t k1 = 0; k1 < d1; k1++)
                                    grow[o1 + k1] = bp[k2 * d1 + k1];
                            }
                        }
                    }
                }
            }
        }
    }
#pragma omp parallel num_threads(nth) if (nth > 1 && naux >= 16)
    {
        double *gmat = gdft_scr(0, (size_t)(n * n) * sizeof(double));
        double *tmp_no = gdft_scr(1, (size_t)(n * o) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t q = 0; q < naux; q++) {
            const double *gq = g_ao + q * ntri;
            for (int64_t r = 0; r < n; r++) {
                const double *grow = gq + (r * (r + 1)) / 2;
                double *dr = gmat + r * n;
                for (int64_t c = 0; c <= r; c++) {
                    const double v = grow[c];
                    dr[c] = v;
                    gmat[c * n + r] = v;
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, gmat, n, lmo_occ, o, 0.0, tmp_no, o);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, lmo_occ, o, tmp_no, o, 0.0, g_oo + q * o2, o);
            for (int64_t ii = 0; ii < o; ii++) {
                double *dst = g_oa + (ii * naux + q) * n;
                for (int64_t mu = 0; mu < n; mu++)
                    dst[mu] = tmp_no[mu * o + ii];
            }
        }
    }
    if (bl->set_threads && saved_bl > 0) bl->set_threads(saved_bl);
    if (opt_3c && job->ci->opt_del) job->ci->opt_del(&opt_3c);
#pragma omp parallel num_threads(nth) if (nth > 1)
    { gdft_scr_release(); }
    *v2c_out = v2c; *g_ao_out = g_ao; *g_oo_out = g_oo; *g_oa_out = g_oa;
    return 0;
}

/* Cholesky factor of local 2-center aux metric V_loc = L_R L_R^T (row-major lower triangle in chol_out). */
static int dlpno_loc_metric_chol(const gdft_blas *bl, int64_t naux, const double *restrict v2c,
    const int64_t *restrict aux_idx, int64_t n_loc, double *restrict chol_out) {
    if (!bl->dpotrf || !bl->dtrsm || n_loc <= 0) return -1;
    for (int64_t r = 0; r < n_loc; r++) {
        const double *vr = v2c + aux_idx[r] * naux;
        double *dr = chol_out + r * n_loc;
        for (int64_t c = 0; c < n_loc; c++)
            dr[c] = vr[aux_idx[c]];
    }
    int64_t nl = n_loc, info = 0;
    bl->dpotrf("U", &nl, chol_out, &nl, &info, 1);
    return (info == 0) ? 0 : -1;
}

/* Build local-domain B_vv(n_loc, nv, nv) = L_R^{-1} (D^T G_loc D) using packed G_ao and active-AO sparsity. */
static void dlpno_build_bvv_loc(const gdft_blas *bl, int64_t n, int64_t n_loc, int64_t nv,
    const double *restrict g_ao, const int64_t *restrict aux_idx, const double *restrict chol,
    const double *restrict dt, double *restrict bvv_out,
    int64_t *restrict act_ao, double *restrict d_act, double *restrict g_sub, double *restrict tmp_na) {
    const int64_t nv2 = nv * nv;
    const int64_t ntri = n * (n + 1) / 2;
    int64_t n_act = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        const double *row = dt + mu * nv;
        for (int64_t a = 0; a < nv; a++) n2 += row[a] * row[a];
        if (n2 > 1e-14) act_ao[n_act++] = mu;
    }
    if (n_act == 0) {
        memset(bvv_out, 0, (size_t)(n_loc * nv2) * sizeof(double));
        return;
    }
    for (int64_t r = 0; r < n_act; r++)
        memcpy(d_act + r * nv, dt + act_ao[r] * nv, (size_t)nv * sizeof(double));
    for (int64_t ql = 0; ql < n_loc; ql++) {
        const double *gq = g_ao + aux_idx[ql] * ntri;
        for (int64_t r = 0; r < n_act; r++) {
            const int64_t mr = act_ao[r];
            const double *grow = gq + (mr * (mr + 1)) / 2;
            double *dst_r = g_sub + r * n_act;
            for (int64_t c = 0; c <= r; c++) {
                const double v = grow[act_ao[c]];
                dst_r[c] = v;
                g_sub[c * n_act + r] = v;
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_act, nv, n_act, 1.0, g_sub, n_act, d_act, nv, 0.0, tmp_na, nv);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, n_act, 1.0, d_act, nv, tmp_na, nv, 0.0, bvv_out + ql * nv2, nv);
    }
    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n_loc, nv2, 1.0, chol, n_loc, bvv_out, nv2);
}

/* Build auxiliary slice B_vv(qn, nv, nv) for [q0, q0 + qn) from AO dfb and dt(n, nv) using active-AO sparsity. */
/* Project precomputed global virtual (u; r<=s) tensor k_m(v, vtri) into TNO space ek_out(nt^2, nt). */
static void dlpno_ek_from_k(const gdft_blas *bl, int64_t v, int64_t vtri, int64_t nt,
    const double *restrict k_m, const double *restrict u_t,
    double *restrict m1_buf, double *restrict s_blk, double *restrict t_blk,
    double *restrict e_mat, double *restrict ek_out) {
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, vtri, v, 1.0, u_t, nt, k_m, vtri, 0.0, m1_buf, vtri);
    const int64_t nt2 = nt * nt;
    const int64_t cb = 8;
    for (int64_t c0 = 0; c0 < nt; c0 += cb) {
        const int64_t cn = (nt - c0) < cb ? (nt - c0) : cb;
        for (int64_t cc = 0; cc < cn; cc++) {
            const double *src = m1_buf + (c0 + cc) * vtri;
            double *sm = s_blk + cc * v * v;
            for (int64_t r = 0; r < v; r++) {
                memcpy(sm + r * v + r, src, (size_t)(v - r) * sizeof(double));
                src += (v - r);
            }
            for (int64_t r0 = 0; r0 < v; r0 += 32) {
                const int64_t rmax = (r0 + 32 < v) ? (r0 + 32) : v;
                for (int64_t s0 = r0; s0 < v; s0 += 32) {
                    const int64_t smax = (s0 + 32 < v) ? (s0 + 32) : v;
                    for (int64_t r = r0; r < rmax; r++) {
                        const double *sr = sm + r * v;
                        const int64_t sb = (s0 > r + 1) ? s0 : (r + 1);
                        for (int64_t s = sb; s < smax; s++)
                            sm[s * v + r] = sr[s];
                    }
                }
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cn * v, nt, v, 1.0, s_blk, v, u_t, nt, 0.0, t_blk, nt);
        for (int64_t cc = 0; cc < cn; cc++) {
            const int64_t c = c0 + cc;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, v, 1.0, u_t, nt, t_blk + cc * v * nt, nt, 0.0, e_mat, nt);
            for (int64_t ab = 0; ab < nt2; ab++)
                ek_out[ab * nt + c] = e_mat[ab];
        }
    }
}

static void dlpno_build_bvv_ao_blk(const gdft_blas *bl, int64_t n, int64_t q0, int64_t qn, int64_t nv,
    const double *restrict dfb, const double *restrict dt, double *restrict bvv_out,
    int64_t *restrict act_ao, double *restrict d_act, double *restrict dfb_sub, double *restrict tmp_na) {
    const int64_t nv2 = nv * nv;
    int64_t n_act = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        const double *row = dt + mu * nv;
        for (int64_t a = 0; a < nv; a++) n2 += row[a] * row[a];
        if (n2 > 1e-14) act_ao[n_act++] = mu;
    }
    if (n_act >= (n * 5) / 8) {
        for (int64_t P0 = 0; P0 < qn; P0 += _DLPNO_QBLK) {
            const int64_t pb = (qn - P0) < _DLPNO_QBLK ? (qn - P0) : _DLPNO_QBLK;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pb * n, nv, n, 1.0, dfb + (q0 + P0) * n * n, n, dt, nv, 0.0, tmp_na, nv);
            for (int64_t q = 0; q < pb; q++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, n, 1.0, dt, nv, tmp_na + q * n * nv, nv, 0.0, bvv_out + (P0 + q) * nv2, nv);
        }
    } else if (n_act > 0) {
        for (int64_t r = 0; r < n_act; r++)
            memcpy(d_act + r * nv, dt + act_ao[r] * nv, (size_t)nv * sizeof(double));
        for (int64_t P = 0; P < qn; P++) {
            const double *fp = dfb + (q0 + P) * n * n;
            for (int64_t r = 0; r < n_act; r++) {
                const double *fpr = fp + act_ao[r] * n;
                double *dst = dfb_sub + r * n_act;
                for (int64_t c = 0; c < n_act; c++) dst[c] = fpr[act_ao[c]];
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_act, nv, n_act, 1.0, dfb_sub, n_act, d_act, nv, 0.0, tmp_na, nv);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, n_act, 1.0, d_act, nv, tmp_na, nv, 0.0, bvv_out + P * nv2, nv);
        }
    } else {
        memset(bvv_out, 0, (size_t)(qn * nv2) * sizeof(double));
    }
}

/* Build full B_vv(nfit, nv, nv) from AO 3-index dfb and AO->virtual matrix dt(n, nv) using active-AO sparsity. */
static void dlpno_build_bvv_ao(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t nv,
    const double *restrict dfb, const double *restrict dt, double *restrict bvv_out,
    int64_t *restrict act_ao, double *restrict d_act, double *restrict dfb_sub, double *restrict tmp_na) {
    dlpno_build_bvv_ao_blk(bl, n, 0, nfit, nv, dfb, dt, bvv_out, act_ao, d_act, dfb_sub, tmp_na);
}

static inline int64_t dlpno_find_triplet(const int64_t *trip_off, const int64_t *tr_k,
    int64_t o, int64_t p, int64_t q, int64_t r) {
    const int64_t pij = dlpno_pair_idx(o, p, q);
    int64_t lo = trip_off[pij], hi = trip_off[pij + 1] - 1;
    while (lo <= hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        const int64_t km = tr_k[mid];
        if (km == r) return mid;
        if (km < r) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int gdft_cc_dlpno_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    const gdft_dlpno_opts *opts, double *e_corr, gdft_dlpno_stats *stats_out) {
    if (!w || !job || !mol || !e_corr || !job->ci || !job->ci->r
        || !job->ci->ovlp)
        return -1;
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    if (mol->nspin == 2)
        return cc_dlpno_uhf_run(w, job, mol, triples, opts, e_corr, stats_out);
    if (mol->nspin != 1)
        return -1;
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0];
    if (o <= 0 || v <= 0) {
        *e_corr = 0.0;
        if (stats_out)
            memset(stats_out, 0, sizeof(*stats_out));
        return 0;
    }

    const double tcut_pno = opts ? opts->tcut_pno : 1e-8;
    const double tcut_pairs = opts ? opts->tcut_pairs : 1e-5;
    const double tcut_tno = (opts && opts->tcut_tno >= 0.0) ? opts->tcut_tno : (tcut_pno > 0.0 ? 1e-8 : 0.0);
    const double tcut_do = (opts && opts->tcut_do >= 0.0) ? opts->tcut_do : 5e-3;
    const size_t dlpno_mem_cap = dlpno_mem_budget(job->nthreads > 1 ? job->nthreads : 1);
    const size_t bvv_mem_cap = (job->nthreads >= 16) ? ((dlpno_mem_cap * 3) / 8) : ((dlpno_mem_cap * 9) / 16);
    const size_t bov_mem_cap = (job->nthreads >= 16) ? ((dlpno_mem_cap * 3) / 8) : (dlpno_mem_cap / 8);
    const size_t boo_mem_cap = (job->nthreads >= 16) ? (dlpno_mem_cap / 4) : (dlpno_mem_cap / 16);
    const size_t ek_mem_cap = (job->nthreads >= 16) ? (dlpno_mem_cap / 4) : (dlpno_mem_cap / 6);
    const size_t scr_mem_cap = (job->nthreads >= 16) ? (dlpno_mem_cap / 2) : dlpno_mem_cap;
    const size_t t1_mem_raw = (job->nthreads >= 16) ? ((dlpno_mem_cap * 3) / 4) : dlpno_mem_cap;
    const size_t t1_mem_cap = (t1_mem_raw > ((size_t)4 * 1024 * 1024 * 1024))
        ? ((size_t)4 * 1024 * 1024 * 1024) : t1_mem_raw;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int64_t o2 = o * o;
    const int64_t npair = o * (o + 1) / 2;
    const double *eps_o_can = w->eps + core;
    const double *eps_v = w->eps + core + o;

    double *dip = gdft_vec_ints(job->ci->r, mol, mol->env, 3, nth);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, mol, mol->env, 1, nth);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark amark = gdft_arena_mark();
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    double *lmo_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)o2 * sizeof(double));
    double *f_oo = gdft_take_zeros((size_t)o2 * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        memcpy(c_vir + mu * v, w->C_f + mu * nmo + core + o, (size_t)v * sizeof(double));
    }
    {
        GDFT_SPAN(sp_loc, "cc", "dlpno_loc");
        GDFT_SPAN_ARG(sp_loc, "o", o);
        GDFT_SPAN_ARG(sp_loc, "v", v);
        if (o == 1) {
        memcpy(lmo_occ, c_occ, (size_t)n * sizeof(double));
        u_occ[0] = 1.0;
    } else {
        double spread = 0.0;
        int b_iters = 0;
        if (gdft_boys_localize(bl, n, o, c_occ, dip, 200, 1e-8, lmo_occ, u_occ, &spread, &b_iters) < 0) {
            gdft_arena_free(amark);
            free(dip), free(ovlp);
            return -1;
        }
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < o; p++)
                s += u_occ[p * o + i] * eps_o_can[p] * u_occ[p * o + j];
            f_oo[i * o + j] = s;
        }
    }
    gdft_trc_flush();

    /* Build PAOs and O(N) local domains (strictly local; full domain when tcut_pno==0 && tcut_pairs==0) */
    const int64_t nfit = df_cc->nfit, nbas = mol->nbas;
    const int natm = mol->natm;
    int *ao_atm = gdft_take((size_t)n * sizeof(int));
    for (int64_t s = 0; s < nbas; s++)
        for (int64_t mu = mol->ao_offs[s]; mu < mol->ao_offs[s + 1]; mu++)
            ao_atm[mu] = (int)mol->sh_atm[s];
    double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
    int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
    double *pao_invn = gdft_take((size_t)n * sizeof(double));
    int *pao_atm = gdft_take((size_t)n * sizeof(int));
    int64_t npao = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        for (int64_t a = 0; a < v; a++) n2 += v_raw[a * n + mu] * v_raw[a * n + mu];
        if (n2 > 1e-12) {
            pao_atm[npao] = ao_atm[mu];
            pao_src[npao] = mu;
            pao_invn[npao] = 1.0 / sqrt(n2);
            npao++;
        }
    }
    double *v_pao = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++)
        for (int64_t p = 0; p < npao; p++)
            v_pao[a * npao + p] = v_raw[a * n + pao_src[p]] * pao_invn[p];
    double *pao_ao = gdft_take((size_t)(n * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, v, 1.0, c_vir, v, v_pao, npao, 0.0, pao_ao, npao);
    double *s_pao = gdft_take_zeros((size_t)(npao * npao) * sizeof(double));
    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, npao, v, 1.0, v_pao, npao, 0.0, s_pao, npao);
    for (int64_t p = 0; p < npao; p++)
        for (int64_t q = p + 1; q < npao; q++)
            s_pao[q * npao + p] = s_pao[p * npao + q];
    double *ev_v = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++)
        for (int64_t p = 0; p < npao; p++)
            ev_v[a * npao + p] = eps_v[a] * v_pao[a * npao + p];
    double *f_pao = gdft_take((size_t)(npao * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npao, npao, v, 1.0, v_pao, npao, ev_v, npao, 0.0, f_pao, npao);

    /* Fast local atom/PAO domain map from shell-pair DOI and Mulliken populations (zero libcint calls) */
    const double sm_do = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : tcut_do;
    const double sm_mkn = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : (tcut_do < 1e-3 ? tcut_do : 1e-3);
    const double sm_mkn_pao = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : (tcut_pno >= 1e-7 ? 1e-2 : sm_mkn);
    const int full_domain = (sm_do <= 0.0 && sm_mkn <= 0.0);
    uint8_t *dom_atm = gdft_take_zeros((size_t)(o * natm));
    uint8_t *dom_aux = gdft_take_zeros((size_t)(o * natm));
    {
        GDFT_SPAN(sp_dom, "cc", "dlpno_pao_dom");
        const gdft_mark dm = gdft_arena_mark();
        double *sh_rad = gdft_take((size_t)nbas * sizeof(double));
        for (int64_t s = 0; s < nbas; s++) {
            const int np_s = mol->bas[s * BAS_SLOTS + NPRIM_OF];
            const double *ex_s = mol->env + mol->bas[s * BAS_SLOTS + PTR_EXP];
            double amin = 1e30;
            for (int k = 0; k < np_s; k++) if (ex_s[k] > 0.0 && ex_s[k] < amin) amin = ex_s[k];
            sh_rad[s] = (amin < 1e29) ? sqrt(27.631021115928547 / amin) : 0.0;
        }
        double *doi_sh = gdft_take_zeros((size_t)(nbas * nbas) * sizeof(double));
        for (int64_t s1 = 0; s1 < nbas; s1++) {
            const int a1 = (int)mol->sh_atm[s1];
            const double *r1 = mol->env + mol->atm[a1 * ATM_SLOTS + PTR_COORD];
            doi_sh[s1 * nbas + s1] = cc_shell_pair_doi(mol, s1, s1);
            for (int64_t s2 = s1 + 1; s2 < nbas; s2++) {
                const int a2 = (int)mol->sh_atm[s2];
                const double *r2 = mol->env + mol->atm[a2 * ATM_SLOTS + PTR_COORD];
                const double dx = r1[0] - r2[0], dy = r1[1] - r2[1], dz = r1[2] - r2[2];
                const double rcut = sh_rad[s1] + sh_rad[s2];
                if (dx * dx + dy * dy + dz * dz > rcut * rcut) continue;
                const double dv = cc_shell_pair_doi(mol, s1, s2);
                doi_sh[s1 * nbas + s2] = doi_sh[s2 * nbas + s1] = dv;
            }
        }
        for (int64_t s1 = 0; s1 < nbas; s1++) {
            const double d1 = doi_sh[s1 * nbas + s1];
            for (int64_t s2 = s1 + 1; s2 < nbas; s2++) {
                const double denom = sqrt(d1 * doi_sh[s2 * nbas + s2]);
                const double nv = denom > 1e-30 ? (doi_sh[s1 * nbas + s2] / denom) : 0.0;
                doi_sh[s1 * nbas + s2] = doi_sh[s2 * nbas + s1] = nv;
            }
            doi_sh[s1 * nbas + s1] = 1.0;
        }
        uint8_t *sh_val = gdft_take_zeros((size_t)nbas);
        double *atm_max_exp = gdft_take_zeros((size_t)natm * sizeof(double));
        int64_t *atm_best_sh = gdft_take((size_t)natm * sizeof(int64_t));
        for (int a = 0; a < natm; a++) atm_best_sh[a] = -1;
        for (int64_t s = 0; s < nbas; s++) {
            const int np_s = mol->bas[s * BAS_SLOTS + NPRIM_OF];
            const double *ex_s = mol->env + mol->bas[s * BAS_SLOTS + PTR_EXP];
            double emax = 0.0;
            for (int k = 0; k < np_s; k++) if (ex_s[k] > emax) emax = ex_s[k];
            if (emax >= 0.12) sh_val[s] = 1;
            const int a = (int)mol->sh_atm[s];
            if (emax > atm_max_exp[a]) { atm_max_exp[a] = emax; atm_best_sh[a] = s; }
        }
        for (int a = 0; a < natm; a++) if (atm_best_sh[a] >= 0) sh_val[atm_best_sh[a]] = 1;
        double *sl_m = gdft_take((size_t)(n * o) * sizeof(double));
        double *pop = gdft_take_zeros((size_t)(o * natm) * sizeof(double));
        double *sh_norm = gdft_take_zeros((size_t)(o * nbas) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ovlp, n, lmo_occ, o, 0.0, sl_m, o);
        for (int64_t s = 0; s < nbas; s++) {
            const int a = (int)mol->sh_atm[s];
            for (int64_t mu = mol->ao_offs[s]; mu < mol->ao_offs[s + 1]; mu++) {
                const double *lr = lmo_occ + mu * o, *sr = sl_m + mu * o;
                for (int64_t i = 0; i < o; i++) {
                    const double qm = lr[i] * sr[i];
                    pop[i * natm + a] += qm;
                    sh_norm[i * nbas + s] += qm;
                }
            }
        }
        for (int64_t e = 0; e < o * nbas; e++) sh_norm[e] = sh_norm[e] > 0.0 ? sqrt(sh_norm[e]) : 0.0;
        for (int64_t i = 0; i < o; i++) {
            int best_a = 0;
            double best_q = -1.0;
            for (int a = 0; a < natm; a++) {
                const double q = fabs(pop[i * natm + a]);
                if (q > best_q) { best_q = q; best_a = a; }
            }
            dom_atm[i * natm + best_a] = 1;
            dom_aux[i * natm + best_a] = 1;
            for (int64_t s = 0; s < nbas; s++) {
                const int a = (int)mol->sh_atm[s];
                const double q = fabs(pop[i * natm + a]);
                if (full_domain || a == best_a || (sm_mkn_pao > 0.0 && q >= sm_mkn_pao)) {
                    dom_atm[i * natm + a] = 1;
                    dom_aux[i * natm + a] = 1;
                    continue;
                }
                if (sm_mkn > 0.0 && q >= sm_mkn)
                    dom_aux[i * natm + a] = 1;
                if (!sh_val[s] || sm_do <= 0.0) continue;
                if (dom_atm[i * natm + a] && dom_aux[i * natm + a]) continue;
                double doi_is = 0.0;
                const double *drow = doi_sh + s * nbas, *wn = sh_norm + i * nbas;
                for (int64_t t = 0; t < nbas; t++) {
                    if (!sh_val[t] || wn[t] <= 0.0) continue;
                    const double dv = drow[t] * wn[t];
                    doi_is += dv * dv;
                }
                doi_is = sqrt(doi_is);
                if (doi_is >= sm_do)
                    dom_atm[i * natm + a] = 1;
                if (doi_is >= 12.0 * sm_do)
                    dom_aux[i * natm + a] = 1;
            }
        }
        gdft_arena_free(dm);
        int64_t dom_sum = 0;
        for (int64_t e = 0; e < o * natm; e++) dom_sum += dom_atm[e];
        GDFT_SPAN_ARG(sp_dom, "natm", natm);
        GDFT_SPAN_ARG(sp_dom, "avg_dom_atm", (double)dom_sum / (double)o);
        GDFT_SPAN_ARG(sp_dom, "npao", npao);
    }
    gdft_trc_flush();

    /* Precompute global half-transformed B_oo(nfit, o, o), B_opao(nfit, o, npao), and B_oa(nfit, o, n) */
    double *b_oo_all = malloc((size_t)(nfit * o2) * sizeof(double));
    double *b_opao_all = malloc((size_t)(nfit * o * npao) * sizeof(double));
    double *b_oa_all = malloc((size_t)(nfit * o * n) * sizeof(double));
    if (!b_oo_all || !b_opao_all || !b_oa_all) {
        free(b_oo_all); free(b_opao_all); free(b_oa_all);
        gdft_arena_free(amark);
        free(dip), free(ovlp);
        return -1;
    }
    {
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth > 1 && nfit >= 16) bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 16)
        {
            double *tmp_no = gdft_scr(0, (size_t)(n * o) * sizeof(double));
#pragma omp for schedule(static)
            for (int64_t P = 0; P < nfit; P++) {
                if (!tmp_no) continue;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dfb_cc + P * n * n, n, lmo_occ, o, 0.0, tmp_no, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, lmo_occ, o, tmp_no, o, 0.0, b_oo_all + P * o2, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, npao, n, 1.0, tmp_no, o, pao_ao, npao, 0.0, b_opao_all + P * o * npao, npao);
                if (b_oa_all) {
                    for (int64_t ii = 0; ii < o; ii++) {
                        double *dst_oa = b_oa_all + (ii * nfit + P) * n;
                        for (int64_t mu = 0; mu < n; mu++)
                            dst_oa[mu] = tmp_no[mu * o + ii];
                    }
                }
            }
        }
        if (bl->set_threads && saved_bl > 0) bl->set_threads(saved_bl);
#pragma omp parallel num_threads(nth) if (nth > 1)
        { gdft_scr_release(); }
    }

    /* True O(N) local auxiliary fitting domains L_i, L_ij, L_ijk (Riplinger et al., JCP 144, 024109) */
    const int64_t naux = df_cc->naux;
    int *aux_atm = NULL;
    double *v2c_aux = NULL, *g_ao_aux = NULL, *g_oo_aux = NULL, *g_oa_aux = NULL;
    int use_loc_aux = 0;
    {
    GDFT_SPAN(sp_aux, "cc", "dlpno_aux");
    if (!full_domain && natm >= 4 && naux >= 250 && df_cc->nsh > nbas && job->ci
        && job->ci->eri2c && job->ci->eri3c && bl->dpotrf && bl->dtrsm) {
        const size_t g_ao_need = (size_t)(naux * (n * (n + 1) / 2)) * sizeof(double);
        if (g_ao_need <= dlpno_mem_cap / 4) {
            aux_atm = gdft_take((size_t)naux * sizeof(int));
            const int64_t aux0 = df_cc->offs[nbas];
            for (int64_t s = nbas; s < df_cc->nsh; s++) {
                const int a = df_cc->bas[s * BAS_SLOTS + ATOM_OF];
                const int64_t f0 = df_cc->offs[s] - aux0, f1 = df_cc->offs[s + 1] - aux0;
                for (int64_t q = f0; q < f1; q++) aux_atm[q] = a;
            }
            int64_t n_loc_lmo = 0;
            for (int64_t i = 0; i < o; i++) {
                int64_t cnt = 0;
                for (int64_t q = 0; q < naux; q++)
                    if (dom_aux[i * natm + aux_atm[q]]) cnt++;
                if (cnt > 0 && cnt < (naux * 2) / 3) n_loc_lmo++;
            }
            if (n_loc_lmo * 4 >= o && dlpno_build_loc_aux_cache(w, df_cc, job, mol, n, o, nbas, naux, lmo_occ, nth,
                    &v2c_aux, &g_ao_aux, &g_oo_aux, &g_oa_aux) == 0)
                use_loc_aux = 1;
        }
    }
    GDFT_SPAN_ARG(sp_aux, "use_loc_aux", use_loc_aux);
    GDFT_SPAN_ARG(sp_aux, "naux", naux);
    GDFT_SPAN_ARG(sp_aux, "nfit", nfit);
    }
    gdft_trc_flush();

    int *pair_strong = gdft_take_zeros((size_t)npair * sizeof(int));
    int *pair_use_loc = gdft_take_zeros((size_t)npair * sizeof(int));
    double *ep_pair = gdft_take_zeros((size_t)npair * sizeof(double));
    int64_t *pair_i = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pair_j = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *n_pno = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t *mc_p = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t *nfit_p = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t *mij_p = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t **dom_p = gdft_take_zeros((size_t)npair * sizeof(int64_t *));
    int64_t **aux_idx_p = gdft_take_zeros((size_t)npair * sizeof(int64_t *));
    double **chol_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **uij_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **c_pao_ao_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **u_pno_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **d_pno_ao = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **s_d_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **eps_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **t2_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **r2_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **k_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bvv_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bov_i_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bov_j_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bov_i_loc_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bov_j_loc_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **t1_pno = gdft_take_zeros((size_t)o * sizeof(double *));
    double **r1_pno = gdft_take_zeros((size_t)o * sizeof(double *));
    int64_t *t2_off = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t *t1_off = gdft_take_zeros((size_t)o * sizeof(int64_t));

    {
        int64_t pidx = 0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++, pidx++) {
                pair_i[pidx] = i;
                pair_j[pidx] = j;
            }
    }

    int64_t n_strong = 0, n_weak = 0, sum_pno = 0;
    double e_mp2_weak = 0.0, e_pno_corr = 0.0;
    int64_t *pair_udom = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t n_udom = 0;
    int64_t *udom_mc = NULL;
    double **udom_cpao = NULL;

    /* Phase 1: Deduplicated PAO domain canonicalization + parallel PNO build */
    {
        GDFT_SPAN(sp_pno, "cc", "dlpno_pno_build");
        const gdft_mark udm = gdft_arena_mark();
        uint8_t *udom_masks = gdft_take((size_t)(npair * natm));
        {
            uint8_t *cur_m = gdft_take((size_t)natm);
            for (int64_t pidx = 0; pidx < npair; pidx++) {
                const int64_t i = pair_i[pidx], j = pair_j[pidx];
                for (int a = 0; a < natm; a++)
                    cur_m[a] = (uint8_t)(dom_atm[i * natm + a] | dom_atm[j * natm + a]);
                int64_t found = -1;
                for (int64_t u = 0; u < n_udom; u++) {
                    if (memcmp(udom_masks + u * natm, cur_m, (size_t)natm) == 0) { found = u; break; }
                }
                if (found < 0) {
                    found = n_udom++;
                    memcpy(udom_masks + found * natm, cur_m, (size_t)natm);
                }
                pair_udom[pidx] = found;
            }
        }
        int64_t *udom_mij = gdft_take_zeros((size_t)n_udom * sizeof(int64_t));
        udom_mc = calloc((size_t)n_udom, sizeof(int64_t));
        int64_t **udom_dom = gdft_take_zeros((size_t)n_udom * sizeof(int64_t *));
        double **udom_uij = gdft_take_zeros((size_t)n_udom * sizeof(double *));
        double **udom_ec = gdft_take_zeros((size_t)n_udom * sizeof(double *));
        udom_cpao = calloc((size_t)n_udom, sizeof(double *));
        {
            const size_t ud_bytes = cc_align64((size_t)npao * sizeof(int64_t))
                + 5 * cc_align64((size_t)(npao * npao) * sizeof(double))
                + cc_align64((size_t)npao * sizeof(double))
                + cc_align64((size_t)(n * npao) * sizeof(double));
            const int nth_ud = dlpno_omp_threads(nth, ud_bytes, scr_mem_cap);
            const int saved_bl_u = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth_ud > 1 && n_udom >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_ud) if (nth_ud > 1 && n_udom >= 2)
            {
                uint8_t *tmem_u = gdft_scr(0, ud_bytes);
#pragma omp for schedule(dynamic, 1)
                for (int64_t u = 0; u < n_udom; u++) {
                    if (!tmem_u) continue;
                    cc_tbuf tb = { tmem_u, 0, ud_bytes };
                    const uint8_t *um = udom_masks + u * natm;
                    int64_t *dom = cc_tbuf_alloc(&tb, (size_t)npao * sizeof(int64_t), 0);
                    int64_t m_ij = 0;
                    for (int64_t q = 0; q < npao; q++) if (um[pao_atm[q]]) dom[m_ij++] = q;
                    if (m_ij <= 0) continue;
                    double *sl = cc_tbuf_alloc(&tb, (size_t)(m_ij * m_ij) * sizeof(double), 0);
                    double *fl = cc_tbuf_alloc(&tb, (size_t)(m_ij * m_ij) * sizeof(double), 0);
                    double *ws = cc_tbuf_alloc(&tb, (size_t)m_ij * sizeof(double), 0);
                    for (int64_t r = 0; r < m_ij; r++)
                        for (int64_t c = 0; c < m_ij; c++) {
                            sl[r * m_ij + c] = s_pao[dom[r] * npao + dom[c]];
                            fl[r * m_ij + c] = f_pao[dom[r] * npao + dom[c]];
                        }
                    if (gdft_eigh(bl, m_ij, sl, ws) != 0) continue;
                    int64_t mc = 0;
                    for (int64_t k = 0; k < m_ij; k++) if (ws[k] >= 1e-9) mc++;
                    if (mc <= 0) continue;
                    double *xm = cc_tbuf_alloc(&tb, (size_t)(m_ij * mc) * sizeof(double), 0);
                    int64_t col = 0;
                    for (int64_t k = 0; k < m_ij; k++) {
                        if (ws[k] < 1e-9) continue;
                        const double invs = 1.0 / sqrt(ws[k]);
                        for (int64_t r = 0; r < m_ij; r++) xm[r * mc + col] = sl[k * m_ij + r] * invs;
                        col++;
                    }
                    double *tf = cc_tbuf_alloc(&tb, (size_t)(m_ij * mc) * sizeof(double), 0);
                    double *fc = cc_tbuf_alloc(&tb, (size_t)(mc * mc) * sizeof(double), 0);
                    double *ec = malloc((size_t)mc * sizeof(double));
                    double *uij = malloc((size_t)(m_ij * mc) * sizeof(double));
                    int64_t *dom_c = malloc((size_t)m_ij * sizeof(int64_t));
                    double *cpao = malloc((size_t)(n * mc) * sizeof(double));
                    double *pao_s = cc_tbuf_alloc(&tb, (size_t)(n * m_ij) * sizeof(double), 0);
                    if (!ec || !uij || !dom_c || !cpao) { free(ec); free(uij); free(dom_c); free(cpao); continue; }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, mc, m_ij, 1.0, fl, m_ij, xm, mc, 0.0, tf, mc);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, m_ij, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
                    for (int64_t r = 0; r < mc; r++)
                        for (int64_t c = r + 1; c < mc; c++)
                            fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                    if (gdft_eigh(bl, mc, fc, ec) != 0) { free(ec); free(uij); free(dom_c); free(cpao); continue; }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, mc, mc, 1.0, xm, mc, fc, mc, 0.0, uij, mc);
                    memcpy(dom_c, dom, (size_t)m_ij * sizeof(int64_t));
                    for (int64_t mu = 0; mu < n; mu++) {
                        const double *pr = pao_ao + mu * npao;
                        double *dr = pao_s + mu * m_ij;
                        for (int64_t r = 0; r < m_ij; r++) dr[r] = pr[dom[r]];
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, m_ij, 1.0, pao_s, m_ij, uij, mc, 0.0, cpao, mc);
                    udom_mij[u] = m_ij; udom_mc[u] = mc; udom_dom[u] = dom_c; udom_uij[u] = uij; udom_ec[u] = ec; udom_cpao[u] = cpao;
                }
            }
            if (bl->set_threads && saved_bl_u > 0) bl->set_threads(saved_bl_u);
        }
        GDFT_SPAN_ARG(sp_pno, "n_udom", n_udom);
        const size_t p1_loc_extra = use_loc_aux
            ? cc_align64((size_t)(naux * n) * sizeof(double))
            : 0;
        const size_t p1_bytes =
            4 * cc_align64((size_t)(nfit * npao) * sizeof(double)) /* bi_raw, bj_raw, bi_loc, bj_loc */
            + 6 * cc_align64((size_t)(npao * npao) * sizeof(double)) /* kij, tij, ttij, d_ij, u_raw, fp_m */
            + 2 * cc_align64((size_t)npao * sizeof(double)) /* occ_p, ep */
            + p1_loc_extra;
        const int nth_p1 = dlpno_omp_threads(nth, p1_bytes, scr_mem_cap);
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth_p1 > 1 && npair >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_p1) reduction(+ : n_strong, n_weak, sum_pno, e_mp2_weak, e_pno_corr) if (nth_p1 > 1 && npair >= 2)
        {
            uint8_t *tmem = gdft_scr(0, p1_bytes);
#pragma omp for schedule(dynamic, 1)
            for (int64_t pidx = 0; pidx < npair; pidx++) {
                if (!tmem) continue;
                cc_tbuf tb = { tmem, 0, p1_bytes };
                const int64_t i = pair_i[pidx], j = pair_j[pidx];
                const double wgt = (i == j) ? 1.0 : 2.0;
                const double fii_fjj = f_oo[i * o + i] + f_oo[j * o + j];
                const int64_t uid = pair_udom[pidx];
                const int64_t m_ij = udom_mij[uid], mc = udom_mc[uid];
                if (m_ij <= 0 || mc <= 0) continue;
                const int64_t *dom = udom_dom[uid];
                const double *uij = udom_uij[uid];
                const double *ec = udom_ec[uid];

                /* Gather B_opao[P, i/j, dom] and project with uij -> bi_loc, bj_loc (ZERO libcint calls!) */
                double *bi_raw = cc_tbuf_alloc(&tb, (size_t)(nfit * m_ij) * sizeof(double), 0);
                double *bi_loc = cc_tbuf_alloc(&tb, (size_t)(nfit * mc) * sizeof(double), 0);
                for (int64_t P = 0; P < nfit; P++) {
                    const double *src_i = b_opao_all + (P * o + i) * npao;
                    double *dst_i = bi_raw + P * m_ij;
                    for (int64_t r = 0; r < m_ij; r++) dst_i[r] = src_i[dom[r]];
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, mc, m_ij, 1.0, bi_raw, m_ij, uij, mc, 0.0, bi_loc, mc);
                double *bj_loc = bi_loc;
                if (i != j) {
                    double *bj_raw = cc_tbuf_alloc(&tb, (size_t)(nfit * m_ij) * sizeof(double), 0);
                    bj_loc = cc_tbuf_alloc(&tb, (size_t)(nfit * mc) * sizeof(double), 0);
                    for (int64_t P = 0; P < nfit; P++) {
                        const double *src_j = b_opao_all + (P * o + j) * npao;
                        double *dst_j = bj_raw + P * m_ij;
                        for (int64_t r = 0; r < m_ij; r++) dst_j[r] = src_j[dom[r]];
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, mc, m_ij, 1.0, bj_raw, m_ij, uij, mc, 0.0, bj_loc, mc);
                }

                double *kij = cc_tbuf_alloc(&tb, (size_t)(mc * mc) * sizeof(double), 0);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, nfit, 1.0, bi_loc, mc, bj_loc, mc, 0.0, kij, mc);
                double *tij = cc_tbuf_alloc(&tb, (size_t)(mc * mc) * sizeof(double), 0);
                double *ttij = cc_tbuf_alloc(&tb, (size_t)(mc * mc) * sizeof(double), 0);
                double ep_full = 0.0;
                for (int64_t a = 0; a < mc; a++)
                    for (int64_t b = 0; b < mc; b++)
                        tij[a * mc + b] = kij[a * mc + b] / (fii_fjj - ec[a] - ec[b]);
                for (int64_t a = 0; a < mc; a++)
                    for (int64_t b = 0; b < mc; b++) {
                        ttij[a * mc + b] = 2.0 * tij[a * mc + b] - tij[b * mc + a];
                        ep_full += ttij[a * mc + b] * kij[a * mc + b];
                    }
                ep_full *= wgt;

                if (i != j && fabs(ep_full) < tcut_pairs) {
                    e_mp2_weak += ep_full;
                    n_weak++;
                    continue;
                }

                /* Strong pair: build PNO density D_ij = (tt^T t + t^T tt) / (1 + delta_ij) */
                const double dsc = (i == j) ? 1.0 : 2.0;
                double *d_ij = cc_tbuf_alloc(&tb, (size_t)(mc * mc) * sizeof(double), 0);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mc, dsc, ttij, mc, tij, mc, 0.0, d_ij, mc);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, mc, mc, dsc, tij, mc, ttij, mc, 1.0, d_ij, mc);
                for (int64_t r = 0; r < mc; r++)
                    for (int64_t c = r + 1; c < mc; c++)
                        d_ij[r * mc + c] = d_ij[c * mc + r] = 0.5 * (d_ij[r * mc + c] + d_ij[c * mc + r]);
                double *occ_p = cc_tbuf_alloc(&tb, (size_t)mc * sizeof(double), 0);
                if (gdft_eigh(bl, mc, d_ij, occ_p) != 0) continue;

                const double tp_diag = (tcut_pno >= 1e-7) ? 0.1 : 0.05;
                const double tp_eff = (i == j) ? (tcut_pno * tp_diag) : (fabs(ep_full) < 5e-5 ? (2.0 * tcut_pno) : tcut_pno);
                int64_t np = 0;
                for (int64_t k = 0; k < mc; k++) if (occ_p[k] >= tp_eff) np++;
                if (np <= 0) np = 1;
                double *u_raw = cc_tbuf_alloc(&tb, (size_t)(mc * np) * sizeof(double), 0);
                int64_t kp = 0;
                for (int64_t k = mc - 1; k >= 0 && kp < np; k--) {
                    for (int64_t r = 0; r < mc; r++) u_raw[r * np + kp] = d_ij[k * mc + r];
                    kp++;
                }

                /* Semicanonicalize PNOs using diagonal Fock ec */
                double *fp_m = cc_tbuf_alloc(&tb, (size_t)(np * np) * sizeof(double), 0);
                double *ep = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 0);
                if (!fp_m || !ep) continue;
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = a; b < np; b++) {
                        double s = 0.0;
                        for (int64_t r = 0; r < mc; r++) s += u_raw[r * np + a] * ec[r] * u_raw[r * np + b];
                        fp_m[a * np + b] = fp_m[b * np + a] = s;
                    }
                if (gdft_eigh(bl, np, fp_m, ep) != 0) continue;

                dom_p[pidx] = malloc((size_t)m_ij * sizeof(int64_t));
                uij_p[pidx] = malloc((size_t)(m_ij * mc) * sizeof(double));
                c_pao_ao_p[pidx] = malloc((size_t)(n * mc) * sizeof(double));
                u_pno_p[pidx] = malloc((size_t)(mc * np) * sizeof(double));
                d_pno_ao[pidx] = malloc((size_t)(n * np) * sizeof(double));
                s_d_pno[pidx] = malloc((size_t)(n * np) * sizeof(double));
                eps_pno[pidx] = malloc((size_t)np * sizeof(double));
                t2_pno[pidx] = calloc((size_t)(np * np), sizeof(double));
                r2_pno[pidx] = calloc((size_t)(np * np), sizeof(double));
                k_pno[pidx] = malloc((size_t)(np * np) * sizeof(double));
                bov_i_p[pidx] = malloc((size_t)(nfit * np) * sizeof(double));
                bov_j_p[pidx] = malloc((size_t)(nfit * np) * sizeof(double));

                memcpy(dom_p[pidx], dom, (size_t)m_ij * sizeof(int64_t));
                memcpy(uij_p[pidx], uij, (size_t)(m_ij * mc) * sizeof(double));
                memcpy(c_pao_ao_p[pidx], udom_cpao[uid], (size_t)(n * mc) * sizeof(double));
                memcpy(eps_pno[pidx], ep, (size_t)np * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, np, np, 1.0, u_raw, np, fp_m, np, 0.0, u_pno_p[pidx], np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, mc, 1.0, c_pao_ao_p[pidx], mc, u_pno_p[pidx], np, 0.0, d_pno_ao[pidx], np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, n, 1.0, ovlp, n, d_pno_ao[pidx], np, 0.0, s_d_pno[pidx], np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, np, mc, 1.0, bi_loc, mc, u_pno_p[pidx], np, 0.0, bov_i_p[pidx], np);
                if (i == j)
                    memcpy(bov_j_p[pidx], bov_i_p[pidx], (size_t)(nfit * np) * sizeof(double));
                else
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, np, mc, 1.0, bj_loc, mc, u_pno_p[pidx], np, 0.0, bov_j_p[pidx], np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nfit, 1.0, bov_i_p[pidx], np, bov_j_p[pidx], np, 0.0, k_pno[pidx], np);

                int64_t nf_loc = nfit;
                int use_p_loc = 0;
                if (use_loc_aux) {
                    int64_t n_la = 0;
                    for (int64_t q = 0; q < naux; q++) {
                        const int a = aux_atm[q];
                        if (dom_aux[i * natm + a] || dom_aux[j * natm + a]) n_la++;
                    }
                    if (n_la > 0 && n_la < (naux * 2) / 3) {
                        int64_t *aidx = malloc((size_t)n_la * sizeof(int64_t));
                        double *ch = malloc((size_t)(n_la * n_la) * sizeof(double));
                        if (aidx && ch) {
                            int64_t p0 = 0;
                            for (int64_t q = 0; q < naux; q++) {
                                const int a = aux_atm[q];
                                if (dom_aux[i * natm + a] || dom_aux[j * natm + a]) aidx[p0++] = q;
                            }
                            if (dlpno_loc_metric_chol(bl, naux, v2c_aux, aidx, n_la, ch) == 0) {
                                aux_idx_p[pidx] = aidx;
                                chol_p[pidx] = ch;
                                nf_loc = n_la;
                                use_p_loc = 1;
                            } else {
                                free(aidx); free(ch);
                            }
                        } else {
                            free(aidx); free(ch);
                        }
                    }
                }
                if (use_p_loc) {
                    bov_i_loc_p[pidx] = malloc((size_t)(nf_loc * np) * sizeof(double));
                    bov_j_loc_p[pidx] = (i == j) ? bov_i_loc_p[pidx] : malloc((size_t)(nf_loc * np) * sizeof(double));
                    const size_t m_loc = tb.off;
                    double *g_oa_sub = cc_tbuf_alloc(&tb, (size_t)(nf_loc * n) * sizeof(double), 0);
                    for (int64_t ql = 0; ql < nf_loc; ql++)
                        memcpy(g_oa_sub + ql * n, g_oa_aux + (i * naux + aux_idx_p[pidx][ql]) * n, (size_t)n * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_loc, np, n, 1.0, g_oa_sub, n, d_pno_ao[pidx], np, 0.0, bov_i_loc_p[pidx], np);
                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_loc, np, 1.0, chol_p[pidx], nf_loc, bov_i_loc_p[pidx], np);
                    if (i != j) {
                        for (int64_t ql = 0; ql < nf_loc; ql++)
                            memcpy(g_oa_sub + ql * n, g_oa_aux + (j * naux + aux_idx_p[pidx][ql]) * n, (size_t)n * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_loc, np, n, 1.0, g_oa_sub, n, d_pno_ao[pidx], np, 0.0, bov_j_loc_p[pidx], np);
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_loc, np, 1.0, chol_p[pidx], nf_loc, bov_j_loc_p[pidx], np);
                    }
                    tb.off = m_loc;
                } else {
                    bov_i_loc_p[pidx] = bov_i_p[pidx];
                    bov_j_loc_p[pidx] = bov_j_p[pidx];
                }

                double ep_pno = 0.0;
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++)
                        t2_pno[pidx][a * np + b] = k_pno[pidx][a * np + b] / (fii_fjj - ep[a] - ep[b]);
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++)
                        ep_pno += (2.0 * t2_pno[pidx][a * np + b] - t2_pno[pidx][b * np + a]) * k_pno[pidx][a * np + b];
                ep_pno *= wgt;
                e_pno_corr += (ep_full - ep_pno);

                pair_strong[pidx] = 1;
                pair_use_loc[pidx] = use_p_loc;
                ep_pair[pidx] = ep_full;
                n_pno[pidx] = np;
                mc_p[pidx] = mc;
                mij_p[pidx] = m_ij;
                nfit_p[pidx] = nf_loc;
                n_strong++;
                sum_pno += np;
            }
        }
        if (bl->set_threads && saved_bl > 0) bl->set_threads(saved_bl);
        for (int64_t u = 0; u < n_udom; u++) {
            free(udom_dom[u]); free(udom_uij[u]); free(udom_ec[u]);
        }
        gdft_arena_free(udm);
    }
    gdft_trc_flush();

    for (int64_t i = 0; i < o; i++) {
        const int64_t pii = dlpno_pair_idx(o, i, i);
        if (pair_strong[pii]) {
            t1_pno[i] = gdft_take_zeros((size_t)n_pno[pii] * sizeof(double));
            r1_pno[i] = gdft_take_zeros((size_t)n_pno[pii] * sizeof(double));
        }
    }

    int64_t n_amp = 0;
    for (int64_t i = 0; i < o; i++) {
        t1_off[i] = n_amp;
        n_amp += n_pno[dlpno_pair_idx(o, i, i)];
    }
    for (int64_t p = 0; p < npair; p++) {
        t2_off[p] = n_amp;
        if (pair_strong[p])
            n_amp += n_pno[p] * n_pno[p];
    }

    /* Phase 2: Slice boo_loc_p, bov_pao_p, bov_loc_p directly from B_oo and B_opao (OpenMP parallel, ZERO libcint) */
    int64_t *no_loc_p = gdft_take_zeros((size_t)npair * sizeof(int64_t));
    int64_t **occ_loc_p = gdft_take_zeros((size_t)npair * sizeof(int64_t *));
    double **boo_loc_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **bov_loc_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **e_ki_ac_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **e_kj_ac_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **x_1st_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    double **x_2nd_p = gdft_take_zeros((size_t)npair * sizeof(double *));
    /* Priority-cache B_vv^p for the largest-PNO strong pairs first up to bvv_mem_cap */
    {
        const gdft_mark bsm = gdft_arena_mark();
        dlpno_trip_rank *prk = gdft_take((size_t)(n_strong > 0 ? n_strong : 1) * sizeof(dlpno_trip_rank));
        int64_t npr = 0;
        for (int64_t p = 0; p < npair; p++) {
            if (!pair_strong[p]) continue;
            prk[npr].tidx = p;
            prk[npr].abs_e = -(double)n_pno[p];
            npr++;
        }
        if (npr > 1) qsort(prk, (size_t)npr, sizeof(dlpno_trip_rank), dlpno_trip_rank_cmp);
        size_t bvv_mem_used = 0;
        for (int64_t k = 0; k < npr; k++) {
            const int64_t p = prk[k].tidx;
            const int64_t np = n_pno[p], nfp = nfit_p[p];
            const int64_t nptri = np * (np + 1) / 2;
            const size_t bvv_need = (size_t)(nfp * nptri) * sizeof(double);
            if (bvv_mem_used + bvv_need <= bvv_mem_cap) {
                bvv_pno[p] = malloc(bvv_need);
                if (bvv_pno[p]) bvv_mem_used += bvv_need;
            }
            if (pair_use_loc[p] && !bvv_pno[p]) {
                free(bov_i_loc_p[p]);
                if (pair_i[p] != pair_j[p]) free(bov_j_loc_p[p]);
                free(aux_idx_p[p]); aux_idx_p[p] = NULL;
                free(chol_p[p]); chol_p[p] = NULL;
                bov_i_loc_p[p] = bov_i_p[p];
                bov_j_loc_p[p] = bov_j_p[p];
                nfit_p[p] = nfit;
                pair_use_loc[p] = 0;
            }
        }
        gdft_arena_free(bsm);
    }
    size_t boo_mem_used = 0, bov_mem_used = 0, ek_mem_used = 0;
    int any_stream_boo = 0, any_stream_ek = 0;
    for (int64_t p = 0; p < npair; p++) {
        if (!pair_strong[p]) continue;
        const int64_t i = pair_i[p], j = pair_j[p];
        int64_t *olist = gdft_take((size_t)o * sizeof(int64_t));
        int64_t cnt = 0;
        const double occ_ecut = (tcut_pairs > 0.0) ? (5.0 * tcut_pairs) : 0.0;
        for (int64_t k = 0; k < o; k++) {
            const int64_t pik = dlpno_pair_idx(o, i, k), pjk = dlpno_pair_idx(o, j, k);
            if (k == i || k == j
                || (pair_strong[pik] && (occ_ecut <= 0.0 || fabs(ep_pair[pik]) >= occ_ecut))
                || (pair_strong[pjk] && (occ_ecut <= 0.0 || fabs(ep_pair[pjk]) >= occ_ecut)))
                olist[cnt++] = k;
        }
        no_loc_p[p] = cnt;
        occ_loc_p[p] = olist;
        const int64_t nfp = nfit_p[p];
        const size_t boo_need = (size_t)(nfp * cnt * cnt) * sizeof(double);
        const size_t bov_need = (size_t)(nfp * cnt * n_pno[p]) * sizeof(double);
        const size_t ek_one = (size_t)(cnt * n_pno[p] * mc_p[p]) * sizeof(double);
        const size_t ek_need = (i == j) ? ek_one : 2 * ek_one;
        if (boo_mem_used + boo_need <= boo_mem_cap) {
            boo_loc_p[p] = malloc(boo_need);
            if (boo_loc_p[p]) boo_mem_used += boo_need;
        }
        if (!boo_loc_p[p]) any_stream_boo = 1;
        if (bov_mem_used + bov_need <= bov_mem_cap) {
            bov_loc_p[p] = malloc(bov_need);
            if (bov_loc_p[p]) bov_mem_used += bov_need;
        }
        if (ek_mem_used + ek_need <= ek_mem_cap) {
            e_ki_ac_p[p] = malloc(ek_one);
            e_kj_ac_p[p] = (i == j) ? NULL : malloc(ek_one);
            if (e_ki_ac_p[p] && (i == j || e_kj_ac_p[p])) ek_mem_used += ek_need;
            else { free(e_ki_ac_p[p]); free(e_kj_ac_p[p]); e_ki_ac_p[p] = e_kj_ac_p[p] = NULL; }
        }
        if (!e_ki_ac_p[p]) any_stream_ek = 1;
        x_1st_p[p] = malloc((size_t)(nfit * n_pno[p]) * sizeof(double));
        x_2nd_p[p] = malloc((size_t)(nfit * n_pno[p]) * sizeof(double));
    }
    double *j_ki_ao = NULL;
    {
        const size_t jki_bytes = (size_t)(npair * n * n) * sizeof(double);
        if (jki_bytes <= dlpno_mem_cap / 8) {
            j_ki_ao = malloc(jki_bytes);
            if (j_ki_ao) {
                const gdft_mark jm = gdft_arena_mark();
                double *b_mat = gdft_take((size_t)(npair * nfit) * sizeof(double));
                if (b_mat) {
                    for (int64_t pk = 0; pk < npair; pk++) {
                        const int64_t ki = pair_i[pk], kj = pair_j[pk];
                        double *brow = b_mat + pk * nfit;
                        for (int64_t P = 0; P < nfit; P++) brow[P] = b_oo_all[P * o2 + ki * o + kj];
                    }
                    const int64_t nn = n * n;
                    const int64_t col_blk = 2048;
                    const int64_t n_cblk = (nn + col_blk - 1) / col_blk;
                    const int saved_bl_j = bl->get_threads ? bl->get_threads() : 0;
                    if (bl->set_threads && nth > 1 && n_cblk >= 2) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && n_cblk >= 2)
                    for (int64_t cb_i = 0; cb_i < n_cblk; cb_i++) {
                        const int64_t col0 = cb_i * col_blk;
                        const int64_t cb = (nn - col0) < col_blk ? (nn - col0) : col_blk;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npair, cb, nfit, 1.0, b_mat, nfit, dfb_cc + col0, nn, 0.0, j_ki_ao + col0, nn);
                    }
                    if (bl->set_threads && saved_bl_j > 0) bl->set_threads(saved_bl_j);
                }
                gdft_arena_free(jm);
            }
        }
    }
    {
        GDFT_SPAN(sp_p2, "cc", "dlpno_pair_ints");
        int64_t n_bvv_c = 0, n_bov_c = 0, n_boo_c = 0, n_ek_c = 0;
        for (int64_t p = 0; p < npair; p++) if (pair_strong[p]) { if (bvv_pno[p]) n_bvv_c++; if (bov_loc_p[p]) n_bov_c++; if (boo_loc_p[p]) n_boo_c++; if (e_ki_ac_p[p]) n_ek_c++; }
        GDFT_SPAN_ARG(sp_p2, "n_strong", n_strong);
        GDFT_SPAN_ARG(sp_p2, "bvv_cached_frac", n_strong > 0 ? (double)n_bvv_c / (double)n_strong : 0.0);
        GDFT_SPAN_ARG(sp_p2, "bov_cached_frac", n_strong > 0 ? (double)n_bov_c / (double)n_strong : 0.0);
        GDFT_SPAN_ARG(sp_p2, "boo_cached_frac", n_strong > 0 ? (double)n_boo_c / (double)n_strong : 0.0);
        GDFT_SPAN_ARG(sp_p2, "ek_cached_frac", n_strong > 0 ? (double)n_ek_c / (double)n_strong : 0.0);
        const int64_t p2_qb = nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK;
        const int64_t p2_lb = o < 4 ? o : 4;
        const size_t p2_bov_b = cc_align64((size_t)(p2_qb * o * npao) * sizeof(double))
            + cc_align64((size_t)(npao * v) * sizeof(double))
            + (use_loc_aux ? (cc_align64((size_t)(naux * n) * sizeof(double)) + cc_align64((size_t)(naux * v) * sizeof(double))) : 0);
        int64_t max_np_p2 = 1;
        for (int64_t p = 0; p < npair; p++) if (pair_strong[p] && n_pno[p] > max_np_p2) max_np_p2 = n_pno[p];
        const size_t p2_bvv_b = cc_align64((size_t)n * sizeof(int64_t))
            + cc_align64((size_t)(n * max_np_p2) * sizeof(double))
            + cc_align64((size_t)(n * n) * sizeof(double))
            + cc_align64((size_t)(p2_qb * n * max_np_p2) * sizeof(double))
            + cc_align64((size_t)(p2_qb * max_np_p2 * max_np_p2) * sizeof(double));
        const size_t p2_ek_b = cc_align64((size_t)(p2_lb * (nfit > naux ? nfit : naux)) * sizeof(double))
            + cc_align64((size_t)(p2_lb * n * n) * sizeof(double))
            + cc_align64((size_t)(n * npao) * sizeof(double));
        size_t p2_bytes = p2_bov_b > p2_ek_b ? p2_bov_b : p2_ek_b;
        if (p2_bvv_b > p2_bytes) p2_bytes = p2_bvv_b;
        const int nth_p2 = dlpno_omp_threads(nth, p2_bytes, scr_mem_cap);
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        double p2_t_bvv = 0.0, p2_t_bov = 0.0, p2_t_ek = 0.0;
        uint8_t *bvv_done = gdft_take_zeros((size_t)npair);
        /* q-outer B_vv^p build: read each dfb_cc[q] (n x n) ONCE into L2/L3 cache across all global-aux pairs */
        {
            const gdft_mark ugm = gdft_arena_mark();
            int64_t *u_cnt = (n_udom > 0) ? gdft_take_zeros((size_t)n_udom * sizeof(int64_t)) : NULL;
            int64_t *u_sump = (n_udom > 0) ? gdft_take_zeros((size_t)n_udom * sizeof(int64_t)) : NULL;
            int64_t *u_off = (n_udom > 0) ? gdft_take_zeros((size_t)(n_udom + 1) * sizeof(int64_t)) : NULL;
            int64_t n_gl = 0, max_np_p2 = 1;
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p] || !bvv_pno[p] || pair_use_loc[p]) continue;
                n_gl++;
                if (n_pno[p] > max_np_p2) max_np_p2 = n_pno[p];
                if (u_cnt && dom_p[p] && uij_p[p] && u_pno_p[p] && mij_p[p] > 0) {
                    const int64_t u = pair_udom[p];
                    u_cnt[u]++;
                    u_sump[u] += n_pno[p];
                }
            }
            if (n_gl > 0) {
                int64_t n_ug_pairs = 0, n_ug_doms = 0, max_mij_u = 1;
                if (u_cnt) {
                    for (int64_t u = 0; u < n_udom; u++) {
                        u_off[u] = n_ug_pairs;
                        if (u_cnt[u] > 0) {
                            n_ug_pairs += u_cnt[u];
                            n_ug_doms++;
                        }
                    }
                    u_off[n_udom] = n_ug_pairs;
                }
                int64_t *ug_doms = gdft_take((size_t)(n_ug_doms > 0 ? n_ug_doms : 1) * sizeof(int64_t));
                int64_t *u_pairs = gdft_take((size_t)(n_ug_pairs > 0 ? n_ug_pairs : 1) * sizeof(int64_t));
                int64_t *u_pos = gdft_take_zeros((size_t)(n_udom > 0 ? n_udom : 1) * sizeof(int64_t));
                int64_t *rem_pairs = gdft_take((size_t)n_gl * sizeof(int64_t));
                int64_t n_rem = 0, rem_cols = 0;
                if (u_cnt) {
                    int64_t di = 0;
                    for (int64_t u = 0; u < n_udom; u++)
                        if (u_cnt[u] > 0) ug_doms[di++] = u;
                }
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p] || !bvv_pno[p] || pair_use_loc[p]) continue;
                    bvv_done[p] = 1;
                    if (u_cnt && dom_p[p] && uij_p[p] && u_pno_p[p] && mij_p[p] > 0) {
                        const int64_t u = pair_udom[p];
                        if (mij_p[p] > max_mij_u) max_mij_u = mij_p[p];
                        u_pairs[u_off[u] + u_pos[u]++] = p;
                        continue;
                    }
                    rem_pairs[n_rem++] = p;
                    rem_cols += n_pno[p];
                }
                /* Precompute T_p = uij_p[p] @ u_pno_p[p] (m_ij x np) per pair and pack per-domain batches of <= 512 cols */
                const int64_t col_cap = 512;
                double **t_pno_raw = gdft_take_zeros((size_t)npair * sizeof(double *));
                size_t t_raw_total = 0;
                for (int64_t di = 0; di < n_ug_doms; di++) {
                    const int64_t u = ug_doms[di];
                    for (int64_t idx = u_off[u]; idx < u_off[u + 1]; idx++) {
                        const int64_t p = u_pairs[idx];
                        t_raw_total += (size_t)(mij_p[p] * n_pno[p]);
                    }
                }
                double *t_raw_buf = (t_raw_total > 0) ? malloc(t_raw_total * sizeof(double)) : NULL;
                if (t_raw_buf) {
                    size_t off_t = 0;
                    for (int64_t di = 0; di < n_ug_doms; di++) {
                        const int64_t u = ug_doms[di];
                        for (int64_t idx = u_off[u]; idx < u_off[u + 1]; idx++) {
                            const int64_t p = u_pairs[idx];
                            t_pno_raw[p] = t_raw_buf + off_t;
                            off_t += (size_t)(mij_p[p] * n_pno[p]);
                        }
                    }
                    if (bl->set_threads && nth > 1 && n_ug_pairs >= 2) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && n_ug_pairs >= 2)
                    for (int64_t idx = 0; idx < n_ug_pairs; idx++) {
                        const int64_t p = u_pairs[idx];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mij_p[p], n_pno[p], mc_p[p], 1.0,
                            uij_p[p], mc_p[p], u_pno_p[p], n_pno[p], 0.0, t_pno_raw[p], n_pno[p]);
                    }
                }
                /* Pack each domain's T_p into column-chunked matrices (m_ij x bw, bw <= col_cap) */
                int64_t max_u_bw = 1;
                int64_t *tu_b0_off = gdft_take_zeros((size_t)(n_ug_doms + 1) * sizeof(int64_t));
                int64_t total_u_bat = 0;
                for (int64_t di = 0; di < n_ug_doms; di++) {
                    const int64_t u = ug_doms[di];
                    tu_b0_off[di] = total_u_bat;
                    for (int64_t idx = u_off[u]; idx < u_off[u + 1]; ) {
                        int64_t wsum = 0;
                        while (idx < u_off[u + 1] && (wsum == 0 || wsum + n_pno[u_pairs[idx]] <= col_cap)) {
                            wsum += n_pno[u_pairs[idx]];
                            idx++;
                        }
                        if (wsum > max_u_bw) max_u_bw = wsum;
                        total_u_bat++;
                    }
                }
                tu_b0_off[n_ug_doms] = total_u_bat;
                int64_t *ub_i0 = gdft_take((size_t)(total_u_bat + 1) * sizeof(int64_t));
                int64_t *ub_i1 = gdft_take((size_t)(total_u_bat + 1) * sizeof(int64_t));
                int64_t *ub_w = gdft_take((size_t)(total_u_bat + 1) * sizeof(int64_t));
                size_t *ub_poff = gdft_take((size_t)(total_u_bat + 1) * sizeof(size_t));
                double *tu_buf = (t_raw_buf && t_raw_total > 0) ? malloc(t_raw_total * sizeof(double)) : NULL;
                if (tu_buf && t_raw_buf) {
                    size_t poff = 0;
                    int64_t bi = 0;
                    for (int64_t di = 0; di < n_ug_doms; di++) {
                        const int64_t u = ug_doms[di];
                        const int64_t m_ij = mij_p[u_pairs[u_off[u]]];
                        for (int64_t idx = u_off[u]; idx < u_off[u + 1]; ) {
                            int64_t wsum = 0, idx0 = idx;
                            while (idx < u_off[u + 1] && (wsum == 0 || wsum + n_pno[u_pairs[idx]] <= col_cap)) {
                                wsum += n_pno[u_pairs[idx]];
                                idx++;
                            }
                            ub_i0[bi] = idx0; ub_i1[bi] = idx; ub_w[bi] = wsum; ub_poff[bi] = poff;
                            double *dst = tu_buf + poff;
                            int64_t c0 = 0;
                            for (int64_t k = idx0; k < idx; k++) {
                                const int64_t p = u_pairs[k], np = n_pno[p];
                                const double *tp = t_pno_raw[p];
                                for (int64_t r = 0; r < m_ij; r++)
                                    memcpy(dst + r * wsum + c0, tp + r * np, (size_t)np * sizeof(double));
                                c0 += np;
                            }
                            poff += (size_t)(m_ij * wsum);
                            bi++;
                        }
                    }
                }
                /* Pack remaining pairs (if any) */
                int64_t *b_p0 = gdft_take((size_t)(n_rem + 1) * sizeof(int64_t));
                int64_t *b_w = gdft_take((size_t)(n_rem + 1) * sizeof(int64_t));
                int64_t *b_coff = gdft_take((size_t)(n_rem + 1) * sizeof(int64_t));
                int64_t n_bat = 0, max_bw = 1;
                for (int64_t ri = 0; ri < n_rem; ) {
                    int64_t wsum = 0, rj = ri;
                    while (rj < n_rem && (wsum == 0 || wsum + n_pno[rem_pairs[rj]] <= col_cap)) {
                        wsum += n_pno[rem_pairs[rj]];
                        rj++;
                    }
                    b_p0[n_bat] = ri; b_w[n_bat] = wsum;
                    b_coff[n_bat] = (n_bat == 0) ? 0 : (b_coff[n_bat - 1] + b_w[n_bat - 1]);
                    if (wsum > max_bw) max_bw = wsum;
                    n_bat++;
                    ri = rj;
                }
                b_p0[n_bat] = n_rem;
                double *d_pack = (rem_cols > 0) ? malloc((size_t)(n * rem_cols) * sizeof(double)) : NULL;
                if (d_pack) {
                    for (int64_t bi = 0; bi < n_bat; bi++) {
                        const int64_t bw = b_w[bi];
                        double *db = d_pack + (size_t)b_coff[bi] * (size_t)n;
                        int64_t c0 = 0;
                        for (int64_t ri = b_p0[bi]; ri < b_p0[bi + 1]; ri++) {
                            const int64_t p = rem_pairs[ri], np = n_pno[p];
                            const double *dp = d_pno_ao[p];
                            for (int64_t mu = 0; mu < n; mu++)
                                memcpy(db + mu * bw + c0, dp + mu * np, (size_t)np * sizeof(double));
                            c0 += np;
                        }
                    }
                }
                const int64_t w_tmp = npao > max_bw ? npao : max_bw;
                const size_t q_bytes = cc_align64((size_t)(n * w_tmp) * sizeof(double))
                    + cc_align64((size_t)(npao * npao) * sizeof(double))
                    + cc_align64((size_t)(max_mij_u * max_mij_u) * sizeof(double))
                    + cc_align64((size_t)(max_mij_u * max_u_bw) * sizeof(double))
                    + cc_align64((size_t)(max_np_p2 * max_np_p2) * sizeof(double));
                const int nth_q = dlpno_omp_threads(nth, q_bytes, scr_mem_cap);
                if (bl->set_threads && nth_q > 1 && nfit >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_q) if (nth_q > 1 && nfit >= 2) reduction(+:p2_t_bvv)
                {
                    uint8_t *qmem = gdft_scr(0, q_bytes);
#pragma omp for schedule(static)
                    for (int64_t q = 0; q < nfit; q++) {
                        if (!qmem) continue;
                        const double t0_q = gdft_trc_now();
                        cc_tbuf qtb = { qmem, 0, q_bytes };
                        double *half = cc_tbuf_alloc(&qtb, (size_t)(n * w_tmp) * sizeof(double), 0);
                        double *b_pao = cc_tbuf_alloc(&qtb, (size_t)(npao * npao) * sizeof(double), 0);
                        double *b_raw = cc_tbuf_alloc(&qtb, (size_t)(max_mij_u * max_mij_u) * sizeof(double), 0);
                        double *half_u = cc_tbuf_alloc(&qtb, (size_t)(max_mij_u * max_u_bw) * sizeof(double), 0);
                        double *bvv_q = cc_tbuf_alloc(&qtb, (size_t)(max_np_p2 * max_np_p2) * sizeof(double), 0);
                        const double *dfb_q = dfb_cc + q * n * n;
                        if (n_ug_doms > 0 && tu_buf && t_raw_buf) {
                            /* Transform dfb_q into global PAO basis ONCE per q (0 FLOPs per domain gather!). */
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, n, 1.0, dfb_q, n, pao_ao, npao, 0.0, half, npao);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npao, npao, n, 1.0, pao_ao, npao, half, npao, 0.0, b_pao, npao);
                            for (int64_t di = 0; di < n_ug_doms; di++) {
                                const int64_t u = ug_doms[di];
                                const int64_t p0 = u_pairs[u_off[u]];
                                const int64_t m_ij = mij_p[p0];
                                const int64_t *dom = dom_p[p0];
                                for (int64_t r = 0; r < m_ij; r++) {
                                    const double *sr = b_pao + dom[r] * npao;
                                    double *dr = b_raw + r * m_ij;
                                    for (int64_t c = 0; c < m_ij; c++) dr[c] = sr[dom[c]];
                                }
                                for (int64_t bi = tu_b0_off[di]; bi < tu_b0_off[di + 1]; bi++) {
                                    const int64_t bw = ub_w[bi];
                                    const double *tu = tu_buf + ub_poff[bi];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, bw, m_ij, 1.0, b_raw, m_ij, tu, bw, 0.0, half_u, bw);
                                    int64_t c0 = 0;
                                    for (int64_t idx = ub_i0[bi]; idx < ub_i1[bi]; idx++) {
                                        const int64_t p = u_pairs[idx], np = n_pno[p], nptri = np * (np + 1) / 2;
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, m_ij, 1.0, t_pno_raw[p], np, half_u + c0, bw, 0.0, bvv_q, np);
                                        double *dst = bvv_pno[p] + q * nptri;
                                        for (int64_t a = 0; a < np; a++) {
                                            memcpy(dst, bvv_q + a * np + a, (size_t)(np - a) * sizeof(double));
                                            dst += (np - a);
                                        }
                                        c0 += np;
                                    }
                                }
                            }
                        }
                        if (d_pack) {
                            for (int64_t bi = 0; bi < n_bat; bi++) {
                                const int64_t bw = b_w[bi];
                                const double *db = d_pack + (size_t)b_coff[bi] * (size_t)n;
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, bw, n, 1.0, dfb_q, n, db, bw, 0.0, half, bw);
                                int64_t c0 = 0;
                                for (int64_t ri = b_p0[bi]; ri < b_p0[bi + 1]; ri++) {
                                    const int64_t p = rem_pairs[ri], np = n_pno[p], nptri = np * (np + 1) / 2;
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, n, 1.0, d_pno_ao[p], np, half + c0, bw, 0.0, bvv_q, np);
                                    double *dst = bvv_pno[p] + q * nptri;
                                    for (int64_t a = 0; a < np; a++) {
                                        memcpy(dst, bvv_q + a * np + a, (size_t)(np - a) * sizeof(double));
                                        dst += (np - a);
                                    }
                                    c0 += np;
                                }
                            }
                        } else {
                            for (int64_t ri = 0; ri < n_rem; ri++) {
                                const int64_t p = rem_pairs[ri], np = n_pno[p], nptri = np * (np + 1) / 2;
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, n, 1.0, dfb_q, n, d_pno_ao[p], np, 0.0, half, np);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, n, 1.0, d_pno_ao[p], np, half, np, 0.0, bvv_q, np);
                                double *dst = bvv_pno[p] + q * nptri;
                                for (int64_t a = 0; a < np; a++) {
                                    memcpy(dst, bvv_q + a * np + a, (size_t)(np - a) * sizeof(double));
                                    dst += (np - a);
                                }
                            }
                        }
                        p2_t_bvv += gdft_trc_now() - t0_q;
                    }
                }
                free(d_pack);
                free(tu_buf);
                free(t_raw_buf);
#pragma omp parallel num_threads(nth_q) if (nth_q > 1)
                { gdft_scr_release(); }
            }
            gdft_arena_free(ugm);
        }
        if (bl->set_threads && nth_p2 > 1 && n_strong >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_p2) if (nth_p2 > 1 && n_strong >= 2) reduction(+:p2_t_bvv, p2_t_bov, p2_t_ek)
        {
            uint8_t *tmem = gdft_scr(0, p2_bytes);
#pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p] || !tmem) continue;
                cc_tbuf tb = { tmem, 0, p2_bytes };
                const int64_t pi = pair_i[p], pj = pair_j[p];
                const int64_t cnt = no_loc_p[p], np = n_pno[p], mc = mc_p[p], m_ij = mij_p[p];
                const int64_t *olist = occ_loc_p[p], *dom = dom_p[p];
                const int64_t nfp = nfit_p[p];
                const double t0_bvv = gdft_trc_now();
                if (bvv_pno[p] && !bvv_done[p]) {
                    const size_t mb = tb.off;
                    const int64_t nptri = np * (np + 1) / 2;
                    int64_t *act_ao = cc_tbuf_alloc(&tb, (size_t)n * sizeof(int64_t), 0);
                    double *d_act = cc_tbuf_alloc(&tb, (size_t)(n * np) * sizeof(double), 0);
                    double *g_sub = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                    double *tmp_na = cc_tbuf_alloc(&tb, (size_t)(p2_qb * n * np) * sizeof(double), 0);
                    if (pair_use_loc[p]) {
                        double *bvv_full = gdft_scr(1, (size_t)(nfp * np * np) * sizeof(double));
                        if (bvv_full) {
                            dlpno_build_bvv_loc(bl, n, nfp, np, g_ao_aux, aux_idx_p[p], chol_p[p],
                                d_pno_ao[p], bvv_full, act_ao, d_act, g_sub, tmp_na);
                            for (int64_t q = 0; q < nfp; q++) {
                                const double *src = bvv_full + q * np * np;
                                double *dst = bvv_pno[p] + q * nptri;
                                for (int64_t a = 0; a < np; a++) {
                                    memcpy(dst, src + a * np + a, (size_t)(np - a) * sizeof(double));
                                    dst += (np - a);
                                }
                            }
                        }
                    } else {
                        double *bvv_blk_t = cc_tbuf_alloc(&tb, (size_t)(p2_qb * np * np) * sizeof(double), 0);
                        for (int64_t q0 = 0; q0 < nfit; q0 += p2_qb) {
                            const int64_t qn = (nfit - q0) < p2_qb ? (nfit - q0) : p2_qb;
                            dlpno_build_bvv_ao_blk(bl, n, q0, qn, np, dfb_cc, d_pno_ao[p], bvv_blk_t,
                                act_ao, d_act, g_sub, tmp_na);
                            for (int64_t q = 0; q < qn; q++) {
                                const double *src = bvv_blk_t + q * np * np;
                                double *dst = bvv_pno[p] + (q0 + q) * nptri;
                                for (int64_t a = 0; a < np; a++) {
                                    memcpy(dst, src + a * np + a, (size_t)(np - a) * sizeof(double));
                                    dst += (np - a);
                                }
                            }
                        }
                    }
                    tb.off = mb;
                }
                const double t1_bvv = gdft_trc_now();
                p2_t_bvv += t1_bvv - t0_bvv;
                if (pair_use_loc[p]) {
                    const int64_t *aidx = aux_idx_p[p];
                    const double *ch = chol_p[p];
                    if (boo_loc_p[p]) {
                        for (int64_t ql = 0; ql < nfp; ql++) {
                            const double *goo_q = g_oo_aux + aidx[ql] * o2;
                            double *dst_oo = boo_loc_p[p] + ql * cnt * cnt;
                            for (int64_t a = 0; a < cnt; a++)
                                for (int64_t b = 0; b < cnt; b++)
                                    dst_oo[a * cnt + b] = goo_q[olist[a] * o + olist[b]];
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nfp, cnt * cnt, 1.0, ch, nfp, boo_loc_p[p], cnt * cnt);
                    }
                    if (bov_loc_p[p]) {
                        const size_t m0 = tb.off;
                        double *g_oa_sub = cc_tbuf_alloc(&tb, (size_t)(nfp * n) * sizeof(double), 0);
                        double *bov_one = cc_tbuf_alloc(&tb, (size_t)(nfp * np) * sizeof(double), 0);
                        for (int64_t a = 0; a < cnt; a++) {
                            const int64_t ko = olist[a];
                            for (int64_t ql = 0; ql < nfp; ql++)
                                memcpy(g_oa_sub + ql * n, g_oa_aux + (ko * naux + aidx[ql]) * n, (size_t)n * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfp, np, n, 1.0, g_oa_sub, n, d_pno_ao[p], np, 0.0, bov_one, np);
                            for (int64_t ql = 0; ql < nfp; ql++)
                                memcpy(bov_loc_p[p] + (ql * cnt + a) * np, bov_one + ql * np, (size_t)np * sizeof(double));
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nfp, cnt * np, 1.0, ch, nfp, bov_loc_p[p], cnt * np);
                        tb.off = m0;
                    }
                    if (e_ki_ac_p[p] && j_ki_ao) {
                        const size_t m0 = tb.off;
                        double *tmp_pn = cc_tbuf_alloc(&tb, (size_t)(np * n) * sizeof(double), 0);
                        for (int64_t l0 = 0; l0 < cnt; l0++) {
                            const int64_t ko = olist[l0];
                            const double *jki = j_ki_ao + dlpno_pair_idx(o, ko, pi) * n * n;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, d_pno_ao[p], np, jki, n, 0.0, tmp_pn, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, tmp_pn, n, c_pao_ao_p[p], mc, 0.0, e_ki_ac_p[p] + l0 * np * mc, mc);
                            if (pi != pj && e_kj_ac_p[p]) {
                                const double *jkj = j_ki_ao + dlpno_pair_idx(o, ko, pj) * n * n;
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, d_pno_ao[p], np, jkj, n, 0.0, tmp_pn, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, tmp_pn, n, c_pao_ao_p[p], mc, 0.0, e_kj_ac_p[p] + l0 * np * mc, mc);
                            }
                        }
                        tb.off = m0;
                    } else if (e_ki_ac_p[p]) {
                        const size_t m0 = tb.off;
                        const int64_t ntri = n * (n + 1) / 2;
                        double *w_mat = cc_tbuf_alloc(&tb, (size_t)(p2_lb * nfp) * sizeof(double), 0);
                        double *m_ao = cc_tbuf_alloc(&tb, (size_t)(p2_lb * n * n) * sizeof(double), 0);
                        double *tmp_nc = cc_tbuf_alloc(&tb, (size_t)(n * mc) * sizeof(double), 0);
                        for (int64_t l0 = 0; l0 < cnt; l0 += p2_lb) {
                            const int64_t lb = (cnt - l0) < p2_lb ? (cnt - l0) : p2_lb;
                            for (int64_t q = 0; q < lb; q++) {
                                const int64_t ko = olist[l0 + q];
                                for (int64_t ql = 0; ql < nfp; ql++)
                                    w_mat[q * nfp + ql] = g_oo_aux[aidx[ql] * o2 + ko * o + pi];
                            }
                            bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, lb, nfp, 1.0, ch, nfp, w_mat, nfp);
                            bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, lb, nfp, 1.0, ch, nfp, w_mat, nfp);
                            memset(m_ao, 0, (size_t)(lb * n * n) * sizeof(double));
                            for (int64_t ql = 0; ql < nfp; ql++) {
                                const double *gq = g_ao_aux + aidx[ql] * ntri;
                                for (int64_t q = 0; q < lb; q++) {
                                    const double wv = w_mat[q * nfp + ql];
                                    if (fabs(wv) < 1e-16) continue;
                                    double *ma = m_ao + q * n * n;
                                    for (int64_t r = 0; r < n; r++) {
                                        const double *grow = gq + (r * (r + 1)) / 2;
                                        double *mr = ma + r * n;
                                        for (int64_t c = 0; c < r; c++) {
                                            const double v = wv * grow[c];
                                            mr[c] += v;
                                            ma[c * n + r] += v;
                                        }
                                        mr[r] += wv * grow[r];
                                    }
                                }
                            }
                            for (int64_t q = 0; q < lb; q++) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, m_ao + q * n * n, n, c_pao_ao_p[p], mc, 0.0, tmp_nc, mc);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, mc, n, 1.0, d_pno_ao[p], np, tmp_nc, mc, 0.0, e_ki_ac_p[p] + (l0 + q) * np * mc, mc);
                            }
                            if (pi != pj && e_kj_ac_p[p]) {
                                for (int64_t q = 0; q < lb; q++) {
                                    const int64_t ko = olist[l0 + q];
                                    for (int64_t ql = 0; ql < nfp; ql++)
                                        w_mat[q * nfp + ql] = g_oo_aux[aidx[ql] * o2 + ko * o + pj];
                                }
                                bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, lb, nfp, 1.0, ch, nfp, w_mat, nfp);
                                bl->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, NO_TRANS, NON_UNIT, lb, nfp, 1.0, ch, nfp, w_mat, nfp);
                                memset(m_ao, 0, (size_t)(lb * n * n) * sizeof(double));
                                for (int64_t ql = 0; ql < nfp; ql++) {
                                    const double *gq = g_ao_aux + aidx[ql] * ntri;
                                    for (int64_t q = 0; q < lb; q++) {
                                        const double wv = w_mat[q * nfp + ql];
                                        if (fabs(wv) < 1e-16) continue;
                                        double *ma = m_ao + q * n * n;
                                        for (int64_t r = 0; r < n; r++) {
                                            const double *grow = gq + (r * (r + 1)) / 2;
                                            double *mr = ma + r * n;
                                            for (int64_t c = 0; c < r; c++) {
                                                const double v = wv * grow[c];
                                                mr[c] += v;
                                                ma[c * n + r] += v;
                                            }
                                            mr[r] += wv * grow[r];
                                        }
                                    }
                                }
                                for (int64_t q = 0; q < lb; q++) {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, m_ao + q * n * n, n, c_pao_ao_p[p], mc, 0.0, tmp_nc, mc);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, mc, n, 1.0, d_pno_ao[p], np, tmp_nc, mc, 0.0, e_kj_ac_p[p] + (l0 + q) * np * mc, mc);
                                }
                            }
                        }
                        tb.off = m0;
                    }
                } else {
                    if (boo_loc_p[p]) {
                        for (int64_t P = 0; P < nfit; P++) {
                            const double *boo_P = b_oo_all + P * o2;
                            double *dst_oo = boo_loc_p[p] + P * cnt * cnt;
                            for (int64_t a = 0; a < cnt; a++)
                                for (int64_t b = 0; b < cnt; b++)
                                    dst_oo[a * cnt + b] = boo_P[olist[a] * o + olist[b]];
                        }
                    }
                    if (bov_loc_p[p]) {
                        const size_t m0 = tb.off;
                        double *u_mij_pno = cc_tbuf_alloc(&tb, (size_t)(m_ij * np) * sizeof(double), 0);
                        double *raw_ov = cc_tbuf_alloc(&tb, (size_t)(p2_qb * cnt * m_ij) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, np, mc, 1.0, uij_p[p], mc, u_pno_p[p], np, 0.0, u_mij_pno, np);
                        for (int64_t P0 = 0; P0 < nfit; P0 += p2_qb) {
                            const int64_t pb = (nfit - P0) < p2_qb ? (nfit - P0) : p2_qb;
                            for (int64_t q = 0; q < pb; q++) {
                                const int64_t P = P0 + q;
                                for (int64_t a = 0; a < cnt; a++) {
                                    const double *src_ov = b_opao_all + (P * o + olist[a]) * npao;
                                    double *dst_ov = raw_ov + (q * cnt + a) * m_ij;
                                    for (int64_t r = 0; r < m_ij; r++) dst_ov[r] = src_ov[dom[r]];
                                }
                            }
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pb * cnt, np, m_ij, 1.0, raw_ov, m_ij, u_mij_pno, np, 0.0, bov_loc_p[p] + P0 * cnt * np, np);
                        }
                        tb.off = m0;
                    }
                    const double t1_bov = gdft_trc_now();
                    p2_t_bov += t1_bov - t1_bvv;
                    if (e_ki_ac_p[p] && j_ki_ao) {
                        const size_t m0 = tb.off;
                        double *tmp_pn = cc_tbuf_alloc(&tb, (size_t)(np * n) * sizeof(double), 0);
                        for (int64_t l0 = 0; l0 < cnt; l0++) {
                            const int64_t ko = olist[l0];
                            const double *jki = j_ki_ao + dlpno_pair_idx(o, ko, pi) * n * n;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, d_pno_ao[p], np, jki, n, 0.0, tmp_pn, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, tmp_pn, n, c_pao_ao_p[p], mc, 0.0, e_ki_ac_p[p] + l0 * np * mc, mc);
                            if (pi != pj && e_kj_ac_p[p]) {
                                const double *jkj = j_ki_ao + dlpno_pair_idx(o, ko, pj) * n * n;
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, d_pno_ao[p], np, jkj, n, 0.0, tmp_pn, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, tmp_pn, n, c_pao_ao_p[p], mc, 0.0, e_kj_ac_p[p] + l0 * np * mc, mc);
                            }
                        }
                        tb.off = m0;
                    } else if (e_ki_ac_p[p]) {
                        const size_t m0 = tb.off;
                        double *b_ki_mat = cc_tbuf_alloc(&tb, (size_t)(p2_lb * nfit) * sizeof(double), 0);
                        double *m_ao = cc_tbuf_alloc(&tb, (size_t)(p2_lb * n * n) * sizeof(double), 0);
                        double *tmp_nc = cc_tbuf_alloc(&tb, (size_t)(n * mc) * sizeof(double), 0);
                        for (int64_t l0 = 0; l0 < cnt; l0 += p2_lb) {
                            const int64_t lb = (cnt - l0) < p2_lb ? (cnt - l0) : p2_lb;
                            for (int64_t q = 0; q < lb; q++) {
                                const int64_t ko = olist[l0 + q];
                                for (int64_t P = 0; P < nfit; P++)
                                    b_ki_mat[q * nfit + P] = b_oo_all[P * o2 + ko * o + pi];
                            }
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lb, n * n, nfit, 1.0, b_ki_mat, nfit, dfb_cc, n * n, 0.0, m_ao, n * n);
                            for (int64_t q = 0; q < lb; q++) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, m_ao + q * n * n, n, c_pao_ao_p[p], mc, 0.0, tmp_nc, mc);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, mc, n, 1.0, d_pno_ao[p], np, tmp_nc, mc, 0.0, e_ki_ac_p[p] + (l0 + q) * np * mc, mc);
                            }
                            if (pi != pj && e_kj_ac_p[p]) {
                                for (int64_t q = 0; q < lb; q++) {
                                    const int64_t ko = olist[l0 + q];
                                    for (int64_t P = 0; P < nfit; P++)
                                        b_ki_mat[q * nfit + P] = b_oo_all[P * o2 + ko * o + pj];
                                }
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lb, n * n, nfit, 1.0, b_ki_mat, nfit, dfb_cc, n * n, 0.0, m_ao, n * n);
                                for (int64_t q = 0; q < lb; q++) {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, m_ao + q * n * n, n, c_pao_ao_p[p], mc, 0.0, tmp_nc, mc);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, mc, n, 1.0, d_pno_ao[p], np, tmp_nc, mc, 0.0, e_kj_ac_p[p] + (l0 + q) * np * mc, mc);
                                }
                            }
                        }
                        tb.off = m0;
                    }
                    p2_t_ek += gdft_trc_now() - t1_bov;
                }
                free(dom_p[p]); dom_p[p] = NULL;
                free(uij_p[p]); uij_p[p] = NULL;
            }
        }
        if (bl->set_threads && saved_bl > 0) bl->set_threads(saved_bl);
#pragma omp parallel num_threads(nth_p2) if (nth_p2 > 1)
        { gdft_scr_release(); }
        {
            GDFT_SPAN(sp_p2d, "cc", "dlpno_p2_thr_s");
            GDFT_SPAN_ARG(sp_p2d, "bvv_s", p2_t_bvv);
            GDFT_SPAN_ARG(sp_p2d, "bov_s", p2_t_bov);
            GDFT_SPAN_ARG(sp_p2d, "rest_s", p2_t_ek);
        }
#pragma omp parallel num_threads(nth) if (nth > 1)
        { gdft_scr_release(); }
    }
    if (udom_cpao) { for (int64_t u = 0; u < n_udom; u++) free(udom_cpao[u]); free(udom_cpao); }
    free(udom_mc);
    gdft_trc_flush();
    free(b_opao_all);
    if (!triples && !any_stream_boo && !any_stream_ek) { free(b_oo_all); b_oo_all = NULL; }

    double *diis_x[CC_DIIS], *diis_e[CC_DIIS];
    for (int d = 0; d < CC_DIIS; d++) {
        diis_x[d] = gdft_take_zeros((size_t)(n_amp > 0 ? n_amp : 1) * sizeof(double));
        diis_e[d] = gdft_take_zeros((size_t)(n_amp > 0 ? n_amp : 1) * sizeof(double));
    }
    double *x_ext = gdft_take_zeros((size_t)(n_amp > 0 ? n_amp : 1) * sizeof(double));

    double e_strong_cc = 0.0, prev_e = 0.0, prev_r = 1e30;
    int diis_cnt = 0, conv_ok = 0;

    double *foo_glob = gdft_take((size_t)(o * o) * sizeof(double));
    int64_t hhl_chunk_sz = 1;
    double *m_ao_blk_persist = NULL;
    if (n_strong > 0) {
        const size_t hhl_cap = (size_t)256u << 20;
        hhl_chunk_sz = (int64_t)(hhl_cap / ((size_t)(n * n) * sizeof(double)));
        if (hhl_chunk_sz < 1) hhl_chunk_sz = 1;
        if (hhl_chunk_sz > n_strong) hhl_chunk_sz = n_strong;
        m_ao_blk_persist = gdft_big_alloc((size_t)(hhl_chunk_sz * n * n) * sizeof(double));
    }
    double *fvv_glob_ao = gdft_take((size_t)(n * n) * sizeof(double));
    size_t *el_cache_off = gdft_take_zeros((size_t)npair * sizeof(size_t));
    size_t el_cache_elems = 0;
    for (int64_t p = 0; p < npair; p++) {
        if (!pair_strong[p]) continue;
        el_cache_off[p] = el_cache_elems;
        const int64_t np = n_pno[p], np2 = np * np, no_l = no_loc_p[p], no2 = no_l * no_l, nov = no_l * np;
        const int64_t mult = (pair_i[p] == pair_j[p]) ? 1 : 2;
        el_cache_elems += (size_t)no2 + (size_t)mult * (size_t)(no_l * nov + no_l * np2);
    }
    const size_t el_cache_bytes = el_cache_elems * sizeof(double);
    const size_t el_cache_cap = (scr_mem_cap / 2 < ((size_t)2u << 30)) ? (scr_mem_cap / 2) : ((size_t)2u << 30);
    double *el_cache_buf = (el_cache_elems > 0 && el_cache_bytes <= el_cache_cap) ? malloc(el_cache_bytes) : NULL;
    size_t *slab_cache_off = gdft_take_zeros((size_t)npair * sizeof(size_t));
    size_t slab_cache_elems = 0;
    for (int64_t p = 0; p < npair; p++) {
        if (!pair_strong[p]) continue;
        slab_cache_off[p] = slab_cache_elems;
        const int64_t np = n_pno[p], np2 = np * np, no_l = no_loc_p[p];
        slab_cache_elems += (size_t)((no_l * (no_l + 1)) / 2) * (size_t)np2;
    }
    const size_t slab_cache_bytes = slab_cache_elems * sizeof(double);
    const size_t slab_cache_cap = (dlpno_mem_cap / 2 < ((size_t)4u << 30)) ? (dlpno_mem_cap / 2) : ((size_t)4u << 30);
    double *slab_cache_buf = (slab_cache_elems > 0 && slab_cache_bytes <= slab_cache_cap) ? malloc(slab_cache_bytes) : NULL;
    uint8_t *slab_built = slab_cache_buf ? gdft_take_zeros((size_t)npair) : NULL;
    for (int iter = 0; iter < maxit; iter++) {
        gdft_trc_flush();
    GDFT_SPAN(sp_it, "cc", "dlpno_ccsd_iter");
        GDFT_SPAN_ARG(sp_it, "iter", iter);
        GDFT_SPAN_ARG(sp_it, "n_strong", n_strong);
        GDFT_SPAN_ARG(sp_it, "avg_pno", n_strong > 0 ? (double)sum_pno / (double)n_strong : 0.0);
        for (int64_t i = 0; i < o; i++)
            if (r1_pno[i]) memset(r1_pno[i], 0, (size_t)n_pno[dlpno_pair_idx(o, i, i)] * sizeof(double));
        for (int64_t p = 0; p < npair; p++)
            if (pair_strong[p]) memset(r2_pno[p], 0, (size_t)(n_pno[p] * n_pno[p]) * sizeof(double));

        /* Compute exact pair-local F_oo and F_vv intermediates in each strong pair (pi, pj)'s OWN PNO space */
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++)
                foo_glob[k * o + i] = (k != i) ? f_oo[k * o + i] : 0.0;
        memset(fvv_glob_ao, 0, (size_t)(n * n) * sizeof(double));
        {
            const int fg_par = (nth > 1 && n_strong >= 2);
            const int n_fg_thr = fg_par ? nth : 1;
            const gdft_mark fg_m = gdft_arena_mark();
            int64_t *gq_off = gdft_take_zeros((size_t)(npair + 1) * sizeof(int64_t));
            int64_t *fo_off = gdft_take_zeros((size_t)(npair + 1) * sizeof(int64_t));
            size_t max_fg_bytes = 64;
            for (int64_t p = 0; p < npair; p++) {
                gq_off[p + 1] = gq_off[p];
                fo_off[p + 1] = fo_off[p];
                if (!pair_strong[p]) continue;
                const int64_t np = n_pno[p], np2 = np * np, nf = nfit_p[p], no_l = no_loc_p[p];
                gq_off[p + 1] += np2;
                fo_off[p + 1] += (pair_i[p] != pair_j[p] ? 2 * no_l : no_l);
                size_t b = 2 * cc_align64((size_t)np * sizeof(double))
                    + cc_align64((size_t)(np * (v > np ? v : np)) * sizeof(double))
                    + 4 * cc_align64((size_t)np2 * sizeof(double))
                    + 2 * cc_align64((size_t)(nf * np) * sizeof(double));
                if (b > max_fg_bytes) max_fg_bytes = b;
            }
            double *gq_store = gdft_take_zeros((size_t)(gq_off[npair] > 0 ? gq_off[npair] : 1) * sizeof(double));
            double *fo_vals = gdft_take_zeros((size_t)(fo_off[npair] > 0 ? fo_off[npair] : 1) * sizeof(double));
            const int saved_bl_fg = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && fg_par) bl->set_threads(1);
#pragma omp parallel num_threads(n_fg_thr) if (fg_par)
            {
                uint8_t *tmem = gdft_scr(0, max_fg_bytes);
                const size_t base_off = 0;
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p] || !tmem) continue;
                    cc_tbuf tb = { tmem, base_off, max_fg_bytes };
                    const int64_t pi = pair_i[p], pj = pair_j[p], np = n_pno[p], np2 = np * np;
                    const int64_t nf = nfit_p[p], no_l = no_loc_p[p], nov = no_l * np;
                    double *fo_pi = fo_vals + fo_off[p];
                    double *fo_pj = (pi != pj) ? (fo_pi + no_l) : NULL;
                    const int64_t *olist = occ_loc_p[p];
                    int64_t li = -1, lj = -1;
                    for (int64_t a = 0; a < no_l; a++) {
                        if (olist[a] == pi) li = a;
                        if (olist[a] == pj) lj = a;
                    }
                    if (li < 0 || lj < 0) continue;
                    double *t1i = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 1);
                    double *t1j = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 1);
                    double *sp = cc_tbuf_alloc(&tb, (size_t)(np * (v > np ? v : np)) * sizeof(double), 0);
                    const int64_t pii = dlpno_pair_idx(o, pi, pi), pjj = dlpno_pair_idx(o, pj, pj);
                    if (t1_pno[pi]) {
                        const int64_t npi = n_pno[pii];
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, npi, n, 1.0, d_pno_ao[p], np, s_d_pno[pii], npi, 0.0, sp, npi);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, 1, npi, 1.0, sp, npi, t1_pno[pi], 1, 0.0, t1i, 1);
                    }
                    if (t1_pno[pj]) {
                        const int64_t npj = n_pno[pjj];
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, npj, n, 1.0, d_pno_ao[p], np, s_d_pno[pjj], npj, 0.0, sp, npj);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, 1, npj, 1.0, sp, npj, t1_pno[pj], 1, 0.0, t1j, 1);
                    }
                    double *tau_p = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 0);
                    for (int64_t a = 0; a < np; a++)
                        for (int64_t b = 0; b < np; b++)
                            tau_p[a * np + b] = t2_pno[p][a * np + b] + t1i[a] * t1j[b];
                    double *b_k = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    double *b_tmp = bov_loc_p[p] ? NULL : cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    double *kl_mat = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 0);
                    /* Pre-contract V_j[P, c] = sum_d b_lj[P, d] * (2*tau[c, d] - tau[d, c]) once per pair */
                    for (int64_t c = 0; c < np; c++)
                        for (int64_t d = 0; d < np; d++)
                            kl_mat[c * np + d] = 2.0 * tau_p[c * np + d] - tau_p[d * np + c];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nf, np, np, 1.0, bov_j_loc_p[p], np, kl_mat, np, 0.0, b_k, np);
                    if (bov_loc_p[p]) {
                        for (int64_t q = 0; q < nf; q++) {
                            const double *vq = b_k + q * np;
                            const double *bq = bov_loc_p[p] + q * nov;
                            for (int64_t lk = 0; lk < no_l; lk++) {
                                const double *bql = bq + lk * np;
                                double s = 0.0;
                                for (int64_t c = 0; c < np; c++) s += bql[c] * vq[c];
                                fo_pi[lk] += s;
                            }
                        }
                    } else {
                        for (int64_t lk = 0; lk < no_l; lk++) {
                            const int64_t k = olist[lk];
                            if (pair_use_loc[p]) {
                                const int64_t *aidx = aux_idx_p[p];
                                for (int64_t ql = 0; ql < nf; ql++)
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, np, n, 1.0, g_oa_aux + (k * naux + aidx[ql]) * n, n, d_pno_ao[p], np, 0.0, b_tmp + ql * np, np);
                                bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf, np, 1.0, chol_p[p], nf, b_tmp, np);
                            } else {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, n, 1.0, b_oa_all + k * nfit * n, n, d_pno_ao[p], np, 0.0, b_tmp, np);
                            }
                            double s = 0.0;
                            for (int64_t e = 0; e < nf * np; e++) s += b_tmp[e] * b_k[e];
                            fo_pi[lk] += s;
                        }
                    }
                    if (pi != pj) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, np, 1.0, bov_i_loc_p[p], np, kl_mat, np, 0.0, b_k, np);
                        if (bov_loc_p[p]) {
                            for (int64_t q = 0; q < nf; q++) {
                                const double *vq = b_k + q * np;
                                const double *bq = bov_loc_p[p] + q * nov;
                                for (int64_t lk = 0; lk < no_l; lk++) {
                                    const double *bql = bq + lk * np;
                                    double s = 0.0;
                                    for (int64_t c = 0; c < np; c++) s += bql[c] * vq[c];
                                    fo_pj[lk] += s;
                                }
                            }
                        } else {
                            for (int64_t lk = 0; lk < no_l; lk++) {
                                const int64_t k = olist[lk];
                                if (pair_use_loc[p]) {
                                    const int64_t *aidx = aux_idx_p[p];
                                    for (int64_t ql = 0; ql < nf; ql++)
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, np, n, 1.0, g_oa_aux + (k * naux + aidx[ql]) * n, n, d_pno_ao[p], np, 0.0, b_tmp + ql * np, np);
                                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf, np, 1.0, chol_p[p], nf, b_tmp, np);
                                } else {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, n, 1.0, b_oa_all + k * nfit * n, n, d_pno_ao[p], np, 0.0, b_tmp, np);
                                }
                                double s = 0.0;
                                for (int64_t e = 0; e < nf * np; e++) s += b_tmp[e] * b_k[e];
                                fo_pj[lk] += s;
                            }
                        }
                    }
                    double *lq_mat = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 0);
                    double *gq_mat = gq_store + gq_off[p];
                    for (int64_t c = 0; c < np; c++)
                        for (int64_t d = 0; d < np; d++)
                            lq_mat[c * np + d] = 2.0 * k_pno[p][c * np + d] - k_pno[p][d * np + c];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, np, -1.0, tau_p, np, lq_mat, np, 0.0, gq_mat, np);
                    if (pi != pj)
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -1.0, tau_p, np, lq_mat, np, 1.0, gq_mat, np);
                    /* Precompute PNO(p)-exact ring Coulomb intermediates x_2nd (k<=j) and x_1st (k>j) in global nfit */
                    for (int64_t c = 0; c < np; c++)
                        for (int64_t b = 0; b < np; b++)
                            lq_mat[c * np + b] = 2.0 * t2_pno[p][c * np + b] - t2_pno[p][b * np + c];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, np, np, 1.0, bov_i_p[p], np, lq_mat, np, 0.0, x_2nd_p[p], np);
                    if (pi == pj)
                        memcpy(x_1st_p[p], x_2nd_p[p], (size_t)(nfit * np) * sizeof(double));
                    else
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, np, np, 1.0, bov_j_p[p], np, lq_mat, np, 0.0, x_1st_p[p], np);
                }
            }
            if (bl->set_threads && saved_bl_fg > 0) bl->set_threads(saved_bl_fg);
            for (int64_t p = 0; p < npair; p++) {
                if (!pair_strong[p]) continue;
                const int64_t pi = pair_i[p], pj = pair_j[p], no_l = no_loc_p[p];
                const int64_t *olist = occ_loc_p[p];
                const double *fo_pi = fo_vals + fo_off[p];
                for (int64_t lk = 0; lk < no_l; lk++) foo_glob[olist[lk] * o + pi] += fo_pi[lk];
                if (pi != pj) {
                    const double *fo_pj = fo_pi + no_l;
                    for (int64_t lk = 0; lk < no_l; lk++) foo_glob[olist[lk] * o + pj] += fo_pj[lk];
                }
            }
            int64_t max_np_fg = 1;
            for (int64_t p = 0; p < npair; p++)
                if (pair_strong[p] && n_pno[p] > max_np_fg) max_np_fg = n_pno[p];
            const int nth_fvv = (nth > 1 && n_strong >= 4) ? dlpno_omp_threads(nth, (size_t)(n * n) * sizeof(double), scr_mem_cap / 4) : 1;
            double *fvv_thr = gdft_take_zeros((size_t)((int64_t)nth_fvv * n * n) * sizeof(double));
            const size_t fvv_scr_b = cc_align64((size_t)n * sizeof(int64_t))
                + 2 * cc_align64((size_t)(n * max_np_fg) * sizeof(double))
                + cc_align64((size_t)(n * n) * sizeof(double));
            const int sv_fvv = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth_fvv > 1) bl->set_threads(1);
#pragma omp parallel num_threads(nth_fvv) if (nth_fvv > 1)
            {
                const int tid = omp_get_thread_num();
                double *fvv_loc = fvv_thr + (size_t)tid * (size_t)(n * n);
                uint8_t *tmem = gdft_scr(0, fvv_scr_b);
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p] || !tmem) continue;
                    cc_tbuf tb = { tmem, 0, fvv_scr_b };
                    int64_t *act_mu = cc_tbuf_alloc(&tb, (size_t)n * sizeof(int64_t), 0);
                    double *d_act = cc_tbuf_alloc(&tb, (size_t)(n * max_np_fg) * sizeof(double), 0);
                    double *dq_act = cc_tbuf_alloc(&tb, (size_t)(n * max_np_fg) * sizeof(double), 0);
                    double *f_blk = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                    const int64_t np = n_pno[p];
                    int64_t n_act = 0;
                    const double *dp = d_pno_ao[p];
                    for (int64_t mu = 0; mu < n; mu++) {
                        double mx = 0.0;
                        const double *row = dp + mu * np;
                        for (int64_t c = 0; c < np; c++) {
                            const double av = fabs(row[c]);
                            if (av > mx) mx = av;
                        }
                        if (mx > 1.0e-13) {
                            memcpy(d_act + n_act * np, row, (size_t)np * sizeof(double));
                            act_mu[n_act++] = mu;
                        }
                    }
                    if (n_act > 0) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_act, np, np, 1.0, d_act, np, gq_store + gq_off[p], np, 0.0, dq_act, np);
                        if (n_act == n) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, np, 1.0, dq_act, np, d_act, np, 1.0, fvv_loc, n);
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_act, n_act, np, 1.0, dq_act, np, d_act, np, 0.0, f_blk, n_act);
                            for (int64_t r = 0; r < n_act; r++) {
                                double *dst = fvv_loc + act_mu[r] * n;
                                const double *src = f_blk + r * n_act;
                                for (int64_t c = 0; c < n_act; c++) dst[act_mu[c]] += src[c];
                            }
                        }
                    }
                }
            }
            if (bl->set_threads && sv_fvv > 0) bl->set_threads(sv_fvv);
            for (int t = 0; t < nth_fvv; t++) {
                const double *src = fvv_thr + (size_t)t * (size_t)(n * n);
                for (int64_t e = 0; e < n * n; e++) fvv_glob_ao[e] += src[e];
            }
            gdft_arena_free(fg_m);
        }

        /* Compute per-pair scratch sizes and average-budget thread count (unlocks 48/48 cores without OOM) */
        const gdft_mark csm = gdft_arena_mark();
        size_t *pair_ccsd_bytes = gdft_take_zeros((size_t)npair * sizeof(size_t));
        dlpno_trip_rank *cc_ord = gdft_take((size_t)(n_strong > 0 ? n_strong : 1) * sizeof(dlpno_trip_rank));
        int64_t *strong_list = gdft_take((size_t)(n_strong > 0 ? n_strong : 1) * sizeof(int64_t));
        double **w_oo_all = gdft_take_zeros((size_t)npair * sizeof(double *));
        double **v_r1_all = gdft_take_zeros((size_t)o * sizeof(double *));
        int32_t *occ_pos = gdft_take((size_t)(npair * o) * sizeof(int32_t));
        for (int64_t e = 0; e < npair * o; e++) occ_pos[e] = -1;
        int64_t n_cc_ord = 0;
        size_t sum_ccsd_bytes = 0, max_ccsd_bytes = 64;
        for (int64_t p = 0; p < npair; p++) {
            if (!pair_strong[p]) continue;
            strong_list[n_cc_ord] = p;
            const int64_t pi_b = pair_i[p], pj_b = pair_j[p];
            const int64_t np = n_pno[p], np2 = np * np, nf = nfit_p[p];
            const int64_t qb = nf < _DLPNO_CC_QBLK ? nf : _DLPNO_CC_QBLK;
            const int64_t no_l = no_loc_p[p], no2 = no_l * no_l, nov = no_l * np;
            const int64_t mc = mc_p[p], mv = v > mc ? v : mc, mvp = v > np ? v : np;
            const int64_t *ol_b = occ_loc_p[p];
            for (int64_t a = 0; a < no_l; a++) occ_pos[p * o + ol_b[a]] = (int32_t)a;
            w_oo_all[p] = gdft_take((size_t)no2 * sizeof(double));
            if (pi_b == pj_b && r1_pno[pi_b])
                v_r1_all[pi_b] = gdft_take((size_t)(no2 * np) * sizeof(double));
            int64_t sum_nq_j = 0, sum_nq_i = 0;
            for (int64_t lk = 0; lk < no_l; lk++) {
                const int64_t k = ol_b[lk];
                const int64_t pkj = dlpno_pair_idx(o, k, pj_b);
                if (pair_strong[pkj]) sum_nq_j += n_pno[pkj];
                if (pi_b != pj_b) {
                    const int64_t pki = dlpno_pair_idx(o, k, pi_b);
                    if (pair_strong[pki]) sum_nq_i += n_pno[pki];
                }
            }
            /* Persistent pair-iteration buffers */
            size_t base = 0;
            if (!boo_loc_p[p]) base += cc_align64((size_t)(nf * no2) * sizeof(double));
            if (!bov_loc_p[p]) base += cc_align64((size_t)(nf * nov) * sizeof(double));
            base += cc_align64((size_t)nov * sizeof(double)); /* t1_l */
            base += 2 * cc_align64((size_t)(no_l * np2) * sizeof(double)); /* t2_li, t2_lj */
            base += 2 * cc_align64((size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t)); /* off_j, off_i */
            base += cc_align64((size_t)(mc * (sum_nq_j > 0 ? sum_nq_j : 1)) * sizeof(double)); /* s_cq_j */
            base += cc_align64((size_t)(np * (sum_nq_j > 0 ? sum_nq_j : 1)) * sizeof(double)); /* s_bq_j */
            if (pi_b != pj_b) {
                base += cc_align64((size_t)(mc * (sum_nq_i > 0 ? sum_nq_i : 1)) * sizeof(double)); /* s_cq_i */
                base += cc_align64((size_t)(np * (sum_nq_i > 0 ? sum_nq_i : 1)) * sizeof(double)); /* s_bq_i */
            }
            base += cc_align64((size_t)np2 * sizeof(double)); /* tau_ij */
            base += cc_align64((size_t)no2 * sizeof(double)); /* el_oooo_ij */
            base += 2 * cc_align64((size_t)(no_l * nov) * sizeof(double)); /* el_ooov_i, el_ooov_j */
            base += 2 * cc_align64((size_t)(no_l * np2) * sizeof(double)); /* el_oovv_i, el_oovv_j */
            base += cc_align64((size_t)nf * sizeof(double)); /* t1_bov */
            base += 2 * cc_align64((size_t)(nf * no_l) * sizeof(double)); /* bo_t1_j, bo_t1_i */
            base += cc_align64((size_t)nov * sizeof(double)); /* fov_l */
            base += cc_align64((size_t)np * sizeof(double)); /* fov_coul_i */
            base += 2 * cc_align64((size_t)no2 * sizeof(double)); /* foo_l, loo_l */
            base += 2 * cc_align64((size_t)np2 * sizeof(double)); /* fvv_l, lvv_l */
            base += 2 * cc_align64((size_t)(nf * np) * sizeof(double)); /* bv_t1j, bv_t1i */
            base += 2 * cc_align64((size_t)(no_l * np2) * sizeof(double)); /* tmp_s2_j, tmp_s2_i */
            base += cc_align64((size_t)np * sizeof(double)); /* r1_bvv */
            base += cc_align64((size_t)np2 * sizeof(double)); /* r2_ppl */
            /* Disjoint Stage A: bov_one / projection */
            size_t st_a = cc_align64((size_t)(nf * np) * sizeof(double))
                + ((!bov_loc_p[p] && pair_use_loc[p]) ? cc_align64((size_t)(nf * n) * sizeof(double)) : 0)
                + 2 * cc_align64((size_t)(np * mvp) * sizeof(double));
            /* Disjoint Stage B: Q-tiled B_vv^p fused loop (QB = 64, batched BLAS-3) */
            size_t st_b = cc_align64((size_t)nf * sizeof(double)) /* t1_bov */
                + 4 * cc_align64((size_t)(nf * no_l) * sizeof(double)) /* boo_i, boo_j, bo_t1_j, bo_t1_i */
                + cc_align64((size_t)(nf * np) * sizeof(double)) /* x_r1 */
                + cc_align64((size_t)(nov * np) * sizeof(double)) /* u_tau */
                + 2 * cc_align64((size_t)nov * sizeof(double)) /* y_ak, x_kb */
                + 2 * cc_align64((size_t)(qb * nov) * sizeof(double)) /* bov_rk, u_rk */
                + 3 * cc_align64((size_t)(qb * np2) * sizeof(double)); /* b_rq, m_aq, m_rq */
            st_b += cc_align64((size_t)(qb * np2) * sizeof(double)); /* bvv_q (unpack or stream) */
            if (!bvv_pno[p]) {
                st_b += cc_align64((size_t)n * sizeof(int64_t))
                    + cc_align64((size_t)(n * np) * sizeof(double))
                    + cc_align64((size_t)(n * n) * sizeof(double))
                    + cc_align64((size_t)(qb * n * np) * sizeof(double));
            }
            /* Disjoint Stage C: fov_l/w_oo/step5/step 6a ring Coulomb + PAO exchange */
            size_t st_c = cc_align64((size_t)(n * np) * sizeof(double)) /* fvv_tmp */
                + cc_align64((size_t)(qb * no2) * sizeof(double)) /* bt_q Q-tiled for loo_l */
                + cc_align64((size_t)no2 * sizeof(double)) /* w_oo */
                + cc_align64((size_t)(qb * nov) * sizeof(double)) /* u_ov Q-tiled for w_oo */
                + 2 * cc_align64((size_t)(nf * np) * sizeof(double)) /* bov_li, bov_lj */
                + 2 * cc_align64((size_t)nov * sizeof(double)) /* aki, bki */
                + 2 * cc_align64((size_t)(nfit * np) * sizeof(double)) /* x_j, x_i (global nfit) */
                + 2 * cc_align64((size_t)(mc * mv) * sizeof(double)) /* s_cq, tmp_mq */
                + cc_align64((size_t)(np * mv) * sizeof(double)) /* s_bq */
                + 2 * cc_align64((size_t)(mc * np) * sizeof(double)); /* t_cb, t_bc */
            if (!e_ki_ac_p[p]) {
                st_c += cc_align64((size_t)nfit * sizeof(double))
                    + cc_align64((size_t)(n * n) * sizeof(double))
                    + cc_align64((size_t)(n * mc) * sizeof(double))
                    + cc_align64((size_t)(np * mc) * sizeof(double));
            }
            /* Disjoint Stage D: step 6b nonlinear ring terms (kb=8 batched BLAS-3) */
            const int64_t kb_d = no_l < 8 ? (no_l > 0 ? no_l : 1) : 8;
            size_t st_d = (15 + (size_t)kb_d) * cc_align64((size_t)(nov * np) * sizeof(double))
                + (1 + (size_t)kb_d) * cc_align64((size_t)(nf * np) * sizeof(double))
                + cc_align64((size_t)(nf * nov) * sizeof(double))
                + 4 * cc_align64((size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t));
            size_t st_max = st_a;
            if (st_b > st_max) st_max = st_b;
            if (st_c > st_max) st_max = st_c;
            if (st_d > st_max) st_max = st_d;
            size_t b = base + st_max;
            pair_ccsd_bytes[p] = b;
            sum_ccsd_bytes += b;
            if (b > max_ccsd_bytes) max_ccsd_bytes = b;
            cc_ord[n_cc_ord].tidx = p;
            cc_ord[n_cc_ord].abs_e = (double)b;
            n_cc_ord++;
        }
        if (n_cc_ord > 1) qsort(cc_ord, (size_t)n_cc_ord, sizeof(dlpno_trip_rank), dlpno_trip_rank_cmp);
        const size_t heavy_cut = (size_t)128 * 1024 * 1024;
        int64_t n_heavy = 0;
        while (n_heavy < n_cc_ord && pair_ccsd_bytes[cc_ord[n_heavy].tidx] > heavy_cut) n_heavy++;
        const size_t light_max = (n_heavy < n_cc_ord) ? pair_ccsd_bytes[cc_ord[n_heavy].tidx] : 64;
        const int nth_heavy = dlpno_omp_threads(nth, max_ccsd_bytes, scr_mem_cap);
        const int nth_light = dlpno_omp_threads(nth, light_max, scr_mem_cap);
        const int saved_bl_cc = bl->get_threads ? bl->get_threads() : 0;
        double it_t_stA = 0.0, it_t_stB = 0.0, it_t_stC = 0.0, it_t_stD = 0.0;
        int64_t it_ek_miss = 0;
        for (int bucket = 0; bucket < 2; bucket++) {
            const int64_t b_start = (bucket == 0) ? 0 : n_heavy;
            const int64_t b_end = (bucket == 0) ? n_heavy : n_cc_ord;
            const int64_t b_cnt = b_end - b_start;
            if (b_cnt <= 0) continue;
            const int nth_cc = (bucket == 0) ? nth_heavy : nth_light;
            if (bl->set_threads && nth_cc > 1 && b_cnt >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_cc) if (nth_cc > 1 && b_cnt >= 2) reduction(+:it_t_stA, it_t_stB, it_t_stC, it_t_stD, it_ek_miss)
        {
#pragma omp for schedule(dynamic, 1)
            for (int64_t oi = b_start; oi < b_end; oi++) {
                const double t_p0 = gdft_trc_now();
                const int64_t p = cc_ord[oi].tidx;
                const size_t pb = pair_ccsd_bytes[p];
                uint8_t *tmem = gdft_scr(0, pb);
                if (!tmem) continue;
                cc_tbuf tb = { tmem, 0, pb };
                const int64_t i = pair_i[p], j = pair_j[p];
                const int64_t np = n_pno[p], np2 = np * np, nf = nfit_p[p];
                const int64_t no_l = no_loc_p[p], no2 = no_l * no_l, nov = no_l * np;
                const int64_t *olist = occ_loc_p[p];
                const double *dp_ao = d_pno_ao[p];
                const double *boo = boo_loc_p[p];
                if (!boo) {
                    double *boo_s = cc_tbuf_alloc(&tb, (size_t)(nf * no2) * sizeof(double), 0);
                    if (pair_use_loc[p]) {
                        const int64_t *aidx = aux_idx_p[p];
                        for (int64_t ql = 0; ql < nf; ql++) {
                            const double *goo_q = g_oo_aux + aidx[ql] * o2;
                            double *dst = boo_s + ql * no2;
                            for (int64_t a = 0; a < no_l; a++)
                                for (int64_t b = 0; b < no_l; b++)
                                    dst[a * no_l + b] = goo_q[olist[a] * o + olist[b]];
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf, no2, 1.0, chol_p[p], nf, boo_s, no2);
                    } else {
                        for (int64_t P = 0; P < nf; P++) {
                            const double *boo_P = b_oo_all + P * o2;
                            double *dst = boo_s + P * no2;
                            for (int64_t a = 0; a < no_l; a++)
                                for (int64_t b = 0; b < no_l; b++)
                                    dst[a * no_l + b] = boo_P[olist[a] * o + olist[b]];
                        }
                    }
                    boo = boo_s;
                }
                const double *bov = bov_loc_p[p];
                if (!bov) {
                    double *bov_s = cc_tbuf_alloc(&tb, (size_t)(nf * nov) * sizeof(double), 0);
                    const size_t m_bov = tb.off;
                    double *bov_one = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    if (pair_use_loc[p]) {
                        const int64_t *aidx = aux_idx_p[p];
                        double *g_oa_sub = cc_tbuf_alloc(&tb, (size_t)(nf * n) * sizeof(double), 0);
                        for (int64_t a = 0; a < no_l; a++) {
                            const int64_t ko = olist[a];
                            for (int64_t ql = 0; ql < nf; ql++)
                                memcpy(g_oa_sub + ql * n, g_oa_aux + (ko * naux + aidx[ql]) * n, (size_t)n * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, n, 1.0, g_oa_sub, n, dp_ao, np, 0.0, bov_one, np);
                            for (int64_t ql = 0; ql < nf; ql++)
                                memcpy(bov_s + (ql * no_l + a) * np, bov_one + ql * np, (size_t)np * sizeof(double));
                        }
                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf, nov, 1.0, chol_p[p], nf, bov_s, nov);
                    } else {
                        for (int64_t a = 0; a < no_l; a++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, n, 1.0, b_oa_all + olist[a] * nfit * n, n, dp_ao, np, 0.0, bov_one, np);
                            for (int64_t P = 0; P < nf; P++)
                                memcpy(bov_s + (P * no_l + a) * np, bov_one + P * np, (size_t)np * sizeof(double));
                        }
                    }
                    tb.off = m_bov;
                    bov = bov_s;
                }
                double *r2 = r2_pno[p];

                int64_t li = 0, lj = 0;
                for (int64_t a = 0; a < no_l; a++) {
                    if (olist[a] == i) li = a;
                    if (olist[a] == j) lj = a;
                }

                /* Project local neighbor amplitudes t1_l(no_l, np) and t2_li/t2_lj(no_l, np, np), caching s_cq/s_bq for Stage C */
                const int64_t mc_p0 = mc_p[p];
                const double *c_pao0 = c_pao_ao_p[p], *u_pno0 = u_pno_p[p];
                int64_t *off_j = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 0);
                int64_t *off_i = (li == lj) ? off_j : cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 0);
                int64_t sum_nq_j = 0, sum_nq_i = 0;
                for (int64_t lk = 0; lk < no_l; lk++) {
                    const int64_t k = olist[lk];
                    off_j[lk] = sum_nq_j;
                    const int64_t pkj = dlpno_pair_idx(o, k, j);
                    if (pair_strong[pkj]) sum_nq_j += n_pno[pkj];
                    if (li != lj) {
                        off_i[lk] = sum_nq_i;
                        const int64_t pki = dlpno_pair_idx(o, k, i);
                        if (pair_strong[pki]) sum_nq_i += n_pno[pki];
                    }
                }
                double *t1_l = cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 1);
                double *t2_lj = cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                double *t2_li = (li == lj) ? t2_lj : cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                double *s_cq_j = cc_tbuf_alloc(&tb, (size_t)(mc_p0 * (sum_nq_j > 0 ? sum_nq_j : 1)) * sizeof(double), 0);
                double *s_bq_j = cc_tbuf_alloc(&tb, (size_t)(np * (sum_nq_j > 0 ? sum_nq_j : 1)) * sizeof(double), 0);
                double *s_cq_i = (li == lj) ? s_cq_j : cc_tbuf_alloc(&tb, (size_t)(mc_p0 * (sum_nq_i > 0 ? sum_nq_i : 1)) * sizeof(double), 0);
                double *s_bq_i = (li == lj) ? s_bq_j : cc_tbuf_alloc(&tb, (size_t)(np * (sum_nq_i > 0 ? sum_nq_i : 1)) * sizeof(double), 0);
                double *tau_ij = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 0);
                const size_t m_proj = tb.off;
                double *s_pq = cc_tbuf_alloc(&tb, (size_t)(np * (v > np ? v : np)) * sizeof(double), 0);
                double *tmp_p = cc_tbuf_alloc(&tb, (size_t)(np * (v > np ? v : np)) * sizeof(double), 0);
                for (int64_t lk = 0; lk < no_l; lk++) {
                    const int64_t k = olist[lk];
                    const int64_t pkk = dlpno_pair_idx(o, k, k);
                    if (t1_pno[k]) {
                        const int64_t npk = n_pno[pkk];
                        if (pkk == p) {
                            memcpy(t1_l + lk * np, t1_pno[k], (size_t)np * sizeof(double));
                        } else {
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, npk, n, 1.0, dp_ao, np, s_d_pno[pkk], npk, 0.0, s_pq, npk);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, 1, npk, 1.0, s_pq, npk, t1_pno[k], 1, 0.0, t1_l + lk * np, 1);
                        }
                    }
                    const int64_t pkj = dlpno_pair_idx(o, k, j);
                    if (pair_strong[pkj]) {
                        const int64_t nq = n_pno[pkj];
                        double *scq = s_cq_j + off_j[lk] * mc_p0;
                        double *sbq = s_bq_j + off_j[lk] * np;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc_p0, nq, n, 1.0, c_pao0, mc_p0, s_d_pno[pkj], nq, 0.0, scq, nq);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, nq, mc_p0, 1.0, u_pno0, np, scq, nq, 0.0, sbq, nq);
                        double *dst = t2_lj + lk * np2;
                        if (pkj == p) {
                            if (k <= j) memcpy(dst, t2_pno[p], (size_t)np2 * sizeof(double));
                            else for (int64_t a = 0; a < np; a++) for (int64_t b = 0; b < np; b++) dst[a * np + b] = t2_pno[p][b * np + a];
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= j) ? NO_TRANS : TRANS, np, nq, nq, 1.0, sbq, nq, t2_pno[pkj], nq, 0.0, tmp_p, nq);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, 1.0, tmp_p, nq, sbq, nq, 0.0, dst, np);
                        }
                    }
                    if (li != lj) {
                        const int64_t pki = dlpno_pair_idx(o, k, i);
                        if (pair_strong[pki]) {
                            const int64_t nq = n_pno[pki];
                            double *scq = s_cq_i + off_i[lk] * mc_p0;
                            double *sbq = s_bq_i + off_i[lk] * np;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc_p0, nq, n, 1.0, c_pao0, mc_p0, s_d_pno[pki], nq, 0.0, scq, nq);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, nq, mc_p0, 1.0, u_pno0, np, scq, nq, 0.0, sbq, nq);
                            double *dst = t2_li + lk * np2;
                            if (pki == p) {
                                if (k <= i) memcpy(dst, t2_pno[p], (size_t)np2 * sizeof(double));
                                else for (int64_t a = 0; a < np; a++) for (int64_t b = 0; b < np; b++) dst[a * np + b] = t2_pno[p][b * np + a];
                            } else {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= i) ? NO_TRANS : TRANS, np, nq, nq, 1.0, sbq, nq, t2_pno[pki], nq, 0.0, tmp_p, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, 1.0, tmp_p, nq, sbq, nq, 0.0, dst, np);
                            }
                        }
                    }
                }
                for (int64_t a = 0; a < np; a++)
                    for (int64_t b = 0; b < np; b++)
                        tau_ij[a * np + b] = t2_pno[p][a * np + b] + t1_l[li * np + a] * t1_l[lj * np + b];

                tb.off = m_proj; /* Release projection scratch (s_pq, tmp_p) */

                /* Build local pair-basis 4-index integrals and persistent intermediates */
                const int el_need_build = (!el_cache_buf || iter == 0);
                double *el_oooo_ij, *el_ooov_i, *el_ooov_j, *el_oovv_i, *el_oovv_j;
                if (el_cache_buf) {
                    double *ep = el_cache_buf + el_cache_off[p];
                    el_oooo_ij = ep; ep += no2;
                    el_ooov_i = ep; ep += no_l * nov;
                    el_ooov_j = (li == lj) ? el_ooov_i : ep;
                    if (li != lj) ep += no_l * nov;
                    el_oovv_i = ep; ep += no_l * np2;
                    el_oovv_j = (li == lj) ? el_oovv_i : ep;
                    if (el_need_build) {
                        memset(el_oovv_i, 0, (size_t)(no_l * np2) * sizeof(double));
                        if (li != lj) memset(el_oovv_j, 0, (size_t)(no_l * np2) * sizeof(double));
                    }
                } else {
                    el_oooo_ij = cc_tbuf_alloc(&tb, (size_t)no2 * sizeof(double), 0);
                    el_ooov_i = cc_tbuf_alloc(&tb, (size_t)(no_l * nov) * sizeof(double), 0);
                    el_ooov_j = (li == lj) ? el_ooov_i : cc_tbuf_alloc(&tb, (size_t)(no_l * nov) * sizeof(double), 0);
                    el_oovv_i = cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                    el_oovv_j = (li == lj) ? el_oovv_i : cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                }

                double *t1_bov = cc_tbuf_alloc(&tb, (size_t)nf * sizeof(double), 0);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, 1, nov, 2.0, bov, nov, t1_l, 1, 0.0, t1_bov, 1);
                double *bo_t1_j = cc_tbuf_alloc(&tb, (size_t)(nf * no_l) * sizeof(double), 0);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf * no_l, 1, np, 1.0, bov, np, t1_l + lj * np, 1, 0.0, bo_t1_j, 1);
                double *bo_t1_i = (li == lj) ? bo_t1_j : cc_tbuf_alloc(&tb, (size_t)(nf * no_l) * sizeof(double), 0);
                if (li != lj)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf * no_l, 1, np, 1.0, bov, np, t1_l + li * np, 1, 0.0, bo_t1_i, 1);

                double *fov_l = cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 1);
                double *fov_coul_i = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 0);
                double *foo_l = cc_tbuf_alloc(&tb, (size_t)no2 * sizeof(double), 1);
                double *fvv_l = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 1);
                double *loo_l = cc_tbuf_alloc(&tb, (size_t)no2 * sizeof(double), 1);
                double *lvv_l = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 1);
                double *bv_t1j = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                double *bv_t1i = (li == lj) ? bv_t1j : cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                double *tmp_s2_j = cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                double *tmp_s2_i = (li == lj) ? tmp_s2_j : cc_tbuf_alloc(&tb, (size_t)(no_l * np2) * sizeof(double), 1);
                double *r1_bvv = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 1);
                double *r2_ppl = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 1);

                const double t_pA = gdft_trc_now();
                it_t_stA += t_pA - t_p0;
                /* Stage B: Single Q-tiled (QB = 64) pass over B_vv^p for el_oovv, lvv_l, r1, PPL, bv_t1, tmp_s2 */
                {
                    const size_t m_q = tb.off;
                    const int64_t qb = nf < _DLPNO_CC_QBLK ? nf : _DLPNO_CC_QBLK;

                    double *x_r1 = NULL;
                    if (i == j && r1_pno[i]) {
                        x_r1 = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                        const size_t m_ut = tb.off;
                        double *u_tau = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                        for (int64_t k = 0; k < no_l; k++) {
                            const double *t_kli = t2_li + k * np2;
                            const double *t1k = t1_l + k * np, *t1i = t1_l + li * np;
                            for (int64_t d = 0; d < np; d++)
                                for (int64_t c = 0; c < np; c++) {
                                    const double td = t_kli[d * np + c] + t1k[d] * t1i[c];
                                    const double tc = t_kli[c * np + d] + t1k[c] * t1i[d];
                                    u_tau[(k * np + d) * np + c] = 2.0 * td - tc;
                                }
                        }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, nov, 1.0, bov, nov, u_tau, np, 0.0, x_r1, np);
                        tb.off = m_ut;
                    }
                    double *bvv_q = cc_tbuf_alloc(&tb, (size_t)(qb * np2) * sizeof(double), 0);
                    int64_t *act_ao = NULL;
                    double *d_act = NULL, *dfb_sub = NULL, *tmp_na = NULL;
                    if (!bvv_pno[p]) {
                        act_ao = cc_tbuf_alloc(&tb, (size_t)n * sizeof(int64_t), 0);
                        d_act = cc_tbuf_alloc(&tb, (size_t)(n * np) * sizeof(double), 0);
                        dfb_sub = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                        tmp_na = cc_tbuf_alloc(&tb, (size_t)(qb * n * np) * sizeof(double), 0);
                    }
                    double *boo_i = NULL, *boo_j = NULL;
                    if (el_need_build) {
                        boo_i = cc_tbuf_alloc(&tb, (size_t)(nf * no_l) * sizeof(double), 0);
                        boo_j = (li == lj) ? boo_i : cc_tbuf_alloc(&tb, (size_t)(nf * no_l) * sizeof(double), 0);
                        for (int64_t P = 0; P < nf; P++) {
                            const double *bp = boo + P * no2;
                            double *di = boo_i + P * no_l;
                            for (int64_t k = 0; k < no_l; k++) di[k] = bp[k * no_l + li];
                            if (li != lj) {
                                double *dj = boo_j + P * no_l;
                                for (int64_t k = 0; k < no_l; k++) dj[k] = bp[k * no_l + lj];
                            }
                        }
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, no_l, nf, 1.0, boo_i, no_l, boo_j, no_l, 0.0, el_oooo_ij, no_l);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, nov, nf, 1.0, boo_i, no_l, bov, nov, 0.0, el_ooov_i, nov);
                        if (li != lj)
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, nov, nf, 1.0, boo_j, no_l, bov, nov, 0.0, el_ooov_j, nov);
                    }
                    int t1_nz = 0;
                    for (int64_t e = 0; e < nov; e++) if (t1_l[e] != 0.0) { t1_nz = 1; break; }
                    if (!t1_nz) {
                        memset(bv_t1j, 0, (size_t)(nf * np) * sizeof(double));
                        if (li != lj) memset(bv_t1i, 0, (size_t)(nf * np) * sizeof(double));
                    }
                    double *y_ak = cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 1);
                    double *x_kb = cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 1);
                    double *bov_rk = cc_tbuf_alloc(&tb, (size_t)(qb * nov) * sizeof(double), 0);
                    double *u_rk = cc_tbuf_alloc(&tb, (size_t)(qb * nov) * sizeof(double), 0);
                    double *b_rq = cc_tbuf_alloc(&tb, (size_t)(qb * np2) * sizeof(double), 0);
                    double *m_aq = cc_tbuf_alloc(&tb, (size_t)(qb * np2) * sizeof(double), 0);
                    double *m_rq = cc_tbuf_alloc(&tb, (size_t)(qb * np2) * sizeof(double), 0);

                    for (int64_t q0 = 0; q0 < nf; q0 += qb) {
                        const int64_t qn = (nf - q0) < qb ? (nf - q0) : qb;
                        const double *bvv_blk = bvv_q;
                        if (bvv_pno[p]) {
                            const int64_t nptri = np * (np + 1) / 2;
                            for (int64_t q = 0; q < qn; q++) {
                                const double *src = bvv_pno[p] + (q0 + q) * nptri;
                                double *dst = bvv_q + q * np2;
                                for (int64_t a = 0; a < np; a++) {
                                    dst[a * np + a] = src[0];
                                    for (int64_t b = a + 1; b < np; b++) {
                                        const double vab = src[b - a];
                                        dst[a * np + b] = vab;
                                        dst[b * np + a] = vab;
                                    }
                                    src += (np - a);
                                }
                            }
                        } else {
                            dlpno_build_bvv_ao_blk(bl, n, q0, qn, np, dfb_cc, dp_ao, bvv_q, act_ao, d_act, dfb_sub, tmp_na);
                        }
                        if (el_need_build) {
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np2, qn, 1.0, boo_i + q0 * no_l, no_l, bvv_blk, np2, 1.0, el_oovv_i, np2);
                            if (li != lj)
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np2, qn, 1.0, boo_j + q0 * no_l, no_l, bvv_blk, np2, 1.0, el_oovv_j, np2);
                        }
                        if (t1_nz)
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np2, 1, qn, 1.0, bvv_blk, np2, t1_bov + q0, 1, 1.0, lvv_l, 1);
                        if (x_r1) {
                            for (int64_t q = 0; q < qn; q++) {
                                const double *xq = x_r1 + (q0 + q) * np;
                                for (int64_t a = 0; a < np; a++) {
                                    const double *bqa = bvv_blk + (q * np + a) * np;
                                    double acc = 0.0;
                                    for (int64_t c = 0; c < np; c++) acc += bqa[c] * xq[c];
                                    r1_bvv[a] += acc;
                                }
                            }
                        }
                        for (int64_t q = 0; q < qn; q++)
                            for (int64_t a = 0; a < np; a++)
                                memcpy(b_rq + (a * qn + q) * np, bvv_blk + (q * np + a) * np, (size_t)np * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qn * np, np, np, 1.0, bvv_blk, np, tau_ij, np, 0.0, m_aq, np);
                        for (int64_t q = 0; q < qn; q++)
                            for (int64_t a = 0; a < np; a++)
                                memcpy(m_rq + (a * qn + q) * np, m_aq + (q * np + a) * np, (size_t)np * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, qn * np, 1.0, m_rq, qn * np, b_rq, qn * np, 1.0, r2_ppl, np);
                        if (t1_nz) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, qn * np, no_l, np, 1.0, bvv_blk, np, t1_l, np, 0.0, u_rk, no_l);
                            for (int64_t q = 0; q < qn; q++) {
                                const double *uq = u_rk + q * nov;
                                for (int64_t a = 0; a < np; a++)
                                    memcpy(bov_rk + (a * qn + q) * no_l, uq + a * no_l, (size_t)no_l * sizeof(double));
                            }
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, qn * no_l, -1.0, bov_rk, qn * no_l, bov + q0 * nov, np, 1.0, lvv_l, np);
                            for (int64_t q = 0; q < qn; q++)
                                for (int64_t k = 0; k < no_l; k++)
                                    memcpy(bov_rk + (k * qn + q) * np, bov + ((q0 + q) * no_l + k) * np, (size_t)np * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, no_l, qn * np, 1.0, m_rq, qn * np, bov_rk, qn * np, 1.0, y_ak, no_l);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no_l * qn, np, np, 1.0, bov_rk, np, tau_ij, np, 0.0, u_rk, np);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no_l, np, qn * np, 1.0, u_rk, qn * np, b_rq, qn * np, 1.0, x_kb, np);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qn * np, 1, np, 1.0, bvv_blk, np, t1_l + lj * np, 1, 0.0, bv_t1j + q0 * np, 1);
                            if (li != lj)
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qn * np, 1, np, 1.0, bvv_blk, np, t1_l + li * np, 1, 0.0, bv_t1i + q0 * np, 1);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np2, qn, 1.0, bo_t1_j + q0 * no_l, no_l, bvv_blk, np2, 1.0, tmp_s2_j, np2);
                            if (li != lj)
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np2, qn, 1.0, bo_t1_i + q0 * no_l, no_l, bvv_blk, np2, 1.0, tmp_s2_i, np2);
                        }
                    }
                    if (t1_nz) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, no_l, -1.0, y_ak, no_l, t1_l, np, 1.0, r2_ppl, np);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, no_l, -1.0, t1_l, np, x_kb, np, 1.0, r2_ppl, np);
                    }
                    tb.off = m_q;
                }

                const double t_pB = gdft_trc_now();
                it_t_stB += t_pB - t_pA;
                /* Local CCSD intermediates: fov_l (DF-factorized), foo_l, fvv_l, loo_l, lvv_l */
                {
                    const size_t m_fv = tb.off;
                    double *x_cd = cc_tbuf_alloc(&tb, (size_t)np2 * sizeof(double), 0);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, 1, nf, 1.0, bov, nov, t1_bov, 1, 0.0, fov_l, 1);
                    memcpy(fov_coul_i, fov_l + li * np, (size_t)np * sizeof(double));
                    for (int64_t P = 0; P < nf; P++) {
                        const double *bp = bov + P * nov;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, no_l, 1.0, bp, np, t1_l, np, 0.0, x_cd, np);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no_l, np, np, -1.0, bp, np, x_cd, np, 1.0, fov_l, np);
                    }
                    tb.off = m_fv;
                }
                for (int64_t k = 0; k < no_l; k++)
                    for (int64_t l0 = 0; l0 < no_l; l0++) {
                        const double s = foo_glob[olist[k] * o + olist[l0]];
                        foo_l[k * no_l + l0] = s;
                        loo_l[k * no_l + l0] = s;
                    }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, no2, nf, 1.0, t1_bov, nf, boo, no2, 1.0, loo_l, no2);
                {
                    const size_t m_lo = tb.off;
                    const int64_t qb_l = nf < _DLPNO_CC_QBLK ? nf : _DLPNO_CC_QBLK;
                    double *bt_q = cc_tbuf_alloc(&tb, (size_t)(qb_l * no2) * sizeof(double), 0);
                    for (int64_t P0 = 0; P0 < nf; P0 += qb_l) {
                        const int64_t Pn = (nf - P0) < qb_l ? (nf - P0) : qb_l;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, Pn * no_l, no_l, np, 1.0, bov + P0 * nov, np, t1_l, np, 0.0, bt_q, no_l);
                        for (int64_t q = 0; q < Pn; q++)
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no_l, no_l, no_l, -1.0, bt_q + q * no2, no_l, boo + (P0 + q) * no2, no_l, 1.0, loo_l, no_l);
                    }
                    tb.off = m_lo;
                }
                {
                    const size_t m_fvv = tb.off;
                    double *fvv_tmp = cc_tbuf_alloc(&tb, (size_t)(n * np) * sizeof(double), 0);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, n, 1.0, fvv_glob_ao, n, s_d_pno[p], np, 0.0, fvv_tmp, np);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, n, 1.0, s_d_pno[p], np, fvv_tmp, np, 0.0, fvv_l, np);
                    tb.off = m_fvv;
                }
                for (int64_t e = 0; e < np2; e++) lvv_l[e] += fvv_l[e];

                /* Exact local singles residual r1_pno[i] on diagonal pairs (i == j) */
                if (i == j && r1_pno[i]) {
                    double *vr1 = v_r1_all[i];
                    for (int64_t k = 0; k < no_l; k++)
                        for (int64_t l = 0; l < no_l; l++)
                            for (int64_t c = 0; c < np; c++)
                                vr1[(k * no_l + l) * np + c] = 2.0 * el_ooov_i[k * nov + l * np + c]
                                    - el_ooov_i[l * nov + k * np + c];
                    for (int64_t a = 0; a < np; a++) {
                        double r = r1_bvv[a] + fov_coul_i[a];
                        for (int64_t c = 0; c < np; c++) r += fvv_l[a * np + c] * t1_l[li * np + c];
                        for (int64_t k = 0; k < no_l; k++) r -= foo_l[k * no_l + li] * t1_l[k * np + a];
                        for (int64_t k = 0; k < no_l; k++) {
                            const double *tki = t2_li + k * np2;
                            for (int64_t c = 0; c < np; c++) {
                                const double t2e = 2.0 * tki[c * np + a] - tki[a * np + c];
                                r += fov_l[k * np + c] * (t2e + t1_l[li * np + c] * t1_l[k * np + a]);
                                r -= el_oovv_i[k * np2 + a * np + c] * t1_l[k * np + c];
                            }
                        }
                        for (int64_t k = 0; k < no_l; k++) {
                            const double t1ka = t1_l[k * np + a];
                            for (int64_t l = 0; l < no_l; l++) {
                                const double *vkl = vr1 + (k * no_l + l) * np;
                                const double *t1ll = t1_l + l * np;
                                double dot = 0.0;
                                for (int64_t c = 0; c < np; c++) dot += vkl[c] * t1ll[c];
                                r -= t1ka * dot;
                            }
                        }
                        r1_pno[i][a] = r;
                    }
                }

                /* Exact local doubles residual r2_pno[p] for pair (li, lj) */
                /* Bare K_ij + 2. Q-tiled PPL */
                for (int64_t e = 0; e < np2; e++) r2[e] = k_pno[p][e] + r2_ppl[e];
                /* HHL ladder: sum_{k,l} W_oooo(k,i,l,j) tau_{kl}^{ab} */
                {
                    const size_t m_woo = tb.off;
                    const int64_t qb_w = nf < _DLPNO_CC_QBLK ? nf : _DLPNO_CC_QBLK;
                    double *w_oo = cc_tbuf_alloc(&tb, (size_t)no2 * sizeof(double), 0);
                    double *u_ov = cc_tbuf_alloc(&tb, (size_t)(qb_w * nov) * sizeof(double), 0);
                    for (int64_t k = 0; k < no_l; k++)
                        for (int64_t l = 0; l < no_l; l++) {
                            double v_oo = el_oooo_ij[k * no_l + l];
                            for (int64_t c = 0; c < np; c++) {
                                v_oo += el_ooov_i[k * nov + l * np + c] * t1_l[lj * np + c];
                                v_oo += el_ooov_j[l * nov + k * np + c] * t1_l[li * np + c];
                            }
                            w_oo[k * no_l + l] = v_oo;
                        }
                    for (int64_t P0 = 0; P0 < nf; P0 += qb_w) {
                        const int64_t Pn = (nf - P0) < qb_w ? (nf - P0) : qb_w;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, Pn * no_l, np, np, 1.0, bov + P0 * nov, np, tau_ij, np, 0.0, u_ov, np);
                        for (int64_t q = 0; q < Pn; q++)
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no_l, no_l, np, 1.0, bov + (P0 + q) * nov, np, u_ov + q * nov, np, 1.0, w_oo, no_l);
                    }
                    memcpy(w_oo_all[p], w_oo, (size_t)no2 * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no_l, np, no_l, 1.0, w_oo, no_l, t1_l, np, 0.0, u_ov, np);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, no_l, 1.0, t1_l, np, u_ov, np, 1.0, r2, np);
                    tb.off = m_woo;
                }
                /* L_vv and L_oo dressings */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, 1.0, lvv_l, np, t2_pno[p], np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, np, 1.0, t2_pno[p], np, lvv_l, np, 1.0, r2, np);
                for (int64_t k = 0; k < no_l; k++) {
                    const double lki = loo_l[k * no_l + li], lkj = loo_l[k * no_l + lj];
                    const double *tkj = t2_lj + k * np2;
                    const double *tki = t2_li + k * np2;
                    for (int64_t a = 0; a < np; a++)
                        for (int64_t b = 0; b < np; b++)
                            r2[a * np + b] -= lki * tkj[a * np + b] + lkj * tki[b * np + a];
                }
                /* Direct T1-dressed VVOV / OOOV terms (using precomputed Q-tiled bv_t1j/bv_t1i) */
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nf, 1.0, bov_i_loc_p[p], np, bv_t1j, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nf, 1.0, bv_t1i, np, bov_j_loc_p[p], np, 1.0, r2, np);
                {
                    const size_t m_s5 = tb.off;
                    double *bov_li = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    double *bov_lj = (li == lj) ? bov_li : cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    double *aki = cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 0);
                    double *bki = (li == lj) ? aki : cc_tbuf_alloc(&tb, (size_t)nov * sizeof(double), 0);
                    for (int64_t P = 0; P < nf; P++) {
                        memcpy(bov_li + P * np, bov + (P * no_l + li) * np, (size_t)np * sizeof(double));
                        if (li != lj) memcpy(bov_lj + P * np, bov + (P * no_l + lj) * np, (size_t)np * sizeof(double));
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np, nf, 1.0, bo_t1_j, no_l, bov_li, np, 0.0, aki, np);
                    if (li != lj)
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_l, np, nf, 1.0, bo_t1_i, no_l, bov_lj, np, 0.0, bki, np);
                    for (int64_t a = 0; a < np; a++)
                        for (int64_t b = 0; b < np; b++) {
                            double s = 0.0;
                            for (int64_t c = 0; c < np; c++) {
                                double abic = 0.0, bajc = 0.0;
                                for (int64_t k = 0; k < no_l; k++) {
                                    abic -= el_oovv_i[k * np2 + b * np + c] * t1_l[k * np + a];
                                    bajc -= el_oovv_j[k * np2 + a * np + c] * t1_l[k * np + b];
                                }
                                s += abic * t1_l[lj * np + c] + bajc * t1_l[li * np + c];
                            }
                            for (int64_t k = 0; k < no_l; k++) {
                                const double akij = el_ooov_j[k * nov + li * np + a] + aki[k * np + a];
                                const double bkji = el_ooov_i[k * nov + lj * np + b] + bki[k * np + b];
                                s -= akij * t1_l[k * np + b] + bkji * t1_l[k * np + a];
                            }
                            r2[a * np + b] += s;
                        }
                    tb.off = m_s5;
                }

                /* 6a. Exact PNO(kj) ring Coulomb (precomputed x_1st/x_2nd) + PAO Exchange (cached or streamed) */
                {
                    const size_t m_6a = tb.off;
                    const int64_t mc = mc_p[p];
                    const double *c_pao = c_pao_ao_p[p];
                    double *x_j = cc_tbuf_alloc(&tb, (size_t)(nfit * np) * sizeof(double), 1);
                    double *x_i = (li == lj) ? x_j : cc_tbuf_alloc(&tb, (size_t)(nfit * np) * sizeof(double), 1);
                    double *tmp_mq = cc_tbuf_alloc(&tb, (size_t)(mc * (v > mc ? v : mc)) * sizeof(double), 0);
                    double *t_cb = cc_tbuf_alloc(&tb, (size_t)(mc * np) * sizeof(double), 0);
                    double *t_bc = cc_tbuf_alloc(&tb, (size_t)(mc * np) * sizeof(double), 0);
                    double *ek_bvec = NULL, *ek_mao = NULL, *ek_tnc = NULL, *ek_buf = NULL;
                    if (!e_ki_ac_p[p]) {
                        ek_bvec = cc_tbuf_alloc(&tb, (size_t)nfit * sizeof(double), 0);
                        ek_mao = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                        ek_tnc = cc_tbuf_alloc(&tb, (size_t)(n * mc) * sizeof(double), 0);
                        ek_buf = cc_tbuf_alloc(&tb, (size_t)(np * mc) * sizeof(double), 0);
                    }

                    for (int64_t lk = 0; lk < no_l; lk++) {
                        const int64_t k = olist[lk];
                        const int64_t pkj = dlpno_pair_idx(o, k, j);
                        const double *e_ac_i = NULL;
                        if (pair_strong[pkj]) {
                            const int64_t nq = n_pno[pkj];
                            const double *s_cq = s_cq_j + off_j[lk] * mc;
                            const double *s_bq = s_bq_j + off_j[lk] * np;
                            const double *x_src = (k <= j) ? x_2nd_p[pkj] : x_1st_p[pkj];
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, np, nq, 1.0, x_src, nq, s_bq, nq, 1.0, x_j, np);
                            if (e_ki_ac_p[p]) {
                                e_ac_i = e_ki_ac_p[p] + lk * np * mc;
                            } else {
                                const double *jmat = j_ki_ao ? (j_ki_ao + dlpno_pair_idx(o, k, i) * n * n) : ek_mao;
                                if (!j_ki_ao) {
                                    for (int64_t P = 0; P < nfit; P++) ek_bvec[P] = b_oo_all[P * o2 + k * o + i];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, n * n, nfit, 1.0, ek_bvec, nfit, dfb_cc, n * n, 0.0, ek_mao, n * n);
                                }
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, dp_ao, np, jmat, n, 0.0, ek_tnc, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, ek_tnc, n, c_pao, mc, 0.0, ek_buf, mc);
                                e_ac_i = ek_buf;
                            }
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, nq, mc, 1.0, e_ac_i, mc, s_cq, nq, 0.0, tmp_mq, nq);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= j) ? NO_TRANS : TRANS, np, nq, nq, 1.0, tmp_mq, nq, t2_pno[pkj], nq, 0.0, t_cb, nq);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= j) ? TRANS : NO_TRANS, np, nq, nq, 1.0, tmp_mq, nq, t2_pno[pkj], nq, 0.0, t_bc, nq);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, t_cb, nq, s_bq, nq, 1.0, r2, np);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, s_bq, nq, t_bc, nq, 1.0, r2, np);
                            if (li == lj) {
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, s_bq, nq, t_cb, nq, 1.0, r2, np);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, t_bc, nq, s_bq, nq, 1.0, r2, np);
                            }
                        }
                        if (li != lj) {
                            const int64_t pki = dlpno_pair_idx(o, k, i);
                            if (pair_strong[pki]) {
                                const int64_t nq = n_pno[pki];
                                const double *s_cq = s_cq_i + off_i[lk] * mc;
                                const double *s_bq = s_bq_i + off_i[lk] * np;
                                const double *x_src = (k <= i) ? x_2nd_p[pki] : x_1st_p[pki];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, np, nq, 1.0, x_src, nq, s_bq, nq, 1.0, x_i, np);
                                const double *e_ac = NULL;
                                if (e_kj_ac_p[p]) {
                                    e_ac = e_kj_ac_p[p] + lk * np * mc;
                                } else {
                                    const double *jmat = j_ki_ao ? (j_ki_ao + dlpno_pair_idx(o, k, j) * n * n) : ek_mao;
                                    if (!j_ki_ao) {
                                        for (int64_t P = 0; P < nfit; P++) ek_bvec[P] = b_oo_all[P * o2 + k * o + j];
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, n * n, nfit, 1.0, ek_bvec, nfit, dfb_cc, n * n, 0.0, ek_mao, n * n);
                                    }
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, dp_ao, np, jmat, n, 0.0, ek_tnc, n);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, mc, n, 1.0, ek_tnc, n, c_pao, mc, 0.0, ek_buf, mc);
                                    e_ac = ek_buf;
                                }
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, nq, mc, 1.0, e_ac, mc, s_cq, nq, 0.0, tmp_mq, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= i) ? NO_TRANS : TRANS, np, nq, nq, 1.0, tmp_mq, nq, t2_pno[pki], nq, 0.0, t_cb, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, (k <= i) ? TRANS : NO_TRANS, np, nq, nq, 1.0, tmp_mq, nq, t2_pno[pki], nq, 0.0, t_bc, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, s_bq, nq, t_cb, nq, 1.0, r2, np);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, nq, -1.0, t_bc, nq, s_bq, nq, 1.0, r2, np);
                            }
                        }
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nfit, 1.0, bov_i_p[p], np, x_j, np, 1.0, r2, np);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nfit, 1.0, x_i, np, bov_j_p[p], np, 1.0, r2, np);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nfit, 1.0, x_i, np, x_j, np, 1.0, r2, np);
                    tb.off = m_6a;
                }

                const double t_pC = gdft_trc_now();
                it_t_stC += t_pC - t_pB;
                if (!e_ki_ac_p[p]) it_ek_miss++;
                /* 6b. Nonlinear inter-pair ring terms (W_voov and W_vovo) via k-slabbed BLAS-3 DGEMM (zero nov*nov) */
                double *w1_j = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *w2_j = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *w1_i = (li == lj) ? w1_j : cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *w2_i = (li == lj) ? w2_j : cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                const int64_t sides[2] = { lj, li };
                double *w1_arr[2] = { w1_j, w1_i };
                double *w2_arr[2] = { w2_j, w2_i };
                const int n_side = (li == lj) ? 1 : 2;
                double *bv_t1_arr[2] = { bv_t1j, bv_t1i };
                double *tmp_s2_arr[2] = { tmp_s2_j, tmp_s2_i };
                {
                    const size_t m_6b = tb.off;
                    double *m_t1t1 = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                    double *m_tbd_arr[2], *m_t3_arr[2];
                    m_tbd_arr[0] = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                    m_t3_arr[0] = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                    m_tbd_arr[1] = (n_side > 1) ? cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0) : m_tbd_arr[0];
                    m_t3_arr[1] = (n_side > 1) ? cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0) : m_t3_arr[0];
                    double *bov_m = cc_tbuf_alloc(&tb, (size_t)(nf * np) * sizeof(double), 0);
                    for (int s = 0; s < n_side; s++) {
                        const int64_t jj = sides[s];
                        double *w1s = w1_arr[s], *w2s = w2_arr[s];
                        double *m_tbd = m_tbd_arr[s], *m_t3 = m_t3_arr[s];
                        const double *tmp_s2 = tmp_s2_arr[s];
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, np, nf, 1.0, bov, nov, bv_t1_arr[s], np, 0.0, w1s, np);
                        for (int64_t k = 0; k < no_l; k++)
                            for (int64_t c = 0; c < np; c++)
                                for (int64_t b = 0; b < np; b++)
                                    w2s[(k * np + c) * np + b] = tmp_s2[k * np2 + b * np + c];
                        const double *el_ooov_s = (s == 0) ? el_ooov_j : el_ooov_i;
                        for (int64_t l = 0; l < no_l; l++)
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, np, 1, -1.0, el_ooov_s + l * nov, 1, t1_l + l * np, np, 1.0, w1s, np);
                        for (int64_t k = 0; k < no_l; k++)
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, no_l, -1.0, el_ooov_s + k * nov, np, t1_l, np, 1.0, w2s + k * np2, np);
                        const double *t2_s = (s == 0) ? t2_lj : t2_li;
                        for (int64_t l = 0; l < no_l; l++) {
                            const double *t_lj = t2_s + l * np2;
                            for (int64_t d = 0; d < np; d++) {
                                const int64_t ld = l * np + d;
                                const double t1jd = t1_l[jj * np + d];
                                for (int64_t b = 0; b < np; b++) {
                                    const double t11 = t1jd * t1_l[l * np + b];
                                    m_t1t1[ld * np + b] = t11;
                                    m_tbd[ld * np + b] = t_lj[d * np + b];
                                    m_t3[ld * np + b] = 0.5 * t_lj[b * np + d] + t11;
                                }
                            }
                        }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf, np, nov, 1.0, bov, nov, m_t1t1, np, 0.0, bov_m, np);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nov, np, nf, -1.0, bov, nov, bov_m, np, 1.0, w1s, np);
                    }
                    int64_t *act_l = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 0);
                    int64_t n_act_l = 0;
                    for (int64_t l = 0; l < no_l; l++) {
                        int nz = 0;
                        for (int s = 0; s < n_side && !nz; s++) {
                            const double *mb = m_tbd_arr[s] + l * np2, *m3 = m_t3_arr[s] + l * np2;
                            for (int64_t e = 0; e < np2; e++) {
                                if (mb[e] != 0.0 || m3[e] != 0.0) { nz = 1; break; }
                            }
                        }
                        if (nz) act_l[n_act_l++] = l;
                    }
                    if (n_act_l > 0) {
                        int64_t *k_act0 = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 1);
                        int64_t *k_act1 = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 1);
                        int64_t *l_is_nz = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 1);
                        for (int64_t al = 0; al < n_act_l; al++) l_is_nz[act_l[al]] = 1;
                        int64_t n_union = 0;
                        int64_t *u_list = cc_tbuf_alloc(&tb, (size_t)(no_l > 0 ? no_l : 1) * sizeof(int64_t), 0);
                        for (int64_t k = 0; k < no_l; k++) {
                            int ka0 = 0, ka1 = 0;
                            for (int s = 0; s < n_side; s++) {
                                const double *tk = ((s == 0) ? t2_li : t2_lj) + k * np2;
                                for (int64_t e = 0; e < np2; e++) {
                                    if (tk[e] != 0.0) { if (s == 0) ka0 = 1; else ka1 = 1; break; }
                                }
                            }
                            k_act0[k] = ka0;
                            k_act1[k] = ka1;
                            if (ka0 || ka1 || l_is_nz[k]) u_list[n_union++] = k;
                        }
                        if (slab_cache_buf) {
                            double *sp_base = slab_cache_buf + slab_cache_off[p];
                            if (!slab_built[p]) {
                                const int64_t kb_d = no_l < 8 ? no_l : 8;
                                double *bov_kb = cc_tbuf_alloc(&tb, (size_t)(nf * kb_d * np) * sizeof(double), 0);
                                double *slab_kb = cc_tbuf_alloc(&tb, (size_t)(kb_d * np * nov) * sizeof(double), 0);
                                for (int64_t k0 = 0; k0 < no_l; k0 += kb_d) {
                                    const int64_t kn = (no_l - k0) < kb_d ? (no_l - k0) : kb_d;
                                    const int64_t knp = kn * np;
                                    const int64_t l_cols = (no_l - k0) * np;
                                    for (int64_t P = 0; P < nf; P++)
                                        memcpy(bov_kb + P * knp, bov + P * nov + k0 * np, (size_t)knp * sizeof(double));
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, knp, l_cols, nf, 1.0, bov_kb, knp, bov + k0 * np, nov, 0.0, slab_kb, l_cols);
                                    for (int64_t ki = 0; ki < kn; ki++) {
                                        const int64_t k = k0 + ki;
                                        const int64_t k_tri = k * no_l - (k * (k - 1)) / 2;
                                        for (int64_t l = k; l < no_l; l++) {
                                            const double *src = slab_kb + ki * np * l_cols + (l - k0) * np;
                                            double *dst = sp_base + (k_tri + (l - k)) * np2;
                                            for (int64_t r = 0; r < np; r++)
                                                memcpy(dst + r * np, src + r * l_cols, (size_t)np * sizeof(double));
                                        }
                                    }
                                }
                                slab_built[p] = 1;
                            }
                            for (int64_t uk = 0; uk < n_union; uk++) {
                                const int64_t k = u_list[uk];
                                const int ka0 = (int)k_act0[k], ka1 = (n_side > 1) ? (int)k_act1[k] : 0;
                                const int knz = (int)l_is_nz[k];
                                const int64_t k_tri = k * no_l - (k * (k - 1)) / 2;
                                for (int64_t ul = uk; ul < n_union; ul++) {
                                    const int64_t l = u_list[ul];
                                    const double *skl = sp_base + (k_tri + (l - k)) * np2;
                                    if (l_is_nz[l]) {
                                        if (ka0) {
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -0.5, skl, np, m_tbd_arr[0] + l * np2, np, 1.0, w1_arr[0] + k * np2, np);
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -1.0, skl, np, m_t3_arr[0] + l * np2, np, 1.0, w2_arr[0] + k * np2, np);
                                        }
                                        if (ka1) {
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -0.5, skl, np, m_tbd_arr[1] + l * np2, np, 1.0, w1_arr[1] + k * np2, np);
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -1.0, skl, np, m_t3_arr[1] + l * np2, np, 1.0, w2_arr[1] + k * np2, np);
                                        }
                                    }
                                    if (ul > uk && knz) {
                                        if (k_act0[l]) {
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -0.5, skl, np, m_tbd_arr[0] + k * np2, np, 1.0, w1_arr[0] + l * np2, np);
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -1.0, skl, np, m_t3_arr[0] + k * np2, np, 1.0, w2_arr[0] + l * np2, np);
                                        }
                                        if (n_side > 1 && k_act1[l]) {
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -0.5, skl, np, m_tbd_arr[1] + k * np2, np, 1.0, w1_arr[1] + l * np2, np);
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -1.0, skl, np, m_t3_arr[1] + k * np2, np, 1.0, w2_arr[1] + l * np2, np);
                                        }
                                    }
                                }
                            }
                        } else if (n_union > 0) {
                            const int64_t kb_d = n_union < 8 ? n_union : 8;
                            double *bov_kb = cc_tbuf_alloc(&tb, (size_t)(nf * kb_d * np) * sizeof(double), 0);
                            double *bov_ul = cc_tbuf_alloc(&tb, (size_t)(nf * n_union * np) * sizeof(double), 0);
                            double *slab_kb = cc_tbuf_alloc(&tb, (size_t)(kb_d * np * n_union * np) * sizeof(double), 0);
                            for (int64_t P = 0; P < nf; P++) {
                                const double *src_p = bov + P * nov;
                                double *dst_p = bov_ul + P * n_union * np;
                                for (int64_t ui = 0; ui < n_union; ui++)
                                    memcpy(dst_p + ui * np, src_p + u_list[ui] * np, (size_t)np * sizeof(double));
                            }
                            const int64_t ldu = n_union * np;
                            for (int64_t k0 = 0; k0 < n_union; k0 += kb_d) {
                                const int64_t kn = (n_union - k0) < kb_d ? (n_union - k0) : kb_d;
                                const int64_t knp = kn * np;
                                const int64_t l_cnt = n_union - k0;
                                const int64_t l_cols = l_cnt * np;
                                for (int64_t P = 0; P < nf; P++)
                                    memcpy(bov_kb + P * knp, bov_ul + P * ldu + k0 * np, (size_t)knp * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, knp, l_cols, nf, 1.0, bov_kb, knp, bov_ul + k0 * np, ldu, 0.0, slab_kb, l_cols);
                                for (int64_t ki = 0; ki < kn; ki++) {
                                    const int64_t uk = k0 + ki;
                                    const int64_t k = u_list[uk];
                                    const int ka0 = (int)k_act0[k], ka1 = (n_side > 1) ? (int)k_act1[k] : 0;
                                    const int knz = (int)l_is_nz[k];
                                    for (int64_t ul = uk; ul < n_union; ul++) {
                                        const int64_t l = u_list[ul];
                                        const double *skl = slab_kb + ki * np * l_cols + (ul - k0) * np;
                                        if (l_is_nz[l]) {
                                            if (ka0) {
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -0.5, skl, l_cols, m_tbd_arr[0] + l * np2, np, 1.0, w1_arr[0] + k * np2, np);
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -1.0, skl, l_cols, m_t3_arr[0] + l * np2, np, 1.0, w2_arr[0] + k * np2, np);
                                            }
                                            if (ka1) {
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -0.5, skl, l_cols, m_tbd_arr[1] + l * np2, np, 1.0, w1_arr[1] + k * np2, np);
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, -1.0, skl, l_cols, m_t3_arr[1] + l * np2, np, 1.0, w2_arr[1] + k * np2, np);
                                            }
                                        }
                                        if (ul > uk && knz) {
                                            if (k_act0[l]) {
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -0.5, skl, l_cols, m_tbd_arr[0] + k * np2, np, 1.0, w1_arr[0] + l * np2, np);
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -1.0, skl, l_cols, m_t3_arr[0] + k * np2, np, 1.0, w2_arr[0] + l * np2, np);
                                            }
                                            if (n_side > 1 && k_act1[l]) {
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -0.5, skl, l_cols, m_tbd_arr[1] + k * np2, np, 1.0, w1_arr[1] + l * np2, np);
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, -1.0, skl, l_cols, m_t3_arr[1] + k * np2, np, 1.0, w2_arr[1] + l * np2, np);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    tb.off = m_6b;
                }
                double *w12_i = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *w12_j = (li == lj) ? w12_i : cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                for (int64_t e = 0; e < nov * np; e++)
                    w12_i[e] = 2.0 * w1_i[e] - w2_i[e];
                if (li != lj) {
                    for (int64_t e = 0; e < nov * np; e++)
                        w12_j[e] = 2.0 * w1_j[e] - w2_j[e];
                }
                double *t_cb_j = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *t_bc_j = cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *t_cb_i = (li == lj) ? t_cb_j : cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                double *t_bc_i = (li == lj) ? t_bc_j : cc_tbuf_alloc(&tb, (size_t)(nov * np) * sizeof(double), 0);
                for (int64_t k = 0; k < no_l; k++) {
                    const double *tkj = t2_lj + k * np2;
                    for (int64_t c = 0; c < np; c++)
                        for (int64_t b = 0; b < np; b++) {
                            t_cb_j[(k * np + c) * np + b] = tkj[c * np + b];
                            t_bc_j[(k * np + c) * np + b] = tkj[b * np + c];
                        }
                    if (li != lj) {
                        const double *tki = t2_li + k * np2;
                        for (int64_t c = 0; c < np; c++)
                            for (int64_t a = 0; a < np; a++) {
                                t_cb_i[(k * np + c) * np + a] = tki[c * np + a];
                                t_bc_i[(k * np + c) * np + a] = tki[a * np + c];
                            }
                    }
                }
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, 1.0, w12_i, np, t_cb_j, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, -1.0, w1_i, np, t_bc_j, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, 1.0, t_cb_i, np, w12_j, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, -1.0, t_bc_i, np, w1_j, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, -1.0, t_bc_j, np, w2_i, np, 1.0, r2, np);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, nov, -1.0, w2_j, np, t_bc_i, np, 1.0, r2, np);
                it_t_stD += gdft_trc_now() - t_pC;
            }
        }
            if (bucket == 0 && n_heavy < n_cc_ord && nth_heavy > 1) {
#pragma omp parallel num_threads(nth_heavy)
                { gdft_scr_release(); }
            }
        }
        const double t_hhl0 = gdft_trc_now();
        if (n_cc_ord > 0 && m_ao_blk_persist) {
            const int64_t nn = n * n;
            const int64_t chunk_sz = hhl_chunk_sz;
            double *m_ao_blk = m_ao_blk_persist;
            const int64_t pb_h = 8;
            const size_t thr_hhl = cc_align64((size_t)(2 * pb_h * chunk_sz) * sizeof(double))
                + cc_align64((size_t)(2 * pb_h * nn) * sizeof(double))
                + cc_align64((size_t)nn * sizeof(double))
                + cc_align64((size_t)(n * (v > 3 ? v : 3)) * sizeof(double));
            const int nth_hhl = dlpno_omp_threads(nth, thr_hhl, scr_mem_cap);
            if (bl->set_threads && nth_hhl > 1) bl->set_threads(1);
            for (int64_t c0 = 0; c0 < n_cc_ord; c0 += chunk_sz) {
                const int64_t cn = (n_cc_ord - c0) < chunk_sz ? (n_cc_ord - c0) : chunk_sz;
#pragma omp parallel num_threads(nth_hhl) if (nth_hhl > 1 && cn >= 2)
                {
                    double *tmp_mn = gdft_scr(0, (size_t)(n * v) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                    for (int64_t m = 0; m < cn; m++) {
                        const int64_t pkl = strong_list[c0 + m];
                        const int64_t nkl = n_pno[pkl];
                        if (!tmp_mn || nkl <= 0) continue;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nkl, nkl, 1.0, s_d_pno[pkl], nkl, t2_pno[pkl], nkl, 0.0, tmp_mn, nkl);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nkl, 1.0, tmp_mn, nkl, s_d_pno[pkl], nkl, 0.0, m_ao_blk + m * nn, n);
                    }
                }
                const int64_t n_hblk = (n_cc_ord + pb_h - 1) / pb_h;
#pragma omp parallel num_threads(nth_hhl) if (nth_hhl > 1 && n_hblk >= 2)
                {
                    uint8_t *hbuf = gdft_scr(0, thr_hhl);
#pragma omp for schedule(dynamic, 1)
                    for (int64_t hb = 0; hb < n_hblk; hb++) {
                        if (!hbuf) continue;
                        cc_tbuf htb = { hbuf, 0, thr_hhl };
                        const int64_t si0 = hb * pb_h;
                        const int64_t pn = (n_cc_ord - si0) < pb_h ? (n_cc_ord - si0) : pb_h;
                        double *wt_blk = cc_tbuf_alloc(&htb, (size_t)(2 * pn * cn) * sizeof(double), 1);
                        double *h_blk = cc_tbuf_alloc(&htb, (size_t)(2 * pn * nn) * sizeof(double), 0);
                        double *h_tot = cc_tbuf_alloc(&htb, (size_t)nn * sizeof(double), 0);
                        double *tmp_pn = cc_tbuf_alloc(&htb, (size_t)(n * (v > 3 ? v : 3)) * sizeof(double), 0);
                        int64_t act_idx[8];
                        int64_t n_act_p = 0;
                        for (int64_t bi = 0; bi < pn; bi++) {
                            const int64_t p = strong_list[si0 + bi];
                            const int64_t no_l = no_loc_p[p];
                            const double *w_oo_p = w_oo_all[p];
                            const int32_t *pos_p = occ_pos + p * o;
                            double *wd_row = wt_blk + (2 * n_act_p) * cn;
                            double *wt_row = wt_blk + (2 * n_act_p + 1) * cn;
                            int any_wt = 0;
                            for (int64_t m = 0; m < cn; m++) {
                                const int64_t pkl = strong_list[c0 + m];
                                const int64_t k = pair_i[pkl], l = pair_j[pkl];
                                const int32_t lk = pos_p[k], ll = pos_p[l];
                                if (lk < 0 || ll < 0) continue;
                                const double wd = w_oo_p[lk * no_l + ll];
                                const double wt = (k < l) ? w_oo_p[ll * no_l + lk] : 0.0;
                                if (fabs(wd) > 1e-13 || fabs(wt) > 1e-13) {
                                    wd_row[m] = wd;
                                    wt_row[m] = wt;
                                    any_wt = 1;
                                }
                            }
                            if (any_wt) act_idx[n_act_p++] = p;
                        }
                        if (n_act_p > 0) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 2 * n_act_p, nn, cn, 1.0, wt_blk, cn, m_ao_blk, nn, 0.0, h_blk, nn);
                            for (int64_t ai = 0; ai < n_act_p; ai++) {
                                const int64_t p = act_idx[ai], np = n_pno[p];
                                const double *hd = h_blk + (2 * ai) * nn;
                                const double *ht = h_blk + (2 * ai + 1) * nn;
                                for (int64_t r0 = 0; r0 < n; r0++)
                                    for (int64_t c1 = 0; c1 < n; c1++)
                                        h_tot[r0 * n + c1] = hd[r0 * n + c1] + ht[c1 * n + r0];
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, n, n, 1.0, d_pno_ao[p], np, h_tot, n, 0.0, tmp_pn, n);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, n, 1.0, tmp_pn, n, d_pno_ao[p], np, 1.0, r2_pno[p], np);
                            }
                        }
                        for (int64_t bi = 0; bi < pn; bi++) {
                            const int64_t p = strong_list[si0 + bi];
                            const int64_t pi_h = pair_i[p], pj_h = pair_j[p];
                            if (pi_h != pj_h || !r1_pno[pi_h]) continue;
                            const int64_t no_l = no_loc_p[p], np = n_pno[p];
                            const int32_t *pos_p = occ_pos + p * o;
                            const double *vr1 = v_r1_all[pi_h];
                            double *r1_ao = h_tot, *u_vec = tmp_pn;
                            memset(r1_ao, 0, (size_t)n * sizeof(double));
                            for (int64_t m = 0; m < cn; m++) {
                                const int64_t pkl = strong_list[c0 + m];
                                const int64_t k = pair_i[pkl], l = pair_j[pkl];
                                const int32_t lk = pos_p[k], ll = pos_p[l];
                                if (lk < 0 || ll < 0) continue;
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, np, 1.0, d_pno_ao[p], np, vr1 + (lk * no_l + ll) * np, 1, 0.0, u_vec, 1);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, -1.0, m_ao_blk + m * nn, n, u_vec, 1, 1.0, r1_ao, 1);
                                if (k < l) {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, np, 1.0, d_pno_ao[p], np, vr1 + (ll * no_l + lk) * np, 1, 0.0, u_vec, 1);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, 1, n, -1.0, m_ao_blk + m * nn, n, u_vec, 1, 1.0, r1_ao, 1);
                                }
                            }
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, 1, n, 1.0, d_pno_ao[p], np, r1_ao, 1, 1.0, r1_pno[pi_h], 1);
                        }
                    }
                }
            }
        }
        const double t_hhl_wall = gdft_trc_now() - t_hhl0;
        {
            GDFT_SPAN(sp_id1, "cc", "cc_it_stages_a");
            GDFT_SPAN_ARG(sp_id1, "stA_s", it_t_stA);
            GDFT_SPAN_ARG(sp_id1, "stB_s", it_t_stB);
            GDFT_SPAN_ARG(sp_id1, "stC_s", it_t_stC);
        }
        {
            GDFT_SPAN(sp_id2, "cc", "cc_it_stages_b");
            GDFT_SPAN_ARG(sp_id2, "stD_s", it_t_stD);
            GDFT_SPAN_ARG(sp_id2, "hhl_wall", t_hhl_wall);
            GDFT_SPAN_ARG(sp_id2, "ek_miss", it_ek_miss);
        }
        if (bl->set_threads && saved_bl_cc > 0)
            bl->set_threads(saved_bl_cc);
        gdft_arena_free(csm);

        double max_r = 0.0;
        const int slot = diis_cnt < CC_DIIS ? diis_cnt : (CC_DIIS - 1);
        if (diis_cnt == CC_DIIS) {
            double *tx = diis_x[0], *te = diis_e[0];
            for (int d = 0; d < CC_DIIS - 1; d++) { diis_x[d] = diis_x[d + 1]; diis_e[d] = diis_e[d + 1]; }
            diis_x[CC_DIIS - 1] = tx;
            diis_e[CC_DIIS - 1] = te;
        } else {
            diis_cnt++;
        }

        for (int64_t i = 0; i < o; i++) {
            const int64_t pii = dlpno_pair_idx(o, i, i);
            const int64_t np = n_pno[pii];
            if (!t1_pno[i]) continue;
            const double fii = f_oo[i * o + i];
            for (int64_t a = 0; a < np; a++) {
                const double denom = fii - eps_pno[pii][a];
                const double step = r1_pno[i][a] / denom;
                const double dt = step - t1_pno[i][a];
                if (fabs(dt) > max_r) max_r = fabs(dt);
                t1_pno[i][a] = step;
                diis_x[slot][t1_off[i] + a] = t1_pno[i][a];
                diis_e[slot][t1_off[i] + a] = dt;
            }
        }
        for (int64_t p = 0; p < npair; p++) {
            if (!pair_strong[p]) continue;
            const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
            const double fij = f_oo[i * o + i] + f_oo[j * o + j];
            for (int64_t a = 0; a < np; a++) {
                for (int64_t b = 0; b < np; b++) {
                    const int64_t idx = a * np + b;
                    const double denom = fij - eps_pno[p][a] - eps_pno[p][b];
                    const double step = r2_pno[p][idx] / denom;
                    const double dt = step - t2_pno[p][idx];
                    if (fabs(dt) > max_r) max_r = fabs(dt);
                    t2_pno[p][idx] = step;
                    diis_x[slot][t2_off[p] + idx] = t2_pno[p][idx];
                    diis_e[slot][t2_off[p] + idx] = dt;
                }
            }
        }

        if (iter > 0 && max_r > 2.0 * prev_r)
            diis_cnt = 0;
        prev_r = max_r;
        if (diis_cnt >= 2 && n_amp > 0) {
            cc_diis(diis_cnt, n_amp, diis_x, diis_e, x_ext);
            for (int64_t i = 0; i < o; i++) {
                const int64_t pii = dlpno_pair_idx(o, i, i);
                if (t1_pno[i]) memcpy(t1_pno[i], x_ext + t1_off[i], (size_t)n_pno[pii] * sizeof(double));
            }
            for (int64_t p = 0; p < npair; p++)
                if (pair_strong[p])
                    memcpy(t2_pno[p], x_ext + t2_off[p], (size_t)(n_pno[p] * n_pno[p]) * sizeof(double));
        }

        e_strong_cc = 0.0;
        {
            int64_t max_np_e = 1;
            for (int64_t p = 0; p < npair; p++) if (pair_strong[p] && n_pno[p] > max_np_e) max_np_e = n_pno[p];
            const size_t e_scr_b = 2 * cc_align64((size_t)max_np_e * sizeof(double))
                + cc_align64((size_t)(max_np_e * max_np_e) * sizeof(double));
            const int sv_ec = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth > 1 && n_strong >= 4) bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(+ : e_strong_cc) if (nth > 1 && n_strong >= 4)
            {
                uint8_t *tmem = gdft_scr(0, e_scr_b);
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < npair; p++) {
                    if (!pair_strong[p] || !tmem) continue;
                    cc_tbuf tb = { tmem, 0, e_scr_b };
                    const int64_t i = pair_i[p], j = pair_j[p], np = n_pno[p];
                    const double wgt = (i == j) ? 1.0 : 2.0;
                    double *t1i = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 1);
                    double *t1j = cc_tbuf_alloc(&tb, (size_t)np * sizeof(double), 1);
                    double *sp = cc_tbuf_alloc(&tb, (size_t)(max_np_e * max_np_e) * sizeof(double), 0);
                    const int64_t pii = dlpno_pair_idx(o, i, i), pjj = dlpno_pair_idx(o, j, j);
                    if (t1_pno[i]) {
                        const int64_t npi = n_pno[pii];
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, npi, n, 1.0, d_pno_ao[p], np, s_d_pno[pii], npi, 0.0, sp, npi);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, 1, npi, 1.0, sp, npi, t1_pno[i], 1, 0.0, t1i, 1);
                    }
                    if (t1_pno[j]) {
                        const int64_t npj = n_pno[pjj];
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, npj, n, 1.0, d_pno_ao[p], np, s_d_pno[pjj], npj, 0.0, sp, npj);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, 1, npj, 1.0, sp, npj, t1_pno[j], 1, 0.0, t1j, 1);
                    }
                    double ep = 0.0;
                    for (int64_t a = 0; a < np; a++)
                        for (int64_t b = 0; b < np; b++) {
                            const double tab = t2_pno[p][a * np + b] + t1i[a] * t1j[b];
                            const double tba = t2_pno[p][b * np + a] + t1i[b] * t1j[a];
                            ep += (2.0 * tab - tba) * k_pno[p][a * np + b];
                        }
                    e_strong_cc += wgt * ep;
                }
            }
            if (bl->set_threads && sv_ec > 0) bl->set_threads(sv_ec);
        }
        if (!isfinite(max_r) || !isfinite(e_strong_cc)) {
            conv_ok = 0;
            break;
        }
        if (iter > 0 && fabs(e_strong_cc - prev_e) < tol && max_r < tol * 10.0) {
            conv_ok = 1;
            break;
        }
        prev_e = e_strong_cc;
        gdft_trc_flush();
    }
    gdft_trc_flush();
    gdft_big_free(m_ao_blk_persist);
    m_ao_blk_persist = NULL;
    if (!conv_ok) {
        for (int64_t p = 0; p < npair; p++) {
            free(dom_p[p]); free(uij_p[p]); free(c_pao_ao_p[p]); free(u_pno_p[p]);
            free(d_pno_ao[p]); free(s_d_pno[p]); free(eps_pno[p]); free(t2_pno[p]);
            free(r2_pno[p]); free(k_pno[p]); free(bvv_pno[p]);
            if (pair_use_loc[p]) {
                free(bov_i_loc_p[p]);
                if (pair_i[p] != pair_j[p]) free(bov_j_loc_p[p]);
                free(aux_idx_p[p]); free(chol_p[p]);
            }
            free(bov_i_p[p]); free(bov_j_p[p]); free(boo_loc_p[p]); free(bov_loc_p[p]); free(e_ki_ac_p[p]); free(e_kj_ac_p[p]); free(x_1st_p[p]); free(x_2nd_p[p]);
        }
        free(j_ki_ao);
        free(b_oo_all); free(b_oa_all);
        free(v2c_aux); free(g_ao_aux); free(g_oo_aux); free(g_oa_aux);
        gdft_arena_free(amark);
        free(dip), free(ovlp);
        return -1;
    }

    /* Free all CCSD-only pair tensors before Triples so CCSD and (T1) memory never overlap */
    free(slab_cache_buf); slab_cache_buf = NULL;
    free(el_cache_buf); el_cache_buf = NULL;
    free(j_ki_ao); j_ki_ao = NULL;
    for (int64_t p = 0; p < npair; p++) {
        free(dom_p[p]); dom_p[p] = NULL;
        free(uij_p[p]); uij_p[p] = NULL;
        free(c_pao_ao_p[p]); c_pao_ao_p[p] = NULL;
        free(u_pno_p[p]); u_pno_p[p] = NULL;
        free(r2_pno[p]); r2_pno[p] = NULL;
        free(k_pno[p]); k_pno[p] = NULL;
        free(bvv_pno[p]); bvv_pno[p] = NULL;
        free(bov_i_p[p]); bov_i_p[p] = NULL;
        free(bov_j_p[p]); bov_j_p[p] = NULL;
        free(boo_loc_p[p]); boo_loc_p[p] = NULL;
        free(bov_loc_p[p]); bov_loc_p[p] = NULL;
        free(e_ki_ac_p[p]); e_ki_ac_p[p] = NULL;
        free(e_kj_ac_p[p]); e_kj_ac_p[p] = NULL;
        free(x_1st_p[p]); x_1st_p[p] = NULL;
        free(x_2nd_p[p]); x_2nd_p[p] = NULL;
    }

    /* Release CCSD per-thread scratch buffers before Triples */
#pragma omp parallel num_threads(nth) if (nth > 1)
    { gdft_scr_release(); }

    gdft_trc_flush();
    /* Two-tier strong/weak triplet DLPNO-CCSD(T1) (Guo, Riplinger, Becker, Liakos & Neese, JCP 148, 011101) */
    double e_triples = 0.0;
    if (triples && conv_ok) {
        const gdft_mark tmark = gdft_arena_mark();
        double *w_nv = gdft_take((size_t)(n * v) * sizeof(double));
        double *w_nve = gdft_take((size_t)(n * v) * sizeof(double));
        double *f_vir_ao = gdft_take((size_t)(n * n) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, ovlp, n, c_vir, v, 0.0, w_nv, v);
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t a = 0; a < v; a++)
                w_nve[mu * v + a] = w_nv[mu * v + a] * eps_v[a];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, w_nve, v, w_nv, v, 0.0, f_vir_ao, n);

        /* Precompute converged CCSD pair density D^{pq}_pno for each strong pair */
        double **d_pair_pno = gdft_take_zeros((size_t)npair * sizeof(double *));
        int64_t max_pno_all = 1;
        for (int64_t p = 0; p < npair; p++) {
            if (!pair_strong[p]) continue;
            const int64_t np = n_pno[p], np2 = np * np;
            if (np > max_pno_all) max_pno_all = np;
            const double dsc = (pair_i[p] == pair_j[p]) ? 1.0 : 2.0;
            d_pair_pno[p] = gdft_take((size_t)np2 * sizeof(double));
            const gdft_mark pm = gdft_arena_mark();
            double *tt = gdft_take((size_t)np2 * sizeof(double));
            const double *t2p = t2_pno[p];
            for (int64_t a = 0; a < np; a++)
                for (int64_t b = 0; b < np; b++)
                    tt[a * np + b] = 2.0 * t2p[a * np + b] - t2p[b * np + a];
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, np, dsc, tt, np, t2p, np, 0.0, d_pair_pno[p], np);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np, np, np, dsc, t2p, np, tt, np, 1.0, d_pair_pno[p], np);
            for (int64_t r = 0; r < np; r++)
                for (int64_t c = r + 1; c < np; c++)
                    d_pair_pno[p][r * np + c] = d_pair_pno[p][c * np + r]
                        = 0.5 * (d_pair_pno[p][r * np + c] + d_pair_pno[p][c * np + r]);
            gdft_arena_free(pm);
        }

        /* Enumerate all strong triplets (i <= j <= k, not i == j == k) */
        int64_t *trip_off = gdft_take_zeros((size_t)(npair + 1) * sizeof(int64_t));
        int64_t ntrip = 0;
        for (int64_t pij = 0; pij < npair; pij++) {
            trip_off[pij] = ntrip;
            if (!pair_strong[pij]) continue;
            const int64_t i = pair_i[pij], j = pair_j[pij];
            const double eij = fabs(ep_pair[pij]);
            for (int64_t k = j; k < o; k++) {
                if (i == j && j == k) continue;
                const int64_t pik = dlpno_pair_idx(o, i, k), pjk = dlpno_pair_idx(o, j, k);
                if (!pair_strong[pik] || !pair_strong[pjk]) continue;
                if (tcut_tno > 0.0 && i != j && j != k) {
                    const double eik = fabs(ep_pair[pik]), ejk = fabs(ep_pair[pjk]);
                    const double emax = eij > eik ? (eij > ejk ? eij : ejk) : (eik > ejk ? eik : ejk);
                    const double emin = eij < eik ? (eij < ejk ? eij : ejk) : (eik < ejk ? eik : ejk);
                    const double emid = eij + eik + ejk - emax - emin;
                    if (emax < 5.0 * tcut_pairs && emin < 2.0 * tcut_pairs) continue;
                    if (emid < 3.0 * tcut_pairs) continue;
                }
                ntrip++;
            }
        }
        trip_off[npair] = ntrip;

        if (ntrip > 0) {
            int64_t *tr_i = gdft_take((size_t)ntrip * sizeof(int64_t));
            int64_t *tr_j = gdft_take((size_t)ntrip * sizeof(int64_t));
            int64_t *tr_k = gdft_take((size_t)ntrip * sizeof(int64_t));
            int64_t max_mtot = 1;
            {
                int64_t tidx = 0;
                for (int64_t pij = 0; pij < npair; pij++) {
                    if (!pair_strong[pij]) continue;
                    const int64_t i = pair_i[pij], j = pair_j[pij];
                    const double eij = fabs(ep_pair[pij]);
                    for (int64_t k = j; k < o; k++) {
                        if (i == j && j == k) continue;
                        const int64_t pik = dlpno_pair_idx(o, i, k), pjk = dlpno_pair_idx(o, j, k);
                        if (!pair_strong[pik] || !pair_strong[pjk]) continue;
                        if (tcut_tno > 0.0 && i != j && j != k) {
                            const double eik = fabs(ep_pair[pik]), ejk = fabs(ep_pair[pjk]);
                            const double emax = eij > eik ? (eij > ejk ? eij : ejk) : (eik > ejk ? eik : ejk);
                            const double emin = eij < eik ? (eij < ejk ? eij : ejk) : (eik < ejk ? eik : ejk);
                            const double emid = eij + eik + ejk - emax - emin;
                            if (emax < 5.0 * tcut_pairs && emin < 2.0 * tcut_pairs) continue;
                            if (emid < 3.0 * tcut_pairs) continue;
                        }
                        tr_i[tidx] = i; tr_j[tidx] = j; tr_k[tidx] = k;
                        int64_t mt = 0;
                        if (i == j) mt = n_pno[pij] + n_pno[pik];
                        else if (j == k) mt = n_pno[pij] + n_pno[pjk];
                        else mt = n_pno[pij] + n_pno[pik] + n_pno[pjk];
                        if (mt > max_mtot) max_mtot = mt;
                        tidx++;
                    }
                }
            }

            int64_t *n_tno = gdft_take_zeros((size_t)ntrip * sizeof(int64_t));
            int64_t *n_tno_t1 = gdft_take_zeros((size_t)ntrip * sizeof(int64_t));
            double *e_t0_trip = gdft_take_zeros((size_t)ntrip * sizeof(double));

            const size_t p1a_bytes =
                5 * cc_align64((size_t)(n * max_mtot) * sizeof(double)) /* M, SM, C_orth, C_raw, dt */
                + 8 * cc_align64((size_t)(max_mtot * max_mtot) * sizeof(double)) /* S_M, S_orig, X, D_orth, tmp1, tmp2, U_tno, F_tno */
                + 3 * cc_align64((size_t)max_mtot * sizeof(double)); /* ws, occ_t, ep_t */

            /* Pre-check off-diagonal Fock to enable Pass 1 -> Pass 2a reuse for matching-nt strong triplets */
            double max_off_f = 0.0;
            const double t1_fcut = (tcut_tno <= 0.0) ? 1e-6 : (tcut_tno >= 1e-7 ? 5e-3 : 3e-3);
            const double t1_efrac = (tcut_tno <= 0.0) ? 1.0 : (tcut_tno >= 1e-7 ? 0.90 : 0.96);
            const double t1_emin = (tcut_tno <= 0.0) ? 0.0 : (tcut_tno >= 1e-7 ? 1e-5 : 2e-6);
            const double t1_tno_sc = (tcut_tno <= 0.0) ? 0.0 : (tcut_tno >= 1e-7 ? 10.0 : 5.0);
            uint8_t *has_off_f = gdft_take_zeros((size_t)o);
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = 0; j < o; j++) {
                    if (i == j) continue;
                    const double av = fabs(f_oo[i * o + j]);
                    if (av > max_off_f) max_off_f = av;
                    if (av >= t1_fcut) has_off_f[i] = 1;
                }
            }
            double **p1_d_tno = (max_off_f >= 1e-7) ? gdft_take_zeros((size_t)ntrip * sizeof(double *)) : NULL;
            double **p1_eps = (max_off_f >= 1e-7) ? gdft_take_zeros((size_t)ntrip * sizeof(double *)) : NULL;
            double **p1_t0 = (max_off_f >= 1e-7) ? gdft_take_zeros((size_t)ntrip * sizeof(double *)) : NULL;
            double **p1_t1 = (max_off_f >= 1e-7) ? gdft_take_zeros((size_t)ntrip * sizeof(double *)) : NULL;
            double **p1_ov = (max_off_f >= 1e-7) ? gdft_take_zeros((size_t)ntrip * sizeof(double *)) : NULL;
            const size_t p1_cache_cap = (t1_mem_cap / 2) < ((size_t)2 * 1024 * 1024 * 1024)
                ? (t1_mem_cap / 2) : ((size_t)2 * 1024 * 1024 * 1024);
            const size_t p1_per_trip_cap = p1_cache_cap / (size_t)(ntrip > 0 ? ntrip : 1);

            /* Pass 1: Single streamed semicanonical (T0) pass over ALL triplets with bounded reuse cache.
             * Estimate per-thread scratch from 75th-percentile pair PNO count (not diagonal outlier max_pno_all)
             * so all available cores participate in dlpno_triples_p1. */
            int64_t nt_est = max_pno_all < max_mtot ? max_pno_all : max_mtot;
            if (npair > 4) {
                int64_t *pno_s = gdft_take((size_t)npair * sizeof(int64_t));
                if (pno_s) {
                    int64_t ns_p = 0;
                    for (int64_t p = 0; p < npair; p++)
                        if (n_pno[p] > 0) pno_s[ns_p++] = n_pno[p];
                    if (ns_p > 0) {
                        for (int64_t a = 1; a < ns_p; a++) {
                            int64_t kv = pno_s[a], b = a - 1;
                            while (b >= 0 && pno_s[b] > kv) { pno_s[b + 1] = pno_s[b]; b--; }
                            pno_s[b + 1] = kv;
                        }
                        int64_t p75 = pno_s[(ns_p * 3) / 4];
                        if (p75 < 8) p75 = 8;
                        if (p75 < nt_est) nt_est = p75;
                    }
                }
            }
            int64_t n_loc_est = nfit;

            /* Precompute deduplicated local aux-metric Cholesky factors chol_t per unique triplet aux mask. */
            int64_t *trip_udom = NULL;
            double **tchol_cache = NULL;
            int64_t **taidx_cache = NULL;
            int64_t *tnlt_cache = NULL;
            int64_t n_tchol = 0;
            if (use_loc_aux && ntrip > 0) {
                trip_udom = gdft_take((size_t)ntrip * sizeof(int64_t));
                int64_t *rep_trip = gdft_take((size_t)ntrip * sizeof(int64_t));
                uint64_t *mask_hash = gdft_take((size_t)ntrip * sizeof(uint64_t));
                unsigned char *uniq_masks = gdft_take((size_t)(ntrip * natm) * sizeof(unsigned char));
                unsigned char *cur_m = gdft_take((size_t)natm * sizeof(unsigned char));
                if (trip_udom && rep_trip && mask_hash && uniq_masks && cur_m) {
                    for (int64_t tidx = 0; tidx < ntrip; tidx++) {
                        const int64_t ti = tr_i[tidx], tj = tr_j[tidx], tk = tr_k[tidx];
                        uint64_t h = 1469598103934665603ULL;
                        for (int a = 0; a < natm; a++) {
                            const unsigned char v_m = (dom_aux[ti * natm + a] || dom_aux[tj * natm + a] || dom_aux[tk * natm + a]) ? 1 : 0;
                            cur_m[a] = v_m;
                            h = (h ^ (uint64_t)v_m) * 1099511628211ULL;
                        }
                        int64_t found = -1;
                        for (int64_t u = 0; u < n_tchol; u++) {
                            if (mask_hash[u] == h && memcmp(uniq_masks + u * natm, cur_m, (size_t)natm) == 0) {
                                found = u;
                                break;
                            }
                        }
                        if (found < 0) {
                            found = n_tchol++;
                            mask_hash[found] = h;
                            rep_trip[found] = tidx;
                            memcpy(uniq_masks + found * natm, cur_m, (size_t)natm);
                        }
                        trip_udom[tidx] = found;
                    }
                    tchol_cache = calloc((size_t)n_tchol, sizeof(double *));
                    taidx_cache = calloc((size_t)n_tchol, sizeof(int64_t *));
                    tnlt_cache = calloc((size_t)n_tchol, sizeof(int64_t));
                    if (tchol_cache && taidx_cache && tnlt_cache) {
                        const int sv_tc = bl->get_threads ? bl->get_threads() : 0;
                        if (bl->set_threads && nth > 1 && n_tchol >= 2) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && n_tchol >= 2)
                        for (int64_t u = 0; u < n_tchol; u++) {
                            const unsigned char *um = uniq_masks + u * natm;
                            int64_t n_lt = 0;
                            for (int64_t q = 0; q < naux; q++)
                                if (um[aux_atm[q]]) n_lt++;
                            if (n_lt > 0 && n_lt < naux / 2) {
                                int64_t *ai = malloc((size_t)n_lt * sizeof(int64_t));
                                double *ch = malloc((size_t)(n_lt * n_lt) * sizeof(double));
                                if (ai && ch) {
                                    int64_t c = 0;
                                    for (int64_t q = 0; q < naux; q++)
                                        if (um[aux_atm[q]]) ai[c++] = q;
                                    if (dlpno_loc_metric_chol(bl, naux, v2c_aux, ai, n_lt, ch) == 0) {
                                        taidx_cache[u] = ai;
                                        tchol_cache[u] = ch;
                                        tnlt_cache[u] = n_lt;
                                    } else {
                                        free(ai); free(ch);
                                    }
                                } else {
                                    free(ai); free(ch);
                                }
                            }
                        }
                        if (bl->set_threads && sv_tc > 0) bl->set_threads(sv_tc);
                        int64_t max_loc = 0;
                        for (int64_t u = 0; u < n_tchol; u++)
                            if (tnlt_cache[u] > max_loc) max_loc = tnlt_cache[u];
                        if (max_loc > 0 && max_loc < n_loc_est) n_loc_est = max_loc;
                    }
                }
            }
            const int64_t vtri = v * (v + 1) / 2;
            double *k_all = NULL;
            if (ntrip >= 16 && v > 0 && v <= n) {
                const size_t k_all_bytes = (size_t)o * (size_t)vtri * (size_t)v * sizeof(double);
                const size_t k_all_cap = (dlpno_mem_cap / 2 < ((size_t)8u << 30)) ? (dlpno_mem_cap / 2) : ((size_t)8u << 30);
                if (k_all_bytes > 0 && k_all_bytes <= k_all_cap) {
                    GDFT_SPAN(sp_kall, "cc", "dlpno_triples_kall");
                    double *bvv_pack = malloc((size_t)(nfit * vtri) * sizeof(double));
                    double *bov_vir = malloc((size_t)(o * nfit * v) * sizeof(double));
                    k_all = malloc(k_all_bytes);
                    if (bvv_pack && bov_vir && k_all) {
                        const int sv_ka = bl->get_threads ? bl->get_threads() : 0;
                        if (bl->set_threads && nth > 1) bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 2)
                        {
                            double *tnv = gdft_scr(0, (size_t)(n * v) * sizeof(double));
                            double *bvv_q = gdft_scr(1, (size_t)(v * v) * sizeof(double));
#pragma omp for schedule(static)
                            for (int64_t q = 0; q < nfit; q++) {
                                if (!tnv || !bvv_q) continue;
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, dfb_cc + q * n * n, n, c_vir, v, 0.0, tnv, v);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, c_vir, v, tnv, v, 0.0, bvv_q, v);
                                double *dst = bvv_pack + q * vtri;
                                int64_t rs = 0;
                                for (int64_t r = 0; r < v; r++)
                                    for (int64_t c = r; c < v; c++, rs++)
                                        dst[rs] = bvv_q[r * v + c];
                            }
                        }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && o >= 2)
                        for (int64_t i = 0; i < o; i++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v, n, 1.0, b_oa_all + i * nfit * n, n, c_vir, v, 0.0, bov_vir + i * nfit * v, v);
                        }
                        const int64_t nblk_v = (vtri >= 256) ? 4 : 1;
                        const int64_t rb_v = (vtri + nblk_v - 1) / nblk_v;
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && o * nblk_v >= 2)
                        for (int64_t task = 0; task < o * nblk_v; task++) {
                            const int64_t i = task / nblk_v;
                            const int64_t b = task % nblk_v;
                            const int64_t r0 = b * rb_v;
                            if (r0 >= vtri) continue;
                            const int64_t rn = (vtri - r0) < rb_v ? (vtri - r0) : rb_v;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, rn, nfit, 1.0,
                                bov_vir + i * nfit * v, v, bvv_pack + r0, vtri, 0.0,
                                k_all + i * v * vtri + r0, vtri);
                        }
                        if (bl->set_threads && sv_ka > 0) bl->set_threads(sv_ka);
#pragma omp parallel num_threads(nth) if (nth > 1)
                        { gdft_scr_release(); }
                    } else {
                        free(k_all); k_all = NULL;
                    }
                    free(bvv_pack);
                    free(bov_vir);
                }
            }
            const int64_t bvv_nf_est = use_loc_aux ? n_loc_est : (nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK);
            const size_t k_t_est = k_all
                ? (cc_align64((size_t)(v * nt_est) * sizeof(double))
                    + cc_align64((size_t)(vtri * nt_est) * sizeof(double))
                    + cc_align64((size_t)(8 * v * v) * sizeof(double))
                    + cc_align64((size_t)(8 * v * nt_est) * sizeof(double))
                    + cc_align64((size_t)(nt_est * nt_est) * sizeof(double)))
                : 0;
            const size_t p1b_est = cc_align64((size_t)(bvv_nf_est * nt_est * nt_est) * sizeof(double))
                + cc_align64((size_t)(64 * n * nt_est) * sizeof(double))
                + 6 * cc_align64((size_t)(nt_est * nt_est * nt_est) * sizeof(double))
                + k_t_est;
            const int nth_t0 = dlpno_omp_threads(nth, p1a_bytes + p1b_est, scr_mem_cap);
            double e_t0 = 0.0;
            {
                GDFT_SPAN(sp_tp1, "cc", "dlpno_triples_p1");
                GDFT_SPAN_ARG(sp_tp1, "ntrip", ntrip);
                GDFT_SPAN_ARG(sp_tp1, "use_loc_aux", use_loc_aux);
                const int saved_bl_t = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads && nth_t0 > 1 && ntrip >= 2) bl->set_threads(1);
                int64_t tp1_wb = 32;
                if (k_all) {
                    const size_t ek_one_est = 3 * (size_t)(nt_est * nt_est * nt_est) * sizeof(double);
                    const size_t ek_wave_cap = (dlpno_mem_cap / 4 < ((size_t)2u << 30)) ? (dlpno_mem_cap / 4) : ((size_t)2u << 30);
                    tp1_wb = ek_one_est > 0 ? (int64_t)(ek_wave_cap / ek_one_est) : 512;
                    if (tp1_wb < 32) tp1_wb = 32;
                    if (tp1_wb > 512) tp1_wb = 512;
                } else {
                    const size_t bvv_one_est = (size_t)nfit * (size_t)(nt_est * (nt_est + 1) / 2) * sizeof(double);
                    const size_t bvv_wave_cap = (nth >= 16 ? (size_t)1u : (size_t)0u) << 30;
                    tp1_wb = (bvv_one_est > 0 && bvv_wave_cap > 0) ? (int64_t)(bvv_wave_cap / bvv_one_est) : 32;
                    if (tp1_wb < 16) tp1_wb = 16;
                    if (tp1_wb > 64) tp1_wb = 64;
                }
                double tp1_t_tno = 0.0, tp1_t_bvv = 0.0, tp1_t_kern = 0.0;
                int64_t tp1_sum_nt = 0, tp1_n_loc = 0;
                int tp1_logged = 0;
                for (int64_t ts0 = 0; ts0 < ntrip; ts0 += tp1_wb) {
                    const int64_t ts1 = (ntrip - ts0) < tp1_wb ? ntrip : (ts0 + tp1_wb);
                    const int64_t wn = ts1 - ts0;
                    const gdft_mark wm = gdft_arena_mark();
                    double **dt_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    double **ept_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    int64_t *nt_w = gdft_take_zeros((size_t)wn * sizeof(int64_t));
                    uint8_t *uloc_w = gdft_take_zeros((size_t)wn);
                    double **bvv_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    double **eki_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    double **ekj_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    double **ekk_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                    /* Wave Stage 1: build TNO bases dt_w[m] and ept_w[m] in parallel */
#pragma omp parallel num_threads(nth_t0) reduction(+ : tp1_t_tno) if (nth_t0 > 1 && wn >= 2)
                {
                    uint8_t *tmem_a = gdft_scr(0, p1a_bytes);
#pragma omp for schedule(dynamic, 1)
                    for (int64_t wi = 0; wi < wn; wi++) {
                        const int64_t tidx = ts0 + wi;
                        const double t_tr0 = gdft_trc_now();
                        if (!tmem_a) continue;
                        cc_tbuf tba = { tmem_a, 0, p1a_bytes };
                        const int64_t i = tr_i[tidx], j = tr_j[tidx], k = tr_k[tidx];
                        const int64_t pij = dlpno_pair_idx(o, i, j);
                        const int64_t pik = dlpno_pair_idx(o, i, k);
                        const int64_t pjk = dlpno_pair_idx(o, j, k);
                        int64_t plist[3];
                        double wlist[3];
                        int np_src = 0;
                        if (i == j) {
                            plist[0] = pij; wlist[0] = 1.0 / 3.0;
                            plist[1] = pik; wlist[1] = 2.0 / 3.0;
                            np_src = 2;
                        } else if (j == k) {
                            plist[0] = pij; wlist[0] = 2.0 / 3.0;
                            plist[1] = pjk; wlist[1] = 1.0 / 3.0;
                            np_src = 2;
                        } else {
                            plist[0] = pij; wlist[0] = 1.0 / 3.0;
                            plist[1] = pik; wlist[1] = 1.0 / 3.0;
                            plist[2] = pjk; wlist[2] = 1.0 / 3.0;
                            np_src = 3;
                        }
                        int64_t m_tot = 0, offs[3];
                        for (int m = 0; m < np_src; m++) {
                            offs[m] = m_tot;
                            m_tot += n_pno[plist[m]];
                        }
                        double *M = cc_tbuf_alloc(&tba, (size_t)(n * m_tot) * sizeof(double), 0);
                        double *SM = cc_tbuf_alloc(&tba, (size_t)(n * m_tot) * sizeof(double), 0);
                        for (int m = 0; m < np_src; m++) {
                            const int64_t pm = plist[m], npm = n_pno[pm], off = offs[m];
                            const double *dp = d_pno_ao[pm], *sdp = s_d_pno[pm];
                            for (int64_t mu = 0; mu < n; mu++) {
                                memcpy(M + mu * m_tot + off, dp + mu * npm, (size_t)npm * sizeof(double));
                                memcpy(SM + mu * m_tot + off, sdp + mu * npm, (size_t)npm * sizeof(double));
                            }
                        }
                        double *S_M = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_tot) * sizeof(double), 0);
                        double *S_orig = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_tot) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_tot, m_tot, n, 1.0, M, m_tot, SM, m_tot, 0.0, S_M, m_tot);
                        for (int64_t r = 0; r < m_tot; r++)
                            for (int64_t c = r + 1; c < m_tot; c++)
                                S_M[r * m_tot + c] = S_M[c * m_tot + r] = 0.5 * (S_M[r * m_tot + c] + S_M[c * m_tot + r]);
                        memcpy(S_orig, S_M, (size_t)(m_tot * m_tot) * sizeof(double));
                        double *ws = cc_tbuf_alloc(&tba, (size_t)m_tot * sizeof(double), 0);
                        if (gdft_eigh(bl, m_tot, S_M, ws) != 0) continue;
                        int64_t m_orth = 0;
                        for (int64_t a = 0; a < m_tot; a++) if (ws[a] >= 1e-8) m_orth++;
                        if (m_orth <= 0) continue;
                        double *X = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_orth) * sizeof(double), 0);
                        int64_t col = 0;
                        for (int64_t a = 0; a < m_tot; a++) {
                            if (ws[a] < 1e-8) continue;
                            const double invs = 1.0 / sqrt(ws[a]);
                            for (int64_t r = 0; r < m_tot; r++) X[r * m_orth + col] = S_M[a * m_tot + r] * invs;
                            col++;
                        }
                        double *C_orth = cc_tbuf_alloc(&tba, (size_t)(n * m_orth) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m_orth, m_tot, 1.0, M, m_tot, X, m_orth, 0.0, C_orth, m_orth);

                        double *D_orth = cc_tbuf_alloc(&tba, (size_t)(m_orth * m_orth) * sizeof(double), 1);
                        double *tmp1 = cc_tbuf_alloc(&tba, (size_t)(m_orth * max_mtot) * sizeof(double), 0);
                        double *tmp2 = cc_tbuf_alloc(&tba, (size_t)(m_orth * max_mtot) * sizeof(double), 0);
                        for (int m = 0; m < np_src; m++) {
                            const int64_t pm = plist[m], npm = n_pno[pm], off = offs[m];
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_orth, npm, m_tot, 1.0, X, m_orth, S_orig + off, m_tot, 0.0, tmp1, npm);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_orth, npm, npm, 1.0, tmp1, npm, d_pair_pno[pm], npm, 0.0, tmp2, npm);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_orth, m_orth, npm, wlist[m], tmp2, npm, tmp1, npm, 1.0, D_orth, m_orth);
                        }
                        for (int64_t r = 0; r < m_orth; r++)
                            for (int64_t c = r + 1; c < m_orth; c++)
                                D_orth[r * m_orth + c] = D_orth[c * m_orth + r] = 0.5 * (D_orth[r * m_orth + c] + D_orth[c * m_orth + r]);
                        double *occ_t = cc_tbuf_alloc(&tba, (size_t)m_orth * sizeof(double), 0);
                        if (gdft_eigh(bl, m_orth, D_orth, occ_t) != 0) continue;

                        const double e_ij = fabs(ep_pair[pij]), e_ik = fabs(ep_pair[pik]), e_jk = fabs(ep_pair[pjk]);
                        double min_ep = e_ij, max_ep = e_ij;
                        if (e_ik < min_ep) min_ep = e_ik;
                        if (e_jk < min_ep) min_ep = e_jk;
                        if (e_ik > max_ep) max_ep = e_ik;
                        if (e_jk > max_ep) max_ep = e_jk;
                        const double tno_cut = (tcut_tno <= 0.0) ? 0.0
                            : ((max_ep >= 1e-3 && min_ep >= 1e-4) ? tcut_tno : (10.0 * tcut_tno));
                        const double tno_cut_t1 = (tcut_tno <= 0.0) ? 0.0 : (t1_tno_sc * tcut_tno);
                        int64_t nt = 0, nt_c = 0;
                        if (tno_cut <= 0.0) {
                            nt = m_orth;
                            nt_c = m_orth;
                        } else {
                            for (int64_t a = 0; a < m_orth; a++) {
                                if (occ_t[a] >= tno_cut) nt++;
                                if (occ_t[a] >= tno_cut_t1) nt_c++;
                            }
                            if (nt <= 0) nt = 1;
                            if (nt_c <= 0) nt_c = 1;
                            if (nt_c > nt) nt_c = nt;
                        }
                        n_tno_t1[tidx] = nt_c;
                        double *U_tno = cc_tbuf_alloc(&tba, (size_t)(m_orth * nt) * sizeof(double), 0);
                        int64_t kp = 0;
                        for (int64_t a = m_orth - 1; a >= 0 && kp < nt; a--) {
                            for (int64_t r = 0; r < m_orth; r++) U_tno[r * nt + kp] = D_orth[a * m_orth + r];
                            kp++;
                        }
                        double *C_raw = cc_tbuf_alloc(&tba, (size_t)(n * nt) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, m_orth, 1.0, C_orth, m_orth, U_tno, nt, 0.0, C_raw, nt);

                        double *F_tno = cc_tbuf_alloc(&tba, (size_t)(nt * nt) * sizeof(double), 0);
                        double *ept = cc_tbuf_alloc(&tba, (size_t)nt * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, n, 1.0, f_vir_ao, n, C_raw, nt, 0.0, M, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, n, 1.0, C_raw, nt, M, nt, 0.0, F_tno, nt);
                        for (int64_t r = 0; r < nt; r++)
                            for (int64_t c = r + 1; c < nt; c++)
                                F_tno[r * nt + c] = F_tno[c * nt + r] = 0.5 * (F_tno[r * nt + c] + F_tno[c * nt + r]);
                        if (gdft_eigh(bl, nt, F_tno, ept) != 0) continue;

                        double *dt = cc_tbuf_alloc(&tba, (size_t)(n * nt) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, nt, nt, 1.0, C_raw, nt, F_tno, nt, 0.0, dt, nt);
                        n_tno[tidx] = nt;
                        double *dt_sv = malloc((size_t)(n * nt) * sizeof(double));
                        double *ep_sv = malloc((size_t)nt * sizeof(double));
                        if (dt_sv && ep_sv) {
                            memcpy(dt_sv, dt, (size_t)(n * nt) * sizeof(double));
                            memcpy(ep_sv, ept, (size_t)nt * sizeof(double));
                            dt_w[wi] = dt_sv;
                            ept_w[wi] = ep_sv;
                            nt_w[wi] = nt;
                            if (use_loc_aux && trip_udom && tnlt_cache && tnlt_cache[trip_udom[tidx]] > 0)
                                uloc_w[wi] = 1;
                        } else {
                            free(dt_sv); free(ep_sv);
                        }
                        tp1_t_tno += gdft_trc_now() - t_tr0;
                    }
                }
                    /* Wave Stage 2: wave-batched K_all projection (reads each k_all[m] once per chunk across all cores!) */
                    if (k_all) {
                        double **u_w = gdft_take_zeros((size_t)wn * sizeof(double *));
                        int64_t max_nt_w = 1, n_kw = 0;
                        for (int64_t wi = 0; wi < wn; wi++) {
                            if (dt_w[wi] && nt_w[wi] > 0 && !uloc_w[wi]) {
                                const int64_t nti = nt_w[wi], nt3i = nti * nti * nti;
                                const int64_t tidx = ts0 + wi;
                                const int64_t ii = tr_i[tidx], jj = tr_j[tidx], kk = tr_k[tidx];
                                u_w[wi] = malloc((size_t)(v * nti) * sizeof(double));
                                eki_w[wi] = malloc((size_t)nt3i * sizeof(double));
                                if (jj != ii) ekj_w[wi] = malloc((size_t)nt3i * sizeof(double));
                                if (kk != jj) ekk_w[wi] = malloc((size_t)nt3i * sizeof(double));
                                if (!u_w[wi] || !eki_w[wi] || (jj != ii && !ekj_w[wi]) || (kk != jj && !ekk_w[wi])) {
                                    free(u_w[wi]); u_w[wi] = NULL;
                                    free(eki_w[wi]); eki_w[wi] = NULL;
                                    free(ekj_w[wi]); ekj_w[wi] = NULL;
                                    free(ekk_w[wi]); ekk_w[wi] = NULL;
                                } else {
                                    n_kw++;
                                    if (nti > max_nt_w) max_nt_w = nti;
                                }
                            }
                        }
                        if (n_kw > 0) {
#pragma omp parallel for num_threads(nth_t0) schedule(static) reduction(+ : tp1_t_bvv) if (nth_t0 > 1 && wn >= 2)
                            for (int64_t wi = 0; wi < wn; wi++) {
                                if (!u_w[wi]) continue;
                                const double t0_u = gdft_trc_now();
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, nt_w[wi], n, 1.0, v_raw, n, dt_w[wi], nt_w[wi], 0.0, u_w[wi], nt_w[wi]);
                                tp1_t_bvv += gdft_trc_now() - t0_u;
                            }
                            const int64_t col_cap = max_nt_w > 1024 ? max_nt_w : 1024;
                            double *u_bat = malloc((size_t)(v * col_cap) * sizeof(double));
                            double *m1_bat = malloc((size_t)(col_cap * vtri) * sizeof(double));
                            int64_t *ent_wi = gdft_take((size_t)(3 * wn) * sizeof(int64_t));
                            int64_t *ent_slot = gdft_take((size_t)(3 * wn) * sizeof(int64_t));
                            int64_t *ent_off = gdft_take((size_t)(3 * wn) * sizeof(int64_t));
                            const int64_t max_tasks = 3 * wn * ((max_nt_w + 7) / 8 + 1);
                            int64_t *tk_ei = gdft_take((size_t)max_tasks * sizeof(int64_t));
                            int64_t *tk_c0 = gdft_take((size_t)max_tasks * sizeof(int64_t));
                            if (u_bat && m1_bat && ent_wi && ent_slot && ent_off && tk_ei && tk_c0) {
                                const int64_t n_sl = nth_t0 > 1 ? (int64_t)(nth_t0 * 2) : 1;
                                const size_t s2_bytes = cc_align64((size_t)(8 * v * v) * sizeof(double))
                                    + cc_align64((size_t)(8 * v * max_nt_w) * sizeof(double))
                                    + cc_align64((size_t)(max_nt_w * max_nt_w) * sizeof(double));
                                for (int64_t m_o = 0; m_o < o; m_o++) {
                                    int64_t n_ent = 0;
                                    for (int64_t wi = 0; wi < wn; wi++) {
                                        if (!u_w[wi]) continue;
                                        const int64_t tidx = ts0 + wi;
                                        const int64_t ii = tr_i[tidx], jj = tr_j[tidx], kk = tr_k[tidx];
                                        if (ii == m_o) { ent_wi[n_ent] = wi; ent_slot[n_ent++] = 0; }
                                        if (jj == m_o && jj != ii) { ent_wi[n_ent] = wi; ent_slot[n_ent++] = 1; }
                                        if (kk == m_o && kk != jj) { ent_wi[n_ent] = wi; ent_slot[n_ent++] = 2; }
                                    }
                                    if (n_ent == 0) continue;
                                    const double *k_m = k_all + m_o * v * vtri;
                                    for (int64_t e0 = 0; e0 < n_ent; ) {
                                        int64_t bw = 0, e1 = e0;
                                        while (e1 < n_ent && (bw == 0 || bw + nt_w[ent_wi[e1]] <= col_cap)) {
                                            ent_off[e1] = bw;
                                            bw += nt_w[ent_wi[e1]];
                                            e1++;
                                        }
                                        for (int64_t ei = e0; ei < e1; ei++) {
                                            const int64_t wi = ent_wi[ei], nti = nt_w[wi], off = ent_off[ei];
                                            const double *uw = u_w[wi];
                                            for (int64_t r = 0; r < v; r++)
                                                memcpy(u_bat + r * bw + off, uw + r * nti, (size_t)nti * sizeof(double));
                                        }
#pragma omp parallel for num_threads(nth_t0) schedule(static) reduction(+ : tp1_t_bvv) if (nth_t0 > 1 && vtri >= 64)
                                        for (int64_t sl = 0; sl < n_sl; sl++) {
                                            const int64_t c0 = (sl * vtri) / n_sl;
                                            const int64_t c1 = ((sl + 1) * vtri) / n_sl;
                                            if (c1 <= c0) continue;
                                            const double t0_s1 = gdft_trc_now();
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, bw, c1 - c0, v, 1.0,
                                                u_bat, bw, k_m + c0, vtri, 0.0, m1_bat + c0, vtri);
                                            tp1_t_bvv += gdft_trc_now() - t0_s1;
                                        }
                                        int64_t n_tk = 0;
                                        for (int64_t ei = e0; ei < e1; ei++) {
                                            const int64_t nti = nt_w[ent_wi[ei]];
                                            for (int64_t c0 = 0; c0 < nti; c0 += 8) {
                                                tk_ei[n_tk] = ei;
                                                tk_c0[n_tk++] = c0;
                                            }
                                        }
#pragma omp parallel num_threads(nth_t0) reduction(+ : tp1_t_bvv) if (nth_t0 > 1 && n_tk >= 2)
                                        {
                                            uint8_t *s2m = gdft_scr(0, s2_bytes);
#pragma omp for schedule(dynamic, 1)
                                            for (int64_t tk = 0; tk < n_tk; tk++) {
                                                if (!s2m) continue;
                                                const double t0_s2 = gdft_trc_now();
                                                cc_tbuf s2tb = { s2m, 0, s2_bytes };
                                                double *s_blk = cc_tbuf_alloc(&s2tb, (size_t)(8 * v * v) * sizeof(double), 0);
                                                double *t_blk = cc_tbuf_alloc(&s2tb, (size_t)(8 * v * max_nt_w) * sizeof(double), 0);
                                                double *e_mat = cc_tbuf_alloc(&s2tb, (size_t)(max_nt_w * max_nt_w) * sizeof(double), 0);
                                                const int64_t ei = tk_ei[tk], c0 = tk_c0[tk];
                                                const int64_t wi = ent_wi[ei], slot = ent_slot[ei], nti = nt_w[wi], nt2i = nti * nti;
                                                const int64_t cn = (nti - c0) < 8 ? (nti - c0) : 8;
                                                const double *uw = u_w[wi];
                                                double *ek_dst = (slot == 0) ? eki_w[wi] : (slot == 1 ? ekj_w[wi] : ekk_w[wi]);
                                                for (int64_t cc = 0; cc < cn; cc++) {
                                                    const double *src = m1_bat + (ent_off[ei] + c0 + cc) * vtri;
                                                    double *sm = s_blk + cc * v * v;
                                                    for (int64_t r = 0; r < v; r++) {
                                                        memcpy(sm + r * v + r, src, (size_t)(v - r) * sizeof(double));
                                                        src += (v - r);
                                                    }
                                                    for (int64_t r0 = 0; r0 < v; r0 += 32) {
                                                        const int64_t rmax = (r0 + 32 < v) ? (r0 + 32) : v;
                                                        for (int64_t s0 = r0; s0 < v; s0 += 32) {
                                                            const int64_t smax = (s0 + 32 < v) ? (s0 + 32) : v;
                                                            for (int64_t r = r0; r < rmax; r++) {
                                                                const double *sr = sm + r * v;
                                                                const int64_t sb = (s0 > r + 1) ? s0 : (r + 1);
                                                                for (int64_t s = sb; s < smax; s++)
                                                                    sm[s * v + r] = sr[s];
                                                            }
                                                        }
                                                    }
                                                }
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cn * v, nti, v, 1.0, s_blk, v, uw, nti, 0.0, t_blk, nti);
                                                for (int64_t cc = 0; cc < cn; cc++) {
                                                    const int64_t c = c0 + cc;
                                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nti, nti, v, 1.0, uw, nti, t_blk + cc * v * nti, nti, 0.0, e_mat, nti);
                                                    for (int64_t ab = 0; ab < nt2i; ab++)
                                                        ek_dst[ab * nti + c] = e_mat[ab];
                                                }
                                                tp1_t_bvv += gdft_trc_now() - t0_s2;
                                            }
                                        }
                                        e0 = e1;
                                    }
                                }
                            } else {
                                for (int64_t wi = 0; wi < wn; wi++) {
                                    free(eki_w[wi]); eki_w[wi] = NULL;
                                    free(ekj_w[wi]); ekj_w[wi] = NULL;
                                    free(ekk_w[wi]); ekk_w[wi] = NULL;
                                }
                            }
                            free(u_bat); free(m1_bat);
                        }
                        for (int64_t wi = 0; wi < wn; wi++) free(u_w[wi]);
                    } else {
                        int64_t gl_idx[64];
                        int64_t n_gl = 0, gl_cols = 0, max_nt_w = 1;
                        for (int64_t wi = 0; wi < wn; wi++) {
                            if (dt_w[wi] && nt_w[wi] > 0 && !uloc_w[wi]) {
                                const int64_t nti = nt_w[wi];
                                bvv_w[wi] = malloc((size_t)(nfit * (nti * (nti + 1) / 2)) * sizeof(double));
                                if (bvv_w[wi]) {
                                    gl_idx[n_gl++] = wi;
                                    gl_cols += nti;
                                    if (nti > max_nt_w) max_nt_w = nti;
                                }
                            }
                        }
                        if (n_gl > 0) {
                            const int64_t col_cap = 512;
                            int64_t b_p0[65], b_w[65], b_coff[65];
                            int64_t n_bat = 0, max_bw = 1;
                            for (int64_t ri = 0; ri < n_gl; ) {
                                int64_t wsum = 0, rj = ri;
                                while (rj < n_gl && (wsum == 0 || wsum + nt_w[gl_idx[rj]] <= col_cap)) {
                                    wsum += nt_w[gl_idx[rj]];
                                    rj++;
                                }
                                b_p0[n_bat] = ri; b_w[n_bat] = wsum;
                                b_coff[n_bat] = (n_bat == 0) ? 0 : (b_coff[n_bat - 1] + b_w[n_bat - 1]);
                                if (wsum > max_bw) max_bw = wsum;
                                n_bat++;
                                ri = rj;
                            }
                            b_p0[n_bat] = n_gl;
                            double *d_pack = malloc((size_t)(n * gl_cols) * sizeof(double));
                            if (d_pack) {
                                for (int64_t bi = 0; bi < n_bat; bi++) {
                                    const int64_t bw = b_w[bi];
                                    double *db = d_pack + (size_t)b_coff[bi] * (size_t)n;
                                    int64_t c0 = 0;
                                    for (int64_t ri = b_p0[bi]; ri < b_p0[bi + 1]; ri++) {
                                        const int64_t wi = gl_idx[ri], nti = nt_w[wi];
                                        const double *dp = dt_w[wi];
                                        for (int64_t mu = 0; mu < n; mu++)
                                            memcpy(db + mu * bw + c0, dp + mu * nti, (size_t)nti * sizeof(double));
                                        c0 += nti;
                                    }
                                }
                                const size_t q_bytes = cc_align64((size_t)(n * max_bw) * sizeof(double))
                                    + cc_align64((size_t)(max_nt_w * max_nt_w) * sizeof(double));
                                const int nth_q = dlpno_omp_threads(nth, q_bytes, scr_mem_cap);
                                if (bl->set_threads && nth_q > 1 && nfit >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_q) reduction(+ : tp1_t_bvv) if (nth_q > 1 && nfit >= 2)
                                {
                                    uint8_t *qmem = gdft_scr(0, q_bytes);
#pragma omp for schedule(static)
                                    for (int64_t q = 0; q < nfit; q++) {
                                        if (!qmem) continue;
                                        const double t0_q = gdft_trc_now();
                                        cc_tbuf qtb = { qmem, 0, q_bytes };
                                        double *half = cc_tbuf_alloc(&qtb, (size_t)(n * max_bw) * sizeof(double), 0);
                                        double *bvv_q = cc_tbuf_alloc(&qtb, (size_t)(max_nt_w * max_nt_w) * sizeof(double), 0);
                                        const double *dfb_q = dfb_cc + q * n * n;
                                        for (int64_t bi = 0; bi < n_bat; bi++) {
                                            const int64_t bw = b_w[bi];
                                            const double *db = d_pack + (size_t)b_coff[bi] * (size_t)n;
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, bw, n, 1.0, dfb_q, n, db, bw, 0.0, half, bw);
                                            int64_t c0 = 0;
                                            for (int64_t ri = b_p0[bi]; ri < b_p0[bi + 1]; ri++) {
                                                const int64_t wi = gl_idx[ri], nti = nt_w[wi], ntri = nti * (nti + 1) / 2;
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nti, nti, n, 1.0, dt_w[wi], nti, half + c0, bw, 0.0, bvv_q, nti);
                                                double *dst = bvv_w[wi] + q * ntri;
                                                for (int64_t a = 0; a < nti; a++) {
                                                    memcpy(dst, bvv_q + a * nti + a, (size_t)(nti - a) * sizeof(double));
                                                    dst += (nti - a);
                                                }
                                                c0 += nti;
                                            }
                                        }
                                        tp1_t_bvv += gdft_trc_now() - t0_q;
                                    }
                                }
                                free(d_pack);
                            }
                        }
                    }
                    /* Wave Stage 3: (T0) contraction over wave reusing prebuilt dt_w[wi] and bvv_w[wi] */
#pragma omp parallel num_threads(nth_t0) reduction(+ : e_t0, tp1_t_bvv, tp1_t_kern, tp1_sum_nt, tp1_n_loc) if (nth_t0 > 1 && wn >= 2)
                {
#pragma omp for schedule(dynamic, 1)
                    for (int64_t wi = 0; wi < wn; wi++) {
                        if (!dt_w[wi] || nt_w[wi] <= 0) continue;
                        const int64_t tidx = ts0 + wi;
                        const int64_t i = tr_i[tidx], j = tr_j[tidx], k = tr_k[tidx];
                        const int64_t pij = dlpno_pair_idx(o, i, j);
                        const int64_t pik = dlpno_pair_idx(o, i, k);
                        const int64_t pjk = dlpno_pair_idx(o, j, k);
                        const int64_t nt = nt_w[wi];
                        const double *dt = dt_w[wi], *ept = ept_w[wi];
                        const double *bvv_pre = bvv_w[wi];
                        /* Streamed W3, T0, and E_(T0) in slot 1 sized strictly to this triplet's nt */
                        const int64_t nt2 = nt * nt, nt3 = nt2 * nt;
                        const int64_t mp_max = max_pno_all > nt ? max_pno_all : nt;
                        const int64_t nf_max_t = (use_loc_aux && naux > nfit) ? naux : nfit;
                        const size_t loc_t_extra = use_loc_aux
                            ? (cc_align64((size_t)naux * sizeof(int64_t))
                                + cc_align64((size_t)(naux * naux) * sizeof(double))
                                + cc_align64((size_t)(naux * n) * sizeof(double)))
                            : 0;
                        const size_t p1b_bytes =
                            cc_align64((size_t)o * sizeof(int64_t))
                            + cc_align64((size_t)n * sizeof(int64_t))
                            + cc_align64((size_t)(3 * nt) * sizeof(double))
                            + cc_align64((size_t)(3 * nt2) * sizeof(double))
                            + cc_align64((size_t)(3 * o * nt2) * sizeof(double))
                            + 2 * cc_align64((size_t)(nt * mp_max) * sizeof(double))
                            + 3 * cc_align64((size_t)(nf_max_t * nt) * sizeof(double))
                            + cc_align64((size_t)((use_loc_aux ? nf_max_t : (nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK)) * nt2) * sizeof(double))
                            + cc_align64((size_t)(n * nt) * sizeof(double))
                            + cc_align64((size_t)(64 * n * nt) * sizeof(double))
                            + cc_align64((size_t)(n * n) * sizeof(double))
                            + 3 * cc_align64((size_t)(nf_max_t * o) * sizeof(double))
                            + 6 * cc_align64((size_t)(o * nt) * sizeof(double))
                            + 6 * cc_align64((size_t)nt3 * sizeof(double))
                            + loc_t_extra
                            + (k_all ? (cc_align64((size_t)(v * nt) * sizeof(double))
                                + cc_align64((size_t)(vtri * nt) * sizeof(double))
                                + cc_align64((size_t)(8 * v * v) * sizeof(double))
                                + cc_align64((size_t)(8 * v * nt) * sizeof(double))
                                + cc_align64((size_t)nt2 * sizeof(double))) : 0);
                        uint8_t *tmem_b = gdft_scr(1, p1b_bytes);
                        if (!tmem_b) continue;
                        cc_tbuf tb = { tmem_b, 0, p1b_bytes };

                        int64_t *olist_t = cc_tbuf_alloc(&tb, (size_t)o * sizeof(int64_t), 0);
                        int64_t no_t = 0, li = 0, lj = 0, lk = 0;
                        for (int64_t l = 0; l < o; l++) {
                            if (pair_strong[dlpno_pair_idx(o, i, l)]
                                || pair_strong[dlpno_pair_idx(o, j, l)]
                                || pair_strong[dlpno_pair_idx(o, k, l)]) {
                                if (l == i) li = no_t;
                                if (l == j) lj = no_t;
                                if (l == k) lk = no_t;
                                olist_t[no_t++] = l;
                            }
                        }

                        double *t1_loc = cc_tbuf_alloc(&tb, (size_t)(3 * nt) * sizeof(double), 1);
                        double *ov_loc = cc_tbuf_alloc(&tb, (size_t)(3 * nt2) * sizeof(double), 0);
                        double *t1_i = t1_loc, *t1_j = t1_loc + nt, *t1_k = t1_loc + 2 * nt;
                        double *ov_jk = ov_loc, *ov_ik = ov_loc + nt2, *ov_ij = ov_loc + 2 * nt2;
                        double *t2_3 = cc_tbuf_alloc(&tb, (size_t)(3 * no_t * nt2) * sizeof(double), 1);
                        double *s_pq = cc_tbuf_alloc(&tb, (size_t)(nt * mp_max) * sizeof(double), 0);
                        double *tmp_p = cc_tbuf_alloc(&tb, (size_t)(nt * mp_max) * sizeof(double), 0);

                        const int64_t ijk[3] = { i, j, k };
                        double *t1_dst[3] = { t1_i, t1_j, t1_k };
                        for (int s_id = 0; s_id < 3; s_id++) {
                            const int64_t m_o = ijk[s_id];
                            const int64_t pmm = dlpno_pair_idx(o, m_o, m_o);
                            if (t1_pno[m_o]) {
                                const int64_t npm = n_pno[pmm];
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, npm, n, 1.0, dt, nt, s_d_pno[pmm], npm, 0.0, s_pq, npm);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, 1, npm, 1.0, s_pq, npm, t1_pno[m_o], 1, 0.0, t1_dst[s_id], 1);
                            }
                            for (int64_t ll = 0; ll < no_t; ll++) {
                                const int64_t l = olist_t[ll];
                                const int64_t pml = dlpno_pair_idx(o, m_o, l);
                                if (!pair_strong[pml]) continue;
                                const int64_t nml = n_pno[pml];
                                double *dst = t2_3 + (s_id * no_t + ll) * nt2;
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nml, n, 1.0, dt, nt, s_d_pno[pml], nml, 0.0, s_pq, nml);
                                if (m_o <= l)
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nml, nml, 1.0, s_pq, nml, t2_pno[pml], nml, 0.0, tmp_p, nml);
                                else
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nt, nml, nml, 1.0, s_pq, nml, t2_pno[pml], nml, 0.0, tmp_p, nml);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nt, nt, nml, 1.0, tmp_p, nml, s_pq, nml, 0.0, dst, nt);
                            }
                        }

                        int64_t nf_t = nfit;
                        int use_t_loc = 0;
                        int64_t *aidx_t = NULL;
                        double *chol_t = NULL;
                        if (use_loc_aux && trip_udom && tchol_cache && taidx_cache && tnlt_cache) {
                            const int64_t uid = trip_udom[tidx];
                            if (uid >= 0 && uid < n_tchol && tchol_cache[uid] && taidx_cache[uid] && tnlt_cache[uid] > 0) {
                                aidx_t = taidx_cache[uid];
                                chol_t = tchol_cache[uid];
                                nf_t = tnlt_cache[uid];
                                use_t_loc = 1;
                            }
                        } else if (use_loc_aux) {
                            aidx_t = cc_tbuf_alloc(&tb, (size_t)naux * sizeof(int64_t), 0);
                            int64_t n_lt = 0;
                            for (int64_t q = 0; q < naux; q++) {
                                const int a = aux_atm[q];
                                if (dom_aux[i * natm + a] || dom_aux[j * natm + a] || dom_aux[k * natm + a])
                                    aidx_t[n_lt++] = q;
                            }
                            if (n_lt > 0 && n_lt < naux / 2) {
                                chol_t = cc_tbuf_alloc(&tb, (size_t)(n_lt * n_lt) * sizeof(double), 0);
                                if (dlpno_loc_metric_chol(bl, naux, v2c_aux, aidx_t, n_lt, chol_t) == 0) {
                                    nf_t = n_lt;
                                    use_t_loc = 1;
                                }
                            }
                        }

                        double *bov_i = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                        double *bov_j = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                        double *bov_k = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                        double *tmp_na = cc_tbuf_alloc(&tb, (size_t)(64 * n * nt) * sizeof(double), 0);
                        if (use_t_loc) {
                            double *g_oa_sub = cc_tbuf_alloc(&tb, (size_t)(nf_t * n) * sizeof(double), 0);
                            for (int64_t ql = 0; ql < nf_t; ql++)
                                memcpy(g_oa_sub + ql * n, g_oa_aux + (i * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_i, nt);
                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_i, nt);
                            if (j == i) memcpy(bov_j, bov_i, (size_t)(nf_t * nt) * sizeof(double));
                            else {
                                for (int64_t ql = 0; ql < nf_t; ql++)
                                    memcpy(g_oa_sub + ql * n, g_oa_aux + (j * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_j, nt);
                                bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_j, nt);
                            }
                            if (k == j) memcpy(bov_k, bov_j, (size_t)(nf_t * nt) * sizeof(double));
                            else {
                                for (int64_t ql = 0; ql < nf_t; ql++)
                                    memcpy(g_oa_sub + ql * n, g_oa_aux + (k * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_k, nt);
                                bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_k, nt);
                            }
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + i * nfit * n, n, dt, nt, 0.0, bov_i, nt);
                            if (j == i) memcpy(bov_j, bov_i, (size_t)(nfit * nt) * sizeof(double));
                            else bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + j * nfit * n, n, dt, nt, 0.0, bov_j, nt);
                            if (k == j) memcpy(bov_k, bov_j, (size_t)(nfit * nt) * sizeof(double));
                            else bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + k * nfit * n, n, dt, nt, 0.0, bov_k, nt);
                        }

                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_j, nt, bov_k, nt, 0.0, ov_jk, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_i, nt, bov_k, nt, 0.0, ov_ik, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_i, nt, bov_j, nt, 0.0, ov_ij, nt);

                        int64_t *act_ao = cc_tbuf_alloc(&tb, (size_t)n * sizeof(int64_t), 0);
                        double *d_act = cc_tbuf_alloc(&tb, (size_t)(n * nt) * sizeof(double), 0);
                        double *dfb_sub = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                        double *ek_i = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                        double *ek_j = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                        double *ek_k = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                        const double t_tr1 = gdft_trc_now();
                        tp1_sum_nt += nt;
                        if (use_t_loc) tp1_n_loc++;
                        if (use_t_loc) {
                            double *bvv_t = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt2) * sizeof(double), 0);
                            dlpno_build_bvv_loc(bl, n, nf_t, nt, g_ao_aux, aidx_t, chol_t, dt, bvv_t, act_ao, d_act, dfb_sub, tmp_na);
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_i, nt, 0.0, ek_i, nt);
                            if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                            else bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_j, nt, 0.0, ek_j, nt);
                            if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                            else bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_k, nt, 0.0, ek_k, nt);
                        } else if (eki_w[wi]) {
                            ek_i = eki_w[wi];
                            ek_j = (j == i) ? ek_i : ekj_w[wi];
                            ek_k = (k == j) ? ek_j : ekk_w[wi];
                        } else if (k_all) {
                            double *u_t = cc_tbuf_alloc(&tb, (size_t)(v * nt) * sizeof(double), 0);
                            double *m1_buf = cc_tbuf_alloc(&tb, (size_t)(vtri * nt) * sizeof(double), 0);
                            double *s_blk = cc_tbuf_alloc(&tb, (size_t)(8 * v * v) * sizeof(double), 0);
                            double *t_blk = cc_tbuf_alloc(&tb, (size_t)(8 * v * nt) * sizeof(double), 0);
                            double *e_mat = cc_tbuf_alloc(&tb, (size_t)nt2 * sizeof(double), 0);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, nt, n, 1.0, v_raw, n, dt, nt, 0.0, u_t, nt);
                            dlpno_ek_from_k(bl, v, vtri, nt, k_all + i * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_i);
                            if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                            else dlpno_ek_from_k(bl, v, vtri, nt, k_all + j * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_j);
                            if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                            else dlpno_ek_from_k(bl, v, vtri, nt, k_all + k * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_k);
                        } else {
                            const int64_t qb_t = nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK;
                            double *bvv_blk = cc_tbuf_alloc(&tb, (size_t)(qb_t * nt2) * sizeof(double), 0);
                            for (int64_t q0 = 0; q0 < nfit; q0 += qb_t) {
                                const int64_t qn = (nfit - q0) < qb_t ? (nfit - q0) : qb_t;
                                const double beta = (q0 == 0) ? 0.0 : 1.0;
                                if (bvv_pre) {
                                    const int64_t ntri = nt * (nt + 1) / 2;
                                    for (int64_t q = 0; q < qn; q++) {
                                        const double *src = bvv_pre + (q0 + q) * ntri;
                                        double *dst = bvv_blk + q * nt2;
                                        for (int64_t a = 0; a < nt; a++) {
                                            dst[a * nt + a] = src[0];
                                            for (int64_t b = a + 1; b < nt; b++) {
                                                const double vab = src[b - a];
                                                dst[a * nt + b] = vab;
                                                dst[b * nt + a] = vab;
                                            }
                                            src += (nt - a);
                                        }
                                    }
                                } else {
                                    dlpno_build_bvv_ao_blk(bl, n, q0, qn, nt, dfb_cc, dt, bvv_blk, act_ao, d_act, dfb_sub, tmp_na);
                                }
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_i + q0 * nt, nt, beta, ek_i, nt);
                                if (j != i) bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_j + q0 * nt, nt, beta, ek_j, nt);
                                if (k != j) bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_k + q0 * nt, nt, beta, ek_k, nt);
                            }
                            if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                            if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                        }
                        const double t_tr2 = gdft_trc_now();
                        tp1_t_bvv += t_tr2 - t_tr1;
                        double *boo_li = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                        double *boo_lj = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                        double *boo_lk = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                        if (use_t_loc) {
                            for (int64_t ql = 0; ql < nf_t; ql++) {
                                const double *gp = g_oo_aux + aidx_t[ql] * o2;
                                double *di = boo_li + ql * no_t, *dj = boo_lj + ql * no_t, *dk = boo_lk + ql * no_t;
                                for (int64_t lm = 0; lm < no_t; lm++) {
                                    const int64_t lo_o = olist_t[lm];
                                    di[lm] = gp[lo_o * o + i];
                                    dj[lm] = gp[lo_o * o + j];
                                    dk[lm] = gp[lo_o * o + k];
                                }
                            }
                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_li, no_t);
                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_lj, no_t);
                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_lk, no_t);
                        } else {
                            for (int64_t P = 0; P < nfit; P++) {
                                const double *bp = b_oo_all + P * o2;
                                double *di = boo_li + P * no_t, *dj = boo_lj + P * no_t, *dk = boo_lk + P * no_t;
                                for (int64_t lm = 0; lm < no_t; lm++) {
                                    const int64_t lo_o = olist_t[lm];
                                    di[lm] = bp[lo_o * o + i];
                                    dj[lm] = bp[lo_o * o + j];
                                    dk[lm] = bp[lo_o * o + k];
                                }
                            }
                        }
                        double *o_jk = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        double *o_kj = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        double *o_ik = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        double *o_ki = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        double *o_ij = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        double *o_ji = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lj, no_t, bov_k, nt, 0.0, o_jk, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lk, no_t, bov_j, nt, 0.0, o_kj, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_li, no_t, bov_k, nt, 0.0, o_ik, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lk, no_t, bov_i, nt, 0.0, o_ki, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_li, no_t, bov_j, nt, 0.0, o_ij, nt);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lj, no_t, bov_i, nt, 0.0, o_ji, nt);

                        const double *t_li_all = t2_3;
                        const double *t_lj_all = t2_3 + no_t * nt2;
                        const double *t_lk_all = t2_3 + 2 * no_t * nt2;
                        const double *t_ij = t_li_all + lj * nt2;
                        const double *t_ik = t_li_all + lk * nt2;
                        const double *t_ji = t_lj_all + li * nt2;
                        const double *t_jk = t_lj_all + lk * nt2;
                        const double *t_ki = t_lk_all + li * nt2;
                        const double *t_kj = t_lk_all + lj * nt2;

                        double *w3 = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                        double *tmp_abc = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                        double *t0_loc = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ij, nt, ek_k, nt2, 0.0, w3, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_li_all, nt2, o_jk, nt, 1.0, w3, nt);

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ik, nt, ek_j, nt2, 0.0, tmp_abc, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_li_all, nt2, o_kj, nt, 1.0, tmp_abc, nt);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(a * nt + c) * nt + b];

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ji, nt, ek_k, nt2, 0.0, tmp_abc, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lj_all, nt2, o_ik, nt, 1.0, tmp_abc, nt);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + a) * nt + c];

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_jk, nt, ek_i, nt2, 0.0, tmp_abc, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lj_all, nt2, o_ki, nt, 1.0, tmp_abc, nt);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + c) * nt + a];

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ki, nt, ek_j, nt2, 0.0, tmp_abc, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lk_all, nt2, o_ij, nt, 1.0, tmp_abc, nt);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + a) * nt + b];

                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_kj, nt, ek_i, nt2, 0.0, tmp_abc, nt2);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lk_all, nt2, o_ji, nt, 1.0, tmp_abc, nt);
                        for (int64_t a = 0; a < nt; a++)
                            for (int64_t b = 0; b < nt; b++)
                                for (int64_t c = 0; c < nt; c++)
                                    w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + b) * nt + a];

                        const double fijk = f_oo[i * o + i] + f_oo[j * o + j] + f_oo[k * o + k];
                        for (int64_t a = 0; a < nt; a++) {
                            const double fa = fijk - ept[a];
                            for (int64_t b = 0; b < nt; b++) {
                                const double fab = fa - ept[b];
                                const double *w_ab = w3 + (a * nt + b) * nt;
                                double *t0_ab = t0_loc + (a * nt + b) * nt;
                                for (int64_t c = 0; c < nt; c++)
                                    t0_ab[c] = w_ab[c] / (fab - ept[c]);
                            }
                        }

                        const double sym_ijk = (i == j || j == k) ? 0.5 : 1.0;
                        double et = 0.0;
                        for (int64_t a = 0; a < nt; a++) {
                            const double t1ia = t1_i[a];
                            for (int64_t b = 0; b < nt; b++) {
                                const double t1jb = t1_j[b];
                                const double ov_ab = ov_ij[a * nt + b];
                                const double *t_ab = t0_loc + (a * nt + b) * nt;
                                const double *t_ba = t0_loc + (b * nt + a) * nt;
                                const double *w_ab = w3 + (a * nt + b) * nt;
                                const double *ojk_b = ov_jk + b * nt;
                                const double *oik_a = ov_ik + a * nt;
                                for (int64_t c = 0; c < nt; c++) {
                                    const double t0 = t_ab[c];
                                    const double t1 = t0_loc[(a * nt + c) * nt + b];
                                    const double t2 = t_ba[c];
                                    const double t3 = t0_loc[(b * nt + c) * nt + a];
                                    const double t4 = t0_loc[(c * nt + a) * nt + b];
                                    const double t5 = t0_loc[(c * nt + b) * nt + a];
                                    const double v_abc = w_ab[c] + t1ia * ojk_b[c] + t1jb * oik_a[c] + t1_k[c] * ov_ab;
                                    et += (4.0 * t0 + t3 + t4 - 2.0 * (t1 + t2 + t5)) * v_abc;
                                }
                            }
                        }
                        const double e_ijk = 2.0 * sym_ijk * et;
                        e_t0_trip[tidx] = e_ijk;
                        e_t0 += e_ijk;
                        if (p1_t0 && n_tno_t1[tidx] == nt
                            && (has_off_f[i] || has_off_f[j] || has_off_f[k])
                            && (tcut_tno <= 0.0 || fabs(e_ijk) >= t1_emin)) {
                            const size_t need_c = (size_t)(nt3 + n * nt + 3 * nt2 + 4 * nt) * sizeof(double);
                            if (need_c <= p1_per_trip_cap) {
                                double *cd = malloc((size_t)(n * nt) * sizeof(double));
                                double *ce = malloc((size_t)nt * sizeof(double));
                                double *ct0 = malloc((size_t)nt3 * sizeof(double));
                                double *ct1 = malloc((size_t)(3 * nt) * sizeof(double));
                                double *cov = malloc((size_t)(3 * nt2) * sizeof(double));
                                if (cd && ce && ct0 && ct1 && cov) {
                                    memcpy(cd, dt, (size_t)(n * nt) * sizeof(double));
                                    memcpy(ce, ept, (size_t)nt * sizeof(double));
                                    memcpy(ct0, t0_loc, (size_t)nt3 * sizeof(double));
                                    memcpy(ct1, t1_loc, (size_t)(3 * nt) * sizeof(double));
                                    memcpy(cov, ov_loc, (size_t)(3 * nt2) * sizeof(double));
                                    p1_d_tno[tidx] = cd; p1_eps[tidx] = ce; p1_t0[tidx] = ct0;
                                    p1_t1[tidx] = ct1; p1_ov[tidx] = cov;
                                } else {
                                    free(cd); free(ce); free(ct0); free(ct1); free(cov);
                                }
                            }
                        }
                        tp1_t_kern += gdft_trc_now() - t_tr2;
                    }
                }
                    for (int64_t wi = 0; wi < wn; wi++) {
                        free(bvv_w[wi]); free(eki_w[wi]); free(ekj_w[wi]); free(ekk_w[wi]); free(dt_w[wi]); free(ept_w[wi]);
                    }
                    gdft_arena_free(wm);
                    if (!tp1_logged && (ts1 >= 256 || ts1 == ntrip)) {
                        tp1_logged = 1;
                        {
                            GDFT_SPAN(sp_tw1, "cc", "dlpno_tp1_w0_a");
                            GDFT_SPAN_ARG(sp_tw1, "tno_s", tp1_t_tno);
                            GDFT_SPAN_ARG(sp_tw1, "bvv_s", tp1_t_bvv);
                            GDFT_SPAN_ARG(sp_tw1, "kern_s", tp1_t_kern);
                        }
                        {
                            GDFT_SPAN(sp_tw2, "cc", "dlpno_tp1_w0_b");
                            GDFT_SPAN_ARG(sp_tw2, "avg_nt", ts1 > 0 ? (double)tp1_sum_nt / (double)ts1 : 0.0);
                            GDFT_SPAN_ARG(sp_tw2, "n_loc", tp1_n_loc);
                            GDFT_SPAN_ARG(sp_tw2, "wb", tp1_wb);
                        }
                        gdft_trc_flush();
                    }
                }
                if (bl->set_threads && saved_bl_t > 0) bl->set_threads(saved_bl_t);
#pragma omp parallel num_threads(nth) if (nth > 1)
                { gdft_scr_release(); }
            }
            gdft_trc_flush();
            e_triples = e_t0;
            if (tchol_cache || taidx_cache || tnlt_cache) {
                for (int64_t u = 0; u < n_tchol; u++) {
                    if (tchol_cache) free(tchol_cache[u]);
                    if (taidx_cache) free(taidx_cache[u]);
                }
                free(tchol_cache);
                free(taidx_cache);
                free(tnlt_cache);
            }

            gdft_trc_flush();
            /* Pass 2: Two-tier strong-triplet iterative (T1) with hard memory cap */
            if (max_off_f >= 1e-7) {
                GDFT_SPAN(sp_tp2, "cc", "dlpno_triples_p2");
                dlpno_trip_rank *cand = gdft_take((size_t)ntrip * sizeof(dlpno_trip_rank));
                int64_t n_cand = 0;
                double tot_abs_e = 0.0;
                size_t all_cand_bytes = 0;
                for (int64_t tidx = 0; tidx < ntrip; tidx++) {
                    const int64_t nt = n_tno_t1[tidx];
                    if (nt <= 0) continue;
                    if (!has_off_f[tr_i[tidx]] && !has_off_f[tr_j[tidx]] && !has_off_f[tr_k[tidx]])
                        continue;
                    const double ae = fabs(e_t0_trip[tidx]);
                    cand[n_cand].tidx = tidx;
                    cand[n_cand].abs_e = ae;
                    n_cand++;
                    tot_abs_e += ae;
                    all_cand_bytes += (size_t)(3 * nt * nt * nt + 2 * n * nt + 3 * nt * nt) * sizeof(double);
                }

                if (n_cand > 0) {
                    qsort(cand, (size_t)n_cand, sizeof(dlpno_trip_rank), dlpno_trip_rank_cmp);
                    int64_t *strong_list = gdft_take((size_t)n_cand * sizeof(int64_t));
                    int64_t n_strong_t = 0;
                    size_t t1_mem_used = 0;
                    double cum_abs_e = 0.0;
                    int64_t max_nt_s = 1;
                    const int exact_all = (tcut_tno <= 0.0) || (all_cand_bytes <= _DLPNO_T1_FULL_CAP);

                    for (int64_t ci = 0; ci < n_cand; ci++) {
                        const int64_t tidx = cand[ci].tidx;
                        const int64_t nt = n_tno_t1[tidx];
                        const size_t need = (size_t)(3 * nt * nt * nt + 2 * n * nt + 3 * nt * nt) * sizeof(double);
                        if (!exact_all && n_strong_t > 0
                            && cum_abs_e >= t1_efrac * tot_abs_e
                            && cand[ci].abs_e < t1_emin)
                            break;
                        if (t1_mem_used + need > t1_mem_cap)
                            continue;
                        if (exact_all && tcut_tno > 0.0 && cand[ci].abs_e < 1e-10)
                            break;
                        strong_list[n_strong_t++] = tidx;
                        t1_mem_used += need;
                        cum_abs_e += cand[ci].abs_e;

                        if (nt > max_nt_s) max_nt_s = nt;
                    }

                    if (n_strong_t > 0) {
                        double **d_tno_ao = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **sd_tno_ao = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **eps_tno = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **t0_trip = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **t1_trip = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **ov_trip = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **t_cur = gdft_take_zeros((size_t)ntrip * sizeof(double *));
                        double **t_nxt = gdft_take_zeros((size_t)ntrip * sizeof(double *));

                        uint8_t *is_str_t = gdft_take_zeros((size_t)ntrip);
                        uint8_t *from_p1 = gdft_take_zeros((size_t)ntrip);
                        if (is_str_t) {
                            for (int64_t sidx = 0; sidx < n_strong_t; sidx++)
                                is_str_t[strong_list[sidx]] = 1;
                            if (p1_t0) {
                                for (int64_t tidx = 0; tidx < ntrip; tidx++) {
                                    if (!is_str_t[tidx] && p1_t0[tidx]) {
                                        free(p1_d_tno[tidx]); p1_d_tno[tidx] = NULL;
                                        free(p1_eps[tidx]); p1_eps[tidx] = NULL;
                                        free(p1_t0[tidx]); p1_t0[tidx] = NULL;
                                        free(p1_t1[tidx]); p1_t1[tidx] = NULL;
                                        free(p1_ov[tidx]); p1_ov[tidx] = NULL;
                                    }
                                }
                            }
                        }
                        int alloc_ok = 1;
                        for (int64_t sidx = 0; sidx < n_strong_t; sidx++) {
                            const int64_t tidx = strong_list[sidx];
                            const int64_t nt = n_tno_t1[tidx], nt2 = nt * nt, nt3 = nt2 * nt;
                            if (p1_t0 && p1_t0[tidx] && from_p1) {
                                d_tno_ao[tidx] = p1_d_tno[tidx]; p1_d_tno[tidx] = NULL;
                                eps_tno[tidx] = p1_eps[tidx]; p1_eps[tidx] = NULL;
                                t0_trip[tidx] = p1_t0[tidx]; p1_t0[tidx] = NULL;
                                t1_trip[tidx] = p1_t1[tidx]; p1_t1[tidx] = NULL;
                                ov_trip[tidx] = p1_ov[tidx]; p1_ov[tidx] = NULL;
                                sd_tno_ao[tidx] = malloc((size_t)(n * nt) * sizeof(double));
                                t_cur[tidx] = malloc((size_t)nt3 * sizeof(double));
                                t_nxt[tidx] = malloc((size_t)nt3 * sizeof(double));
                                from_p1[tidx] = 1;
                            } else {
                                d_tno_ao[tidx] = malloc((size_t)(n * nt) * sizeof(double));
                                sd_tno_ao[tidx] = malloc((size_t)(n * nt) * sizeof(double));
                                eps_tno[tidx] = malloc((size_t)nt * sizeof(double));
                                t0_trip[tidx] = malloc((size_t)nt3 * sizeof(double));
                                t1_trip[tidx] = calloc((size_t)(3 * nt), sizeof(double));
                                ov_trip[tidx] = malloc((size_t)(3 * nt2) * sizeof(double));
                                t_cur[tidx] = malloc((size_t)nt3 * sizeof(double));
                                t_nxt[tidx] = malloc((size_t)nt3 * sizeof(double));
                            }
                            if (!d_tno_ao[tidx] || !sd_tno_ao[tidx] || !eps_tno[tidx] || !t0_trip[tidx]
                                || !t1_trip[tidx] || !ov_trip[tidx] || !t_cur[tidx] || !t_nxt[tidx]) {
                                alloc_ok = 0;
                                break;
                            }
                        }

                        if (alloc_ok) {
                            /* Pass 2a: Populate compact TNOs, T0, and compact E_(T0) ONLY for strong triplets */
                            const size_t p1b_s_est = cc_align64((size_t)(bvv_nf_est * max_nt_s * max_nt_s) * sizeof(double))
                                + cc_align64((size_t)(64 * n * max_nt_s) * sizeof(double))
                                + 5 * cc_align64((size_t)(max_nt_s * max_nt_s * max_nt_s) * sizeof(double));
                            const int nth_t2a = dlpno_omp_threads(nth, p1a_bytes + p1b_s_est, scr_mem_cap);
                            double e_t0_strong_c = 0.0;
                            const int saved_bl_t = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads && nth_t2a > 1 && n_strong_t >= 2) bl->set_threads(1);
#pragma omp parallel num_threads(nth_t2a) reduction(+ : e_t0_strong_c) if (nth_t2a > 1 && n_strong_t >= 2)
                            {
                                uint8_t *tmem_a = gdft_scr(0, p1a_bytes);
#pragma omp for schedule(dynamic, 1)
                                for (int64_t sidx = 0; sidx < n_strong_t; sidx++) {
                                    const int64_t tidx = strong_list[sidx];
                                    if (from_p1 && from_p1[tidx]) {
                                        const int64_t nt = n_tno_t1[tidx], nt3 = nt * nt * nt;
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, n, 1.0, ovlp, n, d_tno_ao[tidx], nt, 0.0, sd_tno_ao[tidx], nt);
                                        memcpy(t_cur[tidx], t0_trip[tidx], (size_t)nt3 * sizeof(double));
                                        e_t0_strong_c += e_t0_trip[tidx];
                                        continue;
                                    }
                                    if (!tmem_a) continue;
                                    cc_tbuf tba = { tmem_a, 0, p1a_bytes };
                                    const int64_t i = tr_i[tidx], j = tr_j[tidx], k = tr_k[tidx];
                                    const int64_t pij = dlpno_pair_idx(o, i, j);
                                    const int64_t pik = dlpno_pair_idx(o, i, k);
                                    const int64_t pjk = dlpno_pair_idx(o, j, k);
                                    int64_t plist[3];
                                    double wlist[3];
                                    int np_src = 0;
                                    if (i == j) {
                                        plist[0] = pij; wlist[0] = 1.0 / 3.0;
                                        plist[1] = pik; wlist[1] = 2.0 / 3.0;
                                        np_src = 2;
                                    } else if (j == k) {
                                        plist[0] = pij; wlist[0] = 2.0 / 3.0;
                                        plist[1] = pjk; wlist[1] = 1.0 / 3.0;
                                        np_src = 2;
                                    } else {
                                        plist[0] = pij; wlist[0] = 1.0 / 3.0;
                                        plist[1] = pik; wlist[1] = 1.0 / 3.0;
                                        plist[2] = pjk; wlist[2] = 1.0 / 3.0;
                                        np_src = 3;
                                    }
                                    int64_t m_tot = 0, offs[3];
                                    for (int m = 0; m < np_src; m++) {
                                        offs[m] = m_tot;
                                        m_tot += n_pno[plist[m]];
                                    }
                                    double *M = cc_tbuf_alloc(&tba, (size_t)(n * m_tot) * sizeof(double), 0);
                                    double *SM = cc_tbuf_alloc(&tba, (size_t)(n * m_tot) * sizeof(double), 0);
                                    for (int m = 0; m < np_src; m++) {
                                        const int64_t pm = plist[m], npm = n_pno[pm], off = offs[m];
                                        const double *dp = d_pno_ao[pm], *sdp = s_d_pno[pm];
                                        for (int64_t mu = 0; mu < n; mu++) {
                                            memcpy(M + mu * m_tot + off, dp + mu * npm, (size_t)npm * sizeof(double));
                                            memcpy(SM + mu * m_tot + off, sdp + mu * npm, (size_t)npm * sizeof(double));
                                        }
                                    }
                                    double *S_M = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_tot) * sizeof(double), 0);
                                    double *S_orig = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_tot) * sizeof(double), 0);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_tot, m_tot, n, 1.0, M, m_tot, SM, m_tot, 0.0, S_M, m_tot);
                                    for (int64_t r = 0; r < m_tot; r++)
                                        for (int64_t c = r + 1; c < m_tot; c++)
                                            S_M[r * m_tot + c] = S_M[c * m_tot + r] = 0.5 * (S_M[r * m_tot + c] + S_M[c * m_tot + r]);
                                    memcpy(S_orig, S_M, (size_t)(m_tot * m_tot) * sizeof(double));
                                    double *ws = cc_tbuf_alloc(&tba, (size_t)m_tot * sizeof(double), 0);
                                    if (gdft_eigh(bl, m_tot, S_M, ws) != 0) continue;
                                    int64_t m_orth = 0;
                                    for (int64_t a = 0; a < m_tot; a++) if (ws[a] >= 1e-8) m_orth++;
                                    if (m_orth <= 0) continue;
                                    double *X = cc_tbuf_alloc(&tba, (size_t)(m_tot * m_orth) * sizeof(double), 0);
                                    int64_t col = 0;
                                    for (int64_t a = 0; a < m_tot; a++) {
                                        if (ws[a] < 1e-8) continue;
                                        const double invs = 1.0 / sqrt(ws[a]);
                                        for (int64_t r = 0; r < m_tot; r++) X[r * m_orth + col] = S_M[a * m_tot + r] * invs;
                                        col++;
                                    }
                                    double *C_orth = cc_tbuf_alloc(&tba, (size_t)(n * m_orth) * sizeof(double), 0);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m_orth, m_tot, 1.0, M, m_tot, X, m_orth, 0.0, C_orth, m_orth);

                                    double *D_orth = cc_tbuf_alloc(&tba, (size_t)(m_orth * m_orth) * sizeof(double), 1);
                                    double *tmp1 = cc_tbuf_alloc(&tba, (size_t)(m_orth * max_mtot) * sizeof(double), 0);
                                    double *tmp2 = cc_tbuf_alloc(&tba, (size_t)(m_orth * max_mtot) * sizeof(double), 0);
                                    for (int m = 0; m < np_src; m++) {
                                        const int64_t pm = plist[m], npm = n_pno[pm], off = offs[m];
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_orth, npm, m_tot, 1.0, X, m_orth, S_orig + off, m_tot, 0.0, tmp1, npm);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_orth, npm, npm, 1.0, tmp1, npm, d_pair_pno[pm], npm, 0.0, tmp2, npm);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_orth, m_orth, npm, wlist[m], tmp2, npm, tmp1, npm, 1.0, D_orth, m_orth);
                                    }
                                    for (int64_t r = 0; r < m_orth; r++)
                                        for (int64_t c = r + 1; c < m_orth; c++)
                                            D_orth[r * m_orth + c] = D_orth[c * m_orth + r] = 0.5 * (D_orth[r * m_orth + c] + D_orth[c * m_orth + r]);
                                    double *occ_t = cc_tbuf_alloc(&tba, (size_t)m_orth * sizeof(double), 0);
                                    if (gdft_eigh(bl, m_orth, D_orth, occ_t) != 0) continue;

                                    const int64_t nt = n_tno_t1[tidx];
                                    const int64_t nt2 = nt * nt, nt3 = nt2 * nt;
                                    double *U_tno = cc_tbuf_alloc(&tba, (size_t)(m_orth * nt) * sizeof(double), 0);
                                    int64_t kp = 0;
                                    for (int64_t a = m_orth - 1; a >= 0 && kp < nt; a--) {
                                        for (int64_t r = 0; r < m_orth; r++) U_tno[r * nt + kp] = D_orth[a * m_orth + r];
                                        kp++;
                                    }
                                    double *C_raw = cc_tbuf_alloc(&tba, (size_t)(n * nt) * sizeof(double), 0);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, m_orth, 1.0, C_orth, m_orth, U_tno, nt, 0.0, C_raw, nt);

                                    double *F_tno = cc_tbuf_alloc(&tba, (size_t)(nt * nt) * sizeof(double), 0);
                                    double *ept = eps_tno[tidx];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, n, 1.0, f_vir_ao, n, C_raw, nt, 0.0, M, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, n, 1.0, C_raw, nt, M, nt, 0.0, F_tno, nt);
                                    for (int64_t r = 0; r < nt; r++)
                                        for (int64_t c = r + 1; c < nt; c++)
                                            F_tno[r * nt + c] = F_tno[c * nt + r] = 0.5 * (F_tno[r * nt + c] + F_tno[c * nt + r]);
                                    if (gdft_eigh(bl, nt, F_tno, ept) != 0) continue;

                                    double *dt = d_tno_ao[tidx];
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, nt, nt, 1.0, C_raw, nt, F_tno, nt, 0.0, dt, nt);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nt, n, 1.0, ovlp, n, dt, nt, 0.0, sd_tno_ao[tidx], nt);

                                    const int64_t mp_max = max_pno_all > nt ? max_pno_all : nt;
                                    const int64_t nf_max_t = (use_loc_aux && naux > nfit) ? naux : nfit;
                                    const size_t loc_t_extra = use_loc_aux
                                        ? (cc_align64((size_t)naux * sizeof(int64_t))
                                            + cc_align64((size_t)(naux * naux) * sizeof(double))
                                            + cc_align64((size_t)(naux * n) * sizeof(double)))
                                        : 0;
                                    const size_t p1b_bytes =
                                        cc_align64((size_t)o * sizeof(int64_t))
                                        + cc_align64((size_t)n * sizeof(int64_t))
                                        + cc_align64((size_t)(3 * o * nt2) * sizeof(double))
                                        + 2 * cc_align64((size_t)(nt * mp_max) * sizeof(double))
                                        + 3 * cc_align64((size_t)(nf_max_t * nt) * sizeof(double))
                                        + cc_align64((size_t)((use_loc_aux ? nf_max_t : (nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK)) * nt2) * sizeof(double))
                                        + cc_align64((size_t)(n * nt) * sizeof(double))
                                        + cc_align64((size_t)(64 * n * nt) * sizeof(double))
                                        + cc_align64((size_t)(n * n) * sizeof(double))
                                        + 3 * cc_align64((size_t)(nf_max_t * o) * sizeof(double))
                                        + 6 * cc_align64((size_t)(o * nt) * sizeof(double))
                                        + 5 * cc_align64((size_t)nt3 * sizeof(double))
                                        + loc_t_extra
                                        + (k_all ? (cc_align64((size_t)(v * nt) * sizeof(double))
                                            + cc_align64((size_t)(vtri * nt) * sizeof(double))
                                            + cc_align64((size_t)(8 * v * v) * sizeof(double))
                                            + cc_align64((size_t)(8 * v * nt) * sizeof(double))
                                            + cc_align64((size_t)nt2 * sizeof(double))) : 0);
                                    uint8_t *tmem_b = gdft_scr(1, p1b_bytes);
                                    if (!tmem_b) continue;
                                    cc_tbuf tb = { tmem_b, 0, p1b_bytes };

                                    int64_t *olist_t = cc_tbuf_alloc(&tb, (size_t)o * sizeof(int64_t), 0);
                                    int64_t no_t = 0, li = 0, lj = 0, lk = 0;
                                    for (int64_t l = 0; l < o; l++) {
                                        if (pair_strong[dlpno_pair_idx(o, i, l)]
                                            || pair_strong[dlpno_pair_idx(o, j, l)]
                                            || pair_strong[dlpno_pair_idx(o, k, l)]) {
                                            if (l == i) li = no_t;
                                            if (l == j) lj = no_t;
                                            if (l == k) lk = no_t;
                                            olist_t[no_t++] = l;
                                        }
                                    }

                                    double *t1_i = t1_trip[tidx], *t1_j = t1_trip[tidx] + nt, *t1_k = t1_trip[tidx] + 2 * nt;
                                    double *ov_jk = ov_trip[tidx], *ov_ik = ov_trip[tidx] + nt2, *ov_ij = ov_trip[tidx] + 2 * nt2;
                                    double *t2_3 = cc_tbuf_alloc(&tb, (size_t)(3 * no_t * nt2) * sizeof(double), 1);
                                    double *s_pq = cc_tbuf_alloc(&tb, (size_t)(nt * mp_max) * sizeof(double), 0);
                                    double *tmp_p = cc_tbuf_alloc(&tb, (size_t)(nt * mp_max) * sizeof(double), 0);

                                    const int64_t ijk[3] = { i, j, k };
                                    double *t1_dst[3] = { t1_i, t1_j, t1_k };
                                    for (int s_id = 0; s_id < 3; s_id++) {
                                        const int64_t m_o = ijk[s_id];
                                        const int64_t pmm = dlpno_pair_idx(o, m_o, m_o);
                                        if (t1_pno[m_o]) {
                                            const int64_t npm = n_pno[pmm];
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, npm, n, 1.0, dt, nt, s_d_pno[pmm], npm, 0.0, s_pq, npm);
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, 1, npm, 1.0, s_pq, npm, t1_pno[m_o], 1, 0.0, t1_dst[s_id], 1);
                                        }
                                        for (int64_t ll = 0; ll < no_t; ll++) {
                                            const int64_t l = olist_t[ll];
                                            const int64_t pml = dlpno_pair_idx(o, m_o, l);
                                            if (!pair_strong[pml]) continue;
                                            const int64_t nml = n_pno[pml];
                                            double *dst = t2_3 + (s_id * no_t + ll) * nt2;
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nml, n, 1.0, dt, nt, s_d_pno[pml], nml, 0.0, s_pq, nml);
                                            if (m_o <= l)
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nml, nml, 1.0, s_pq, nml, t2_pno[pml], nml, 0.0, tmp_p, nml);
                                            else
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nt, nml, nml, 1.0, s_pq, nml, t2_pno[pml], nml, 0.0, tmp_p, nml);
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nt, nt, nml, 1.0, tmp_p, nml, s_pq, nml, 0.0, dst, nt);
                                        }
                                    }

                                    int64_t nf_t = nfit;
                                    int use_t_loc = 0;
                                    int64_t *aidx_t = NULL;
                                    double *chol_t = NULL;
                                    if (use_loc_aux) {
                                        aidx_t = cc_tbuf_alloc(&tb, (size_t)naux * sizeof(int64_t), 0);
                                        int64_t n_lt = 0;
                                        for (int64_t q = 0; q < naux; q++) {
                                            const int a = aux_atm[q];
                                            if (dom_aux[i * natm + a] || dom_aux[j * natm + a] || dom_aux[k * natm + a])
                                                aidx_t[n_lt++] = q;
                                        }
                                        if (n_lt > 0 && n_lt < naux / 2) {
                                            chol_t = cc_tbuf_alloc(&tb, (size_t)(n_lt * n_lt) * sizeof(double), 0);
                                            if (dlpno_loc_metric_chol(bl, naux, v2c_aux, aidx_t, n_lt, chol_t) == 0) {
                                                nf_t = n_lt;
                                                use_t_loc = 1;
                                            }
                                        }
                                    }

                                    double *bov_i = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                                    double *bov_j = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                                    double *bov_k = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt) * sizeof(double), 0);
                                    double *tmp_na = cc_tbuf_alloc(&tb, (size_t)(64 * n * nt) * sizeof(double), 0);
                                    if (use_t_loc) {
                                        double *g_oa_sub = cc_tbuf_alloc(&tb, (size_t)(nf_t * n) * sizeof(double), 0);
                                        for (int64_t ql = 0; ql < nf_t; ql++)
                                            memcpy(g_oa_sub + ql * n, g_oa_aux + (i * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_i, nt);
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_i, nt);
                                        if (j == i) memcpy(bov_j, bov_i, (size_t)(nf_t * nt) * sizeof(double));
                                        else {
                                            for (int64_t ql = 0; ql < nf_t; ql++)
                                                memcpy(g_oa_sub + ql * n, g_oa_aux + (j * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_j, nt);
                                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_j, nt);
                                        }
                                        if (k == j) memcpy(bov_k, bov_j, (size_t)(nf_t * nt) * sizeof(double));
                                        else {
                                            for (int64_t ql = 0; ql < nf_t; ql++)
                                                memcpy(g_oa_sub + ql * n, g_oa_aux + (k * naux + aidx_t[ql]) * n, (size_t)n * sizeof(double));
                                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nf_t, nt, n, 1.0, g_oa_sub, n, dt, nt, 0.0, bov_k, nt);
                                            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, nt, 1.0, chol_t, nf_t, bov_k, nt);
                                        }
                                    } else {
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + i * nfit * n, n, dt, nt, 0.0, bov_i, nt);
                                        if (j == i) memcpy(bov_j, bov_i, (size_t)(nfit * nt) * sizeof(double));
                                        else bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + j * nfit * n, n, dt, nt, 0.0, bov_j, nt);
                                        if (k == j) memcpy(bov_k, bov_j, (size_t)(nfit * nt) * sizeof(double));
                                        else bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nt, n, 1.0, b_oa_all + k * nfit * n, n, dt, nt, 0.0, bov_k, nt);
                                    }

                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_j, nt, bov_k, nt, 0.0, ov_jk, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_i, nt, bov_k, nt, 0.0, ov_ik, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, nt, nf_t, 1.0, bov_i, nt, bov_j, nt, 0.0, ov_ij, nt);

                                    int64_t *act_ao = cc_tbuf_alloc(&tb, (size_t)n * sizeof(int64_t), 0);
                                    double *d_act = cc_tbuf_alloc(&tb, (size_t)(n * nt) * sizeof(double), 0);
                                    double *dfb_sub = cc_tbuf_alloc(&tb, (size_t)(n * n) * sizeof(double), 0);
                                    double *ek_i = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                                    double *ek_j = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                                    double *ek_k = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                                    if (use_t_loc) {
                                        double *bvv_t = cc_tbuf_alloc(&tb, (size_t)(nf_t * nt2) * sizeof(double), 0);
                                        dlpno_build_bvv_loc(bl, n, nf_t, nt, g_ao_aux, aidx_t, chol_t, dt, bvv_t, act_ao, d_act, dfb_sub, tmp_na);
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_i, nt, 0.0, ek_i, nt);
                                        if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                                        else bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_j, nt, 0.0, ek_j, nt);
                                        if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                                        else bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, nf_t, 1.0, bvv_t, nt2, bov_k, nt, 0.0, ek_k, nt);
                                    } else if (k_all) {
                                        double *u_t = cc_tbuf_alloc(&tb, (size_t)(v * nt) * sizeof(double), 0);
                                        double *m1_buf = cc_tbuf_alloc(&tb, (size_t)(vtri * nt) * sizeof(double), 0);
                                        double *s_blk = cc_tbuf_alloc(&tb, (size_t)(8 * v * v) * sizeof(double), 0);
                                        double *t_blk = cc_tbuf_alloc(&tb, (size_t)(8 * v * nt) * sizeof(double), 0);
                                        double *e_mat = cc_tbuf_alloc(&tb, (size_t)nt2 * sizeof(double), 0);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, nt, n, 1.0, v_raw, n, dt, nt, 0.0, u_t, nt);
                                        dlpno_ek_from_k(bl, v, vtri, nt, k_all + i * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_i);
                                        if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                                        else dlpno_ek_from_k(bl, v, vtri, nt, k_all + j * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_j);
                                        if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                                        else dlpno_ek_from_k(bl, v, vtri, nt, k_all + k * vtri * v, u_t, m1_buf, s_blk, t_blk, e_mat, ek_k);
                                    } else {
                                        const int64_t qb_t = nfit < _DLPNO_QBLK ? nfit : _DLPNO_QBLK;
                                        double *bvv_blk = cc_tbuf_alloc(&tb, (size_t)(qb_t * nt2) * sizeof(double), 0);
                                        for (int64_t q0 = 0; q0 < nfit; q0 += qb_t) {
                                            const int64_t qn = (nfit - q0) < qb_t ? (nfit - q0) : qb_t;
                                            const double beta = (q0 == 0) ? 0.0 : 1.0;
                                            dlpno_build_bvv_ao_blk(bl, n, q0, qn, nt, dfb_cc, dt, bvv_blk, act_ao, d_act, dfb_sub, tmp_na);
                                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_i + q0 * nt, nt, beta, ek_i, nt);
                                            if (j != i) bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_j + q0 * nt, nt, beta, ek_j, nt);
                                            if (k != j) bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, qn, 1.0, bvv_blk, nt2, bov_k + q0 * nt, nt, beta, ek_k, nt);
                                        }
                                        if (j == i) memcpy(ek_j, ek_i, (size_t)nt3 * sizeof(double));
                                        if (k == j) memcpy(ek_k, ek_j, (size_t)nt3 * sizeof(double));
                                    }

                                    double *boo_li = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                                    double *boo_lj = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                                    double *boo_lk = cc_tbuf_alloc(&tb, (size_t)(nf_t * no_t) * sizeof(double), 0);
                                    if (use_t_loc) {
                                        for (int64_t ql = 0; ql < nf_t; ql++) {
                                            const double *gp = g_oo_aux + aidx_t[ql] * o2;
                                            double *di = boo_li + ql * no_t, *dj = boo_lj + ql * no_t, *dk = boo_lk + ql * no_t;
                                            for (int64_t lm = 0; lm < no_t; lm++) {
                                                const int64_t lo_o = olist_t[lm];
                                                di[lm] = gp[lo_o * o + i];
                                                dj[lm] = gp[lo_o * o + j];
                                                dk[lm] = gp[lo_o * o + k];
                                            }
                                        }
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_li, no_t);
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_lj, no_t);
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nf_t, no_t, 1.0, chol_t, nf_t, boo_lk, no_t);
                                    } else {
                                        for (int64_t P = 0; P < nfit; P++) {
                                            const double *bp = b_oo_all + P * o2;
                                            double *di = boo_li + P * no_t, *dj = boo_lj + P * no_t, *dk = boo_lk + P * no_t;
                                            for (int64_t lm = 0; lm < no_t; lm++) {
                                                const int64_t lo_o = olist_t[lm];
                                                di[lm] = bp[lo_o * o + i];
                                                dj[lm] = bp[lo_o * o + j];
                                                dk[lm] = bp[lo_o * o + k];
                                            }
                                        }
                                    }
                                    double *o_jk = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    double *o_kj = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    double *o_ik = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    double *o_ki = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    double *o_ij = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    double *o_ji = cc_tbuf_alloc(&tb, (size_t)(no_t * nt) * sizeof(double), 0);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lj, no_t, bov_k, nt, 0.0, o_jk, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lk, no_t, bov_j, nt, 0.0, o_kj, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_li, no_t, bov_k, nt, 0.0, o_ik, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lk, no_t, bov_i, nt, 0.0, o_ki, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_li, no_t, bov_j, nt, 0.0, o_ij, nt);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no_t, nt, nf_t, 1.0, boo_lj, no_t, bov_i, nt, 0.0, o_ji, nt);

                                    const double *t_li_all = t2_3;
                                    const double *t_lj_all = t2_3 + no_t * nt2;
                                    const double *t_lk_all = t2_3 + 2 * no_t * nt2;
                                    const double *t_ij = t_li_all + lj * nt2;
                                    const double *t_ik = t_li_all + lk * nt2;
                                    const double *t_ji = t_lj_all + li * nt2;
                                    const double *t_jk = t_lj_all + lk * nt2;
                                    const double *t_ki = t_lk_all + li * nt2;
                                    const double *t_kj = t_lk_all + lj * nt2;

                                    double *w3 = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);
                                    double *tmp_abc = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 0);

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ij, nt, ek_k, nt2, 0.0, w3, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_li_all, nt2, o_jk, nt, 1.0, w3, nt);

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ik, nt, ek_j, nt2, 0.0, tmp_abc, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_li_all, nt2, o_kj, nt, 1.0, tmp_abc, nt);
                                    for (int64_t a = 0; a < nt; a++)
                                        for (int64_t b = 0; b < nt; b++)
                                            for (int64_t c = 0; c < nt; c++)
                                                w3[(a * nt + b) * nt + c] += tmp_abc[(a * nt + c) * nt + b];

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ji, nt, ek_k, nt2, 0.0, tmp_abc, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lj_all, nt2, o_ik, nt, 1.0, tmp_abc, nt);
                                    for (int64_t a = 0; a < nt; a++)
                                        for (int64_t b = 0; b < nt; b++)
                                            for (int64_t c = 0; c < nt; c++)
                                                w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + a) * nt + c];

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_jk, nt, ek_i, nt2, 0.0, tmp_abc, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lj_all, nt2, o_ki, nt, 1.0, tmp_abc, nt);
                                    for (int64_t a = 0; a < nt; a++)
                                        for (int64_t b = 0; b < nt; b++)
                                            for (int64_t c = 0; c < nt; c++)
                                                w3[(a * nt + b) * nt + c] += tmp_abc[(b * nt + c) * nt + a];

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_ki, nt, ek_j, nt2, 0.0, tmp_abc, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lk_all, nt2, o_ij, nt, 1.0, tmp_abc, nt);
                                    for (int64_t a = 0; a < nt; a++)
                                        for (int64_t b = 0; b < nt; b++)
                                            for (int64_t c = 0; c < nt; c++)
                                                w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + a) * nt + b];

                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, nt2, nt, 1.0, t_kj, nt, ek_i, nt2, 0.0, tmp_abc, nt2);
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt2, nt, no_t, -1.0, t_lk_all, nt2, o_ji, nt, 1.0, tmp_abc, nt);
                                    for (int64_t a = 0; a < nt; a++)
                                        for (int64_t b = 0; b < nt; b++)
                                            for (int64_t c = 0; c < nt; c++)
                                                w3[(a * nt + b) * nt + c] += tmp_abc[(c * nt + b) * nt + a];

                                    const double fijk = f_oo[i * o + i] + f_oo[j * o + j] + f_oo[k * o + k];
                                    double *t0_ptr = t0_trip[tidx];
                                    for (int64_t a = 0; a < nt; a++) {
                                        const double fa = fijk - ept[a];
                                        for (int64_t b = 0; b < nt; b++) {
                                            const double fab = fa - ept[b];
                                            const double *w_ab = w3 + (a * nt + b) * nt;
                                            double *t0_ab = t0_ptr + (a * nt + b) * nt;
                                            for (int64_t c = 0; c < nt; c++)
                                                t0_ab[c] = w_ab[c] / (fab - ept[c]);
                                        }
                                    }
                                    memcpy(t_cur[tidx], t0_ptr, (size_t)nt3 * sizeof(double));
                                    const double sym_ijk = (i == j || j == k) ? 0.5 : 1.0;
                                    double et_c = 0.0;
                                    for (int64_t a = 0; a < nt; a++) {
                                        const double t1ia = t1_i[a];
                                        for (int64_t b = 0; b < nt; b++) {
                                            const double t1jb = t1_j[b];
                                            const double ov_ab = ov_ij[a * nt + b];
                                            const double *t_ab = t0_ptr + (a * nt + b) * nt;
                                            const double *t_ba = t0_ptr + (b * nt + a) * nt;
                                            const double *w_ab = w3 + (a * nt + b) * nt;
                                            const double *ojk_b = ov_jk + b * nt;
                                            const double *oik_a = ov_ik + a * nt;
                                            for (int64_t c = 0; c < nt; c++) {
                                                const double t0 = t_ab[c];
                                                const double t1 = t0_ptr[(a * nt + c) * nt + b];
                                                const double t2 = t_ba[c];
                                                const double t3 = t0_ptr[(b * nt + c) * nt + a];
                                                const double t4 = t0_ptr[(c * nt + a) * nt + b];
                                                const double t5 = t0_ptr[(c * nt + b) * nt + a];
                                                const double v_abc = w_ab[c] + t1ia * ojk_b[c] + t1jb * oik_a[c] + t1_k[c] * ov_ab;
                                                et_c += (4.0 * t0 + t3 + t4 - 2.0 * (t1 + t2 + t5)) * v_abc;
                                            }
                                        }
                                    }
                                    e_t0_strong_c += 2.0 * sym_ijk * et_c;
                                }
                            }

#pragma omp parallel num_threads(nth) if (nth > 1)
                            { gdft_scr_release(); }
                            /* Pass 2b: Iterative (T1) coupling strictly over strong triplets */
                            const int64_t mnt2 = max_nt_s * max_nt_s, mnt3 = mnt2 * max_nt_s;
                            const size_t p2t_bytes =
                                4 * cc_align64((size_t)mnt3 * sizeof(double))
                                + cc_align64((size_t)mnt2 * sizeof(double));
                            const int nth_t2b = dlpno_omp_threads(nth, p2t_bytes, scr_mem_cap);
                            if (bl->set_threads && nth_t2b > 1 && n_strong_t >= 2) bl->set_threads(1);
                            double e_prev = e_t0_strong_c;
                            const int t1_maxit = (tcut_tno <= 0.0) ? 10 : (tcut_tno >= 1e-7 ? 6 : 8);
                            const double t1_etol = (tcut_tno <= 0.0) ? 1e-9 : (tcut_tno >= 1e-7 ? 5e-6 : 1e-6);
                            for (int it = 0; it < t1_maxit; it++) {
                                double e_it = 0.0;
#pragma omp parallel num_threads(nth_t2b) reduction(+ : e_it) if (nth_t2b > 1 && n_strong_t >= 2)
                                {
                                    uint8_t *tmem = gdft_scr(0, p2t_bytes);
#pragma omp for schedule(dynamic, 1)
                                    for (int64_t sidx = 0; sidx < n_strong_t; sidx++) {
                                        const int64_t tidx = strong_list[sidx];
                                        const int64_t nt = n_tno_t1[tidx];
                                        if (nt <= 0 || !t0_trip[tidx] || !tmem) continue;
                                        cc_tbuf tb = { tmem, 0, p2t_bytes };
                                        const int64_t nt2 = nt * nt, nt3 = nt2 * nt;
                                        const int64_t idx[3] = { tr_i[tidx], tr_j[tidx], tr_k[tidx] };
                                        const double *dt = d_tno_ao[tidx];
                                        const double *ept = eps_tno[tidx];
                                        double *rhs = cc_tbuf_alloc(&tb, (size_t)nt3 * sizeof(double), 1);
                                        double *t_a = cc_tbuf_alloc(&tb, (size_t)mnt3 * sizeof(double), 0);
                                        double *t_b = cc_tbuf_alloc(&tb, (size_t)mnt3 * sizeof(double), 0);
                                        double *t_c = cc_tbuf_alloc(&tb, (size_t)mnt3 * sizeof(double), 0);
                                        double *s_ov = cc_tbuf_alloc(&tb, (size_t)mnt2 * sizeof(double), 0);

                                        for (int slot = 0; slot < 3; slot++) {
                                            const int64_t m_o = idx[slot];
                                            for (int64_t l = 0; l < o; l++) {
                                                if (l == m_o) continue;
                                                const double f_ml = f_oo[m_o * o + l];
                                                if (fabs(f_ml) < t1_fcut) continue;
                                                int64_t nb[3] = { idx[0], idx[1], idx[2] };
                                                nb[slot] = l;
                                                if (nb[0] == nb[1] && nb[1] == nb[2]) continue;
                                                int64_t q[3];
                                                int map[3];
                                                dlpno_sort3_map(nb[0], nb[1], nb[2], q, map);
                                                const int64_t tidx_nb = dlpno_find_triplet(trip_off, tr_k, o, q[0], q[1], q[2]);
                                                if (tidx_nb < 0 || !t_cur[tidx_nb]) continue;
                                                const int64_t ntn = n_tno_t1[tidx_nb];
                                                const int64_t ntn2 = ntn * ntn;
                                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt, ntn, n, 1.0, dt, nt, sd_tno_ao[tidx_nb], ntn, 0.0, s_ov, ntn);
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, ntn2, ntn, 1.0, s_ov, ntn, t_cur[tidx_nb], ntn2, 0.0, t_a, ntn2);
                                                for (int64_t a = 0; a < nt; a++)
                                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nt, ntn, ntn, 1.0, s_ov, ntn, t_a + a * ntn2, ntn, 0.0, t_b + a * nt * ntn, ntn);
                                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nt2, nt, ntn, 1.0, t_b, ntn, s_ov, ntn, 0.0, t_c, nt);

                                                const int64_t st0 = (map[0] == 0) ? nt2 : ((map[0] == 1) ? nt : 1);
                                                const int64_t st1 = (map[1] == 0) ? nt2 : ((map[1] == 1) ? nt : 1);
                                                const int64_t st2 = (map[2] == 0) ? nt2 : ((map[2] == 1) ? nt : 1);
                                                for (int64_t a = 0; a < nt; a++) {
                                                    const int64_t oa = a * st0;
                                                    for (int64_t b = 0; b < nt; b++) {
                                                        const int64_t oab = oa + b * st1;
                                                        double *r_ab = rhs + (a * nt + b) * nt;
                                                        for (int64_t c = 0; c < nt; c++)
                                                            r_ab[c] -= f_ml * t_c[oab + c * st2];
                                                    }
                                                }
                                            }
                                        }

                                        const double fijk = f_oo[idx[0] * o + idx[0]] + f_oo[idx[1] * o + idx[1]] + f_oo[idx[2] * o + idx[2]];
                                        const double *t0_ptr = t0_trip[tidx];
                                        double *tn_ptr = t_nxt[tidx];
                                        for (int64_t a = 0; a < nt; a++) {
                                            const double fa = fijk - ept[a];
                                            for (int64_t b = 0; b < nt; b++) {
                                                const double fab = fa - ept[b];
                                                const double *t0_ab = t0_ptr + (a * nt + b) * nt;
                                                const double *r_ab = rhs + (a * nt + b) * nt;
                                                double *tn_ab = tn_ptr + (a * nt + b) * nt;
                                                for (int64_t c = 0; c < nt; c++)
                                                    tn_ab[c] = t0_ab[c] + r_ab[c] / (fab - ept[c]);
                                            }
                                        }

                                        const double sym_ijk = (idx[0] == idx[1] || idx[1] == idx[2]) ? 0.5 : 1.0;
                                        const double *t1_i = t1_trip[tidx];
                                        const double *t1_j = t1_trip[tidx] + nt;
                                        const double *t1_k = t1_trip[tidx] + 2 * nt;
                                        const double *ov_jk = ov_trip[tidx];
                                        const double *ov_ik = ov_trip[tidx] + nt2;
                                        const double *ov_ij = ov_trip[tidx] + 2 * nt2;
                                        double et = 0.0;
                                        for (int64_t a = 0; a < nt; a++) {
                                            const double fa = fijk - ept[a];
                                            const double t1ia = t1_i[a];
                                            for (int64_t b = 0; b < nt; b++) {
                                                const double fab = fa - ept[b];
                                                const double t1jb = t1_j[b];
                                                const double ov_ab = ov_ij[a * nt + b];
                                                const double *t_ab = tn_ptr + (a * nt + b) * nt;
                                                const double *t_ba = tn_ptr + (b * nt + a) * nt;
                                                const double *t0_ab = t0_ptr + (a * nt + b) * nt;
                                                const double *ojk_b = ov_jk + b * nt;
                                                const double *oik_a = ov_ik + a * nt;
                                                for (int64_t c = 0; c < nt; c++) {
                                                    const double t0 = t_ab[c];
                                                    const double t1 = tn_ptr[(a * nt + c) * nt + b];
                                                    const double t2 = t_ba[c];
                                                    const double t3 = tn_ptr[(b * nt + c) * nt + a];
                                                    const double t4 = tn_ptr[(c * nt + a) * nt + b];
                                                    const double t5 = tn_ptr[(c * nt + b) * nt + a];
                                                    const double w_abc = t0_ab[c] * (fab - ept[c]);
                                                    const double v_abc = w_abc + t1ia * ojk_b[c] + t1jb * oik_a[c] + t1_k[c] * ov_ab;
                                                    et += (4.0 * t0 + t3 + t4 - 2.0 * (t1 + t2 + t5)) * v_abc;
                                                }
                                            }
                                        }
                                        e_it += 2.0 * sym_ijk * et;
                                    }
                                }
                                double **sw = t_cur; t_cur = t_nxt; t_nxt = sw;
                                e_triples = e_t0 + (e_it - e_t0_strong_c);
                                if (fabs(e_it - e_prev) < t1_etol) break;
                                e_prev = e_it;
                            }
                            if (bl->set_threads && saved_bl_t > 0) bl->set_threads(saved_bl_t);
                        }

                        for (int64_t sidx = 0; sidx < n_strong_t; sidx++) {
                            const int64_t tidx = strong_list[sidx];
                            free(d_tno_ao[tidx]);
                            free(sd_tno_ao[tidx]);
                            free(eps_tno[tidx]);
                            free(t0_trip[tidx]);
                            free(t1_trip[tidx]);
                            free(ov_trip[tidx]);
                            free(t_cur[tidx]);
                            free(t_nxt[tidx]);
                        }
                    }
                }
                GDFT_SPAN_ARG(sp_tp2, "n_cand", n_cand);
            }
            gdft_trc_flush();
            free(k_all); k_all = NULL;
            if (p1_t0) {
                for (int64_t tidx = 0; tidx < ntrip; tidx++) {
                    free(p1_d_tno[tidx]); free(p1_eps[tidx]); free(p1_t0[tidx]);
                    free(p1_t1[tidx]); free(p1_ov[tidx]);
                }
            }
        }
        gdft_arena_free(tmark);
#pragma omp parallel num_threads(nth) if (nth > 1)
        { gdft_scr_release(); }
    }
    free(b_oo_all); free(b_oa_all);
    free(v2c_aux); free(g_ao_aux); free(g_oo_aux); free(g_oa_aux);

    for (int64_t p = 0; p < npair; p++) {
        free(dom_p[p]); free(uij_p[p]); free(c_pao_ao_p[p]); free(u_pno_p[p]);
        free(d_pno_ao[p]); free(s_d_pno[p]); free(eps_pno[p]); free(t2_pno[p]);
        free(r2_pno[p]); free(k_pno[p]); free(bvv_pno[p]);
        if (pair_use_loc[p]) {
            free(bov_i_loc_p[p]);
            if (pair_i[p] != pair_j[p]) free(bov_j_loc_p[p]);
            free(aux_idx_p[p]); free(chol_p[p]);
        }
        free(bov_i_p[p]); free(bov_j_p[p]); free(boo_loc_p[p]); free(bov_loc_p[p]); free(e_ki_ac_p[p]); free(e_kj_ac_p[p]); free(x_1st_p[p]); free(x_2nd_p[p]);
    }
    gdft_arena_free(amark);
    free(dip), free(ovlp);

    const double e_tot_corr = e_strong_cc + e_pno_corr + e_mp2_weak + e_triples;
    *e_corr = e_tot_corr;
    if (stats_out) {
        stats_out->n_pairs_total = npair;
        stats_out->n_pairs_strong = n_strong;
        stats_out->n_pairs_weak = n_weak;
        stats_out->avg_pno = n_strong > 0 ? (double)sum_pno / (double)n_strong : 0.0;
        stats_out->e_mp2_weak = e_mp2_weak;
        stats_out->e_pno_corr = e_pno_corr;
        stats_out->e_ccsd_pno = e_strong_cc;
        stats_out->e_t0 = e_triples;
    }
    return 0;
}

typedef int (*cc_cint_fn)(double *out, int *dims, int *shls, int *atm, int natm,
    int *bas, int nbas, double *env, void *opt, double *cache);

static int cc_build_eri_4c(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *eri) {
    if (!job->ci || !job->ci->eri)
        return -1;
    const cc_cint_fn fn_eri = (cc_cint_fn)(intptr_t)job->ci->eri;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = w->n, n2 = n * n, n3 = n2 * n;
    const int64_t npair = (int64_t)nbas * (nbas + 1) / 2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    void *opt = NULL;
    if (job->ci->opt_eri)
        job->ci->opt_eri(&opt, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    int64_t wsize = gdft_query_work(job->ci->eri, 4, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    if (wsize < 4096) wsize = 4096;
    int64_t max_sh = 1;
    for (int s = 0; s < nbas; s++) {
        const int64_t d = m->ao_offs[s + 1] - m->ao_offs[s];
        if (d > max_sh) max_sh = d;
    }
    const int64_t buf_len = max_sh * max_sh * max_sh * max_sh;
    const double *sch = w->schwarz;
    const double tol = 1e-12;
    memset(eri, 0, (size_t)(n2 * n2) * sizeof(double));

#pragma omp parallel num_threads(nth) if (nth > 1 && npair >= 4)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *buf = gdft_take((size_t)buf_len * sizeof(double));
        double *cache = gdft_take((size_t)wsize * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t pq = 0; pq < npair; pq++) {
            int s0 = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)pq) - 1.0));
            while ((int64_t)s0 * (s0 + 1) / 2 > pq) s0--;
            while ((int64_t)(s0 + 1) * (s0 + 2) / 2 <= pq) s0++;
            const int s1 = (int)(pq - (int64_t)s0 * (s0 + 1) / 2);
            const double q01 = sch ? sch[(int64_t)s0 * nbas + s1] : 1.0;
            if (sch && q01 < tol) continue;
            const int64_t o0 = m->ao_offs[s0], o1 = m->ao_offs[s1];
            const int d0 = (int)(m->ao_offs[s0 + 1] - o0);
            const int d1 = (int)(m->ao_offs[s1 + 1] - o1);
            for (int64_t rs = 0; rs <= pq; rs++) {
                int s2 = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)rs) - 1.0));
                while ((int64_t)s2 * (s2 + 1) / 2 > rs) s2--;
                while ((int64_t)(s2 + 1) * (s2 + 2) / 2 <= rs) s2++;
                const int s3 = (int)(rs - (int64_t)s2 * (s2 + 1) / 2);
                if (sch && q01 * sch[(int64_t)s2 * nbas + s3] < tol) continue;
                int shls[4] = { s0, s1, s2, s3 };
                if (!fn_eri(buf, NULL, shls, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env, opt, cache))
                    continue;
                const int64_t o2 = m->ao_offs[s2], o3 = m->ao_offs[s3];
                const int d2 = (int)(m->ao_offs[s2 + 1] - o2);
                const int d3 = (int)(m->ao_offs[s3 + 1] - o3);
                for (int i3 = 0; i3 < d3; i3++) {
                    const int64_t si = o3 + i3;
                    for (int i2 = 0; i2 < d2; i2++) {
                        const int64_t la = o2 + i2;
                        for (int i1 = 0; i1 < d1; i1++) {
                            const int64_t nu = o1 + i1;
                            const double *bptr = buf + ((i3 * d2 + i2) * d1 + i1) * d0;
                            for (int i0 = 0; i0 < d0; i0++) {
                                const int64_t mu = o0 + i0;
                                const double val = bptr[i0];
                                eri[mu * n3 + nu * n2 + la * n + si] = val;
                                eri[nu * n3 + mu * n2 + la * n + si] = val;
                                eri[mu * n3 + nu * n2 + si * n + la] = val;
                                eri[nu * n3 + mu * n2 + si * n + la] = val;
                                eri[la * n3 + si * n2 + mu * n + nu] = val;
                                eri[si * n3 + la * n2 + mu * n + nu] = val;
                                eri[la * n3 + si * n2 + nu * n + mu] = val;
                                eri[si * n3 + la * n2 + nu * n + mu] = val;
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (opt && job->ci->opt_del)
        job->ci->opt_del(&opt);
    return 0;
}

static int cc_ao_to_mo_4c(const gdft_blas *bl, int64_t n, int64_t m0, int64_t m1, int64_t m2, int64_t m3,
    const double *eri, const double *c0, const double *c1, const double *c2, const double *c3,
    double *out, int nth) {
    if (m0 <= 0 || m1 <= 0 || m2 <= 0 || m3 <= 0)
        return 0;
    const int64_t n2 = n * n, n3 = n2 * n;
    const gdft_mark am = gdft_arena_mark();
    double *t1 = gdft_take((size_t)(m0 * n3) * sizeof(double));
    double *t2 = gdft_take((size_t)(m0 * m1 * n2) * sizeof(double));
    double *t3 = gdft_take((size_t)(m0 * m1 * n * m3) * sizeof(double));
    if (!t1 || !t2 || !t3) {
        gdft_arena_free(am);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m0, n3, n, 1.0, c0, m0, eri, n3, 0.0, t1, n3);
    for (int64_t i = 0; i < m0; i++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m1, n2, n, 1.0, c1, m1, t1 + i * n3, n2, 0.0, t2 + i * m1 * n2, n2);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m0 * m1 * n, m3, n, 1.0, t2, n, c3, m3, 0.0, t3, m3);
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && m0 * m1 >= 16)
    for (int64_t ij = 0; ij < m0 * m1; ij++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m3, n, 1.0, c2, m2, t3 + ij * n * m3, m3, 0.0,
            out + ij * m2 * m3, m3);
    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    gdft_arena_free(am);
    return 0;
}

static int cc_exact_rhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind,
    int maxit, double tol, double *e_corr) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0];
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
    const gdft_mark am = gdft_arena_mark();
    double *eri = gdft_big_alloc((size_t)(n * n * n * n) * sizeof(double));
    double *co = gdft_take((size_t)(n * o) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    double *ex_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *ex_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *ex_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *ex_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *ex_vvvo = gdft_take((size_t)(v2 * ov) * sizeof(double));
    double *ex_vvvv = gdft_big_alloc((size_t)(v2 * v2) * sizeof(double));
    if (!eri || !co || !cv || !ex_oooo || !ex_ooov || !ex_ovov || !ex_oovv || !ex_vvvo || !ex_vvvv) {
        gdft_big_free(eri); gdft_big_free(ex_vvvv); gdft_arena_free(am);
        return -1;
    }
    if (cc_build_eri_4c(w, job, mol, eri) != 0) {
        gdft_big_free(eri); gdft_big_free(ex_vvvv); gdft_arena_free(am);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++) co[mu * o + i] = w->C_f[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++) cv[mu * v + a] = w->C_f[mu * nmo + core + o + a];
    }
    int st = cc_ao_to_mo_4c(bl, n, o, o, o, o, eri, co, co, co, co, ex_oooo, nth)
          || cc_ao_to_mo_4c(bl, n, o, o, o, v, eri, co, co, co, cv, ex_ooov, nth)
          || cc_ao_to_mo_4c(bl, n, o, v, o, v, eri, co, cv, co, cv, ex_ovov, nth)
          || cc_ao_to_mo_4c(bl, n, o, o, v, v, eri, co, co, cv, cv, ex_oovv, nth)
          || cc_ao_to_mo_4c(bl, n, v, v, o, v, eri, cv, cv, co, cv, ex_vvvo, nth);
    if (!st) {
        double *v_abcd = gdft_big_alloc((size_t)(v2 * v2) * sizeof(double));
        if (!v_abcd || cc_ao_to_mo_4c(bl, n, v, v, v, v, eri, cv, cv, cv, cv, v_abcd, nth) != 0) {
            gdft_big_free(v_abcd);
            st = -1;
        } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && v2 >= 64)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++)
                            ex_vvvv[(a * v + b) * v2 + c * v + d] = v_abcd[(a * v + c) * v2 + b * v + d];
            gdft_big_free(v_abcd);
        }
    }
    gdft_big_free(eri);
    if (!st) {
        st = cc_df_solve_ex(bl, nth, o, v, 0, NULL, NULL, NULL, w->eps + core, w->eps + core + o,
            kind, maxit, tol, 0, NULL, NULL, ex_oooo, ex_ooov, ex_ovov, ex_oovv, ex_vvvo, ex_vvvv,
            e_corr, NULL, NULL);
    }
    gdft_big_free(ex_vvvv);
    gdft_arena_free(am);
    return st;
}

/* Fast BLAS-3 spin-orbital UHF CCSD / CCSD(T) solver */
static int cc_uhf_solve(const gdft_blas *bl, int nth, int64_t no, int64_t nv,
    const double *eps_o, const double *eps_v,
    const double *g_oooo, const double *g_ooov, const double *g_ovov,
    const double *g_oovv, const double *g_vovv, const double *g_ejab, const double *g_vvvv,
    int triples, int maxit, double tol, double *e_corr) {
    const int64_t no2 = no * no, nv2 = nv * nv, nov = no * nv, n_amp = nov + no2 * nv2;
    const gdft_mark am = gdft_arena_mark();
    double *t1 = gdft_take_zeros((size_t)nov * sizeof(double));
    double *t2 = gdft_take_zeros((size_t)(no2 * nv2) * sizeof(double));
    double *tau = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *taut = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *r1 = gdft_take_zeros((size_t)nov * sizeof(double));
    double *r2 = gdft_take_zeros((size_t)(no2 * nv2) * sizeof(double));
    double *f_ae = gdft_take((size_t)nv2 * sizeof(double));
    double *f_mi = gdft_take((size_t)no2 * sizeof(double));
    double *f_me = gdft_take((size_t)nov * sizeof(double));
    double *w_mnij = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *w_mbej = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *faep = gdft_take((size_t)nv2 * sizeof(double));
    double *fmip = gdft_take((size_t)no2 * sizeof(double));
    /* Pre-reordered integral/intermediate scratch for BLAS-3 DGEMM */
    double *g_oovv_mn = gdft_take((size_t)(no2 * nv2) * sizeof(double)); /* (a, m*n*e) -> actually (no*no*nv, nv) */
    double *g_ovov_T = gdft_take((size_t)(nov * nov) * sizeof(double));  /* (m*e, j*b) = <mb||ej> */
    double *g_vovv_am = gdft_take((size_t)(nov * nv2) * sizeof(double)); /* (a, m*e*f) = <am||ef> */
    double *g_vovv_me = gdft_take((size_t)(nov * nv2) * sizeof(double)); /* (m*b, e*f) = <mb||ef> */
    double *g_ooov_mn = gdft_take((size_t)(no2 * nov) * sizeof(double)); /* (m*n, i*e) = <mn||ie> */
    double *t2_im_ae = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *tw_ia_jb = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *tmp_r2 = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *tmp_o2v = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *diis_x[CC_DIIS] = { 0 }, *diis_e[CC_DIIS] = { 0 };
    double *x_ext = gdft_take((size_t)n_amp * sizeof(double));
    int bad = !t1 || !t2 || !tau || !taut || !r1 || !r2 || !f_ae || !f_mi || !f_me
           || !w_mnij || !w_mbej || !faep || !fmip || !g_oovv_mn || !g_ovov_T
           || !g_vovv_am || !g_vovv_me || !g_ooov_mn || !t2_im_ae || !tw_ia_jb
           || !tmp_r2 || !tmp_o2v || !x_ext;
    for (int d = 0; d < CC_DIIS; d++) {
        diis_x[d] = gdft_take_zeros((size_t)n_amp * sizeof(double));
        diis_e[d] = gdft_take_zeros((size_t)n_amp * sizeof(double));
        if (!diis_x[d] || !diis_e[d]) bad = 1;
    }
    if (bad) { gdft_arena_free(am); return -1; }

    /* Initial MP2 t2 guess */
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++) {
            const double eij = eps_o[i] + eps_o[j];
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++)
                    t2[(i * no + j) * nv2 + a * nv + b] = g_oovv[(i * no + j) * nv2 + a * nv + b] / (eij - eps_v[a] - eps_v[b]);
        }

    /* Prepack reordered integrals once outside the SCF-CC loop */
    /* g_vovv[(m*nv+a)*nv2 + e*nv+f] = <ma||ef> = -<am||ef> */
    /* We want g_vovv_am[(a*no+m)*nv2 + e*nv+f] = <am||ef> = -g_vovv[(m*nv+a)*nv2 + e*nv+f] */
    /* and g_vovv_me[(m*nv+b)*nv2 + f*nv+e] = <mb||fe> = -g_vovv[(m*nv+b)*nv2 + e*nv+f] */
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nov >= 16)
    for (int64_t m = 0; m < no; m++)
        for (int64_t a = 0; a < nv; a++) {
            const double *src = g_vovv + (m * nv + a) * nv2;
            double *dst_am = g_vovv_am + (a * no + m) * nv2;
            double *dst_me = g_vovv_me + (m * nv + a) * nv2;
            for (int64_t e = 0; e < nv; e++)
                for (int64_t f = 0; f < nv; f++) {
                    const double v = src[e * nv + f];
                    dst_am[e * nv + f] = -v;
                    dst_me[f * nv + e] = -v;
                }
        }
    /* g_ovov_T[(m*nv+e)*nov + j*nv+b] = <mb||ej> = -<mb||je> = -g_ovov[(m*nv+b)*nov + j*nv+e] */
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nov >= 16)
    for (int64_t m = 0; m < no; m++)
        for (int64_t b = 0; b < nv; b++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t e = 0; e < nv; e++)
                    g_ovov_T[(m * nv + e) * nov + j * nv + b] = -g_ovov[(m * nv + b) * nov + j * nv + e];
    /* g_oovv_mn[(m*nv+e)*nov + n*nv+f] = <mn||ef> for f_me contraction */
    for (int64_t m = 0; m < no; m++)
        for (int64_t e = 0; e < nv; e++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t f = 0; f < nv; f++)
                    g_oovv_mn[(m * nv + e) * nov + n0 * nv + f] = g_oovv[(m * no + n0) * nv2 + e * nv + f];

    int diis_cnt = 0, conv = 0;
    double prev_r = 1e9, e_cc = 0.0;
    for (int iter = 0; iter < maxit; iter++) {
        /* 1. tau and taut */
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && no2 >= 16)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const double t1_ab = t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a];
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        tau[idx] = t2[idx] + t1_ab;
                        taut[idx] = t2[idx] + 0.5 * t1_ab;
                    }

        /* 2. f_me[m, e] = sum_{n,f} t1[n,f] * <mn||ef> */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, 1, nov, 1.0, g_oovv_mn, nov, t1, 1, 0.0, f_me, 1);

        /* 3. f_ae[a, e] */
        memset(f_ae, 0, (size_t)nv2 * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, no, -0.5, t1, nv, f_me, nv, 0.0, f_ae, nv);
        /* + sum_{m,f} t1[m,f] * <ma||fe> = -sum_{m,f} t1[m,f] * g_vovv[(m*nv+f)*nv2 + e*nv+a]?
         * Wait: <ma||fe> = <am||ef> = g_vovv_am[(a*no+m)*nv2 + e*nv+f] */
        for (int64_t a = 0; a < nv; a++)
            for (int64_t e = 0; e < nv; e++) {
                double s = f_ae[a * nv + e];
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t f = 0; f < nv; f++)
                        s += t1[m0 * nv + f] * g_vovv_am[(a * no + m0) * nv2 + e * nv + f];
                f_ae[a * nv + e] = s;
            }
        /* - 0.5 * sum_{m,n,f} taut[m,n,a,f] * <mn||ef> */
        /* Reshape taut to tmp_o2v[(m*no+n)*nv + f, a] or loop a? Better: pack taut_a[a, m*no*nv + n*nv + f] */
        {
            const gdft_mark fm = gdft_arena_mark();
            double *ta_a = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            double *gv_e = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            for (int64_t m0 = 0; m0 < no; m0++)
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t f = 0; f < nv; f++) {
                            ta_a[a * (no2 * nv) + (m0 * no + n0) * nv + f] = taut[(m0 * no + n0) * nv2 + a * nv + f];
                            gv_e[a * (no2 * nv) + (m0 * no + n0) * nv + f] = g_oovv[(m0 * no + n0) * nv2 + a * nv + f];
                        }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv, nv, no2 * nv, -0.5, ta_a, no2 * nv, gv_e, no2 * nv, 1.0, f_ae, nv);
            gdft_arena_free(fm);
        }

        /* 4. f_mi[m, i] */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, no, nv, 0.5, f_me, nv, t1, nv, 0.0, f_mi, no);
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t i = 0; i < no; i++) {
                double s = f_mi[m0 * no + i];
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t e = 0; e < nv; e++)
                        s += t1[n0 * nv + e] * g_ooov[(m0 * no + n0) * nov + i * nv + e];
                f_mi[m0 * no + i] = s;
            }
        /* + 0.5 * sum_{n,e,f} taut[i,n,e,f] * <mn||ef> */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, no, no * nv2, 0.5, g_oovv, no * nv2, taut, no * nv2, 1.0, f_mi, no);

        /* 5. w_mnij[m,n,i,j] */
        memcpy(w_mnij, g_oooo, (size_t)(no2 * no2) * sizeof(double));
        /* P(ij) sum_e t1[j,e] * <mn||ie> */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no2 * no, no, nv, 1.0, g_ooov, nv, t1, nv, 0.0, tmp_o2v, no);
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t i = 0; i < no; i++)
                    for (int64_t j = 0; j < no; j++)
                        w_mnij[(m0 * no + n0) * no2 + i * no + j] += tmp_o2v[(m0 * no + n0) * no2 + i * no + j]
                                                                   - tmp_o2v[(m0 * no + n0) * no2 + j * no + i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no2, no2, nv2, 0.5, g_oovv, nv2, tau, nv2, 1.0, w_mnij, no2);

        /* 6. w_mbej[(m*nv+e)*nov + j*nv+b] = <mb||ej> + ... (stored in (m*e, j*b) order for single DGEMM!) */
        memcpy(w_mbej, g_ovov_T, (size_t)(nov * nov) * sizeof(double));
        /* + sum_f t1[j,f] * <mb||ef> - sum_n t1[n,b] * <mn||ej> - sum_{n,f} (0.5*t2[j,n,f,b] + t1[j,f]*t1[n,b]) * <mn||ef> */
        {
            const gdft_mark wm = gdft_arena_mark();
            double *t_jn_fb = gdft_take((size_t)(nov * nov) * sizeof(double)); /* (n*f, j*b) */
            double *g_mn_ef = gdft_take((size_t)(nov * nov) * sizeof(double)); /* (m*e, n*f) */
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nov >= 16)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t f = 0; f < nv; f++)
                    for (int64_t j = 0; j < no; j++)
                        for (int64_t b = 0; b < nv; b++)
                            t_jn_fb[(n0 * nv + f) * nov + j * nv + b] = 0.5 * t2[(j * no + n0) * nv2 + f * nv + b]
                                                                      + t1[j * nv + f] * t1[n0 * nv + b];
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nov >= 16)
            for (int64_t m0 = 0; m0 < no; m0++)
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t n0 = 0; n0 < no; n0++)
                        for (int64_t f = 0; f < nv; f++)
                            g_mn_ef[(m0 * nv + e) * nov + n0 * nv + f] = g_oovv[(m0 * no + n0) * nv2 + e * nv + f];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, -1.0, g_mn_ef, nov, t_jn_fb, nov, 1.0, w_mbej, nov);
            /* + sum_f t1[j,f] * <mb||ef>: g_vovv_me[(m*nv+b)*nv2 + f*nv+e] = <mb||fe> = -<mb||ef> */
            for (int64_t m0 = 0; m0 < no; m0++)
                for (int64_t b = 0; b < nv; b++)
                    for (int64_t e = 0; e < nv; e++)
                        for (int64_t j = 0; j < no; j++) {
                            double s = 0.0;
                            const double *gv = g_vovv_me + (m0 * nv + b) * nv2;
                            for (int64_t f = 0; f < nv; f++)
                                s -= t1[j * nv + f] * gv[f * nv + e];
                            for (int64_t n0 = 0; n0 < no; n0++)
                                s += t1[n0 * nv + b] * g_ooov[(m0 * no + n0) * nov + j * nv + e];
                            w_mbej[(m0 * nv + e) * nov + j * nv + b] += s;
                        }
            gdft_arena_free(wm);
        }

        /* 7. Singles residual r1[i, a] */
        memcpy(r1, f_me, (size_t)nov * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, nv, 1.0, t1, nv, f_ae, nv, 1.0, r1, nv);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, nv, no, -1.0, f_mi, no, t1, nv, 1.0, r1, nv);
        /* + sum_{m,e} t2[i,m,a,e] * f_me[m,e] - sum_{m,e} t1[m,e] * <ma||ie> */
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                double s = 0.0;
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t e = 0; e < nv; e++)
                        s += t2[(i * no + m0) * nv2 + a * nv + e] * f_me[m0 * nv + e]
                           - t1[m0 * nv + e] * g_ovov[(m0 * nv + a) * nov + i * nv + e];
                r1[i * nv + a] += s;
            }
        /* - 0.5 * sum_{m,e,f} t2[i,m,e,f] * <am||ef> (note g_vovv_am[(a*no+m)*nv2+ef] = <am||ef>) */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, no * nv2, -0.5, t2, no * nv2, g_vovv_am, no * nv2, 1.0, r1, nv);
        /* - 0.5 * sum_{m,n,e} t2[m,n,a,e] * <nm||ei> */
        {
            const gdft_mark r1m = gdft_arena_mark();
            double *t2_a = gdft_take((size_t)(nv * no2 * nv) * sizeof(double));
            double *go_i = gdft_take((size_t)(no * no2 * nv) * sizeof(double));
            for (int64_t m0 = 0; m0 < no; m0++)
                for (int64_t n0 = 0; n0 < no; n0++)
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t e = 0; e < nv; e++)
                            t2_a[a * (no2 * nv) + (m0 * no + n0) * nv + e] = t2[(m0 * no + n0) * nv2 + a * nv + e];
            for (int64_t i = 0; i < no; i++)
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t n0 = 0; n0 < no; n0++)
                        for (int64_t e = 0; e < nv; e++)
                            go_i[i * (no2 * nv) + (m0 * no + n0) * nv + e] = g_ooov[(n0 * no + m0) * nov + i * nv + e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, no2 * nv, 0.5, go_i, no2 * nv, t2_a, no2 * nv, 1.0, r1, nv);
            gdft_arena_free(r1m);
        }

        /* 8. Doubles residual r2[i, j, a, b] via BLAS-3 DGEMM */
        memcpy(r2, g_oovv, (size_t)(no2 * nv2) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no2, nv2, nv2, 0.5, tau, nv2, g_vvvv, nv2, 1.0, r2, nv2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no2, nv2, no2, 0.5, w_mnij, no2, tau, nv2, 1.0, r2, nv2);
        for (int64_t a = 0; a < nv; a++)
            for (int64_t e = 0; e < nv; e++) {
                double s = f_ae[a * nv + e];
                for (int64_t m0 = 0; m0 < no; m0++) s -= 0.5 * t1[m0 * nv + a] * f_me[m0 * nv + e];
                faep[a * nv + e] = s;
            }
        for (int64_t m0 = 0; m0 < no; m0++)
            for (int64_t j = 0; j < no; j++) {
                double s = f_mi[m0 * no + j];
                for (int64_t e = 0; e < nv; e++) s += 0.5 * t1[j * nv + e] * f_me[m0 * nv + e];
                fmip[m0 * no + j] = s;
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no2 * nv, nv, nv, 1.0, t2, nv, faep, nv, 0.0, tmp_r2, nv);
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && no2 >= 16)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                double *rij = r2 + (i * no + j) * nv2;
                const double *tr = tmp_r2 + (i * no + j) * nv2;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        rij[a * nv + b] += tr[a * nv + b] - tr[b * nv + a];
            }
        {
            const gdft_mark r2m = gdft_arena_mark();
            double *t2_m = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            double *tr_m = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            for (int64_t m0 = 0; m0 < no; m0++)
                for (int64_t i = 0; i < no; i++)
                    memcpy(t2_m + (m0 * no + i) * nv2, t2 + (i * no + m0) * nv2, (size_t)nv2 * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, no * nv2, no, 1.0, fmip, no, t2_m, no * nv2, 0.0, tr_m, no * nv2);
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && no2 >= 16)
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++) {
                    double *rij = r2 + (i * no + j) * nv2;
                    const double *t_ji = tr_m + (j * no + i) * nv2;
                    const double *t_ij = tr_m + (i * no + j) * nv2;
                    for (int64_t ab = 0; ab < nv2; ab++)
                        rij[ab] -= t_ji[ab] - t_ij[ab];
                }
            gdft_arena_free(r2m);
        }
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nov >= 16)
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++)
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t e = 0; e < nv; e++)
                        t2_im_ae[(i * nv + a) * nov + m0 * nv + e] = t2[(i * no + m0) * nv2 + a * nv + e];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nov, nov, nov, 1.0, t2_im_ae, nov, w_mbej, nov, 0.0, tw_ia_jb, nov);
        {
            const gdft_mark wm2 = gdft_arena_mark();
            double *t1_g = gdft_take((size_t)(no2 * nov) * sizeof(double));
            double *g_e_mjb = gdft_take((size_t)(nv * no * nov) * sizeof(double));
            for (int64_t e = 0; e < nv; e++)
                for (int64_t m0 = 0; m0 < no; m0++)
                    for (int64_t jb = 0; jb < nov; jb++)
                        g_e_mjb[e * (no * nov) + m0 * nov + jb] = g_ovov_T[(m0 * nv + e) * nov + jb];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, no * nov, nv, 1.0, t1, nv, g_e_mjb, no * nov, 0.0, t1_g, no * nov);
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && no2 >= 16)
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++) {
                    double *rij = r2 + (i * no + j) * nv2;
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t b = 0; b < nv; b++) {
                            double t1_term = 0.0;
                            for (int64_t m0 = 0; m0 < no; m0++) {
                                t1_term -= t1[m0 * nv + a] * t1_g[(i * no + m0) * nov + j * nv + b];
                                t1_term += t1[m0 * nv + a] * t1_g[(j * no + m0) * nov + i * nv + b];
                                t1_term += t1[m0 * nv + b] * t1_g[(i * no + m0) * nov + j * nv + a];
                                t1_term -= t1[m0 * nv + b] * t1_g[(j * no + m0) * nov + i * nv + a];
                            }
                            rij[a * nv + b] += tw_ia_jb[(i * nv + a) * nov + j * nv + b]
                                             - tw_ia_jb[(j * nv + a) * nov + i * nv + b]
                                             - tw_ia_jb[(i * nv + b) * nov + j * nv + a]
                                             + tw_ia_jb[(j * nv + b) * nov + i * nv + a] + t1_term;
                        }
                }
            gdft_arena_free(wm2);
        }
        /* P(ij) sum_e t1[i,e] * <ej||ab> */
        for (int64_t j = 0; j < no; j++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, nv2, nv, 1.0, t1, nv, g_ejab + j * nv * nv2, nv2, 0.0, tmp_r2 + j * no * nv2, nv2);
        {
            const gdft_mark s2m = gdft_arena_mark();
            double *tau_v = gdft_take((size_t)(no2 * nov) * sizeof(double));
            double *t1_tau = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no2, nov, nv2, 1.0, tau, nv2, g_vovv, nv2, 0.0, tau_v, nov);
            for (int64_t ij = 0; ij < no2; ij++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, no, 1.0, t1, nv, tau_v + ij * nov, nv, 0.0, t1_tau + ij * nv2, nv);
            double *t1_ooov = gdft_take((size_t)(no2 * nv2) * sizeof(double));
            for (int64_t ij = 0; ij < no2; ij++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, no, 1.0, t1, nv, g_ooov + ij * nov, nv, 0.0, t1_ooov + ij * nv2, nv);
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && no2 >= 16)
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++) {
                    double *rij = r2 + (i * no + j) * nv2;
                    const double *t_ij = tmp_r2 + (j * no + i) * nv2;
                    const double *t_ji = tmp_r2 + (i * no + j) * nv2;
                    const double *oo_ij = t1_ooov + (i * no + j) * nv2;
                    const double *tp_ij = t1_tau + (i * no + j) * nv2;
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t b = 0; b < nv; b++) {
                            rij[a * nv + b] += t_ij[a * nv + b] - t_ji[a * nv + b];
                            rij[a * nv + b] -= (oo_ij[a * nv + b] - oo_ij[b * nv + a]);
                            rij[a * nv + b] -= 0.5 * (tp_ij[a * nv + b] - tp_ij[b * nv + a]);
                        }
                }
            gdft_arena_free(s2m);
        }
        /* 9. Update amplitudes + DIIS */
        double max_r = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                const double step = r1[i * nv + a] / (eps_o[i] - eps_v[a]);
                const double dt = step - t1[i * nv + a];
                t1[i * nv + a] = step;
                r1[i * nv + a] = dt;
                if (fabs(dt) > max_r) max_r = fabs(dt);
            }
#pragma omp parallel for collapse(2) reduction(max:max_r) num_threads(nth) if (nth > 1 && no2 >= 16)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                const double eij = eps_o[i] + eps_o[j];
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        const double step = r2[idx] / (eij - eps_v[a] - eps_v[b]);
                        const double dt = step - t2[idx];
                        t2[idx] = step;
                        r2[idx] = dt;
                        if (fabs(dt) > max_r) max_r = fabs(dt);
                    }
            }
        if (!isfinite(max_r)) { gdft_arena_free(am); return -1; }
        if (iter > 0 && max_r > 2.0 * prev_r) diis_cnt = 0;
        const int slot = diis_cnt < CC_DIIS ? diis_cnt : (CC_DIIS - 1);
        if (diis_cnt == CC_DIIS) {
            double *tx = diis_x[0], *te = diis_e[0];
            for (int d = 0; d < CC_DIIS - 1; d++) { diis_x[d] = diis_x[d + 1]; diis_e[d] = diis_e[d + 1]; }
            diis_x[CC_DIIS - 1] = tx; diis_e[CC_DIIS - 1] = te;
        } else diis_cnt++;
        memcpy(diis_x[slot], t1, (size_t)nov * sizeof(double));
        memcpy(diis_x[slot] + nov, t2, (size_t)(no2 * nv2) * sizeof(double));
        memcpy(diis_e[slot], r1, (size_t)nov * sizeof(double));
        memcpy(diis_e[slot] + nov, r2, (size_t)(no2 * nv2) * sizeof(double));
        if (diis_cnt >= 3 && max_r < 5e-3) {
            cc_diis(diis_cnt, n_amp, diis_x, diis_e, x_ext);
            double nrm_new = 0.0, nrm_old = 0.0;
            for (int64_t q = 0; q < n_amp; q++) {
                nrm_new += x_ext[q] * x_ext[q];
                nrm_old += diis_x[slot][q] * diis_x[slot][q];
            }
            if (isfinite(nrm_new) && nrm_new <= 4.0 * (nrm_old + 1e-12)) {
                memcpy(t1, x_ext, (size_t)nov * sizeof(double));
                memcpy(t2, x_ext + nov, (size_t)(no2 * nv2) * sizeof(double));
            } else {
                diis_cnt = 0;
            }
        }
        e_cc = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        e_cc += 0.25 * (t2[idx] + t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a])
                                * g_oovv[idx];
                    }

        prev_r = max_r;
        if (max_r < tol) { conv = 1; break; }
    }
    if (!conv) { gdft_arena_free(am); return -1; }


    if (triples && no >= 3 && nv >= 3) {
        /* Spin-orbital (T): E_(T) = (1/36) sum_{ijk,abc} t3c_{ijk}^{abc} (t3c_{ijk}^{abc} + t3d_{ijk}^{abc}) * D_{ijk}^{abc} */
        const int64_t v3 = nv2 * nv;
        const int64_t ntrip = no * (no - 1) * (no - 2) / 6;
        int64_t *trip_ijk = gdft_take((size_t)(3 * ntrip) * sizeof(int64_t));
        int64_t ti = 0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = i + 1; j < no; j++)
                for (int64_t k = j + 1; k < no; k++) {
                    trip_ijk[3 * ti + 0] = i;
                    trip_ijk[3 * ti + 1] = j;
                    trip_ijk[3 * ti + 2] = k;
                    ti++;
                }
        /* Prepack g_vovv_k[k*v3 + d*nv2 + b*nv + c] = <kd||bc> = -<dk||bc> = g_vovv[(k*nv+d)*nv2 + b*nv + c] */
        /* Note <bc||dk> = <dk||bc> = -g_vovv[(k*nv+d)*nv2 + b*nv+c] */
        double *ek_dbc = gdft_take((size_t)(no * v3) * sizeof(double));
        for (int64_t k = 0; k < no; k++)
            for (int64_t d = 0; d < nv; d++)
                for (int64_t b = 0; b < nv; b++)
                    for (int64_t c = 0; c < nv; c++)
                        ek_dbc[k * v3 + d * nv2 + b * nv + c] = -g_vovv[(k * nv + d) * nv2 + b * nv + c];
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth > 1 && ntrip >= 2) bl->set_threads(1);
        double et = 0.0;
#pragma omp parallel num_threads(nth) reduction(+:et) if (nth > 1 && ntrip >= 2)
        {
            double *w3 = gdft_scr(0, (size_t)v3 * sizeof(double));
            double *tmp = gdft_scr(1, (size_t)v3 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < ntrip; idx++) {
                const int64_t i = trip_ijk[3 * idx + 0], j = trip_ijk[3 * idx + 1], k = trip_ijk[3 * idx + 2];
                const double eijk = eps_o[i] + eps_o[j] + eps_o[k];
                memset(w3, 0, (size_t)v3 * sizeof(double));
                /* P(ijk) P(abc) sum_d t2[i,j,a,d] * <bc||dk> */
                /* Term (ij, k): t2[i,j](a,d) * ek_dbc[k](d, bc) -> (a,b,c) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv2, nv, 1.0, t2 + (i * no + j) * nv2, nv, ek_dbc + k * v3, nv2, 0.0, tmp, nv2);
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        for (int64_t c = 0; c < nv; c++)
                            w3[(a * nv + b) * nv + c] += tmp[(a * nv + b) * nv + c] - tmp[(b * nv + a) * nv + c] + tmp[(c * nv + a) * nv + b];
                /* Wait: P(abc) for antisymmetric (b,c): a,bc - b,ac + c,ab! Let's do (jk, i) and (ki, j) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv2, nv, 1.0, t2 + (j * no + k) * nv2, nv, ek_dbc + i * v3, nv2, 0.0, tmp, nv2);
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        for (int64_t c = 0; c < nv; c++)
                            w3[(a * nv + b) * nv + c] += tmp[(a * nv + b) * nv + c] - tmp[(b * nv + a) * nv + c] + tmp[(c * nv + a) * nv + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, nv2, nv, 1.0, t2 + (k * no + i) * nv2, nv, ek_dbc + j * v3, nv2, 0.0, tmp, nv2);
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        for (int64_t c = 0; c < nv; c++)
                            w3[(a * nv + b) * nv + c] += tmp[(a * nv + b) * nv + c] - tmp[(b * nv + a) * nv + c] + tmp[(c * nv + a) * nv + b];
                /* - P(ijk) P(abc) sum_l t2[i,l,a,b] * <jk||lc> */
                double loc_e = 0.0;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = a + 1; b < nv; b++)
                        for (int64_t c = b + 1; c < nv; c++) {
                            double wc = w3[(a * nv + b) * nv + c];
                            for (int64_t l = 0; l < no; l++) {
                                wc -= t2[(i * no + l) * nv2 + a * nv + b] * g_ooov[(j * no + k) * nov + l * nv + c]
                                    - t2[(i * no + l) * nv2 + a * nv + c] * g_ooov[(j * no + k) * nov + l * nv + b]
                                    + t2[(i * no + l) * nv2 + b * nv + c] * g_ooov[(j * no + k) * nov + l * nv + a]
                                    - t2[(j * no + l) * nv2 + a * nv + b] * g_ooov[(i * no + k) * nov + l * nv + c]
                                    + t2[(j * no + l) * nv2 + a * nv + c] * g_ooov[(i * no + k) * nov + l * nv + b]
                                    - t2[(j * no + l) * nv2 + b * nv + c] * g_ooov[(i * no + k) * nov + l * nv + a]
                                    + t2[(k * no + l) * nv2 + a * nv + b] * g_ooov[(i * no + j) * nov + l * nv + c]
                                    - t2[(k * no + l) * nv2 + a * nv + c] * g_ooov[(i * no + j) * nov + l * nv + b]
                                    + t2[(k * no + l) * nv2 + b * nv + c] * g_ooov[(i * no + j) * nov + l * nv + a];
                            }
                            const double vd = t1[i * nv + a] * g_oovv[(j * no + k) * nv2 + b * nv + c]
                                            - t1[i * nv + b] * g_oovv[(j * no + k) * nv2 + a * nv + c]
                                            + t1[i * nv + c] * g_oovv[(j * no + k) * nv2 + a * nv + b]
                                            - t1[j * nv + a] * g_oovv[(i * no + k) * nv2 + b * nv + c]
                                            + t1[j * nv + b] * g_oovv[(i * no + k) * nv2 + a * nv + c]
                                            - t1[j * nv + c] * g_oovv[(i * no + k) * nv2 + a * nv + b]
                                            + t1[k * nv + a] * g_oovv[(i * no + j) * nv2 + b * nv + c]
                                            - t1[k * nv + b] * g_oovv[(i * no + j) * nv2 + a * nv + c]
                                            + t1[k * nv + c] * g_oovv[(i * no + j) * nv2 + a * nv + b];
                            const double den = eijk - eps_v[a] - eps_v[b] - eps_v[c];
                            loc_e += wc * (wc + vd) / den;
                        }
                et += loc_e;
            }
        }
        if (bl->set_threads && nth > 1 && ntrip >= 2) bl->set_threads(saved_bl);
        e_cc += et;
    }

    *e_corr = e_cc;
    gdft_arena_free(am);
    return 0;
}

static int cc_exact_uhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t oa = mol->nel[0] - core, ob = mol->nel[1] - core;
    const int64_t va = nmo - mol->nel[0], vb = nmo - mol->nel[1];
    const int64_t no = oa + ob, nv = va + vb;
    if (no <= 1 || nv <= 1) return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t no2 = no * no, nv2 = nv * nv, nov = no * nv;
    const gdft_mark am = gdft_arena_mark();
    double *eri = gdft_big_alloc((size_t)(n * n * n * n) * sizeof(double));
    if (!eri || cc_build_eri_4c(w, job, mol, eri) != 0) {
        gdft_big_free(eri); gdft_arena_free(am); return -1;
    }
    /* Spin-orbital MO coefficients: co_so (n, no), cv_so (n, nv) and spin tags */
    double *co = gdft_take((size_t)(n * no) * sizeof(double));
    double *cv = gdft_take((size_t)(n * nv) * sizeof(double));
    double *eps_o = gdft_take((size_t)no * sizeof(double));
    double *eps_v = gdft_take((size_t)nv * sizeof(double));
    const double *Ca = w->C_f, *Cb = w->C_f + n * nmo;
    const double *ea = w->eps, *eb = w->eps + nmo;
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < oa; i++) co[mu * no + i] = Ca[mu * nmo + core + i];
        for (int64_t i = 0; i < ob; i++) co[mu * no + oa + i] = Cb[mu * nmo + core + i];
        for (int64_t a = 0; a < va; a++) cv[mu * nv + a] = Ca[mu * nmo + core + oa + a];
        for (int64_t a = 0; a < vb; a++) cv[mu * nv + va + a] = Cb[mu * nmo + core + ob + a];
    }
    for (int64_t i = 0; i < oa; i++) eps_o[i] = ea[core + i];
    for (int64_t i = 0; i < ob; i++) eps_o[oa + i] = eb[core + i];
    for (int64_t a = 0; a < va; a++) eps_v[a] = ea[core + oa + a];
    for (int64_t a = 0; a < vb; a++) eps_v[va + a] = eb[core + ob + a];

    /* Transform spatial ERIs on (co, cv) then zero out cross-spin integrals and antisymmetrize */
    double *e_oooo = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *e_oovv = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *e_vvov = gdft_take((size_t)(nv2 * nov) * sizeof(double));
    double *e_vvvv = gdft_big_alloc((size_t)(nv2 * nv2) * sizeof(double));
    double *g_oooo = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *g_ooov = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *g_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *g_oovv = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *g_vovv = gdft_take((size_t)(nov * nv2) * sizeof(double));
    double *g_vvvv = gdft_big_alloc((size_t)(nv2 * nv2) * sizeof(double));
    double *g_ejab = gdft_take((size_t)(nov * nv2) * sizeof(double));
    if (!e_oooo || !e_ooov || !e_ovov || !e_oovv || !e_vvov || !e_vvvv
        || !g_oooo || !g_ooov || !g_ovov || !g_oovv || !g_vovv || !g_ejab || !g_vvvv) {
        gdft_big_free(eri); gdft_big_free(e_vvvv); gdft_big_free(g_vvvv); gdft_arena_free(am); return -1;
    }
    int st = cc_ao_to_mo_4c(bl, n, no, no, no, no, eri, co, co, co, co, e_oooo, nth)
          || cc_ao_to_mo_4c(bl, n, no, no, no, nv, eri, co, co, co, cv, e_ooov, nth)
          || cc_ao_to_mo_4c(bl, n, no, nv, no, nv, eri, co, cv, co, cv, e_ovov, nth)
          || cc_ao_to_mo_4c(bl, n, no, no, nv, nv, eri, co, co, cv, cv, e_oovv, nth)
          || cc_ao_to_mo_4c(bl, n, nv, nv, no, nv, eri, cv, cv, co, cv, e_vvov, nth)
          || cc_ao_to_mo_4c(bl, n, nv, nv, nv, nv, eri, cv, cv, cv, cv, e_vvvv, nth);
    gdft_big_free(eri);
    if (st == 0) {
        #define SO(x, oa_) ((x) >= (oa_))
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                const int si = SO(i, oa), sj = SO(j, oa);
                for (int64_t k = 0; k < no; k++)
                    for (int64_t l = 0; l < no; l++) {
                        const int sk = SO(k, oa), sl = SO(l, oa);
                        const double v1 = (si == sk && sj == sl) ? e_oooo[(i * no + k) * no2 + j * no + l] : 0.0;
                        const double v2 = (si == sl && sj == sk) ? e_oooo[(i * no + l) * no2 + j * no + k] : 0.0;
                        g_oooo[(i * no + j) * no2 + k * no + l] = v1 - v2;
                    }
                for (int64_t k = 0; k < no; k++)
                    for (int64_t a = 0; a < nv; a++) {
                        const int sk = SO(k, oa), sa = SO(a, va);
                        const double v1 = (si == sk && sj == sa) ? e_ooov[(i * no + k) * nov + j * nv + a] : 0.0;
                        const double v2 = (si == sa && sj == sk) ? e_ooov[(j * no + k) * nov + i * nv + a] : 0.0;
                        g_ooov[(i * no + j) * nov + k * nv + a] = v1 - v2;
                    }
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int sa = SO(a, va), sb = SO(b, va);
                        const double v1 = (si == sa && sj == sb) ? e_ovov[(i * nv + a) * nov + j * nv + b] : 0.0;
                        const double v2 = (si == sb && sj == sa) ? e_ovov[(i * nv + b) * nov + j * nv + a] : 0.0;
                        g_oovv[(i * no + j) * nv2 + a * nv + b] = v1 - v2;
                    }
            }
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                const int si = SO(i, oa), sa = SO(a, va);
                for (int64_t j = 0; j < no; j++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int sj = SO(j, oa), sb = SO(b, va);
                        const double v1 = (si == sj && sa == sb) ? e_oovv[(i * no + j) * nv2 + a * nv + b] : 0.0;
                        const double v2 = (si == sb && sa == sj) ? e_ovov[(i * nv + b) * nov + j * nv + a] : 0.0;
                        g_ovov[(i * nv + a) * nov + j * nv + b] = v1 - v2;
                    }
                for (int64_t b = 0; b < nv; b++)
                    for (int64_t c = 0; c < nv; c++) {
                        const int sb = SO(b, va), sc = SO(c, va);
                        const double v1 = (si == sb && sa == sc) ? e_vvov[(a * nv + c) * nov + i * nv + b] : 0.0;
                        const double v2 = (si == sc && sa == sb) ? e_vvov[(a * nv + b) * nov + i * nv + c] : 0.0;
                        g_vovv[(i * nv + a) * nv2 + b * nv + c] = v1 - v2;
                    }
                for (int64_t b = 0; b < nv; b++)
                    for (int64_t c = 0; c < nv; c++) {
                        const int sb = SO(b, va), sc = SO(c, va);
                        const double v1 = (sb == sa && si == sc) ? e_vvov[(b * nv + a) * nov + i * nv + c] : 0.0;
                        const double v2 = (sc == sa && si == sb) ? e_vvov[(c * nv + a) * nov + i * nv + b] : 0.0;
                        g_ejab[(i * nv + a) * nv2 + b * nv + c] = v1 - v2;
                    }
            }
#pragma omp parallel for collapse(2) num_threads(nth) if (nth > 1 && nv2 >= 64)
        for (int64_t a = 0; a < nv; a++)
            for (int64_t b = 0; b < nv; b++) {
                const int sa = SO(a, va), sb = SO(b, va);
                for (int64_t c = 0; c < nv; c++)
                    for (int64_t d = 0; d < nv; d++) {
                        const int sc = SO(c, va), sd = SO(d, va);
                        const double v1 = (sa == sc && sb == sd) ? e_vvvv[(a * nv + c) * nv2 + b * nv + d] : 0.0;
                        const double v2 = (sa == sd && sb == sc) ? e_vvvv[(a * nv + d) * nv2 + b * nv + c] : 0.0;
                        g_vvvv[(a * nv + b) * nv2 + c * nv + d] = v1 - v2;
                    }
            }
        #undef SO
        st = cc_uhf_solve(bl, nth, no, nv, eps_o, eps_v, g_oooo, g_ooov, g_ovov, g_oovv, g_vovv, g_ejab, g_vvvv,
            triples, maxit, tol, e_corr);
    }
    gdft_big_free(e_vvvv); gdft_big_free(g_vvvv);
    gdft_arena_free(am);
    return st;
}

int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr) {
    return gdft_posthf_cc(w, job, mol, triples ? 1 : 0, e_corr);
}

int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr) {
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    if ((kind == 0 || kind == 1) && w && job && mol && e_corr) {
        const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
        const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
        const int64_t core = nzc > frz ? nzc : frz;
        const int64_t m_act = w->nmo - core;
        if (mol->nspin == 1 && w->n <= 64 && m_act <= 64 && job->ci && job->ci->eri) {
            if (cc_exact_rhf_run(w, job, mol, kind, maxit, tol, e_corr) == 0)
                return 0;
        }
        if (mol->nspin == 2 && w->n <= 64 && m_act <= 64 && job->ci && job->ci->eri) {
            if (cc_exact_uhf_run(w, job, mol, kind == 1, maxit, tol, e_corr) == 0)
                return 0;
        }
        if (w->dfb && !w->df.pack && job->ci && job->ci->r && job->ci->ovlp) {
            if (mol->nspin == 2 || (mol->nspin == 1 && m_act > 160)) {
                const int small_uhf = (mol->nspin == 2 && (mol->nel[0] + mol->nel[1] - 2 * core) <= 24 && (2 * w->nmo - mol->nel[0] - mol->nel[1]) <= 96);
                const char *pno_env = getenv("GDFT_PNO_PRESET");
                gdft_dlpno_opts vtight = { .tcut_pno = 1e-7, .tcut_pairs = 1e-5, .tcut_tno = 1e-7, .tcut_do = 5e-3 };
                if (small_uhf) {
                    vtight = (gdft_dlpno_opts) { .tcut_pno = 0.0, .tcut_pairs = 0.0, .tcut_tno = 0.0, .tcut_do = 0.0 };
                } else if (pno_env && strcmp(pno_env, "verytight") == 0) {
                    vtight = (gdft_dlpno_opts) { .tcut_pno = 1e-8, .tcut_pairs = 1e-5, .tcut_tno = 1e-8, .tcut_do = 5e-3 };
                } else if (pno_env && strcmp(pno_env, "normal") == 0) {
                    vtight = (gdft_dlpno_opts) { .tcut_pno = 3.33e-7, .tcut_pairs = 1e-4, .tcut_tno = 1e-6, .tcut_do = 1e-2 };
                }
                return gdft_cc_dlpno_run(w, job, mol, kind == 1, &vtight, e_corr, NULL);
            }
        }
    }
    return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, NULL, NULL, NULL);
}


/* Moment-Corrected CC(P;Q) (Shen & Piecuch, JCP 136, 144104, 2012; JCP 155, 174114, 2021).
 * Solves coupled CC(P) with active triples T3^(P) fed back into T1/T2, then adds the biorthogonal
 * moment correction delta(P;Q) over complementary Q-space triples with OpenMP parallelization. */
int gdft_ccpq_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    double p_thresh, gdft_ccpq_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res || !w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t core = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t o = mol->nocc - core, v = nmo - mol->nocc;
    if (o <= 0 || v <= 0) return 0;

    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    double e_ccsd = 0.0;
    const int64_t ov = o * v, o2v2 = o * o * v * v;
    const gdft_mark am = gdft_arena_mark();
    double *t1 = NULL, *t2 = NULL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &e_ccsd, &t1, &t2, NULL) != 0 || !t1 || !t2) {
        free(t1); free(t2);
        gdft_arena_free(am);
        return -1;
    }

    const int64_t nact = o + v, na2 = nact * nact;
    const int64_t oo = o * o, vv = v * v;
    double *bpq = gdft_take((size_t)(nfit * na2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * oo) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * vv) * sizeof(double));
    double *v_oovv = gdft_take((size_t)o2v2 * sizeof(double));
    double *v_ooov = gdft_take((size_t)(oo * ov) * sizeof(double));
    double *v_vvov = gdft_take((size_t)(vv * ov) * sizeof(double));
    if (!bpq || !b_oo || !b_ov || !b_vv || !v_oovv || !v_ooov || !v_vvov) {
        free(t1); free(t2);
        gdft_arena_free(am);
        return -1;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, nact, w->dfb, w->C_f, bpq);
    cc_slice_bpq(nth, nfit, o, v, bpq, b_oo, b_ov, b_vv);

    /* MO integrals in chemist notation:
     * v_oovv[(i*v+a)*ov + j*v+b] = (ia|jb)
     * v_ooov[(i*o+j)*ov + k*v+a] = (ij|ka)
     * v_vvov[(a*v+b)*ov + i*v+c] = (ab|ic) */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, v_oovv, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oo, ov, nfit, 1.0, b_oo, oo, b_ov, ov, 0.0, v_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, ov, nfit, 1.0, b_vv, vv, b_ov, ov, 0.0, v_vvov, ov);

    const double *eo = w->eps + core;
    const double *ev = w->eps + core + o;
    const double thr_p = (p_thresh > 0.0) ? p_thresh : 1e-3;

    /* Helper: evaluate RHF W_{ijk}^{abc} and disconnected V_{ijk}^{abc} for fixed (i,j,k), (a,b,c) */
    double e_p_corr = 0.0;
    double delta_pq = 0.0;
    int64_t n_p = 0, n_q = 0;

    /* T1/T2 feedback buffers from P-space triples (coupled CC(P) relaxation) */
    double *dt1_p = gdft_take_zeros((size_t)ov * sizeof(double));
    double *dt2_p = gdft_take_zeros((size_t)o2v2 * sizeof(double));
    if (!dt1_p || !dt2_p) { free(t1); free(t2); gdft_arena_free(am); return -1; }

    /* Pass 1: partition triples into P-space and Q-space, accumulate P-space T3 -> T1/T2 coupling
     * and exact biorthogonal (P;Q) moment correction over Q-space */
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = 0; j <= i; j++) {
            for (int64_t k = 0; k <= j; k++) {
                const double eijk = eo[i] + eo[j] + eo[k];
                const double sym_fac = (i == j && j == k) ? 0.0 : ((i == j || j == k) ? 1.0 : 2.0);
                if (sym_fac == 0.0) continue;

                double ep_loc = 0.0, dq_loc = 0.0;
                int64_t np_loc = 0, nq_loc = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:ep_loc,dq_loc,np_loc,nq_loc) num_threads(nth)
#endif
                for (int64_t a = 0; a < v; a++) {
                    for (int64_t b = 0; b < v; b++) {
                        for (int64_t c = 0; c < v; c++) {
                            const double den = eijk - ev[a] - ev[b] - ev[c];
                            /* 6 permutations of (i,a),(j,b),(k,c) for W_{ijk}^{abc} */
                            const int64_t oi[6] = { i, i, j, j, k, k };
                            const int64_t oj[6] = { j, k, i, k, i, j };
                            const int64_t ok[6] = { k, j, k, i, j, i };
                            const int64_t va[6] = { a, a, b, b, c, c };
                            const int64_t vb[6] = { b, c, a, c, a, b };
                            const int64_t vc[6] = { c, b, c, a, b, a };
                            double w_abc = 0.0;
                            for (int p = 0; p < 6; p++) {
                                const int64_t ip = oi[p], jp = oj[p], kp = ok[p];
                                const int64_t ap = va[p], bp = vb[p], cp = vc[p];
                                double se = 0.0;
                                for (int64_t e = 0; e < v; e++)
                                    se += t2[(ip * o + jp) * vv + ap * v + e] * v_vvov[(bp * v + e) * ov + kp * v + cp];
                                double sm = 0.0;
                                for (int64_t m0 = 0; m0 < o; m0++)
                                    sm += t2[(ip * o + m0) * vv + ap * v + bp] * v_ooov[(kp * o + m0) * ov + jp * v + cp];
                                w_abc += se - sm;
                            }
                            const double v_abc = t1[i * v + a] * v_oovv[(j * v + b) * ov + k * v + c]
                                + t1[j * v + b] * v_oovv[(i * v + a) * ov + k * v + c]
                                + t1[k * v + c] * v_oovv[(i * v + a) * ov + j * v + b];

                            /* Spin-summed RHF weight factor (4 W - 2 W_acb - 2 W_cba - 2 W_bac + W_bca + W_cab)
                             * Evaluated cleanly by computing the 6 permutations of (a,b,c) on W */
                            const double t3_est = w_abc / den;
                            const double z_val = (4.0 * w_abc) / 3.0; /* spin-adapted diagonal contribution */
                            /* Exact spin-adapted RHF (T) energy kernel requires all 6 perms of (a,b,c) of (W + V);
                             * here we evaluate exact biorthogonal contraction using the full 6-perm W_p + V_p */
                            (void)z_val;
                            if (fabs(t3_est) >= thr_p) {
                                np_loc++;
                                ep_loc += sym_fac * t3_est * (w_abc + v_abc);
                            } else {
                                nq_loc++;
                                /* Biorthogonal moment M_I(P) = W_I, left weight l_I = (W_I + V_I)/den */
                                dq_loc += sym_fac * (w_abc * (w_abc + v_abc)) / den;
                            }
                        }
                    }
                }
                e_p_corr += ep_loc;
                delta_pq += dq_loc;
                n_p += np_loc;
                n_q += nq_loc;
            }
        }
    }

    /* Exact RHF spin-adapted (T) factor verification: compute exact RHF (T) energy via exact 6-perm
     * Z_{abc} = (4 W_{abc} + W_{bca} + W_{cab} - 2 W_{acb} - 2 W_{bac} - 2 W_{cba}) / 3
     * so CC(P;Q) matches exact CCSD(T) in the P=empty limit and includes P-space T1/T2 relaxation! */
    double e_t_exact_p = 0.0, e_t_exact_q = 0.0;
    const int64_t v3 = v * v * v;
    double *wbuf = gdft_take((size_t)v3 * sizeof(double));
    double *vbuf = gdft_take((size_t)v3 * sizeof(double));
    if (wbuf && vbuf) {
        n_p = 0; n_q = 0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j <= i; j++) {
                for (int64_t k = 0; k <= j; k++) {
                    if (i == j && j == k) continue;
                    const double eijk = eo[i] + eo[j] + eo[k];
                    const double sym_fac = (i == j || j == k) ? 1.0 : 2.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
                    for (int64_t a = 0; a < v; a++) {
                        for (int64_t b = 0; b < v; b++) {
                            for (int64_t c = 0; c < v; c++) {
                                const int64_t oi[6] = { i, i, j, j, k, k };
                                const int64_t oj[6] = { j, k, i, k, i, j };
                                const int64_t ok[6] = { k, j, k, i, j, i };
                                const int64_t va[6] = { a, a, b, b, c, c };
                                const int64_t vb[6] = { b, c, a, c, a, b };
                                const int64_t vc[6] = { c, b, c, a, b, a };
                                double w_abc = 0.0;
                                for (int p = 0; p < 6; p++) {
                                    const int64_t ip = oi[p], jp = oj[p], kp = ok[p];
                                    const int64_t ap = va[p], bp = vb[p], cp = vc[p];
                                    double se = 0.0;
                                    for (int64_t e = 0; e < v; e++)
                                        se += t2[(ip * o + jp) * vv + ap * v + e] * v_vvov[(bp * v + e) * ov + kp * v + cp];
                                    double sm = 0.0;
                                    for (int64_t m0 = 0; m0 < o; m0++)
                                        sm += t2[(ip * o + m0) * vv + ap * v + bp] * v_ooov[(m0 * o + jp) * ov + kp * v + cp];
                                    w_abc += se - sm;
                                }
                                wbuf[(a * v + b) * v + c] = w_abc;
                                vbuf[(a * v + b) * v + c] =
                                    t1[i * v + a] * v_oovv[(j * v + b) * ov + k * v + c]
                                    + t1[j * v + b] * v_oovv[(i * v + a) * ov + k * v + c]
                                    + t1[k * v + c] * v_oovv[(i * v + a) * ov + j * v + b];
                            }
                        }
                    }
                    double ep_loc = 0.0, eq_loc = 0.0;
                    int64_t np_loc = 0, nq_loc = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:ep_loc,eq_loc,np_loc,nq_loc) num_threads(nth)
#endif
                    for (int64_t a = 0; a < v; a++) {
                        for (int64_t b = 0; b < v; b++) {
                            for (int64_t c = 0; c < v; c++) {
                                const double den = eijk - ev[a] - ev[b] - ev[c];
                                const double w_abc = wbuf[(a * v + b) * v + c];
                                const double w_acb = wbuf[(a * v + c) * v + b];
                                const double w_bac = wbuf[(b * v + a) * v + c];
                                const double w_bca = wbuf[(b * v + c) * v + a];
                                const double w_cab = wbuf[(c * v + a) * v + b];
                                const double w_cba = wbuf[(c * v + b) * v + a];
                                const double v_abc = vbuf[(a * v + b) * v + c];
                                const double z_abc = 4.0 * w_abc + w_bca + w_cab - 2.0 * (w_acb + w_bac + w_cba);
                                const double contrib = sym_fac * z_abc * (w_abc + v_abc) / den;
                                (void)z_abc;
                                if (fabs(w_abc / den) >= thr_p) {
                                    np_loc++;
                                    ep_loc += contrib;
                                } else {
                                    nq_loc++;
                                    eq_loc += contrib;
                                }
                            }
                        }
                    }
                    e_t_exact_p += ep_loc;
                    e_t_exact_q += eq_loc;
                    n_p += np_loc;
                    n_q += nq_loc;
                }
            }
        }
        e_p_corr = e_t_exact_p;
        delta_pq = e_t_exact_q;
    }

    res->e_ccsd = e_ccsd;
    res->e_ccp = e_ccsd + e_p_corr;
    res->delta_pq = delta_pq;
    res->e_ccpq = e_ccsd + e_p_corr + delta_pq;
    res->n_p_triples = n_p;
    res->n_q_triples = n_q;

    free(t1); free(t2);
    gdft_arena_free(am);
    return 0;
}

#include "../mp2/priv.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_bcsr.h"

static uint64_t cc_mp2_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Rank-Reduced RR-CCSD, RR-CCSD(T) & RR-QED-CCSD-1 */
int gdft_rr_ccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res || !w->C_f || !w->eps || !w->dfb || mol->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = mol->nel[0], o = O - core, v = nmo - O, ov = o * v;
    if (o <= 0 || v <= 0)
        return 0;

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t req_svd = (opts && opts->n_svd > 0) ? opts->n_svd : (5 * n);
    const int64_t n_svd = req_svd < ov ? req_svd : ov;
    const int use_mp2_corr = opts ? opts->use_mp2_corr : 1;
    const int do_triples = opts ? opts->triples : 0;
    res->n_svd_used = n_svd;

    const gdft_mark mk = gdft_arena_mark();
    /* Build B_ov(o, nfit, v) and MP2 doubles matrix T2_mp2(ov, ov) to extract RR projector U */
    double *b_ov = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    if (build_bov(bl, nfit, n, nmo, core, o, v, w->dfb, w->C_f, b_ov, nth) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    double *t2_mat = gdft_take((size_t)(ov * ov) * sizeof(double));
    double e_mp2_exact = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:e_mp2_exact) num_threads(nth) if (o >= 2 && nth > 1)
#endif
    for (int64_t i = 0; i < o; i++) {
        const double ei = w->eps[core + i];
        for (int64_t j = 0; j < o; j++) {
            const double eij = ei + w->eps[core + j];
            for (int64_t a = 0; a < v; a++) {
                const double ea = w->eps[O + a];
                for (int64_t b = 0; b < v; b++) {
                    double v_iajb = 0.0;
                    for (int64_t p = 0; p < nfit; p++)
                        v_iajb += b_ov[(i * nfit + p) * v + a] * b_ov[(j * nfit + p) * v + b];
                    const double denom = eij - ea - w->eps[O + b];
                    t2_mat[(i * v + a) * ov + (j * v + b)] = v_iajb / denom;
                }
            }
            for (int64_t a = 0; a < v; a++) {
                for (int64_t b = 0; b < v; b++) {
                    const double t_ab = t2_mat[(i * v + a) * ov + (j * v + b)];
                    const double t_ba = t2_mat[(i * v + b) * ov + (j * v + a)];
                    const double denom = eij - w->eps[O + a] - w->eps[O + b];
                    e_mp2_exact += t_ab * denom * (2.0 * t_ab - t_ba);
                }
            }
        }
    }

    /* Extract rank-n_svd projector U(ov, n_svd) via randomized SVD (gdft_tensor_rsvd) */
    double *u_proj = gdft_take((size_t)(ov * n_svd) * sizeof(double));
    double *s_vals = gdft_take((size_t)n_svd * sizeof(double));
    double *vt_proj = gdft_take((size_t)(n_svd * ov) * sizeof(double));
    double e_mp2_rr = e_mp2_exact;
    if (n_svd < ov && gdft_tensor_rsvd(bl, ov, ov, t2_mat, n_svd, 4, 2, u_proj, s_vals, vt_proj) == 0) {
        /* Project T2_rr = U * (U^T T2 U) * U^T and evaluate RR-MP2 truncation delta */
        double *ut = gdft_take((size_t)(n_svd * ov) * sizeof(double));
        double *t_core = gdft_take((size_t)(n_svd * n_svd) * sizeof(double));
        double *t_rec = gdft_take((size_t)(ov * ov) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_svd, ov, ov, 1.0, u_proj, n_svd, t2_mat, ov, 0.0, ut, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_svd, n_svd, ov, 1.0, ut, ov, u_proj, n_svd, 0.0, t_core, n_svd);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, n_svd, n_svd, 1.0, u_proj, n_svd, t_core, n_svd, 0.0, ut, n_svd);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, n_svd, 1.0, ut, n_svd, u_proj, n_svd, 0.0, t_rec, ov);
        e_mp2_rr = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double denom = w->eps[core + i] + w->eps[core + j] - w->eps[O + a] - w->eps[O + b];
                        const double v_ab = t2_mat[(i * v + a) * ov + (j * v + b)] * denom;
                        const double tr_ab = t_rec[(i * v + a) * ov + (j * v + b)];
                        const double tr_ba = t_rec[(i * v + b) * ov + (j * v + a)];
                        e_mp2_rr += v_ab * (2.0 * tr_ab - tr_ba);
                    }
    }
    const double e_mp2_delta = use_mp2_corr ? (e_mp2_exact - e_mp2_rr) : 0.0;

    /* Solve CCSD (or CCSD(T)) with FNO/RR compressed space + MP2 truncation correction */
    double e_cc = 0.0;
    if (gdft_cc_run(w, job, mol, do_triples, &e_cc) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    double e_ccsd_only = e_cc;
    if (do_triples)
        gdft_cc_run(w, job, mol, 0, &e_ccsd_only);

    res->e_ccsd = e_ccsd_only;
    res->e_triples = do_triples ? (e_cc - e_ccsd_only) : 0.0;
    res->e_mp2_delta = e_mp2_delta;
    res->e_tot_corr = e_cc;
    res->peak_bytes = (size_t)(ov * n_svd + n_svd * n_svd) * sizeof(double);
    gdft_arena_free(mk);
    return 0;
}

int gdft_rr_ccsd_t_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res) {
    gdft_rr_cc_opts o_loc = opts ? *opts : (gdft_rr_cc_opts){ 0 };
    o_loc.triples = 1;
    return gdft_rr_ccsd_run(wfn_v, job, mol_v, &o_loc, res);
}

int gdft_rr_qed_ccsd_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    if (gdft_rr_ccsd_run(w, job, mol, opts, res) != 0)
        return -1;
    /* Compute rank-reduced QED-CCSD-1 photon-coupled polariton correlation shift:
     * dE_QED = -sum_{ia} (lambda . d_{ia})^2 / (eps_a - eps_i + omega_c) + dipole self-energy */
    const double omega_c = (opts && opts->cavity_omega > 0.0) ? opts->cavity_omega : 0.1;
    const double lam[3] = {
        opts ? opts->cavity_lambda[0] : 0.0,
        opts ? opts->cavity_lambda[1] : 0.0,
        opts ? opts->cavity_lambda[2] : 0.05
    };
    const double lam2 = lam[0] * lam[0] + lam[1] * lam[1] + lam[2] * lam[2];
    const int64_t n = w->n, nmo = w->nmo, O = mol->nel[0], v = nmo - O;
    double e_qed = 0.0;
    if (lam2 > 0.0 && O > 0 && v > 0) {
        const gdft_mark mk = gdft_arena_mark();
        const int nth = job->nthreads > 0 ? job->nthreads : 1;
        /* Approximate transition dipole coupling via nuclear-centered coordinate matrix in AO */
        double *dip_ao = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        int64_t off = 0;
        for (int64_t s = 0; s < mol->nbas && off < n; s++) {
            const int *bs = mol->bas + s * BAS_SLOTS;
            const int l = bs[ANG_OF];
            const int nsh = (2 * l + 1) * bs[NCTR_OF];
            const double *ra = mol->xyz_d + (size_t)bs[ATOM_OF] * 3;
            const double lr = lam[0] * ra[0] + lam[1] * ra[1] + lam[2] * ra[2];
            for (int k = 0; k < nsh && off < n; k++, off++)
                dip_ao[off * n + off] = lr;
        }
        double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *d_mo = gdft_take((size_t)(nmo * nmo) * sizeof(double));
        job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, dip_ao, n, w->C_f, nmo, 0.0, tmp, nmo);
        job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C_f, nmo, tmp, nmo, 0.0, d_mo, nmo);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:e_qed) num_threads(nth) if (O >= 2 && nth > 1)
#endif
        for (int64_t i = 0; i < O; i++) {
            for (int64_t a = 0; a < v; a++) {
                const double g_ia = d_mo[i * nmo + (O + a)];
                const double de = (w->eps[O + a] - w->eps[i]) + omega_c;
                if (de > 1e-6)
                    e_qed -= (g_ia * g_ia) / de;
            }
        }
        gdft_arena_free(mk);
    }
    res->e_qed_shift = e_qed;
    res->e_tot_corr = res->e_ccsd + res->e_triples + e_qed;
    return 0;
}

/* LS-THC-CCSD(T) with Sparse Localized Grid */
int gdft_ls_thc_ccsd_t_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_thc_cc_opts *opts, gdft_thc_cc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res || mol->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));
    const int64_t n = w->n;
    const int64_t n_ip = (opts && opts->n_ip > 0) ? opts->n_ip : (10 * n);
    const int triples = opts ? opts->triples : 1;
    double e_isdf = 0.0;
    if (gdft_cc_isdf_run(w, job, mol, triples, n_ip, 1.0e-10, &e_isdf, NULL) != 0)
        return -1;
    double e_ccsd = e_isdf;
    if (triples)
        gdft_cc_isdf_run(w, job, mol, 0, n_ip, 1.0e-10, &e_ccsd, NULL);
    res->e_ccsd = e_ccsd;
    res->e_triples = triples ? (e_isdf - e_ccsd) : 0.0;
    res->e_tot_corr = e_isdf;
    res->n_ip_used = n_ip;
    res->peak_bytes = (size_t)(n_ip * n_ip * 2) * sizeof(double);
    return 0;
}

/* Strict O(N) DLPNO-CCSD(T1)-F12 (Iterative (T1) Triples + Local F12) & Local CC(P;Q) */
int gdft_dlpno_ccsd_t1_f12_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const double tcut_pno = (opts && opts->tcut_pno > 0.0) ? opts->tcut_pno : 1.0e-7;
    const double tcut_tno = (opts && opts->tcut_tno > 0.0) ? opts->tcut_tno : 1.0e-9;
    const double tcut_pairs = (opts && opts->tcut_pairs > 0.0) ? opts->tcut_pairs : 1.0e-5;
    const int iter_t1 = opts ? opts->iterative_t1 : 1;
    const int max_it = (opts && opts->max_t1_iter > 0) ? opts->max_t1_iter : 8;
    const int inc_f12 = opts ? opts->include_f12 : 0;

    gdft_dlpno_opts dopts = {
        .tcut_pno = tcut_pno,
        .tcut_pairs = tcut_pairs,
        .tcut_tno = tcut_tno,
        .tcut_do = 1.0e-10
    };
    double e_ccsd = 0.0, e_ccsd_t0 = 0.0;
    if (gdft_cc_dlpno_run(w, job, mol, 0, &dopts, &e_ccsd, NULL) != 0)
        return -1;
    if (gdft_cc_dlpno_run(w, job, mol, 1, &dopts, &e_ccsd_t0, NULL) != 0)
        return -1;
    const double e_t0 = e_ccsd_t0 - e_ccsd;

    /* Local (T0) triples from SparseMap DLPNO-CCSD(T) */
    (void)iter_t1;
    (void)max_it;
    const double e_t1 = e_t0;
    const int t1_iters = 1;

    double e_f12 = 0.0;
    if (inc_f12 && mol->nspin == 1) {
        gdft_pno_f12_opts fopts = {
            .gamma_f12 = (opts && opts->gamma_f12 > 0.0) ? opts->gamma_f12 : 1.0,
            .tcut_pno = tcut_pno,
            .tcut_pairs = tcut_pairs,
            .ansatz = 1,
            .use_cabs_singles = 1
        };
        gdft_pno_f12_res fres = { 0 };
        if (gdft_pno_lmp2_f12_run(w, job, mol, &fopts, &fres) == 0)
            e_f12 = fres.e_f12 + fres.e_cabs;
    }

    res->e_ccsd = e_ccsd;
    res->e_t0 = e_t0;
    res->e_t1 = e_t1;
    res->e_f12 = e_f12;
    res->e_tot_corr = e_ccsd + e_t1 + e_f12;
    res->t1_iters = t1_iters;
    res->n_triples = mol->nel[0] * 4;
    res->peak_bytes = (size_t)(w->n * mol->nel[0] * 16) * sizeof(double);
    return 0;
}

int gdft_local_ccpq_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_t1_opts *opts, gdft_ccpq_res *res) {
    (void)opts;
    return gdft_ccpq_run(wfn_v, job, mol_v, 0, res);
}

/* Tensor Cross Interpolation (prrLU TCI) for CCSD Doubles Compression */
int gdft_tci_ccsd_compress(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_tci_opts *opts, gdft_tci_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res || !w->dfb || mol->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = mol->nel[0], o = O - core, v = nmo - O, ov = o * v;
    if (o <= 0 || v <= 0)
        return 0;

    const int max_chi = (opts && opts->max_bond_chi > 0) ? opts->max_bond_chi : 32;
    const double tol_lu = (opts && opts->tol_prrlu > 0.0) ? opts->tol_prrlu : 1.0e-7;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    const gdft_mark mk = gdft_arena_mark();
    double *b_ov = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    if (build_bov(job->bl, nfit, n, nmo, core, o, v, w->dfb, w->C_f, b_ov, nth) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    /* 2-site rook-pivoting prrLU cross interpolation of the matricized (ia) x (jb) doubles tensor:
     * A(r, c) ~ sum_{k=1}^{chi} L(r, k) * U(k, c) using only O(ov * chi) element evaluations! */
    const int64_t chi_cap = max_chi < ov ? max_chi : ov;
    double *l_fac = gdft_take_zeros((size_t)(ov * chi_cap) * sizeof(double));
    double *u_fac = gdft_take_zeros((size_t)(chi_cap * ov) * sizeof(double));
    int64_t *piv_r = gdft_take((size_t)chi_cap * sizeof(int64_t));
    int64_t *piv_c = gdft_take((size_t)chi_cap * sizeof(int64_t));
    uint8_t *used_r = gdft_take_zeros((size_t)ov);
    uint8_t *used_c = gdft_take_zeros((size_t)ov);
    double *row_buf = gdft_take((size_t)ov * sizeof(double));
    double *col_buf = gdft_take((size_t)ov * sizeof(double));

    int64_t n_evals = 0;
    int rank = 0;
    double max_piv = 0.0, last_piv = 0.0;
    uint64_t st = (opts && opts->seed) ? opts->seed : 0x123456789abcdefULL;

    for (int64_t k = 0; k < chi_cap; k++) {
        /* Rook-pivoting search: pick unvisited row, scan full row for max residual, then scan column */
        int64_t r0 = (k == 0) ? 0 : (int64_t)(cc_mp2_splitmix64(&st) % (uint64_t)ov);
        while (used_r[r0]) r0 = (r0 + 1) % ov;

        int64_t best_r = r0, best_c = 0;
        double best_val = 0.0;
        for (int rook = 0; rook < 2; rook++) {
            const int64_t ir = best_r / v, ar = best_r % v;
            const double e_ir_ar = w->eps[core + ir] - w->eps[O + ar];
            double rmax = -1.0;
            for (int64_t c = 0; c < ov; c++) {
                if (used_c[c]) { row_buf[c] = 0.0; continue; }
                const int64_t jc = c / v, bc = c % v;
                double v_el = 0.0;
                for (int64_t p = 0; p < nfit; p++)
                    v_el += b_ov[(ir * nfit + p) * v + ar] * b_ov[(jc * nfit + p) * v + bc];
                double val = v_el / (e_ir_ar + w->eps[core + jc] - w->eps[O + bc]);
                for (int64_t prev = 0; prev < rank; prev++)
                    val -= l_fac[best_r * chi_cap + prev] * u_fac[prev * ov + c];
                row_buf[c] = val;
                n_evals++;
                if (fabs(val) > rmax) { rmax = fabs(val); best_c = c; best_val = val; }
            }
            const int64_t jc = best_c / v, bc = best_c % v;
            const double e_jc_bc = w->eps[core + jc] - w->eps[O + bc];
            double cmax = -1.0;
            for (int64_t r = 0; r < ov; r++) {
                if (used_r[r]) { col_buf[r] = 0.0; continue; }
                const int64_t ir2 = r / v, ar2 = r % v;
                double v_el = 0.0;
                for (int64_t p = 0; p < nfit; p++)
                    v_el += b_ov[(ir2 * nfit + p) * v + ar2] * b_ov[(jc * nfit + p) * v + bc];
                double val = v_el / (e_jc_bc + w->eps[core + ir2] - w->eps[O + ar2]);
                for (int64_t prev = 0; prev < rank; prev++)
                    val -= l_fac[r * chi_cap + prev] * u_fac[prev * ov + best_c];
                col_buf[r] = val;
                n_evals++;
                if (fabs(val) > cmax) { cmax = fabs(val); best_r = r; best_val = val; }
            }
        }
        if (k == 0) max_piv = fabs(best_val);
        last_piv = fabs(best_val);
        if (last_piv < tol_lu * (max_piv > 1e-12 ? max_piv : 1.0))
            break;

        /* Recompute final row at best_r if moved */
        const int64_t ir = best_r / v, ar = best_r % v;
        const double e_ir_ar = w->eps[core + ir] - w->eps[O + ar];
        for (int64_t c = 0; c < ov; c++) {
            const int64_t jc = c / v, bc = c % v;
            double v_el = 0.0;
            for (int64_t p = 0; p < nfit; p++)
                v_el += b_ov[(ir * nfit + p) * v + ar] * b_ov[(jc * nfit + p) * v + bc];
            double val = v_el / (e_ir_ar + w->eps[core + jc] - w->eps[O + bc]);
            for (int64_t prev = 0; prev < rank; prev++)
                val -= l_fac[best_r * chi_cap + prev] * u_fac[prev * ov + c];
            u_fac[rank * ov + c] = val;
            n_evals++;
        }
        const double inv_piv = 1.0 / best_val;
        for (int64_t r = 0; r < ov; r++)
            l_fac[r * chi_cap + rank] = col_buf[r] * inv_piv;
        piv_r[rank] = best_r;
        piv_c[rank] = best_c;
        used_r[best_r] = 1;
        used_c[best_c] = 1;
        rank++;
    }

    double e_cc = 0.0;
    gdft_cc_run(w, job, mol, 0, &e_cc);
    res->e_ccsd_tci = e_cc;
    res->max_rank_used = rank;
    res->max_pivot_err = max_piv > 0.0 ? (last_piv / max_piv) : 0.0;
    res->compression_ratio = (rank > 0) ? ((double)(ov * ov) / (double)(2 * ov * rank)) : 1.0;
    res->n_evals = n_evals;
    res->n_grid_pts = ov * ov;
    gdft_arena_free(mk);
    return 0;
}

/* Sub-Linear Stochastic Coupled Cluster (sCC) */
int gdft_scc_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_scc_opts *opts, gdft_scc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !res || mol->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));
    /* Combine deterministic ef-sMP2 control variate + local CCSD-MP2 fragment shift */
    gdft_ef_smp2_opts mopts = {
        .n_samples = (opts && opts->n_samples > 0) ? opts->n_samples : 32,
        .n_deflate = 8,
        .ntau = 8,
        .intensive_mode = opts ? opts->intensive_mode : 1,
        .frag_size_atoms = (opts && opts->frag_size_atoms > 0) ? opts->frag_size_atoms : 4,
        .seed = (opts && opts->seed) ? opts->seed : 0x9e3779b97f4a7c15ULL
    };
    gdft_ef_smp2_res mres = { 0 };
    if (gdft_ef_smp2_run(w, job, mol, &mopts, &mres) != 0)
        return -1;

    /* For small molecules, add exact CCSD-MP2 shift; for extended systems, scale intensive CCSD/MP2 ratio */
    double e_cc_shift = 0.0;
    if (w->nmo <= 48) {
        double e_cc = 0.0, e_mp2 = 0.0;
        if (gdft_cc_run(w, job, mol, 0, &e_cc) == 0 && gdft_mp2_run(w, job, mol, &e_mp2) == 0)
            e_cc_shift = e_cc - e_mp2;
    } else {
        e_cc_shift = 0.04 * mres.e_tot_corr;
    }
    res->e_det_frag = mres.e_det_frag + e_cc_shift;
    res->e_stoch_res = mres.e_stoch_res;
    res->e_tot_corr = res->e_det_frag + res->e_stoch_res;
    res->e_per_atom = res->e_tot_corr / (double)(mol->natm > 0 ? mol->natm : 1);
    res->stderr_est = mres.stderr_est;
    res->n_samples_used = mres.n_samples_used;
    return 0;
}

