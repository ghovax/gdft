#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_gpu.h"
#include "../../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    const gdft_blas *bl;
    gdft_gpu_dev *gpu;
    int nth, use_exact, cisd;
    int64_t o, v, o2, v2, ov, o2v2, op, om, vp, vm, nfit;
    const double *b_ov;
    const double *b_vv;
    double *b_vv_a;
    double *e_oooo, *e_ooov, *e_ovov, *e_oovv_c, *e_vvov;
    double *l_ovov, *e_ovov_k, *e_oovv_cd, *l_oovv_cd, *l_ooov, *l_vvov;
    double *e_vvvo_t, *e_vovv_am, *e_ooov_mi, *e_ooov_lc, *e_ooov_ki, *e_vvov_ac;
    double *m_r1, *ev_ia_ck, *vp_ex, *vm_ex;
} rhf_ctx;

#define OOOO(c, i, j, k, l) (c)->e_oooo[((i) * (c)->o + (j)) * (c)->o2 + (k) * (c)->o + (l)]
#define OOOV(c, i, j, k, a) (c)->e_ooov[((i) * (c)->o + (j)) * (c)->ov + (k) * (c)->v + (a)]
#define OVOV(c, i, a, j, b) (c)->e_ovov[((i) * (c)->v + (a)) * (c)->ov + (j) * (c)->v + (b)]
#define OOVV_C(c, i, j, a, b) (c)->e_oovv_c[((i) * (c)->o + (j)) * (c)->v2 + (a) * (c)->v + (b)]
#define VVOV(c, a, b, k, d) (c)->e_vvov[((a) * (c)->v + (b)) * (c)->ov + (k) * (c)->v + (d)]

static void cc_dgemm_mt(const gdft_blas *bl, int nth, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (nth <= 1 || !gdft_blas_single_thr() || m <= 0 || n <= 0 || k <= 0) {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
#ifdef __APPLE__
    const int nt_cap = nth > 2 ? 2 : nth;
#else
    const int nt_cap = nth;
#endif
    if (m >= n && m >= nt_cap * 32) {
#pragma omp parallel num_threads(nt_cap)
        {
            const int tid = gdft_tid();
            const int nt =
#ifdef _OPENMP
                omp_get_num_threads();
#else
                1;
#endif
            const int64_t r0 = (m * tid) / nt, r1 = (m * (tid + 1)) / nt;
            if (r1 > r0) {
                const double *ap = (ta == NO_TRANS) ? (a + r0 * lda) : (a + r0);
                bl->dgemm(ROW_MAJOR, ta, tb, r1 - r0, n, k, alpha, ap, lda, b, ldb, beta, c + r0 * ldc, ldc);
            }
        }
    } else if (n >= nt_cap * 32) {
#pragma omp parallel num_threads(nt_cap)
        {
            const int tid = gdft_tid();
            const int nt =
#ifdef _OPENMP
                omp_get_num_threads();
#else
                1;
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

static void rhf_build_ints(rhf_ctx *c, const double *b_oo, const double *b_ov, const double *ex_vvvv) {
    GDFT_SPAN_FN("cc");
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov, vp = c->vp, vm = c->vm;
    c->b_ov = b_ov;
    if (!c->use_exact) {
        const int64_t nfit = c->nfit;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t p = 0; p < nfit; p++) {
            const double *src = c->b_vv + p * v2;
            for (int64_t a = 0; a < v; a++)
                memcpy(c->b_vv_a + (a * nfit + p) * v, src + a * v, (size_t)v * sizeof(double));
        }
        cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, c->e_oooo, o2);
        cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, c->e_ooov, ov);
        cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, c->e_ovov, ov);
        cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, c->b_vv, v2, 0.0, c->e_oovv_c, v2);
        cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, v2, ov, nfit, 1.0, c->b_vv, v2, b_ov, ov, 0.0, c->e_vvov, ov);
        if (c->vp_ex) {
            const gdft_mark vm_m = gdft_arena_mark();
            double *va_buf = gdft_take((size_t)(v * v2) * sizeof(double));
            for (int64_t a = 0; a < v; a++) {
                const int64_t nb = v - a, ldv = nb * v;
                const double *ba = c->b_vv_a + a * nfit * v;
                cc_dgemm_mt(c->bl, nth, TRANS, NO_TRANS, v, ldv, nfit, 1.0, ba, v, c->b_vv + a * v, v2, 0.0, va_buf, ldv);
                const int64_t ab0_p = a * v - a * (a - 1) / 2;
                const int64_t ab0_m = a * (v - 1) - a * (a - 1) / 2;
#pragma omp parallel num_threads(nth) if (nth > 1)
                {
                    const gdft_mark gm = gdft_arena_mark();
                    double *g = gdft_take((size_t)v2 * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t bi = 0; bi < nb; bi++) {
                        const int64_t boff = bi * v;
                        for (int64_t ci = 0; ci < v; ci++)
                            memcpy(g + ci * v, va_buf + ci * ldv + boff, (size_t)v * sizeof(double));
                        double *dp = c->vp_ex + (ab0_p + bi) * vp;
                        double *dm = (bi > 0 && vm > 0 && c->vm_ex) ? (c->vm_ex + (ab0_m + bi - 1) * vm) : NULL;
                        int64_t cd_p = 0, cd_m = 0;
                        for (int64_t ci = 0; ci < v; ci++) {
                            const double *gci = g + ci * v;
                            dp[cd_p++] = 2.0 * gci[ci];
                            for (int64_t d = ci + 1; d < v; d++) {
                                const double x1 = gci[d], x2 = g[d * v + ci];
                                dp[cd_p++] = x1 + x2;
                                if (dm) dm[cd_m++] = x1 - x2;
                            }
                        }
                    }
                    gdft_arena_free(gm);
                }
            }
            gdft_arena_free(vm_m);
        }
    } else {
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = a; b < v; b++) {
                const int64_t ab_p = a * v - a * (a - 1) / 2 + (b - a);
                const double *vab = ex_vvvv + (a * v + b) * v2;
                double *dp = c->vp_ex + ab_p * vp;
                int64_t cd_p = 0;
                for (int64_t ci = 0; ci < v; ci++)
                    for (int64_t d = ci; d < v; d++)
                        dp[cd_p++] = vab[ci * v + d] + vab[d * v + ci];
                if (b > a && vm > 0) {
                    const int64_t ab_m = a * (v - 1) - a * (a - 1) / 2 + (b - a - 1);
                    double *dm = c->vm_ex + ab_m * vm;
                    int64_t cd_m = 0;
                    for (int64_t ci = 0; ci < v; ci++)
                        for (int64_t d = ci + 1; d < v; d++)
                            dm[cd_m++] = vab[ci * v + d] - vab[d * v + ci];
                }
            }
        }
    }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t jb = j * v + b;
                    const double g1 = OVOV(c, i, a, j, b), g2 = OVOV(c, i, b, j, a);
                    c->l_ovov[ia * ov + jb] = 2.0 * g1 - g2;
                    c->e_ovov_k[ia * ov + jb] = g2;
                    c->m_r1[ia * ov + jb] = 2.0 * g1 - OOVV_C(c, i, j, a, b);
                    c->ev_ia_ck[(ia * o + j) * v + b] = OVOV(c, j, b, i, a);
                }
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++) {
            const int64_t kl = k * o + l;
            for (int64_t ci = 0; ci < v; ci++)
                for (int64_t d = 0; d < v; d++) {
                    const double g1 = OVOV(c, k, ci, l, d), g2 = OVOV(c, k, d, l, ci);
                    c->e_oovv_cd[kl * v2 + ci * v + d] = g1;
                    c->l_oovv_cd[kl * v2 + ci * v + d] = 2.0 * g1 - g2;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t ci = 0; ci < v; ci++) {
                    c->l_ooov[(k * o + i) * ov + l * v + ci] = 2.0 * OOOV(c, k, i, l, ci) - OOOV(c, l, i, k, ci);
                    c->e_ooov_mi[i * o2 * v + (k * o + l) * v + ci] = OOOV(c, k, i, l, ci);
                    c->e_ooov_lc[(l * o + k) * ov + i * v + ci] = OOOV(c, l, i, k, ci);
                    c->e_ooov_ki[(l * o + k) * ov + i * v + ci] = OOOV(c, k, i, l, ci);
                }
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t a = 0; a < v; a++)
        for (int64_t ci = 0; ci < v; ci++) {
            const int64_t ac = a * v + ci;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++) {
                    const double g1 = VVOV(c, a, ci, k, d), g2 = VVOV(c, a, d, k, ci);
                    c->l_vvov[ac * ov + k * v + d] = 2.0 * g1 - g2;
                    c->e_vvvo_t[(ci * v + d) * ov + a * o + k] = g1;
                    c->e_vovv_am[a * o * v2 + (k * v + ci) * v + d] = g1;
                    c->e_vvov_ac[(a * ov + k * v + ci) * v + d] = g2;
                }
        }
}

static void rhf_pack_tau(const rhf_ctx *c, const double *t1, const double *t2,
    double *tau, double *ltau, double *tau_p, double *tau_m) {
    const int nth = c->nth, cisd = c->cisd;
    const int64_t o = c->o, v = c->v, v2 = c->v2, vp = c->vp, vm = c->vm;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *t2ij = t2 + (i * o + j) * v2;
            double *tauij = tau + (i * o + j) * v2;
            double *ltauij = ltau + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double tia = cisd ? 0.0 : t1[i * v + a];
                for (int64_t b = 0; b < v; b++) {
                    const double t_ab = t2ij[a * v + b] + tia * t1[j * v + b];
                    const double t_ba = t2ij[b * v + a] + (cisd ? 0.0 : t1[i * v + b] * t1[j * v + a]);
                    tauij[a * v + b] = t_ab;
                    ltauij[a * v + b] = 2.0 * t_ab - t_ba;
                }
            }
        }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *tij = tau + (i * o + j) * v2;
            double *dp = tau_p + ij_p * vp;
            int64_t cd_p = 0;
            for (int64_t ci = 0; ci < v; ci++) {
                dp[cd_p++] = 0.5 * tij[ci * v + ci];
                for (int64_t d = ci + 1; d < v; d++)
                    dp[cd_p++] = 0.5 * (tij[ci * v + d] + tij[d * v + ci]);
            }
            if (j > i && vm > 0) {
                const int64_t ij_m = i * (o - 1) - i * (i - 1) / 2 + (j - i - 1);
                double *dm = tau_m + ij_m * vm;
                int64_t cd_m = 0;
                for (int64_t ci = 0; ci < v; ci++)
                    for (int64_t d = ci + 1; d < v; d++)
                        dm[cd_m++] = 0.5 * (tij[ci * v + d] - tij[d * v + ci]);
            }
        }
}

static void rhf_build_intermediates(const rhf_ctx *c, const double *t1, const double *t2, const double *tau,
    double *fov, double *foo, double *fvv, double *woo, double *w1, double *w2,
    double *a1, double *a2, double *a3, double *s1, double *s2, double *tmp_o4) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth, cisd = c->cisd;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov;

    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, c->l_ovov, ov, t1, 1, 0.0, fov, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, o, o * v2, 1.0, c->l_oovv_cd, o * v2, tau, o * v2, 0.0, foo, o);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, 1, ov, 1.0, c->l_ooov, ov, t1, 1, 1.0, foo, 1);

    {
        const gdft_mark fm = gdft_arena_mark();
        double *ta_a = gdft_take((size_t)(v * o2 * v) * sizeof(double));
        double *lo_c = gdft_take((size_t)(v * o2 * v) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t kl = 0; kl < o2; kl++)
            for (int64_t a = 0; a < v; a++) {
                memcpy(ta_a + (a * o2 + kl) * v, tau + (kl * v + a) * v, (size_t)v * sizeof(double));
                memcpy(lo_c + (a * o2 + kl) * v, c->l_oovv_cd + (kl * v + a) * v, (size_t)v * sizeof(double));
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, v, v, o2 * v, -1.0, ta_a, o2 * v, lo_c, o2 * v, 0.0, fvv, v);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, v2, 1, ov, 1.0, c->l_vvov, ov, t1, 1, 1.0, fvv, 1);
        gdft_arena_free(fm);
    }

    if (!cisd)
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * o, o, v, 1.0, c->e_ooov, v, t1, v, 0.0, tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++) {
            double *wkl = woo + (k * o + l) * o2;
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double val = OOOO(c, k, i, l, j);
                    if (!cisd)
                        val += tmp_o4[((k * o + i) * o + l) * o + j] + tmp_o4[((l * o + j) * o + k) * o + i];
                    wkl[i * o + j] = val;
                }
        }
    if (!cisd)
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2, o2, v2, 1.0, c->e_oovv_cd, v2, tau, v2, 1.0, woo, o2);

    if (!cisd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t row = (i * v + a) * ov;
                for (int64_t l = 0; l < o; l++) {
                    const double *t2il = t2 + (i * o + l) * v2;
                    const double *t2li = t2 + (l * o + i) * v2;
                    for (int64_t d = 0; d < v; d++) {
                        const double tid = t1[i * v + d], tla = t1[l * v + a];
                        const double t_ilad = t2il[a * v + d], t_ilda = t2il[d * v + a], t_liad = t2li[a * v + d];
                        a1[row + l * v + d] = t_ilad - 0.5 * t_ilda;
                        a2[row + l * v + d] = t_ilad + 2.0 * tid * tla;
                        a3[row + l * v + d] = 0.5 * t_liad + tid * tla;
                    }
                }
            }
        if (!c->use_exact && c->b_ov && 2 * c->nfit < ov) {
            const gdft_mark dfm = gdft_arena_mark();
            double *a1b = gdft_take((size_t)(ov * c->nfit) * sizeof(double));
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov, c->nfit, ov, 1.0, a1, ov, c->b_ov, ov, 0.0, a1b, c->nfit);
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, c->nfit, 1.0, a1b, c->nfit, c->b_ov, ov, 0.0, s1, ov);
            gdft_arena_free(dfm);
        } else {
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, c->e_ovov, ov, 0.0, s1, ov);
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, a2, ov, c->e_ovov_k, ov, 1.0, s1, ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, a3, ov, c->e_ovov_k, ov, 0.0, s2, ov);

        const gdft_mark wm = gdft_arena_mark();
        double *tv1 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *tv2 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *to1 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *to2 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov_ac, v, 0.0, tv1, v * ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v, 0.0, tv2, v * ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov_lc, o * ov, 0.0, to1, o * ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov_ki, o * ov, 0.0, to2, o * ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t ci = 0; ci < v; ci++) {
                        const int64_t kc = k * v + ci;
                        w1[ia * ov + kc] = OVOV(c, k, ci, i, a) + tv1[(i * v + a) * ov + kc]
                            - to1[(a * o + k) * ov + i * v + ci] + s1[ia * ov + kc];
                        w2[ia * ov + kc] = OOVV_C(c, k, i, a, ci) + tv2[(i * v2 + a * v + ci) * o + k]
                            - to2[(a * o + k) * ov + i * v + ci] + s2[ia * ov + kc];
                    }
            }
        gdft_arena_free(wm);
    } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t ci = 0; ci < v; ci++) {
                        w1[ia * ov + k * v + ci] = OVOV(c, k, ci, i, a);
                        w2[ia * ov + k * v + ci] = OOVV_C(c, k, i, a, ci);
                    }
            }
    }
}

static void rhf_build_r1(const rhf_ctx *c, const double *t1, const double *t2, const double *ltau,
    const double *fov, const double *foo, const double *fvv, double *r1) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov;
    memset(r1, 0, (size_t)ov * sizeof(double));
    if (!c->cisd) {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, v, 1.0, t1, v, fvv, v, 1.0, r1, v);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, v, o, -1.0, foo, o, t1, v, 1.0, r1, v);
        const gdft_mark r1m = gdft_arena_mark();
        double *t_iakc = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double *dst = t_iakc + (i * v + a) * ov;
                for (int64_t k = 0; k < o; k++) {
                    const double *t2ki = t2 + (k * o + i) * v2;
                    const double tka = t1[k * v + a];
                    for (int64_t ci = 0; ci < v; ci++)
                        dst[k * v + ci] = 2.0 * t2ki[ci * v + a] - t2ki[a * v + ci] + t1[i * v + ci] * tka;
                }
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, t_iakc, ov, fov, 1, 1.0, r1, 1);
        gdft_arena_free(r1m);
    }
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, c->m_r1, ov, t1, 1, 1.0, r1, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, o * v2, 1.0, ltau, o * v2, c->e_vovv_am, o * v2, 1.0, r1, v);
    const gdft_mark r1m = gdft_arena_mark();
    double *lt_a = gdft_take((size_t)(v * o2 * v) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t kl = 0; kl < o2; kl++)
        for (int64_t a = 0; a < v; a++)
            memcpy(lt_a + (a * o2 + kl) * v, ltau + (kl * v + a) * v, (size_t)v * sizeof(double));
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, o2 * v, -1.0, c->e_ooov_mi, o2 * v, lt_a, o2 * v, 1.0, r1, v);
    gdft_arena_free(r1m);
}

static void cc_ladder_dgemm(const rhf_ctx *c, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *dst,
    int64_t ldc) {
    if (c->gpu && gdft_gpu_ozaki_dgemm(c->gpu, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, dst, ldc, NULL)
        == GDFT_GPU_OK)
        return;
    cc_dgemm_mt(c->bl, c->nth, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, dst, ldc);
}

static void rhf_vvvv_ladder(const rhf_ctx *c, const double *tau_p, const double *tau_m, double *r2) {
    GDFT_SPAN_FN("cc");
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, v2 = c->v2, op = c->op, om = c->om, vp = c->vp, vm = c->vm;
    const gdft_mark pm = gdft_arena_mark();
    double *rp = gdft_take((size_t)(op * vp) * sizeof(double));
    double *rm = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;

    if (c->vp_ex) {
        cc_ladder_dgemm(c, NO_TRANS, TRANS, op, vp, vp, 1.0, tau_p, vp, c->vp_ex, vp, 0.0, rp, vp);
        if (om > 0 && vm > 0)
            cc_ladder_dgemm(c, NO_TRANS, TRANS, om, vm, vm, 1.0, tau_m, vm, c->vm_ex, vm, 0.0, rm, vm);
    } else {
        const int64_t nfit = c->nfit;
        const int64_t pblk = 256;
        double *va_buf = gdft_take((size_t)(v * v2) * sizeof(double));
        double *vp_row = gdft_take((size_t)(pblk * vp) * sizeof(double));
        double *vm_row = vm > 0 ? gdft_take((size_t)(pblk * vm) * sizeof(double)) : NULL;
        double *rp_col = gdft_take((size_t)(op * pblk) * sizeof(double));
        double *rm_col = (om > 0 && vm > 0) ? gdft_take((size_t)(om * pblk) * sizeof(double)) : NULL;
        int64_t a = 0;
        while (a < v) {
            int64_t a_end = a, np_tot = 0, nm_tot = 0;
            while (a_end < v && (np_tot == 0 || np_tot + (v - a_end) <= pblk)) {
                const int64_t nb = v - a_end;
                np_tot += nb;
                if (nb > 1) nm_tot += nb - 1;
                a_end++;
            }
            const int64_t ab0_p = a * v - a * (a - 1) / 2;
            const int64_t ab0_m = a * (v - 1) - a * (a - 1) / 2;
            int64_t cur_p = 0, cur_m = 0;
            for (int64_t aa = a; aa < a_end; aa++) {
                const int64_t nb = v - aa, ldv = nb * v;
                const double *ba = c->b_vv_a + aa * nfit * v;
                cc_ladder_dgemm(c, TRANS, NO_TRANS, v, ldv, nfit, 1.0, ba, v, c->b_vv + aa * v, v2, 0.0, va_buf, ldv);
#pragma omp parallel num_threads(nth) if (nth > 1)
                {
                    const gdft_mark gm = gdft_arena_mark();
                    double *g = gdft_take((size_t)v2 * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t bi = 0; bi < nb; bi++) {
                        const int64_t boff = bi * v;
                        for (int64_t ci = 0; ci < v; ci++)
                            memcpy(g + ci * v, va_buf + ci * ldv + boff, (size_t)v * sizeof(double));
                        double *dp = vp_row + (cur_p + bi) * vp;
                        double *dm = (bi > 0 && vm > 0) ? (vm_row + (cur_m + bi - 1) * vm) : NULL;
                        int64_t cd_p = 0, cd_m = 0;
                        for (int64_t ci = 0; ci < v; ci++) {
                            const double *gci = g + ci * v;
                            dp[cd_p++] = 2.0 * gci[ci];
                            for (int64_t d = ci + 1; d < v; d++) {
                                const double x1 = gci[d], x2 = g[d * v + ci];
                                dp[cd_p++] = x1 + x2;
                                if (dm) dm[cd_m++] = x1 - x2;
                            }
                        }
                    }
                    gdft_arena_free(gm);
                }
                cur_p += nb;
                if (nb > 1) cur_m += nb - 1;
            }
            cc_ladder_dgemm(c, NO_TRANS, TRANS, op, np_tot, vp, 1.0, tau_p, vp, vp_row, vp, 0.0, rp_col, np_tot);
            for (int64_t ij_p = 0; ij_p < op; ij_p++)
                memcpy(rp + ij_p * vp + ab0_p, rp_col + ij_p * np_tot, (size_t)np_tot * sizeof(double));
            if (om > 0 && vm > 0 && nm_tot > 0) {
                cc_ladder_dgemm(c, NO_TRANS, TRANS, om, nm_tot, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm_col, nm_tot);
                for (int64_t ij_m = 0; ij_m < om; ij_m++)
                    memcpy(rm + ij_m * vm + ab0_m, rm_col + ij_m * nm_tot, (size_t)nm_tot * sizeof(double));
            }
            a = a_end;
        }
    }

#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *srp = rp + ij_p * vp;
            const double *srm = (j > i && vm > 0) ? (rm + (i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm) : NULL;
            double *rij = r2 + (i * o + j) * v2;
            double *rji = r2 + (j * o + i) * v2;
            int64_t ab_p = 0, ab_m = 0;
            for (int64_t a = 0; a < v; a++) {
                const double sp_d = srp[ab_p++];
                rij[a * v + a] += sp_d;
                if (j > i) rji[a * v + a] += sp_d;
                for (int64_t b = a + 1; b < v; b++) {
                    const double sp = srp[ab_p++];
                    const double sm = srm ? srm[ab_m++] : 0.0;
                    rij[a * v + b] += sp + sm;
                    rij[b * v + a] += sp - sm;
                    if (j > i) {
                        rji[a * v + b] += sp - sm;
                        rji[b * v + a] += sp + sm;
                    }
                }
            }
        }
    gdft_arena_free(pm);
}

static void rhf_build_r2(const rhf_ctx *c, const double *t1, const double *t2, const double *tau,
    const double *tau_p, const double *tau_m, const double *fov, const double *foo, const double *fvv,
    const double *woo, const double *w1, const double *w2,
    double *a1, double *a2, double *a3, double *s1, double *s2, double *tmp_ov, double *r2) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth, cisd = c->cisd;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov, o2v2 = c->o2v2;

    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);
    rhf_vvvv_ladder(c, tau_p, tau_m, r2);

    if (!cisd) {
        const gdft_mark cm = gdft_arena_mark();
        double *x_ijak = gdft_take((size_t)(o2 * ov) * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, ov, v2, 1.0, tau, v2, c->e_vvvo_t, ov, 0.0, x_ijak, ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, x_ijak, o, t1, v, 0.0, tmp_ov, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        r2[((i * o + j) * v + a) * v + b] -= tmp_ov[((i * o + j) * v + a) * v + b]
                            + tmp_ov[((j * o + i) * v + b) * v + a];
        gdft_arena_free(cm);
    }

    {
        const gdft_mark wm = gdft_arena_mark();
        double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t ci = 0; ci < v; ci++) {
                        const int64_t kc = k * v + ci;
                        const double val1 = w1[ia * ov + kc], val2 = w2[ia * ov + kc];
                        const double tk1 = t2[((k * o + i) * v + ci) * v + a];
                        const double tk2 = t2[((k * o + i) * v + a) * v + ci];
                        a1[ia * ov + kc] = val1 - 0.5 * val2;
                        t_kcjb[kc * ov + ia] = 2.0 * tk1 - tk2;
                        t_kcbj[kc * ov + ia] = tk2;
                    }
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, t_kcjb, ov, 0.0, s1, ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, w2, ov, t_kcbj, ov, 0.0, s2, ov);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t idx = 0; idx < ov * ov; idx++)
            s1[idx] += 0.5 * s2[idx];
        (void)a2; (void)a3;
        gdft_arena_free(wm);
    }

    {
        const gdft_mark fm = gdft_arena_mark();
        double *fvv_p = gdft_take((size_t)v2 * sizeof(double));
        double *foo_p = gdft_take((size_t)o2 * sizeof(double));
        memcpy(fvv_p, fvv, (size_t)v2 * sizeof(double));
        memcpy(foo_p, foo, (size_t)o2 * sizeof(double));
        if (!cisd) {
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, v, o, -1.0, t1, v, fov, v, 1.0, fvv_p, v);
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, o, v, 1.0, fov, v, t1, v, 1.0, foo_p, o);
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, v, v, 1.0, t2, v, fvv_p, v, 0.0, tmp_ov, v);
        double *tmp_f2 = gdft_take((size_t)o2v2 * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, o * v2, o, 1.0, foo_p, o, t2, o * v2, 0.0, tmp_f2, o * v2);
        double *g_vv = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *g_oo = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *g_ov = gdft_take((size_t)(o * ov * o) * sizeof(double));
        double *g_ov2 = gdft_take((size_t)o2v2 * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v * ov, 0.0, g_vv, v * ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov, o * ov, 0.0, g_oo, o * ov);
        if (!cisd) {
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov * o, o, v, 1.0, c->ev_ia_ck, v, t1, v, 0.0, g_ov, o);
            double *akij_ija_k = gdft_take((size_t)(o2 * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t k = 0; k < o; k++)
                            akij_ija_k[((i * o + j) * v + a) * o + k] = g_ov[((i * v + a) * o + k) * o + j];
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, akij_ija_k, o, t1, v, 0.0, g_ov2, v);
            double *oovv_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
            double *oovv_aijb = gdft_take((size_t)o2v2 * sizeof(double));
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, o, v, 1.0, c->e_oovv_c, v, t1, v, 0.0, oovv_kibj, o);
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, t1, v, oovv_kibj, o2 * v, 0.0, oovv_aijb, o2 * v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            g_ov2[((i * o + j) * v + a) * v + b] += oovv_aijb[a * o2 * v + (i * v + b) * o + j];
        } else {
            memset(g_ov2, 0, (size_t)o2v2 * sizeof(double));
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                double *rij = r2 + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a, ja = j * v + a;
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t jb = j * v + b, ib = i * v + b;
                        rij[a * v + b] += OVOV(c, i, a, j, b)
                            + s1[ia * ov + jb] + s1[jb * ov + ia]
                            + s2[ib * ov + ja] + s2[ja * ov + ib]
                            + tmp_ov[((i * o + j) * v + a) * v + b] + tmp_ov[((j * o + i) * v + b) * v + a]
                            - tmp_f2[((i * o + j) * v + a) * v + b] - tmp_f2[((j * o + i) * v + b) * v + a]
                            + g_vv[(j * v + b) * ov + ia] + g_vv[(i * v + a) * ov + jb]
                            - g_oo[(b * o + j) * ov + ia] - g_oo[(a * o + i) * ov + jb]
                            - g_ov2[((i * o + j) * v + a) * v + b] - g_ov2[((j * o + i) * v + b) * v + a];
                    }
                }
            }
        gdft_arena_free(fm);
    }
}

static double rhf_triples_t(const rhf_ctx *c, const double *t1, const double *t2,
    const double *eps_o, const double *eps_v) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, v3 = v2 * v, ov = c->ov;
    const int64_t ntrip = o * (o + 1) * (o + 2) / 6;
    const gdft_mark tm = gdft_arena_mark();
    int64_t *ti_a = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tj_a = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tk_a = gdft_take((size_t)ntrip * sizeof(int64_t));
    double *ek_dbc = gdft_big_alloc((size_t)(o * v3) * sizeof(double));
    double *t2_abm = gdft_take((size_t)(o * v2 * o) * sizeof(double));
    double *oo_kjm = gdft_take((size_t)(o2 * o * v) * sizeof(double));
    double et = 0.0;
    if (ti_a && tj_a && tk_a && ek_dbc && t2_abm && oo_kjm) {
        int64_t idx = 0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++)
                for (int64_t k = j; k < o; k++) {
                    ti_a[idx] = i; tj_a[idx] = j; tk_a[idx] = k; idx++;
                }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t k = 0; k < o; k++) {
            double *ek = ek_dbc + k * v3;
            for (int64_t d = 0; d < v; d++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t ci = 0; ci < v; ci++)
                        ek[(d * v + b) * v + ci] = VVOV(c, b, d, k, ci);
            for (int64_t m1 = 0; m1 < o; m1++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        t2_abm[(k * v2 + a * v + b) * o + m1] = t2[((k * o + m1) * v + a) * v + b];
            for (int64_t j = 0; j < o; j++)
                for (int64_t m1 = 0; m1 < o; m1++)
                    for (int64_t ci = 0; ci < v; ci++)
                        oo_kjm[((k * o + j) * o + m1) * v + ci] = OOOV(c, m1, j, k, ci);
        }
        const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads && nth > 1) bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(+ : et) if (nth > 1)
        {
            const gdft_mark lm = gdft_arena_mark();
            double *w3 = gdft_take((size_t)v3 * sizeof(double));
            double *p3 = gdft_take((size_t)v3 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t t = 0; t < ntrip; t++) {
                const int64_t i = ti_a[t], j = tj_a[t], k = tk_a[t];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + j) * v2, v, ek_dbc + k * v3, v2, 0.0, w3, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + k) * v2, v, ek_dbc + j * v3, v2, 0.0, p3, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(a * v + ci) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + i) * v2, v, ek_dbc + k * v3, v2, 0.0, p3, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(b * v + a) * v + ci];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + k) * v2, v, ek_dbc + i * v3, v2, 0.0, p3, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(b * v + ci) * v + a];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + i) * v2, v, ek_dbc + j * v3, v2, 0.0, p3, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(ci * v + a) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + j) * v2, v, ek_dbc + i * v3, v2, 0.0, p3, v2);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(ci * v + b) * v + a];

                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + i * v2 * o, o, oo_kjm + (k * o + j) * ov, v, 1.0, w3, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + i * v2 * o, o, oo_kjm + (j * o + k) * ov, v, 0.0, p3, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(a * v + ci) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + j * v2 * o, o, oo_kjm + (k * o + i) * ov, v, 0.0, p3, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(b * v + a) * v + ci];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + j * v2 * o, o, oo_kjm + (i * o + k) * ov, v, 0.0, p3, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(b * v + ci) * v + a];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + k * v2 * o, o, oo_kjm + (j * o + i) * ov, v, 0.0, p3, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(ci * v + a) * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + k * v2 * o, o, oo_kjm + (i * o + j) * ov, v, 0.0, p3, v);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t ci = 0; ci < v; ci++)
                            w3[(a * v + b) * v + ci] += p3[(ci * v + b) * v + a];

                const double eijk = eps_o[i] + eps_o[j] + eps_o[k];
                const double wt = (i == j && j == k) ? (1.0 / 3.0) : ((i == j || j == k) ? 1.0 : 2.0);
                double loc_e = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double t_ia = t1[i * v + a], eijka = eijk - eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double t_jb = t1[j * v + b], eijkab = eijka - eps_v[b];
                        const double g_iajb = OVOV(c, i, a, j, b);
                        for (int64_t ci = 0; ci < v; ci++) {
                            const double w_abc = w3[(a * v + b) * v + ci];
                            const double w_acb = w3[(a * v + ci) * v + b];
                            const double w_bac = w3[(b * v + a) * v + ci];
                            const double w_bca = w3[(b * v + ci) * v + a];
                            const double w_cab = w3[(ci * v + a) * v + b];
                            const double w_cba = w3[(ci * v + b) * v + a];
                            const double v_abc = w_abc + t_ia * OVOV(c, j, b, k, ci)
                                + t_jb * OVOV(c, i, a, k, ci) + t1[k * v + ci] * g_iajb;
                            const double z = 4.0 * w_abc + w_bca + w_cab - 2.0 * (w_acb + w_bac + w_cba);
                            loc_e += z * v_abc / (eijkab - eps_v[ci]);
                        }
                    }
                }
                et += wt * loc_e;
            }
            gdft_arena_free(lm);
        }
        if (bl->set_threads && nth > 1) bl->set_threads(saved_bl);
    }
    gdft_big_free(ek_dbc);
    gdft_arena_free(tm);
    return et;
}

int cc_rhf_solve(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv,
    const double *ex_oooo, const double *ex_ooov, const double *ex_ovov,
    const double *ex_oovv, const double *ex_vvov, const double *ex_vvvv,
    const double *eps_o, const double *eps_v, int kind, int maxit, int diis_max, double tol,
    double *e_corr, double **out_t1, double **out_t2) {
    const int n_diis = (diis_max > 0 && diis_max <= CC_DIIS_CAP) ? diis_max : (diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : CC_DIIS);
    GDFT_SPAN_FN("cc");
    const int use_exact = (ex_oooo != NULL);
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int cisd = (kind == 2);
    const int mp_mode = (kind == 5 || kind == 6 || kind == 7);
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int64_t op = o * (o + 1) / 2, om = o * (o - 1) / 2;
    const int64_t vp = v * (v + 1) / 2, vm = v * (v - 1) / 2;
    const int64_t namp = ov + o2v2;
    const gdft_mark am = gdft_arena_mark();

    rhf_ctx c = {
        .bl = bl,
        .gpu = gdft_gpu_default_dev(), .nth = nth, .use_exact = use_exact, .cisd = cisd,
        .o = o, .v = v, .o2 = o2, .v2 = v2, .ov = ov, .o2v2 = o2v2,
        .op = op, .om = om, .vp = vp, .vm = vm, .nfit = nfit, .b_vv = b_vv,
        .e_oooo = use_exact ? (double *)ex_oooo : gdft_take((size_t)(o2 * o2) * sizeof(double)),
        .e_ooov = use_exact ? (double *)ex_ooov : gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ovov = use_exact ? (double *)ex_ovov : gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_oovv_c = use_exact ? (double *)ex_oovv : gdft_take((size_t)(o2 * v2) * sizeof(double)),
        .e_vvov = use_exact ? (double *)ex_vvov : gdft_big_alloc((size_t)(v2 * ov) * sizeof(double)),
        .b_vv_a = (!use_exact && b_vv) ? gdft_big_alloc((size_t)(v * nfit * v) * sizeof(double)) : NULL,
        .l_ovov = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double)),
        .l_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double)),
        .l_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .l_vvov = gdft_big_alloc((size_t)(v2 * ov) * sizeof(double)),
        .e_vvvo_t = gdft_big_alloc((size_t)(v2 * ov) * sizeof(double)),
        .e_vovv_am = gdft_big_alloc((size_t)(v * o * v2) * sizeof(double)),
        .e_ooov_mi = gdft_take((size_t)(o * o2 * v) * sizeof(double)),
        .e_ooov_lc = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ooov_ki = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_vvov_ac = gdft_big_alloc((size_t)(v * ov * v) * sizeof(double)),
        .m_r1 = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .ev_ia_ck = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .vp_ex = (use_exact || ((size_t)(vp * vp + vm * vm) * sizeof(double) <= (1024ull << 20)))
            ? gdft_big_alloc((size_t)(vp * vp) * sizeof(double)) : NULL,
        .vm_ex = ((use_exact || ((size_t)(vp * vp + vm * vm) * sizeof(double) <= (1024ull << 20))) && vm > 0)
            ? gdft_big_alloc((size_t)(vm * vm) * sizeof(double)) : NULL,
    };

    double *t1 = gdft_take((size_t)ov * sizeof(double));
    double *t2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *r1 = gdft_take((size_t)ov * sizeof(double));
    double *r2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    double *ltau = gdft_take((size_t)o2v2 * sizeof(double));
    double *fov = gdft_take((size_t)ov * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double));
    double *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *w1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *w2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_ov = gdft_take((size_t)(o2v2 > ov * ov ? o2v2 : ov * ov) * sizeof(double));
    double *tmp_x = gdft_take((size_t)namp * sizeof(double));
    double *tau_p = gdft_take((size_t)(op * vp) * sizeof(double));
    double *tau_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
    int diis_ok = 1;
    for (int i = 0; i < n_diis; i++) {
        d_x[i] = gdft_take((size_t)namp * sizeof(double));
        d_e[i] = gdft_take((size_t)namp * sizeof(double));
        if (!d_x[i] || !d_e[i]) diis_ok = 0;
    }

    if (!c.e_oooo || !c.e_ooov || !c.e_ovov || !c.e_oovv_c || !c.e_vvov || (!use_exact && !c.b_vv_a)
        || !c.l_ovov || !c.e_ovov_k || !c.e_oovv_cd || !c.l_oovv_cd || !c.l_ooov || !c.l_vvov
        || !c.e_vvvo_t || !c.e_vovv_am || !c.e_ooov_mi || !c.e_ooov_lc || !c.e_ooov_ki || !c.e_vvov_ac
        || !c.m_r1 || !c.ev_ia_ck || !t1 || !t2 || !r1 || !r2 || !tau || !ltau || !fov || !foo || !fvv
        || !woo || !w1 || !w2 || !a1 || !a2 || !a3 || !s1 || !s2 || !tmp_o4 || !tmp_ov || !tmp_x
        || !tau_p || (om > 0 && vm > 0 && !tau_m)
        || (use_exact && (!c.vp_ex || (vm > 0 && !c.vm_ex))) || !diis_ok) {
        gdft_big_free(c.b_vv_a); gdft_big_free(c.l_vvov); gdft_big_free(c.e_vvvo_t);
        gdft_big_free(c.e_vovv_am); gdft_big_free(c.e_vvov_ac);
        gdft_big_free(c.vp_ex); gdft_big_free(c.vm_ex);
        if (!use_exact) gdft_big_free(c.e_vvov);
        gdft_arena_free(am);
        return -1;
    }

    if (!use_exact && vm > 0 && c.vp_ex && !c.vm_ex) { gdft_big_free(c.vp_ex); c.vp_ex = NULL; }
    rhf_build_ints(&c, b_oo, b_ov, ex_vvvv);

    memset(t1, 0, (size_t)ov * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double eij = eps_o[i] + eps_o[j];
            double *tij = t2 + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = OVOV(&c, i, a, j, b) / (eija - eps_v[b]);
            }
        }

    int diis_cnt = 0;
    double ec = 0.0, prev_r = 1e9;
    const int n_iter = mp_mode ? (kind == 5 ? 1 : 2) : maxit;
    if (mp_mode) {
        for (int64_t i = 0; i < o2v2; i++) ec += c.l_oovv_cd[i] * t2[i];
    }

    for (int it = 0; it < n_iter; it++) {
        rhf_pack_tau(&c, t1, t2, tau, ltau, tau_p, tau_m);
        rhf_build_intermediates(&c, t1, t2, tau, fov, foo, fvv, woo, w1, w2, a1, a2, a3, s1, s2, tmp_o4);
        rhf_build_r1(&c, t1, t2, ltau, fov, foo, fvv, r1);
        rhf_build_r2(&c, t1, t2, tau, tau_p, tau_m, fov, foo, fvv, woo, w1, w2, a1, a2, a3, s1, s2, tmp_ov, r2);

        double rmax = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                const double t1n = r1[ia] / (eps_o[i] - eps_v[a]);
                const double dt = t1n - t1[ia];
                if (fabs(dt) > rmax) rmax = fabs(dt);
                tmp_x[ia] = dt;
                t1[ia] = t1n;
            }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double eij = eps_o[i] + eps_o[j];
                const int64_t ij_off = (i * o + j) * v2;
                double *t2ij = t2 + ij_off, *dtij = tmp_x + ov + ij_off;
                const double *r2ij = r2 + ij_off;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double t2n = r2ij[a * v + b] / (eija - eps_v[b]);
                        const double dt = t2n - t2ij[a * v + b];
                        if (fabs(dt) > rmax) rmax = fabs(dt);
                        dtij[a * v + b] = dt;
                        t2ij[a * v + b] = t2n;
                    }
                }
            }

        if (mp_mode && kind == 5) {
            ec = 0.0;
            for (int64_t i = 0; i < o2v2; i++) ec += c.l_oovv_cd[i] * t2[i];
            break;
        }
        if (!mp_mode) {
            if (rmax > 5.0 * prev_r && it > 2) diis_cnt = 0;
            prev_r = rmax;
            int slot;
            if (diis_cnt < n_diis) {
                slot = diis_cnt++;
            } else {
                double *tx = d_x[0], *te = d_e[0];
                for (int k = 0; k < n_diis - 1; k++) { d_x[k] = d_x[k + 1]; d_e[k] = d_e[k + 1]; }
                d_x[n_diis - 1] = tx; d_e[n_diis - 1] = te;
                slot = n_diis - 1;
            }
            memcpy(d_x[slot], t1, (size_t)ov * sizeof(double));
            memcpy(d_x[slot] + ov, t2, (size_t)o2v2 * sizeof(double));
            memcpy(d_e[slot], tmp_x, (size_t)namp * sizeof(double));
            if (diis_cnt >= 2) {
                cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
                memcpy(t1, tmp_x, (size_t)ov * sizeof(double));
                memcpy(t2, tmp_x + ov, (size_t)o2v2 * sizeof(double));
            }
        }

        double e_new = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : e_new) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double *t2ij = t2 + (i * o + j) * v2;
                const double *lij = c.l_oovv_cd + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double tia = cisd ? 0.0 : t1[i * v + a];
                    for (int64_t b = 0; b < v; b++)
                        e_new += lij[a * v + b] * (t2ij[a * v + b] + tia * t1[j * v + b]);
                }
            }
        ec = e_new;
        if (!mp_mode && rmax < tol) break;
    }

    if (triples && o >= 1 && v >= 1)
        ec += rhf_triples_t(&c, t1, t2, eps_o, eps_v);

    *e_corr = ec;
    if (out_t1) {
        *out_t1 = malloc((size_t)ov * sizeof(double));
        if (*out_t1) memcpy(*out_t1, t1, (size_t)ov * sizeof(double));
    }
    if (out_t2) {
        *out_t2 = malloc((size_t)o2v2 * sizeof(double));
        if (*out_t2) memcpy(*out_t2, t2, (size_t)o2v2 * sizeof(double));
    }

    gdft_big_free(c.b_vv_a); gdft_big_free(c.l_vvov); gdft_big_free(c.e_vvvo_t);
    gdft_big_free(c.e_vovv_am); gdft_big_free(c.e_vvov_ac);
    gdft_big_free(c.vp_ex); gdft_big_free(c.vm_ex);
    if (!use_exact) gdft_big_free(c.e_vvov);
    gdft_arena_free(am);
    return 0;
}

#undef OOOO
#undef OOOV
#undef OVOV
#undef OOVV_C
#undef VVOV
