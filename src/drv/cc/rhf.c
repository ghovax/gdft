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
    double *e_vvvo_t, *e_vovv_am, *e_ooov_mi, *e_ooov_lc, *e_ooov_ki;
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
    const int nt_cap = nth;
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
    } else if (k >= nt_cap * 256 && m * n <= 65536) {
        const gdft_mark km = gdft_arena_mark();
        const size_t mn = (size_t)(m * n);
        const size_t stride = (mn + 15u) & ~(size_t)15u;
        double *parts = gdft_take_zeros((size_t)nt_cap * stride * sizeof(double));
        if (parts) {
#pragma omp parallel num_threads(nt_cap)
            {
                const int tid = gdft_tid();
                const int nt =
#ifdef _OPENMP
                    omp_get_num_threads();
#else
                    1;
#endif
                const int64_t k0 = (k * tid) / nt, k1 = (k * (tid + 1)) / nt;
                if (k1 > k0) {
                    const double *ap = (ta == NO_TRANS) ? (a + k0) : (a + k0 * lda);
                    const double *bp = (tb == NO_TRANS) ? (b + k0 * ldb) : (b + k0);
                    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k1 - k0, alpha, ap, lda, bp, ldb, 0.0,
                        parts + (size_t)tid * stride, n);
                }
            }
            for (int64_t r = 0; r < m; r++) {
                double *cr = c + r * ldc;
                if (beta == 0.0) {
                    for (int64_t j = 0; j < n; j++) cr[j] = 0.0;
                } else if (beta != 1.0) {
                    for (int64_t j = 0; j < n; j++) cr[j] *= beta;
                }
                for (int t = 0; t < nt_cap; t++) {
                    const double *pr = parts + (size_t)t * stride + r * n;
                    for (int64_t j = 0; j < n; j++) cr[j] += pr[j];
                }
            }
            gdft_arena_free(km);
        } else {
            gdft_arena_free(km);
            bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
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
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *tr = gdft_take((size_t)ov * sizeof(double));
#pragma omp for collapse(2) schedule(static)
        for (int64_t a = 0; a < v; a++)
            for (int64_t ci = 0; ci < v; ci++) {
                const double *src = c->e_vvov + (a * v + ci) * ov;
                for (int64_t k = 0; k < o; k++) {
                    const double *sk = src + k * v;
                    memcpy(c->e_vovv_am + (a * o + k) * v2 + ci * v, sk, (size_t)v * sizeof(double));
                    for (int64_t d = 0; d < v; d++)
                        tr[d * o + k] = sk[d];
                }
                for (int64_t d = 0; d < v; d++)
                    memcpy(c->e_vvvo_t + (ci * v + d) * ov + a * o, tr + d * o, (size_t)o * sizeof(double));
            }
#pragma omp for schedule(static)
        for (int64_t a = 0; a < v; a++) {
            const double *ea = c->e_vvov + a * v * ov;
            double *la = c->l_vvov + a * v * ov;
            for (int64_t k = 0; k < o; k++) {
                for (int64_t c0 = 0; c0 < v; c0 += 32) {
                    const int64_t c1 = (c0 + 32 < v) ? (c0 + 32) : v;
                    for (int64_t d0 = 0; d0 < v; d0 += 32) {
                        const int64_t d1 = (d0 + 32 < v) ? (d0 + 32) : v;
                        for (int64_t ci = c0; ci < c1; ci++) {
                            const double *src = ea + ci * ov + k * v;
                            double *dst = la + ci * ov + k * v;
                            for (int64_t d = d0; d < d1; d++)
                                dst[d] = 2.0 * src[d] - ea[d * ov + k * v + ci];
                        }
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }
}

static void rhf_pack_tau(const rhf_ctx *c, const double *t1, const double *t2,
    double *tau, double *ltau, double *tau_p, double *tau_m) {
    const int nth = c->nth, cisd = c->cisd;
    const int64_t o = c->o, v = c->v, v2 = c->v2, vp = c->vp, vm = c->vm;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *restrict t2ij = t2 + (i * o + j) * v2;
            const double *restrict t2ji = t2 + (j * o + i) * v2;
            double *restrict tauij = tau + (i * o + j) * v2;
            double *restrict ltauij = ltau + (i * o + j) * v2;
            const double *restrict t1i = t1 + i * v;
            const double *restrict t1j = t1 + j * v;
            for (int64_t a = 0; a < v; a++) {
                const double tia = cisd ? 0.0 : t1i[a];
                const double tja = cisd ? 0.0 : t1j[a];
                const double *restrict r_ij = t2ij + a * v;
                const double *restrict r_ji = t2ji + a * v;
                double *restrict d_tau = tauij + a * v;
                double *restrict d_ltau = ltauij + a * v;
#pragma omp simd
                for (int64_t b = 0; b < v; b++) {
                    const double t_ab = r_ij[b] + tia * t1j[b];
                    const double t_ba = r_ji[b] + tja * t1i[b];
                    d_tau[b] = t_ab;
                    d_ltau[b] = 2.0 * t_ab - t_ba;
                }
            }
        }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *restrict tij = tau + (i * o + j) * v2;
            const double *restrict tji = tau + (j * o + i) * v2;
            double *restrict dp = tau_p + ij_p * vp;
            int64_t cd_p = 0;
            for (int64_t ci = 0; ci < v; ci++) {
                const double *restrict r1 = tij + ci * v;
                const double *restrict r2 = tji + ci * v;
                dp[cd_p++] = 0.5 * r1[ci];
#pragma omp simd
                for (int64_t d = ci + 1; d < v; d++)
                    dp[cd_p + (d - ci - 1)] = 0.5 * (r1[d] + r2[d]);
                cd_p += v - ci - 1;
            }
            if (j > i && vm > 0) {
                const int64_t ij_m = i * (o - 1) - i * (i - 1) / 2 + (j - i - 1);
                double *restrict dm = tau_m + ij_m * vm;
                int64_t cd_m = 0;
                for (int64_t ci = 0; ci < v; ci++) {
                    const double *restrict r1 = tij + ci * v;
                    const double *restrict r2 = tji + ci * v;
#pragma omp simd
                    for (int64_t d = ci + 1; d < v; d++)
                        dm[cd_m + (d - ci - 1)] = 0.5 * (r1[d] - r2[d]);
                    cd_m += v - ci - 1;
                }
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
        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
        const size_t fstride = ((size_t)v2 + 15u) & ~(size_t)15u;
        double *fparts = gdft_take_zeros((size_t)pthr * fstride * sizeof(double));
#pragma omp parallel num_threads(pthr) if (pthr > 1)
        {
            double *floc = fparts + (size_t)gdft_tid() * fstride;
#pragma omp for schedule(static)
            for (int64_t kl = 0; kl < o2; kl++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, -1.0,
                    tau + kl * v2, v, c->l_oovv_cd + kl * v2, v, 1.0, floc, v);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        memset(fvv, 0, (size_t)v2 * sizeof(double));
        for (int t = 0; t < pthr; t++) {
            const double *floc = fparts + (size_t)t * fstride;
            for (int64_t idx = 0; idx < v2; idx++) fvv[idx] += floc[idx];
        }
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
                const double *restrict t1i = t1 + i * v;
                for (int64_t l = 0; l < o; l++) {
                    const double *restrict r_il = t2 + ((i * o + l) * v + a) * v;
                    const double *restrict r_li = t2 + ((l * o + i) * v + a) * v;
                    const double tla = t1[l * v + a];
                    double *restrict d1 = a1 + row + l * v;
                    double *restrict d2 = a2 + row + l * v;
                    double *restrict d3 = a3 + row + l * v;
#pragma omp simd
                    for (int64_t d = 0; d < v; d++) {
                        const double tt = t1i[d] * tla;
                        const double t_ilad = r_il[d], t_liad = r_li[d];
                        d1[d] = t_ilad - 0.5 * t_liad;
                        d2[d] = t_ilad + 2.0 * tt;
                        d3[d] = 0.5 * t_liad + tt;
                    }
                }
            }
        /* Stack [a2; a3] * e_ovov_k into one (2*ov, ov, ov) DGEMM so e_ovov_k is streamed once */
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t idx = 0; idx < ov * ov; idx++)
            a2[idx] *= 0.5;
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, 2 * ov, ov, ov, -1.0, a2, ov, c->e_ovov_k, ov, 0.0, s1, ov);
        if (!c->use_exact && c->b_ov && 2 * c->nfit < ov) {
            const gdft_mark dfm = gdft_arena_mark();
            double *a1b = gdft_take((size_t)(ov * c->nfit) * sizeof(double));
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov, c->nfit, ov, 1.0, a1, ov, c->b_ov, ov, 0.0, a1b, c->nfit);
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, c->nfit, 1.0, a1b, c->nfit, c->b_ov, ov, 1.0, s1, ov);
            gdft_arena_free(dfm);
        } else {
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, c->e_ovov, ov, 1.0, s1, ov);
        }

        const gdft_mark wm = gdft_arena_mark();
        double *to1 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        double *to2 = gdft_take((size_t)(o * v * ov) * sizeof(double));
        /* Reuse a2 for tv1 (= g_vv in rhf_build_r2) and a3 for tv2 */
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v * ov, 0.0, a2, v * ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v, 0.0, a3, v * ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov_lc, o * ov, 0.0, to1, o * ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov_ki, o * ov, 0.0, to2, o * ov);
#pragma omp parallel num_threads(nth) if (nth > 1)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *tv2_t = gdft_take((size_t)ov * sizeof(double));
#pragma omp for collapse(2) schedule(static)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    const double *restrict tv2_ia = a3 + ia * ov;
                    for (int64_t ci = 0; ci < v; ci++)
                        for (int64_t k = 0; k < o; k++)
                            tv2_t[k * v + ci] = tv2_ia[ci * o + k];
                    const double *restrict tv1_ia = a2 + ia * ov;
                    const double *restrict s1_ia = s1 + ia * ov;
                    const double *restrict s2_ia = s2 + ia * ov;
                    const double *restrict ov_ia = c->e_ovov + ia * ov;
                    double *restrict w1_ia = w1 + ia * ov;
                    double *restrict w2_ia = w2 + ia * ov;
                    for (int64_t k = 0; k < o; k++) {
                        const double *restrict oovv_kia = c->e_oovv_c + ((k * o + i) * v + a) * v;
                        const double *restrict to1_aki = to1 + (a * o + k) * ov + i * v;
                        const double *restrict to2_aki = to2 + (a * o + k) * ov + i * v;
                        const double *restrict tv2_k = tv2_t + k * v;
                        const double *restrict ov_k = ov_ia + k * v;
                        const double *restrict tv1_k = tv1_ia + k * v;
                        const double *restrict s1_k = s1_ia + k * v;
                        const double *restrict s2_k = s2_ia + k * v;
                        double *restrict w1_k = w1_ia + k * v;
                        double *restrict w2_k = w2_ia + k * v;
#pragma omp simd
                        for (int64_t ci = 0; ci < v; ci++) {
                            w1_k[ci] = ov_k[ci] + tv1_k[ci] - to1_aki[ci] + s1_k[ci];
                            w2_k[ci] = oovv_kia[ci] + tv2_k[ci] - to2_aki[ci] + s2_k[ci];
                        }
                    }
                }
            gdft_arena_free(tm);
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
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double sum = 0.0;
                const double *restrict t1i = t1 + i * v;
                for (int64_t k = 0; k < o; k++) {
                    const double *restrict r_ik = t2 + ((i * o + k) * v + a) * v;
                    const double *restrict r_ki = t2 + ((k * o + i) * v + a) * v;
                    const double *restrict fk = fov + k * v;
                    const double tka = t1[k * v + a];
                    double s = 0.0;
#pragma omp simd reduction(+ : s)
                    for (int64_t ci = 0; ci < v; ci++)
                        s += (2.0 * r_ik[ci] - r_ki[ci] + t1i[ci] * tka) * fk[ci];
                    sum += s;
                }
                r1[i * v + a] += sum;
            }
    }
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, c->m_r1, ov, t1, 1, 1.0, r1, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, o * v2, 1.0, ltau, o * v2, c->e_vovv_am, o * v2, 1.0, r1, v);
    {
        const gdft_mark r1m = gdft_arena_mark();
        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
        const size_t rstride = ((size_t)ov + 15u) & ~(size_t)15u;
        double *rparts = gdft_take_zeros((size_t)pthr * rstride * sizeof(double));
#pragma omp parallel num_threads(pthr) if (pthr > 1)
        {
            double *rloc = rparts + (size_t)gdft_tid() * rstride;
#pragma omp for schedule(static)
            for (int64_t kl = 0; kl < o2; kl++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, -1.0,
                    c->e_ooov_mi + kl * v, o2 * v, ltau + kl * v2, v, 1.0, rloc, v);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        for (int t = 0; t < pthr; t++) {
            const double *rloc = rparts + (size_t)t * rstride;
            for (int64_t idx = 0; idx < ov; idx++) r1[idx] += rloc[idx];
        }
        gdft_arena_free(r1m);
    }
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

    /* Accumulate asymmetric half-residual into tmp_ov, then symmetrize once into r2 */
    if (!cisd) {
        const gdft_mark cm = gdft_arena_mark();
        double *x_ijak = gdft_take((size_t)(o2 * ov) * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, ov, v2, 1.0, tau, v2, c->e_vvvo_t, ov, 0.0, x_ijak, ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, -1.0, x_ijak, o, t1, v, 0.0, tmp_ov, v);
        gdft_arena_free(cm);
    } else {
        memset(tmp_ov, 0, (size_t)o2v2 * sizeof(double));
    }

    {
        const gdft_mark wm = gdft_arena_mark();
        double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                const double *restrict w1_row = w1 + ia * ov;
                const double *restrict w2_row = w2 + ia * ov;
                double *restrict a1_row = a1 + ia * ov;
                double *restrict jb_row = t_kcjb + ia * ov;
                double *restrict bj_row = t_kcbj + ia * ov;
                for (int64_t k = 0; k < o; k++) {
                    const double *restrict r_ik = t2 + ((i * o + k) * v + a) * v;
                    const double *restrict r_ki = t2 + ((k * o + i) * v + a) * v;
                    const double *restrict w1k = w1_row + k * v;
                    const double *restrict w2k = w2_row + k * v;
                    double *restrict a1k = a1_row + k * v;
                    double *restrict jbk = jb_row + k * v;
                    double *restrict bjk = bj_row + k * v;
#pragma omp simd
                    for (int64_t ci = 0; ci < v; ci++) {
                        a1k[ci] = w1k[ci] - 0.5 * w2k[ci];
                        const double tk1 = r_ik[ci], tk2 = r_ki[ci];
                        jbk[ci] = 2.0 * tk1 - tk2;
                        bjk[ci] = tk2;
                    }
                }
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, t_kcjb, ov, 0.0, s1, ov);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, w2, ov, t_kcbj, ov, 0.0, s2, ov);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t idx = 0; idx < ov * ov; idx++)
            s1[idx] += 0.5 * s2[idx];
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
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, v, v, 1.0, t2, v, fvv_p, v, 1.0, tmp_ov, v);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, o * v2, o, -1.0, foo_p, o, t2, o * v2, 1.0, tmp_ov, o * v2);
        if (cisd)
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v * ov, 0.0, a2, v * ov);
        const double *g_vv = a2;
        double *g_oo = a3;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov, o * ov, 0.0, g_oo, o * ov);
        double *oovv_aijb = NULL;
        if (!cisd) {
            double *g_ov = gdft_take((size_t)(o * ov * o) * sizeof(double));
            double *akij_ija_k = gdft_take((size_t)(o2 * ov) * sizeof(double));
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov * o, o, v, 1.0, c->ev_ia_ck, v, t1, v, 0.0, g_ov, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const double *src = g_ov + (i * v + a) * o2;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t j = 0; j < o; j++)
                            akij_ija_k[((i * o + j) * v + a) * o + k] = src[k * o + j];
                }
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, -1.0, akij_ija_k, o, t1, v, 1.0, tmp_ov, v);
            double *oovv_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
            oovv_aijb = gdft_take((size_t)o2v2 * sizeof(double));
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, o, v, 1.0, c->e_oovv_c, v, t1, v, 0.0, oovv_kibj, o);
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, t1, v, oovv_kibj, o2 * v, 0.0, oovv_aijb, o2 * v);
        }

#pragma omp parallel num_threads(nth) if (nth > 1)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *oo_t = oovv_aijb ? gdft_take((size_t)ov * sizeof(double)) : NULL;
#pragma omp for collapse(2) schedule(static)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    if (oo_t) {
                        const double *restrict src = oovv_aijb + (a * o + i) * ov;
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t j = 0; j < o; j++)
                                oo_t[j * v + b] = src[b * o + j];
                    }
                    const double *restrict s1_ia = s1 + ia * ov;
                    const double *restrict gvv_ia = g_vv + ia * ov;
                    const double *restrict goo_ai = g_oo + (a * o + i) * ov;
                    for (int64_t j = 0; j < o; j++) {
                        double *restrict u_ija = tmp_ov + ((i * o + j) * v + a) * v;
                        const double *restrict s1_j = s1_ia + j * v;
                        const double *restrict s2_ja = s2 + (j * v + a) * ov + i * v;
                        const double *restrict gvv_j = gvv_ia + j * v;
                        const double *restrict goo_j = goo_ai + j * v;
                        if (oo_t) {
                            const double *restrict oo_j = oo_t + j * v;
#pragma omp simd
                            for (int64_t b = 0; b < v; b++)
                                u_ija[b] += s1_j[b] + s2_ja[b] + gvv_j[b] - goo_j[b] - oo_j[b];
                        } else {
#pragma omp simd
                            for (int64_t b = 0; b < v; b++)
                                u_ija[b] += s1_j[b] + s2_ja[b] + gvv_j[b] - goo_j[b];
                        }
                    }
                }
            gdft_arena_free(tm);
        }

#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++) {
                double *restrict rij = r2 + (i * o + j) * v2;
                double *restrict rji = r2 + (j * o + i) * v2;
                const double *restrict uij = tmp_ov + (i * o + j) * v2;
                const double *restrict uji = tmp_ov + (j * o + i) * v2;
                const double *restrict eij = c->e_oovv_cd + (i * o + j) * v2;
                for (int64_t a0 = 0; a0 < v; a0 += 32) {
                    const int64_t a1b = (a0 + 32 < v) ? (a0 + 32) : v;
                    for (int64_t b0 = 0; b0 < v; b0 += 32) {
                        const int64_t b1b = (b0 + 32 < v) ? (b0 + 32) : v;
                        for (int64_t a = a0; a < a1b; a++) {
                            double *restrict r_row = rij + a * v;
                            const double *restrict u_row = uij + a * v;
                            const double *restrict e_row = eij + a * v;
                            for (int64_t b = b0; b < b1b; b++) {
                                const double val = r_row[b] + e_row[b] + u_row[b] + uji[b * v + a];
                                r_row[b] = val;
                                if (j > i) rji[b * v + a] = val;
                            }
                        }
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
    double *a2 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
    double *a3 = a2 ? (a2 + ov * ov) : NULL;
    double *s1 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
    double *s2 = s1 ? (s1 + ov * ov) : NULL;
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
        || !c.e_vvvo_t || !c.e_vovv_am || !c.e_ooov_mi || !c.e_ooov_lc || !c.e_ooov_ki
        || !c.m_r1 || !c.ev_ia_ck || !t1 || !t2 || !r1 || !r2 || !tau || !ltau || !fov || !foo || !fvv
        || !woo || !w1 || !w2 || !a1 || !a2 || !a3 || !s1 || !s2 || !tmp_o4 || !tmp_ov || !tmp_x
        || !tau_p || (om > 0 && vm > 0 && !tau_m)
        || (use_exact && (!c.vp_ex || (vm > 0 && !c.vm_ex))) || !diis_ok) {
        gdft_big_free(c.b_vv_a); gdft_big_free(c.l_vvov); gdft_big_free(c.e_vvvo_t);
        gdft_big_free(c.e_vovv_am);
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
    gdft_big_free(c.e_vovv_am);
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
