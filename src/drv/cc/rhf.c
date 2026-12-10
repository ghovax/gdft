#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_gpu.h"
#include "../../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

enum {
    _CC_AB_BLK = 16,
    _CC_VVVV_PBLK = 640,
    _CC_R2_AB_BLK = 32,
    _CC_T_ABLK = 32
};

typedef struct {
    const gdft_blas *bl;
    int nth, use_exact, cisd;
    int64_t o, v, o2, v2, ov, o2v2, op, om, vp, vm, nfit;
    const double *b_ov;
    const double *b_vv;
    double *e_oooo, *e_ooov, *e_ovov, *e_oovv_c, *e_vvov;
    double *e_ovov_k, *e_oovv_cd, *l_oovv_cd, *l_ooov;
    double *e_ooov_mi, *e_ooov_lc, *e_ooov_ki;
    double *m_r1;
    const double *ex_vvvv;
} rhf_ctx;

#define _OOOO(c, i, j, k, l) (c)->e_oooo[((i) * (c)->o + (j)) * (c)->o2 + (k) * (c)->o + (l)]
#define _OOOV(c, i, j, k, a) (c)->e_ooov[((i) * (c)->o + (j)) * (c)->ov + (k) * (c)->v + (a)]
#define _OVOV(c, i, a, j, b) (c)->e_ovov[((i) * (c)->v + (a)) * (c)->ov + (j) * (c)->v + (b)]
#define _OOVV_C(c, i, j, a, b) (c)->e_oovv_c[((i) * (c)->o + (j)) * (c)->v2 + (a) * (c)->v + (b)]
#define _VVOV(c, a, b, k, d) (c)->e_vvov[((a) * (c)->v + (b)) * (c)->ov + (k) * (c)->v + (d)]

static void cc_dgemm_mt(const gdft_blas *bl, int nth, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0 || k <= 0)
        return;
    if (nth <= 1 || !gdft_blas_single_thr()) {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
#if (defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL))) || defined(GDFT_GPU_CUDA) || defined(GDFT_GPU_HIP)
    if (gdft_gpu_ozaki_dgemm_try(NULL, ta == TRANS, tb == TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            NULL) == GDFT_GPU_OK)
        return;
#endif
    const int nt_cap = nth;
    if (m >= n && m >= nt_cap) {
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
    } else if (n >= nt_cap) {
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
    } else if (k >= nt_cap) {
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
            return;
        }
        gdft_arena_free(km);
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

static void rhf_build_ints(rhf_ctx *c, const double *b_oo, const double *b_ov, const double *ex_vvvv) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov;
    c->b_ov = b_ov;
    if (!c->use_exact) {
        const int64_t nfit = c->nfit;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, c->e_oooo, o2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, c->e_ooov, ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, c->e_ovov, ov);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, c->b_vv, v2, 0.0, c->e_oovv_c, v2);
        if (c->e_vvov)
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, ov, nfit, 1.0, c->b_vv, v2, b_ov, ov, 0.0, c->e_vvov, ov);
    } else {
        c->ex_vvvv = ex_vvvv;
    }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t jb = j * v + b;
                    const double g1 = _OVOV(c, i, a, j, b), g2 = _OVOV(c, i, b, j, a);
                    c->e_ovov_k[ia * ov + jb] = g2;
                    if (c->m_r1) c->m_r1[ia * ov + jb] = 2.0 * g1 - _OOVV_C(c, i, j, a, b);
                }
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++) {
            const int64_t kl = k * o + l;
            for (int64_t ci = 0; ci < v; ci++)
                for (int64_t d = 0; d < v; d++) {
                    const double g1 = _OVOV(c, k, ci, l, d), g2 = _OVOV(c, k, d, l, ci);
                    if (c->e_oovv_cd) c->e_oovv_cd[kl * v2 + ci * v + d] = g1;
                    c->l_oovv_cd[kl * v2 + ci * v + d] = 2.0 * g1 - g2;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t ci = 0; ci < v; ci++) {
                    c->l_ooov[(k * o + i) * ov + l * v + ci] = 2.0 * _OOOV(c, k, i, l, ci) - _OOOV(c, l, i, k, ci);
                    c->e_ooov_mi[i * o2 * v + (k * o + l) * v + ci] = _OOOV(c, k, i, l, ci);
                    c->e_ooov_lc[(l * o + k) * ov + i * v + ci] = _OOOV(c, l, i, k, ci);
                    c->e_ooov_ki[(l * o + k) * ov + i * v + ci] = _OOOV(c, k, i, l, ci);
                }
        }
}

static void rhf_pack_tau(const rhf_ctx *c, const double *t1, const double *t2,
    double *tau, double *ltau, double *tau_p, double *tau_m) {
    const int nth = c->nth, cisd = c->cisd; (void)nth;
    const int64_t o = c->o, v = c->v, v2 = c->v2, vp = c->vp, vm = c->vm;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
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
                const double *restrict r_ij = t2ij + a * v;
                const double *restrict r_ji = t2ji + a * v;
                double *restrict d_tau = tauij + a * v;
                double *restrict d_ltau = ltauij + a * v;
#pragma omp simd
                for (int64_t b = 0; b < v; b++) {
                    const double t_ab = r_ij[b] + tia * t1j[b];
                    d_tau[b] = t_ab;
                    d_ltau[b] = 2.0 * r_ij[b] - r_ji[b];
                }
            }
        }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *restrict tij = tau + (i * o + j) * v2;
            const double *restrict tji = tau + (j * o + i) * v2;
            double *restrict dp = tau_p + ij_p * vp;
            double *restrict dm = (j > i && vm > 0)
                ? (tau_m + (i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm) : NULL;
            int64_t cd_p = 0, cd_m = 0;
            for (int64_t ci = 0; ci < v; ci++) {
                const double *restrict r1 = tij + ci * v;
                const double *restrict r2 = tji + ci * v;
                dp[cd_p++] = 0.5 * r1[ci];
                if (dm) {
#pragma omp simd
                    for (int64_t d = ci + 1; d < v; d++) {
                        const double s1 = r1[d], s2 = r2[d];
                        dp[cd_p + (d - ci - 1)] = 0.5 * (s1 + s2);
                        dm[cd_m + (d - ci - 1)] = 0.5 * (s1 - s2);
                    }
                    cd_m += v - ci - 1;
                } else {
#pragma omp simd
                    for (int64_t d = ci + 1; d < v; d++)
                        dp[cd_p + (d - ci - 1)] = 0.5 * (r1[d] + r2[d]);
                }
                cd_p += v - ci - 1;
            }
        }
}

static int rhf_df_vvov_t1(const rhf_ctx *c, const double *t1, double *a2, double *a3) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov, nfit = c->nfit;
    const gdft_mark dm = gdft_arena_mark();
    double *bt = gdft_take((size_t)(nfit * ov) * sizeof(double));
    if (!bt) { gdft_arena_free(dm); return -1; }
    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
    for (int64_t p = 0; p < nfit; p++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, v, 1.0, t1, v, c->b_vv + p * v2, v, 0.0, bt + p * ov, v);
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ov, ov, nfit, 1.0, bt, ov, c->b_ov, ov, 0.0, a2, ov);
    if (a3) {
        double *bo = gdft_take((size_t)(nfit * o2) * sizeof(double));
        double *tmp = gdft_take((size_t)(v2 * o2) * sizeof(double));
        if (!bo || !tmp) { gdft_arena_free(dm); return -1; }
        const int sv2 = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
        for (int64_t p = 0; p < nfit; p++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 1.0, t1, v, c->b_ov + p * ov, v, 0.0, bo + p * o2, o);
        if (pthr > 1 && bl->set_threads && sv2 > 0) bl->set_threads(sv2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, o2, nfit, 1.0, c->b_vv, v2, bo, o2, 0.0, tmp, o2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double *restrict dst = a3 + (i * v + a) * ov;
                for (int64_t b = 0; b < v; b++)
                    memcpy(dst + b * o, tmp + (a * v + b) * o2 + i * o, (size_t)o * sizeof(double));
            }
    }
    gdft_arena_free(dm);
    return 0;
}

static int rhf_build_intermediates(const rhf_ctx *c, const double *t1, const double *t2, const double *tau,
    double *fov, double *foo, double *fvv, double *woo, double *w1, double *w2,
    double *a1, double *a2, double *a3, double *tmp_o4, double *tmp_ov) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth, cisd = c->cisd;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov;

    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 2.0, c->e_ovov, ov, t1, 1, 0.0, fov, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, -1.0, c->e_ovov_k, ov, t1, 1, 1.0, fov, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, o, o * v2, 1.0, c->l_oovv_cd, o * v2, tau, o * v2, 0.0, foo, o);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2, 1, ov, 1.0, c->l_ooov, ov, t1, 1, 1.0, foo, 1);

    {
        const gdft_mark fm = gdft_arena_mark();
        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
        const size_t fstride = ((size_t)v2 + 15u) & ~(size_t)15u;
        double *fparts = gdft_take_zeros((size_t)pthr * fstride * sizeof(double));
        if (!fparts) {
            if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
            gdft_arena_free(fm);
            return -1;
        }
#pragma omp parallel num_threads(pthr)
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
        if (!c->use_exact && c->b_ov && c->b_vv) {
            const int64_t nfit = c->nfit;
            double *bp = gdft_take((size_t)nfit * sizeof(double));
            double *bt = gdft_take((size_t)(nfit * ov) * sizeof(double));
            if (bp && bt) {
                cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nfit, 1, ov, 2.0, c->b_ov, ov, t1, 1, 0.0, bp, 1);
                cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v2, 1, nfit, 1.0, c->b_vv, v2, bp, 1, 1.0, fvv, 1);
                const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
                if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
                for (int64_t p = 0; p < nfit; p++)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0,
                        t1, v, c->b_vv + p * v2, v, 0.0, bt + p * ov, v);
                if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
                cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, v, nfit * o, -1.0, bt, v, c->b_ov, v, 1.0, fvv, v);
            } else {
                gdft_arena_free(fm);
                return -1;
            }
        } else {
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, v2, 1, ov, 2.0, c->e_vvov, ov, t1, 1, 1.0, fvv, 1);
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t a = 0; a < v; a++) {
                double *restrict fa = fvv + a * v;
                const double *restrict ea = c->e_vvov + a * v * ov;
                for (int64_t d = 0; d < v; d++) {
                    const double *restrict ead = ea + d * ov;
                    for (int64_t k = 0; k < o; k++) {
                        const double tkd = t1[k * v + d];
                        const double *restrict eadk = ead + k * v;
#pragma omp simd
                        for (int64_t b = 0; b < v; b++)
                            fa[b] -= eadk[b] * tkd;
                    }
                }
            }
        }
        gdft_arena_free(fm);
    }

    if (!cisd)
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * o, o, v, 1.0, c->e_ooov, v, t1, v, 0.0, tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++) {
            double *wkl = woo + (k * o + l) * o2;
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double val = _OOOO(c, k, i, l, j);
                    if (!cisd)
                        val += tmp_o4[((k * o + i) * o + l) * o + j] + tmp_o4[((l * o + j) * o + k) * o + i];
                    wkl[i * o + j] = val;
                }
        }
    if (!cisd) {
        const double *e_cd = c->e_oovv_cd;
        if (!e_cd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++) {
                    double *dst = w1 + (k * o + l) * v2;
                    for (int64_t ci = 0; ci < v; ci++)
                        memcpy(dst + ci * v, c->e_ovov + (k * v + ci) * ov + l * v, (size_t)v * sizeof(double));
                }
            e_cd = w1;
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_cd, v2, tau, v2, 1.0, woo, o2);
    }

    if (!cisd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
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
                        d1[d] = t_ilad - 0.5 * t_liad - tt;
                        d2[d] = 0.5 * t_ilad;
                        d3[d] = 0.5 * t_liad + tt;
                    }
                }
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, 2 * ov, ov, ov, -1.0, a2, ov, c->e_ovov_k, ov, 0.0, w1, ov);
        if (!c->use_exact && c->b_ov && 2 * c->nfit < ov) {
            const gdft_mark dfm = gdft_arena_mark();
            double *a1b = gdft_take((size_t)(ov * c->nfit) * sizeof(double));
            if (!a1b) {
                gdft_arena_free(dfm);
                return -1;
            }
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov, c->nfit, ov, 1.0, a1, ov, c->b_ov, ov, 0.0, a1b, c->nfit);
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, c->nfit, 1.0, a1b, c->nfit, c->b_ov, ov, 1.0, w1, ov);
            gdft_arena_free(dfm);
        } else {
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, c->e_ovov, ov, 1.0, w1, ov);
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t row = (i * v + a) * ov;
                const double *restrict t1i = t1 + i * v;
                for (int64_t l = 0; l < o; l++) {
                    const double tla = t1[l * v + a];
                    double *restrict d1 = a1 + row + l * v;
#pragma omp simd
                    for (int64_t d = 0; d < v; d++)
                        d1[d] += t1i[d] * tla;
                }
            }

        if (!c->e_vvov && c->b_ov && c->b_vv) {
            if (rhf_df_vvov_t1(c, t1, a2, a3) != 0) return -1;
        } else {
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v * ov, 0.0, a2, v * ov);
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v, 0.0, a3, v * ov);
        }
        double *to1 = tmp_ov;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov_lc, o * ov, 0.0, to1, o * ov);
        const gdft_mark wm = gdft_arena_mark();
        const int64_t ab_blk = _CC_AB_BLK;
        const int64_t na_max = (v < ab_blk) ? v : ab_blk;
        double *to2_blk = gdft_take((size_t)(na_max * o * ov) * sizeof(double));
        if (!to2_blk) {
            gdft_arena_free(wm);
            return -1;
        }
        int w_err = 0;
        for (int64_t a0 = 0; a0 < v; a0 += ab_blk) {
            const int64_t na = (v - a0 < ab_blk) ? (v - a0) : ab_blk;
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, na, o * ov, o, 1.0, t1 + a0, v, c->e_ooov_ki, o * ov, 0.0, to2_blk, o * ov);
#pragma omp parallel num_threads(nth)
            {
                const gdft_mark tm = gdft_arena_mark();
                double *tv2_t = gdft_take((size_t)ov * sizeof(double));
                if (!tv2_t) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                    w_err = 1;
                }
#pragma omp for collapse(2) schedule(static)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t ai = 0; ai < na; ai++) {
                        if (!tv2_t) continue;
                        const int64_t a = a0 + ai;
                        const int64_t ia = i * v + a;
                        const double *restrict tv2_ia = a3 + ia * ov;
                        for (int64_t ci = 0; ci < v; ci++)
                            for (int64_t k = 0; k < o; k++)
                                tv2_t[k * v + ci] = tv2_ia[ci * o + k];
                        const double *restrict tv1_ia = a2 + ia * ov;
                        const double *restrict ov_ia = c->e_ovov + ia * ov;
                        double *restrict w1_ia = w1 + ia * ov;
                        double *restrict w2_ia = w2 + ia * ov;
                        for (int64_t k = 0; k < o; k++) {
                            const double *restrict oovv_kia = c->e_oovv_c + ((k * o + i) * v + a) * v;
                            const double *restrict to1_aki = to1 + (a * o + k) * ov + i * v;
                            const double *restrict to2_aki = to2_blk + (ai * o + k) * ov + i * v;
                            const double *restrict tv2_k = tv2_t + k * v;
                            const double *restrict ov_k = ov_ia + k * v;
                            const double *restrict tv1_k = tv1_ia + k * v;
                            double *restrict w1_k = w1_ia + k * v;
                            double *restrict w2_k = w2_ia + k * v;
#pragma omp simd
                            for (int64_t ci = 0; ci < v; ci++) {
                                const double v1 = ov_k[ci] + tv1_k[ci] - to1_aki[ci] + w1_k[ci];
                                const double v2 = oovv_kia[ci] + tv2_k[ci] - to2_aki[ci] + w2_k[ci];
                                w1_k[ci] = v1 - 0.5 * v2;
                                w2_k[ci] = v2;
                            }
                        }
                    }
                gdft_arena_free(tm);
            }
            if (w_err) {
                gdft_arena_free(wm);
                return -1;
            }
        }
        gdft_arena_free(wm);
    } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t ci = 0; ci < v; ci++) {
                        const double v1 = _OVOV(c, k, ci, i, a);
                        const double v2 = _OOVV_C(c, k, i, a, ci);
                        w1[ia * ov + k * v + ci] = v1 - 0.5 * v2;
                        w2[ia * ov + k * v + ci] = v2;
                    }
            }
    }
    return 0;
}

static int rhf_build_r1(const rhf_ctx *c, const double *t1, const double *t2, const double *ltau,
    const double *fov, const double *foo, const double *fvv, double *tmp_ov, double *r1) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov;
    memset(r1, 0, (size_t)ov * sizeof(double));
    if (!c->cisd) {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, v, 1.0, t1, v, fvv, v, 1.0, r1, v);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, v, o, -1.0, foo, o, t1, v, 1.0, r1, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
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
    if (c->m_r1) {
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, c->m_r1, ov, t1, 1, 1.0, r1, 1);
    } else {
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, 1, ov, 2.0, c->e_ovov, ov, t1, 1, 1.0, r1, 1);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double sum = 0.0;
                for (int64_t j = 0; j < o; j++) {
                    const double *restrict ec_row = c->e_oovv_c + ((i * o + j) * v + a) * v;
                    const double *restrict t1j = t1 + j * v;
                    double sp = 0.0;
#pragma omp simd reduction(+ : sp)
                    for (int64_t b = 0; b < v; b++)
                        sp += ec_row[b] * t1j[b];
                    sum += sp;
                }
                r1[i * v + a] -= sum;
            }
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t ci = 0; ci < v; ci++) {
            double *restrict dst = tmp_ov + (i * v + ci) * ov;
            for (int64_t k = 0; k < o; k++)
                memcpy(dst + k * v, ltau + ((i * o + k) * v + ci) * v, (size_t)v * sizeof(double));
        }
    if (!c->e_vvov && c->b_ov && c->b_vv) {
        const gdft_mark dfm = gdft_arena_mark();
        const int64_t nfit = c->nfit;
        double *x_pov = gdft_take((size_t)(nfit * ov) * sizeof(double));
        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const size_t rstride = ((size_t)ov + 15u) & ~(size_t)15u;
        double *rparts = gdft_take_zeros((size_t)pthr * rstride * sizeof(double));
        if (!x_pov || !rparts) {
            gdft_arena_free(dfm);
            return -1;
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nfit, ov, ov, 1.0, c->b_ov, ov, tmp_ov, ov, 0.0, x_pov, ov);
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            double *rloc = rparts + (size_t)gdft_tid() * rstride;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nfit; p++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, x_pov + p * ov, v, c->b_vv + p * v2, v, 1.0, rloc, v);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        for (int t = 0; t < pthr; t++) {
            const double *rloc = rparts + (size_t)t * rstride;
            for (int64_t idx = 0; idx < ov; idx++) r1[idx] += rloc[idx];
        }
        gdft_arena_free(dfm);
    } else {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o, v, v * ov, 1.0, tmp_ov, v * ov, c->e_vvov, v * ov, 1.0, r1, v);
    }
    {
        const gdft_mark r1m = gdft_arena_mark();
        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const size_t rstride = ((size_t)ov + 15u) & ~(size_t)15u;
        double *rparts = gdft_take_zeros((size_t)pthr * rstride * sizeof(double));
        if (!rparts) {
            gdft_arena_free(r1m);
            return -1;
        }
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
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
    return 0;
}

static void rhf_vvvv_sym_pack(int nth, int64_t v, int64_t na, int64_t vp, int64_t vm,
    int64_t np_tot, const int64_t *p_ai, const int64_t *p_brel, const int64_t *p_cm,
    const double *va_buf, double *vp_row, double *vm_row) {
    (void)nth;
    const int64_t ld_va = na * v;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t pidx = 0; pidx < np_tot; pidx++) {
        const int64_t ai = p_ai[pidx], b_rel = p_brel[pidx], cm = p_cm[pidx];
        const double *restrict vmat = va_buf + (b_rel * v) * ld_va + ai * v;
        double *restrict dp = vp_row + pidx * vp;
        double *restrict dm = (cm >= 0 && vm > 0 && vm_row) ? (vm_row + cm * vm) : NULL;
        for (int64_t c0 = 0; c0 < v; c0 += 8) {
            const int64_t c1 = (c0 + 8 < v) ? (c0 + 8) : v;
            for (int64_t ci = c0; ci < c1; ci++) {
                const int64_t cd0_p = ci * v - ci * (ci - 1) / 2;
                const int64_t cd0_m = ci * (v - 1) - ci * (ci - 1) / 2;
                const double *restrict row_c = vmat + ci * ld_va;
                dp[cd0_p] = 2.0 * row_c[ci];
                if (dm) {
                    for (int64_t d = ci + 1; d < c1; d++) {
                        const double x1 = vmat[d * ld_va + ci], x2 = row_c[d];
                        dp[cd0_p + (d - ci)] = x1 + x2;
                        dm[cd0_m + (d - ci - 1)] = x1 - x2;
                    }
                } else {
                    for (int64_t d = ci + 1; d < c1; d++)
                        dp[cd0_p + (d - ci)] = row_c[d] + vmat[d * ld_va + ci];
                }
            }
            for (int64_t d0 = c1; d0 < v; d0 += 8) {
                const int64_t d1 = (d0 + 8 < v) ? (d0 + 8) : v;
                double tr[8][8];
                for (int64_t d = d0; d < d1; d++) {
                    const double *restrict row_d = vmat + d * ld_va + c0;
                    for (int64_t dc = 0; dc < c1 - c0; dc++)
                        tr[dc][d - d0] = row_d[dc];
                }
                for (int64_t ci = c0; ci < c1; ci++) {
                    const int64_t cd0_p = ci * v - ci * (ci - 1) / 2 + (d0 - ci);
                    const double *restrict row_c = vmat + ci * ld_va + d0;
                    const double *restrict tr_c = tr[ci - c0];
                    double *restrict dp_c = dp + cd0_p;
                    if (dm) {
                        const int64_t cd0_m = ci * (v - 1) - ci * (ci - 1) / 2 + (d0 - ci - 1);
                        double *restrict dm_c = dm + cd0_m;
#pragma omp simd
                        for (int64_t dd = 0; dd < d1 - d0; dd++) {
                            const double x1 = tr_c[dd], x2 = row_c[dd];
                            dp_c[dd] = x1 + x2;
                            dm_c[dd] = x1 - x2;
                        }
                    } else {
#pragma omp simd
                        for (int64_t dd = 0; dd < d1 - d0; dd++)
                            dp_c[dd] = tr_c[dd] + row_c[dd];
                    }
                }
            }
        }
    }
}

static int rhf_vvvv_ladder(const rhf_ctx *c, const double *tau_p, const double *tau_m, double *r2) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, v2 = c->v2, op = c->op, om = c->om, vp = c->vp, vm = c->vm;
    const gdft_mark pm = gdft_arena_mark();
    double *rp = gdft_take((size_t)(op * vp) * sizeof(double));
    double *rm = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    if (!rp || (om > 0 && vm > 0 && !rm)) {
        gdft_arena_free(pm);
        return -1;
    }

    if (c->use_exact && c->ex_vvvv) {
        const int64_t pblk = (vp < _CC_VVVV_PBLK) ? vp : _CC_VVVV_PBLK;
        double *vp_row = gdft_take((size_t)(pblk * vp) * sizeof(double));
        double *vm_row = (om > 0 && vm > 0) ? gdft_take((size_t)(pblk * vm) * sizeof(double)) : NULL;
        int64_t *ab_a = gdft_take((size_t)(3 * pblk) * sizeof(int64_t));
        if (!vp_row || (om > 0 && vm > 0 && !vm_row) || !ab_a) {
            gdft_arena_free(pm);
            return -1;
        }
        int64_t *ab_b = ab_a + pblk, *ab_m = ab_a + 2 * pblk;
        int64_t a_cur = 0, b_cur = 0, ab_p0 = 0, ab_m0 = 0;
        while (ab_p0 < vp) {
            int64_t np_b = 0, nm_b = 0;
            while (np_b < pblk && a_cur < v) {
                ab_a[np_b] = a_cur;
                ab_b[np_b] = b_cur;
                ab_m[np_b] = (b_cur > a_cur) ? nm_b++ : -1;
                np_b++;
                b_cur++;
                if (b_cur >= v) { a_cur++; b_cur = a_cur; }
            }
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t r = 0; r < np_b; r++) {
                const int64_t a = ab_a[r], b = ab_b[r], mr = ab_m[r];
                const double *vab = c->ex_vvvv + (a * v + b) * v2;
                double *dp = vp_row + r * vp;
                double *dm = (mr >= 0 && vm_row) ? (vm_row + mr * vm) : NULL;
                int64_t cd_p = 0, cd_m = 0;
                for (int64_t ci = 0; ci < v; ci++) {
                    dp[cd_p++] = 2.0 * vab[ci * v + ci];
                    if (dm) {
                        for (int64_t d = ci + 1; d < v; d++) {
                            const double x1 = vab[ci * v + d], x2 = vab[d * v + ci];
                            dp[cd_p++] = x1 + x2;
                            dm[cd_m++] = x1 - x2;
                        }
                    } else {
                        for (int64_t d = ci + 1; d < v; d++)
                            dp[cd_p++] = vab[ci * v + d] + vab[d * v + ci];
                    }
                }
            }
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, op, np_b, vp, 1.0, tau_p, vp, vp_row, vp, 0.0, rp + ab_p0, vp);
            if (nm_b > 0 && vm_row)
                cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, om, nm_b, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm + ab_m0, vm);
            ab_p0 += np_b;
            ab_m0 += nm_b;
        }
    } else {
        const int64_t nfit = c->nfit;
        const int64_t pblk_eff = (v > _CC_VVVV_PBLK) ? v : _CC_VVVV_PBLK;
        double *vp_row = gdft_take((size_t)(pblk_eff * vp) * sizeof(double));
        double *vm_row = vm > 0 ? gdft_take((size_t)(pblk_eff * vm) * sizeof(double)) : NULL;
        double *rp_col = gdft_take((size_t)(op * pblk_eff) * sizeof(double));
        double *rm_col = (om > 0 && vm > 0) ? gdft_take((size_t)(om * pblk_eff) * sizeof(double)) : NULL;
        double *va_buf = gdft_take((size_t)(pblk_eff * v2) * sizeof(double));
        int64_t *p_meta = gdft_take((size_t)(3 * pblk_eff) * sizeof(int64_t));
        if (!vp_row || (vm > 0 && !vm_row) || !rp_col || (om > 0 && vm > 0 && !rm_col) || !va_buf || !p_meta) {
            gdft_arena_free(pm);
            return -1;
        }
        int64_t *p_ai = p_meta;
        int64_t *p_brel = p_meta + pblk_eff;
        int64_t *p_cm = p_meta + 2 * pblk_eff;
        int64_t a0 = 0;
        while (a0 < v) {
            const int64_t nb = v - a0;
            int64_t na = pblk_eff / nb;
            if (na > 12 && nb > 16) na = 12;
            if (na < 1) na = 1;
            if (a0 + na > v) na = v - a0;
            const int64_t a_end = a0 + na;
            const int64_t ab0_p = a0 * v - a0 * (a0 - 1) / 2;
            const int64_t ab0_m = a0 * (v - 1) - a0 * (a0 - 1) / 2;
            int64_t np_tot = 0, nm_tot = 0;
            for (int64_t ai = 0; ai < na; ai++) {
                const int64_t aa = a0 + ai;
                for (int64_t b = aa; b < v; b++) {
                    p_ai[np_tot] = ai;
                    p_brel[np_tot] = b - a0;
                    p_cm[np_tot] = (b > aa) ? nm_tot++ : -1;
                    np_tot++;
                }
            }
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nb * v, na * v, nfit, 1.0,
                c->b_vv + a0 * v, v2, c->b_vv + a0 * v, v2, 0.0, va_buf, na * v);
            rhf_vvvv_sym_pack(nth, v, na, vp, vm, np_tot, p_ai, p_brel, p_cm, va_buf, vp_row, vm_row);
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, op, np_tot, vp, 1.0, tau_p, vp, vp_row, vp, 0.0, rp_col, np_tot);
            for (int64_t ij_p = 0; ij_p < op; ij_p++)
                memcpy(rp + ij_p * vp + ab0_p, rp_col + ij_p * np_tot, (size_t)np_tot * sizeof(double));
            if (om > 0 && vm > 0 && nm_tot > 0 && rm_col && vm_row) {
                cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, om, nm_tot, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm_col, nm_tot);
                for (int64_t ij_m = 0; ij_m < om; ij_m++)
                    memcpy(rm + ij_m * vm + ab0_m, rm_col + ij_m * nm_tot, (size_t)nm_tot * sizeof(double));
            }
            a0 = a_end;
        }
    }

#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *restrict rpi = rp + ij_p * vp;
            const double *restrict rmi = (j > i && rm) ? (rm + (i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm) : NULL;
            double *restrict rij = r2 + (i * o + j) * v2;
            double *restrict rji = r2 + (j * o + i) * v2;
            int64_t ab_p = 0, ab_m = 0;
            for (int64_t a = 0; a < v; a++) {
                const double diag = rpi[ab_p++];
                rij[a * v + a] += diag;
                if (j > i) rji[a * v + a] += diag;
                for (int64_t b = a + 1; b < v; b++) {
                    const double vp_v = rpi[ab_p++];
                    const double vm_v = rmi ? rmi[ab_m++] : 0.0;
                    const double v_ab = vp_v + vm_v, v_ba = vp_v - vm_v;
                    rij[a * v + b] += v_ab;
                    rij[b * v + a] += v_ba;
                    if (j > i) {
                        rji[b * v + a] += v_ab;
                        rji[a * v + b] += v_ba;
                    }
                }
            }
        }
    gdft_arena_free(pm);
    return 0;
}

static void rhf_r2_sym_accum(const rhf_ctx *c, const double *tmp_ov, double *r2) {
    const int nth = c->nth; (void)nth;
    const int64_t o = c->o, v = c->v, v2 = c->v2, ov = c->ov;
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            double *restrict rij = r2 + (i * o + j) * v2;
            double *restrict rji = r2 + (j * o + i) * v2;
            const double *restrict uij = tmp_ov + (i * o + j) * v2;
            const double *restrict uji = tmp_ov + (j * o + i) * v2;
            const double *restrict eij = c->e_oovv_cd ? (c->e_oovv_cd + (i * o + j) * v2) : NULL;
            for (int64_t a0 = 0; a0 < v; a0 += 32) {
                const int64_t a1b = (a0 + 32 < v) ? (a0 + 32) : v;
                for (int64_t b0 = 0; b0 < v; b0 += 32) {
                    const int64_t b1b = (b0 + 32 < v) ? (b0 + 32) : v;
                    for (int64_t a = a0; a < a1b; a++) {
                        double *restrict r_row = rij + a * v;
                        const double *restrict u_row = uij + a * v;
                        const double *restrict e_row = eij ? (eij + a * v) : (c->e_ovov + (i * v + a) * ov + j * v);
                        for (int64_t b = b0; b < b1b; b++) {
                            const double val = r_row[b] + e_row[b] + u_row[b] + uji[b * v + a];
                            r_row[b] = val;
                            if (j > i) rji[b * v + a] = val;
                        }
                    }
                }
            }
        }
}

static int rhf_build_r2(const rhf_ctx *c, const double *t1, const double *t2, double *tau,
    const double *tau_p, const double *tau_m, const double *fov, const double *foo, const double *fvv,
    const double *woo, double *w1, const double *w2,
    double *a1, double *a2, double *a3, double *tmp_ov, double *r2) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth, cisd = c->cisd;
    (void)fov;
    const int64_t o = c->o, v = c->v, o2 = c->o2, v2 = c->v2, ov = c->ov, o2v2 = c->o2v2;
    const int64_t op = c->op, om = c->om, vp = c->vp, vm = c->vm;

    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);

    if (!cisd) {
        const gdft_mark cm = gdft_arena_mark();
        const int64_t ab_blk = _CC_R2_AB_BLK;
        const int64_t nb_max = (v < ab_blk) ? v : ab_blk;
        double *vp_blk = gdft_take((size_t)(vp * nb_max * o) * sizeof(double));
        double *vm_blk = (om > 0 && vm > 0) ? gdft_take((size_t)(vm * nb_max * o) * sizeof(double)) : NULL;
        double *xp_blk = gdft_take((size_t)(op * nb_max * o) * sizeof(double));
        double *up_blk = gdft_take((size_t)(op * nb_max * v) * sizeof(double));
        double *xm_blk = (om > 0 && vm > 0) ? gdft_take((size_t)(om * nb_max * o) * sizeof(double)) : NULL;
        double *um_blk = (om > 0 && vm > 0) ? gdft_take((size_t)(om * nb_max * v) * sizeof(double)) : NULL;
        const int df_vvov = (!c->e_vvov && c->b_ov && c->b_vv);
        double *bvv_blk = df_vvov ? gdft_take((size_t)(c->nfit * nb_max * v) * sizeof(double)) : NULL;
        double *evv_blk = df_vvov ? gdft_take((size_t)(nb_max * v * ov) * sizeof(double)) : NULL;
        if (!vp_blk || !xp_blk || !up_blk || ((om > 0 && vm > 0) && (!vm_blk || !xm_blk || !um_blk))
            || (df_vvov && (!bvv_blk || !evv_blk))) {
            gdft_arena_free(cm);
            return -1;
        }
        for (int64_t a0 = 0; a0 < v; a0 += ab_blk) {
            const int64_t na = (v - a0 < ab_blk) ? (v - a0) : ab_blk;
            const int64_t nao = na * o;
            if (df_vvov) {
                const int64_t nfit = c->nfit, nav = na * v;
#pragma omp parallel for num_threads(nth) schedule(static)
                for (int64_t p = 0; p < nfit; p++)
                    memcpy(bvv_blk + p * nav, c->b_vv + p * v2 + a0 * v, (size_t)nav * sizeof(double));
                cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nav, ov, nfit, 1.0, bvv_blk, nav, c->b_ov, ov, 0.0, evv_blk, ov);
            }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t ai = 0; ai < na; ai++)
                for (int64_t k = 0; k < o; k++) {
                    const double *restrict ea = df_vvov ? (evv_blk + ai * v * ov + k * v) : (c->e_vvov + (a0 + ai) * v * ov + k * v);
                    double *restrict dp = vp_blk + (ai * o + k) * vp;
                    double *restrict dm = vm_blk ? (vm_blk + (ai * o + k) * vm) : NULL;
                    int64_t cd_p = 0, cd_m = 0;
                    for (int64_t ci = 0; ci < v; ci++) {
                        const double *restrict e_ac = ea + ci * ov;
                        dp[cd_p++] = 2.0 * e_ac[ci];
                        if (dm) {
                            for (int64_t d = ci + 1; d < v; d++) {
                                const double x1 = e_ac[d];
                                const double x2 = ea[d * ov + ci];
                                dp[cd_p++] = x1 + x2;
                                dm[cd_m++] = x1 - x2;
                            }
                        } else {
                            for (int64_t d = ci + 1; d < v; d++)
                                dp[cd_p++] = e_ac[d] + ea[d * ov + ci];
                        }
                    }
                }
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, op, nao, vp, 1.0, tau_p, vp, vp_blk, vp, 0.0, xp_blk, nao);
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, op * na, v, o, -1.0, xp_blk, o, t1, v, 0.0, up_blk, v);
            if (xm_blk && um_blk && vm_blk) {
                cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, om, nao, vm, 1.0, tau_m, vm, vm_blk, vm, 0.0, xm_blk, nao);
                cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, om * na, v, o, -1.0, xm_blk, o, t1, v, 0.0, um_blk, v);
            }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = i; j < o; j++) {
                    const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
                    const double *restrict sp = up_blk + ij_p * na * v;
                    double *restrict dij = tmp_ov + ((i * o + j) * v + a0) * v;
                    if (j > i && um_blk) {
                        const int64_t ij_m = i * (o - 1) - i * (i - 1) / 2 + (j - i - 1);
                        const double *restrict sm = um_blk + ij_m * na * v;
                        double *restrict dji = tmp_ov + ((j * o + i) * v + a0) * v;
#pragma omp simd
                        for (int64_t idx = 0; idx < na * v; idx++) {
                            const double vp_v = sp[idx], vm_v = sm[idx];
                            dij[idx] = vp_v + vm_v;
                            dji[idx] = vp_v - vm_v;
                        }
                    } else {
                        memcpy(dij, sp, (size_t)(na * v) * sizeof(double));
                        if (j > i) memcpy(tmp_ov + ((j * o + i) * v + a0) * v, sp, (size_t)(na * v) * sizeof(double));
                    }
                }
        }
        gdft_arena_free(cm);
    } else {
        memset(tmp_ov, 0, (size_t)o2v2 * sizeof(double));
    }
    double *s1 = tau;
    double *s2 = w1;

    if (cisd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                double *restrict a1_row = a1 + ia * ov;
                double *restrict bj_row = a3 + ia * ov;
                for (int64_t k = 0; k < o; k++) {
                    const double *restrict r_ik = t2 + ((i * o + k) * v + a) * v;
                    const double *restrict r_ki = t2 + ((k * o + i) * v + a) * v;
                    double *restrict a1k = a1_row + k * v;
                    double *restrict bjk = bj_row + k * v;
#pragma omp simd
                    for (int64_t ci = 0; ci < v; ci++) {
                        a1k[ci] = r_ik[ci] - 0.5 * r_ki[ci];
                        bjk[ci] = r_ki[ci];
                    }
                }
            }
    } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double *restrict bj_row = a3 + (i * v + a) * ov;
                for (int64_t k = 0; k < o; k++)
                    memcpy(bj_row + k * v, t2 + ((k * o + i) * v + a) * v, (size_t)v * sizeof(double));
            }
    }
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, 2.0, w1, ov, a1, ov, 0.0, s1, ov);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, w2, ov, a3, ov, 0.0, s2, ov);

    {
        const gdft_mark fm = gdft_arena_mark();
        double *fvv_p = gdft_take((size_t)v2 * sizeof(double));
        double *foo_p = gdft_take((size_t)o2 * sizeof(double));
        if (!fvv_p || !foo_p) {
            gdft_arena_free(fm);
            return -1;
        }
        memcpy(fvv_p, fvv, (size_t)v2 * sizeof(double));
        memcpy(foo_p, foo, (size_t)o2 * sizeof(double));
        /* foo and fvv already contain the full tau (= t2 + t1*t1) contraction with L_oovv_cd. */
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, v, v, 1.0, t2, v, fvv_p, v, 1.0, tmp_ov, v);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o, o * v2, o, -1.0, foo_p, o, t2, o * v2, 1.0, tmp_ov, o * v2);
        if (cisd) {
            if (!c->e_vvov && c->b_ov && c->b_vv) {
                if (rhf_df_vvov_t1(c, t1, a2, NULL) != 0) { gdft_arena_free(fm); return -1; }
            } else {
                cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, c->e_vvov, v * ov, 0.0, a2, v * ov);
            }
        }
        const double *g_vv = a2;
        double *g_oo = a3;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, c->e_ooov, o * ov, 0.0, g_oo, o * ov);
        double *oovv_aijb = NULL;
        if (!cisd) {
            double *g_ov = gdft_take((size_t)(o * ov * o) * sizeof(double));
            double *akij_ija_k = gdft_take((size_t)(o2 * ov) * sizeof(double));
            double *oovv_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
            if (!g_ov || !akij_ija_k || !oovv_kibj) {
                gdft_arena_free(fm);
                return -1;
            }
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ov * o, o, v, 1.0, c->e_ovov, v, t1, v, 0.0, g_ov, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const double *src = g_ov + (i * v + a) * o2;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t j = 0; j < o; j++)
                            akij_ija_k[((i * o + j) * v + a) * o + k] = src[k * o + j];
                }
            cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o2 * v, v, o, -1.0, akij_ija_k, o, t1, v, 1.0, tmp_ov, v);
            oovv_aijb = a1;
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, o2 * v, o, v, 1.0, c->e_oovv_c, v, t1, v, 0.0, oovv_kibj, o);
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, v, o2 * v, o, 1.0, t1, v, oovv_kibj, o2 * v, 0.0, oovv_aijb, o2 * v);
        }

        int r2_err = 0;
#pragma omp parallel num_threads(nth)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *oo_t = oovv_aijb ? gdft_take((size_t)ov * sizeof(double)) : NULL;
            if (oovv_aijb && !oo_t) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                r2_err = 1;
            }
#pragma omp for collapse(2) schedule(static)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    if (oovv_aijb && !oo_t) continue;
                    const int64_t ia = i * v + a;
                    if (oo_t) {
                        const double *restrict src = oovv_aijb + (a * o + i) * ov;
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t j = 0; j < o; j++)
                                oo_t[j * v + b] = src[b * o + j];
                    }
                    const double *restrict s1_ia = s1 + ia * ov;
                    const double *restrict s2_ia = s2 + ia * ov;
                    const double *restrict gvv_ia = g_vv + ia * ov;
                    const double *restrict goo_ai = g_oo + (a * o + i) * ov;
                    for (int64_t j = 0; j < o; j++) {
                        double *restrict u_ija = tmp_ov + ((i * o + j) * v + a) * v;
                        const double *restrict s1_j = s1_ia + j * v;
                        const double *restrict s2_ij = s2_ia + j * v;
                        const double *restrict s2_ja = s2 + (j * v + a) * ov + i * v;
                        const double *restrict gvv_j = gvv_ia + j * v;
                        const double *restrict goo_j = goo_ai + j * v;
                        if (oo_t) {
                            const double *restrict oo_j = oo_t + j * v;
#pragma omp simd
                            for (int64_t b = 0; b < v; b++)
                                u_ija[b] += s1_j[b] + 0.5 * s2_ij[b] + s2_ja[b] + gvv_j[b] - goo_j[b] - oo_j[b];
                        } else {
#pragma omp simd
                            for (int64_t b = 0; b < v; b++)
                                u_ija[b] += s1_j[b] + 0.5 * s2_ij[b] + s2_ja[b] + gvv_j[b] - goo_j[b];
                        }
                    }
                }
            gdft_arena_free(tm);
        }
        if (r2_err) {
            gdft_arena_free(fm);
            return -1;
        }

        rhf_r2_sym_accum(c, tmp_ov, r2);
        gdft_arena_free(fm);
    }
    return 0;
}

static void rhf_t_accum_tile(int64_t v, int64_t a0, int64_t na, int perm,
    double *restrict w, const double *restrict out, int64_t ld_out) {
    const int64_t v2 = v * v;
    if (perm == 0) {
        for (int64_t ai = 0; ai < na; ai++) {
            double *restrict wp = w + (a0 + ai) * v2;
            const double *restrict op = out + ai * v * ld_out;
            for (int64_t q = 0; q < v; q++) {
                double *restrict wq = wp + q * v;
                const double *restrict oq = op + q * ld_out;
#pragma omp simd
                for (int64_t r = 0; r < v; r++) wq[r] += oq[r];
            }
        }
    } else if (perm == 1) {
        for (int64_t ai = 0; ai < na; ai++) {
            const int64_t p = a0 + ai;
            const double *restrict op = out + ai * v * ld_out;
            for (int64_t q = 0; q < v; q++) {
                double *restrict wqp = w + (q * v + p) * v;
                const double *restrict oq = op + q * ld_out;
#pragma omp simd
                for (int64_t r = 0; r < v; r++) wqp[r] += oq[r];
            }
        }
    } else if (perm == 2) {
        for (int64_t ai = 0; ai < na; ai++) {
            double *restrict wp = w + (a0 + ai) * v2;
            const double *restrict op = out + ai * v * ld_out;
            for (int64_t q0 = 0; q0 < v; q0 += 8) {
                const int64_t dq_n = (q0 + 8 <= v) ? 8 : (v - q0);
                for (int64_t r0 = 0; r0 < v; r0 += 8) {
                    const int64_t dr_n = (r0 + 8 <= v) ? 8 : (v - r0);
                    double blk[8][8];
                    if (dq_n == 8 && dr_n == 8) {
                        for (int64_t dq = 0; dq < 8; dq++) {
                            const double *restrict src = op + (q0 + dq) * ld_out + r0;
                            for (int64_t dr = 0; dr < 8; dr++) blk[dr][dq] = src[dr];
                        }
                        for (int64_t dr = 0; dr < 8; dr++) {
                            double *restrict dst = wp + (r0 + dr) * v + q0;
#pragma omp simd
                            for (int64_t dq = 0; dq < 8; dq++) dst[dq] += blk[dr][dq];
                        }
                    } else {
                        for (int64_t dq = 0; dq < dq_n; dq++) {
                            const double *restrict src = op + (q0 + dq) * ld_out + r0;
                            for (int64_t dr = 0; dr < dr_n; dr++) blk[dr][dq] = src[dr];
                        }
                        for (int64_t dr = 0; dr < dr_n; dr++) {
                            double *restrict dst = wp + (r0 + dr) * v + q0;
                            for (int64_t dq = 0; dq < dq_n; dq++) dst[dq] += blk[dr][dq];
                        }
                    }
                }
            }
        }
    } else if (perm == 3) {
        for (int64_t q = 0; q < v; q++) {
            double *restrict wq = w + q * v2;
            for (int64_t r0 = 0; r0 < v; r0 += 8) {
                const int64_t dr_n = (r0 + 8 <= v) ? 8 : (v - r0);
                for (int64_t ai0 = 0; ai0 < na; ai0 += 8) {
                    const int64_t di_n = (ai0 + 8 <= na) ? 8 : (na - ai0);
                    double blk[8][8];
                    if (di_n == 8 && dr_n == 8) {
                        for (int64_t di = 0; di < 8; di++) {
                            const double *restrict src = out + ((ai0 + di) * v + q) * ld_out + r0;
                            for (int64_t dr = 0; dr < 8; dr++) blk[dr][di] = src[dr];
                        }
                        for (int64_t dr = 0; dr < 8; dr++) {
                            double *restrict dst = wq + (r0 + dr) * v + a0 + ai0;
#pragma omp simd
                            for (int64_t di = 0; di < 8; di++) dst[di] += blk[dr][di];
                        }
                    } else {
                        for (int64_t di = 0; di < di_n; di++) {
                            const double *restrict src = out + ((ai0 + di) * v + q) * ld_out + r0;
                            for (int64_t dr = 0; dr < dr_n; dr++) blk[dr][di] = src[dr];
                        }
                        for (int64_t dr = 0; dr < dr_n; dr++) {
                            double *restrict dst = wq + (r0 + dr) * v + a0 + ai0;
                            for (int64_t di = 0; di < di_n; di++) dst[di] += blk[dr][di];
                        }
                    }
                }
            }
        }
    } else if (perm == 4) {
        for (int64_t r0 = 0; r0 < v; r0 += 8) {
            const int64_t dr_n = (r0 + 8 <= v) ? 8 : (v - r0);
            for (int64_t ai = 0; ai < na; ai++) {
                const double *restrict op = out + ai * v * ld_out + r0;
                for (int64_t q0 = 0; q0 < v; q0 += 8) {
                    const int64_t dq_n = (q0 + 8 <= v) ? 8 : (v - q0);
                    double blk[8][8];
                    if (dq_n == 8 && dr_n == 8) {
                        for (int64_t dq = 0; dq < 8; dq++) {
                            const double *restrict src = op + (q0 + dq) * ld_out;
                            for (int64_t dr = 0; dr < 8; dr++) blk[dr][dq] = src[dr];
                        }
                        for (int64_t dr = 0; dr < 8; dr++) {
                            double *restrict dst = w + ((r0 + dr) * v + a0 + ai) * v + q0;
#pragma omp simd
                            for (int64_t dq = 0; dq < 8; dq++) dst[dq] += blk[dr][dq];
                        }
                    } else {
                        for (int64_t dq = 0; dq < dq_n; dq++) {
                            const double *restrict src = op + (q0 + dq) * ld_out;
                            for (int64_t dr = 0; dr < dr_n; dr++) blk[dr][dq] = src[dr];
                        }
                        for (int64_t dr = 0; dr < dr_n; dr++) {
                            double *restrict dst = w + ((r0 + dr) * v + a0 + ai) * v + q0;
                            for (int64_t dq = 0; dq < dq_n; dq++) dst[dq] += blk[dr][dq];
                        }
                    }
                }
            }
        }
    } else {
        for (int64_t r0 = 0; r0 < v; r0 += 8) {
            const int64_t dr_n = (r0 + 8 <= v) ? 8 : (v - r0);
            for (int64_t q = 0; q < v; q++) {
                for (int64_t ai0 = 0; ai0 < na; ai0 += 8) {
                    const int64_t di_n = (ai0 + 8 <= na) ? 8 : (na - ai0);
                    double blk[8][8];
                    if (di_n == 8 && dr_n == 8) {
                        for (int64_t di = 0; di < 8; di++) {
                            const double *restrict src = out + ((ai0 + di) * v + q) * ld_out + r0;
                            for (int64_t dr = 0; dr < 8; dr++) blk[dr][di] = src[dr];
                        }
                        for (int64_t dr = 0; dr < 8; dr++) {
                            double *restrict dst = w + ((r0 + dr) * v + q) * v + a0 + ai0;
#pragma omp simd
                            for (int64_t di = 0; di < 8; di++) dst[di] += blk[dr][di];
                        }
                    } else {
                        for (int64_t di = 0; di < di_n; di++) {
                            const double *restrict src = out + ((ai0 + di) * v + q) * ld_out + r0;
                            for (int64_t dr = 0; dr < dr_n; dr++) blk[dr][di] = src[dr];
                        }
                        for (int64_t dr = 0; dr < dr_n; dr++) {
                            double *restrict dst = w + ((r0 + dr) * v + q) * v + a0 + ai0;
                            for (int64_t di = 0; di < di_n; di++) dst[di] += blk[dr][di];
                        }
                    }
                }
            }
        }
    }
}

static void rhf_t_sym_ab(int64_t v, double *restrict w) {
    for (int64_t a = 0; a < v; a++) {
        double *restrict waa = w + (a * v + a) * v;
#pragma omp simd
        for (int64_t c = 0; c < v; c++) waa[c] *= 2.0;
        for (int64_t b = a + 1; b < v; b++) {
            double *restrict wab = w + (a * v + b) * v;
            double *restrict wba = w + (b * v + a) * v;
#pragma omp simd
            for (int64_t c = 0; c < v; c++) {
                const double s = wab[c] + wba[c];
                wab[c] = s;
                wba[c] = s;
            }
        }
    }
}

static void rhf_t_sym_bc(int64_t v, double *restrict w) {
    const int64_t v2 = v * v;
    for (int64_t a = 0; a < v; a++) {
        double *restrict wa = w + a * v2;
        for (int64_t b = 0; b < v; b++) {
            wa[b * v + b] *= 2.0;
            for (int64_t c = b + 1; c < v; c++) {
                const double s = wa[b * v + c] + wa[c * v + b];
                wa[b * v + c] = s;
                wa[c * v + b] = s;
            }
        }
    }
}

static void rhf_t_add_perm(const gdft_blas *bl, int64_t o, int64_t v,
    const double *g, const double *tm, const double *mi, const double *hm,
    int perm_a, int perm_b, double *restrict w, double *restrict out) {
    const int64_t v2 = v * v;
    for (int64_t a0 = 0; a0 < v; a0 += _CC_T_ABLK) {
        const int64_t na = (v - a0 < _CC_T_ABLK) ? (v - a0) : _CC_T_ABLK;
        const int64_t m = na * v;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, v, 1.0, g + a0 * v2, v, tm, v, 0.0, out, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, mi + a0 * v * o, o, hm, v, 1.0, out, v);
        rhf_t_accum_tile(v, a0, na, perm_a, w, out, v);
        if (perm_b > 0) rhf_t_accum_tile(v, a0, na, perm_b, w, out, v);
    }
}

static void rhf_t_build_w3_deg(const gdft_blas *bl, int64_t o, int64_t v,
    int64_t i, int64_t j, int64_t k,
    const double *g_k, const double *t2, const double *t2_abm, const double *ooov_jk,
    double *restrict w, double *restrict out) {
    const int64_t v2 = v * v, v3 = v2 * v, ov = o * v, v2o = v2 * o;
    const double *gi = g_k + i * v3, *gj = g_k + j * v3, *gk = g_k + k * v3;
    const double *t_ij = t2 + (i * o + j) * v2, *t_ji = t2 + (j * o + i) * v2;
    const double *t_ik = t2 + (i * o + k) * v2, *t_jk = t2 + (j * o + k) * v2, *t_kj = t2 + (k * o + j) * v2;
    const double *m_i = t2_abm + i * v2o, *m_j = t2_abm + j * v2o, *m_k = t2_abm + k * v2o;
    const double *h_jk = ooov_jk + (j * o + k) * ov, *h_kj = ooov_jk + (k * o + j) * ov;
    const double *h_ik = ooov_jk + (i * o + k) * ov, *h_ki = ooov_jk + (k * o + i) * ov;
    const double *h_ij = ooov_jk + (i * o + j) * ov;
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, v, 1.0, gj, v, t_ik, v, 0.0, w, v);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, m_i, o, h_jk, v, 1.0, w, v);
    if (i == j) {
        rhf_t_sym_ab(v, w);
        rhf_t_add_perm(bl, o, v, gk, t_ij, m_i, h_kj, 2, 4, w, out);
        rhf_t_add_perm(bl, o, v, gi, t_kj, m_k, h_ij, 3, 5, w, out);
    } else {
        rhf_t_sym_bc(v, w);
        rhf_t_add_perm(bl, o, v, gi, t_jk, m_j, h_ik, 1, 3, w, out);
        rhf_t_add_perm(bl, o, v, gk, t_ji, m_j, h_ki, 4, 5, w, out);
    }
}

static void rhf_t_pack_pair(int64_t rows, int64_t v, const double *restrict a, const double *restrict b,
    double *restrict dst) {
    const int64_t v2 = 2 * v;
    for (int64_t r = 0; r < rows; r++) {
        memcpy(dst + r * v2, a + r * v, (size_t)v * sizeof(double));
        memcpy(dst + r * v2 + v, b + r * v, (size_t)v * sizeof(double));
    }
}

static void rhf_t_build_w3(const gdft_blas *bl, int64_t o, int64_t v,
    int64_t i, int64_t j, int64_t k,
    const double *g_k, const double *t2, const double *t2_abm, const double *ooov_jk,
    double *restrict w, double *restrict out) {
    const int64_t v2 = v * v, v3 = v2 * v, ov = o * v, v2o = v2 * o, two_v = 2 * v;
    const int64_t na_cap = (v < _CC_T_ABLK) ? v : _CC_T_ABLK;
    double *t_pair = out + (size_t)(na_cap * v * two_v);
    const double *gi = g_k + i * v3, *gj = g_k + j * v3, *gk = g_k + k * v3;
    const double *m_i = t2_abm + i * v2o, *m_j = t2_abm + j * v2o, *m_k = t2_abm + k * v2o;
    const double *t_ik = t2 + (i * o + k) * v2, *t_ki = t2 + (k * o + i) * v2;
    const double *t_jk = t2 + (j * o + k) * v2, *t_kj = t2 + (k * o + j) * v2;
    const double *t_ij = t2 + (i * o + j) * v2, *t_ji = t2 + (j * o + i) * v2;
    const double *h_jk = ooov_jk + (j * o + k) * ov, *h_ji = ooov_jk + (j * o + i) * ov;
    const double *h_ik = ooov_jk + (i * o + k) * ov, *h_ij = ooov_jk + (i * o + j) * ov;
    const double *h_kj = ooov_jk + (k * o + j) * ov, *h_ki = ooov_jk + (k * o + i) * ov;

    double *t_ik_ki = t_pair;
    double *t_jk_kj = t_ik_ki + 2 * v2;
    double *t_ij_ji = t_jk_kj + 2 * v2;
    rhf_t_pack_pair(v, v, t_ik, t_ki, t_ik_ki);
    rhf_t_pack_pair(v, v, t_jk, t_kj, t_jk_kj);
    rhf_t_pack_pair(v, v, t_ij, t_ji, t_ij_ji);

    memset(w, 0, (size_t)v3 * sizeof(double));
    for (int64_t a0 = 0; a0 < v; a0 += _CC_T_ABLK) {
        const int64_t na = (v - a0 < _CC_T_ABLK) ? (v - a0) : _CC_T_ABLK;
        const int64_t m = na * v;
        const int64_t m_off = a0 * v * o;

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, two_v, v, 1.0, gj + a0 * v2, v, t_ik_ki, two_v, 0.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_i + m_off, o, h_jk, v, 1.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_k + m_off, o, h_ji, v, 1.0, out + v, two_v);
        rhf_t_accum_tile(v, a0, na, 0, w, out, two_v);
        rhf_t_accum_tile(v, a0, na, 5, w, out + v, two_v);

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, two_v, v, 1.0, gi + a0 * v2, v, t_jk_kj, two_v, 0.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_j + m_off, o, h_ik, v, 1.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_k + m_off, o, h_ij, v, 1.0, out + v, two_v);
        rhf_t_accum_tile(v, a0, na, 1, w, out, two_v);
        rhf_t_accum_tile(v, a0, na, 3, w, out + v, two_v);

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, two_v, v, 1.0, gk + a0 * v2, v, t_ij_ji, two_v, 0.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_i + m_off, o, h_kj, v, 1.0, out, two_v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, v, o, -1.0, m_j + m_off, o, h_ki, v, 1.0, out + v, two_v);
        rhf_t_accum_tile(v, a0, na, 2, w, out, two_v);
        rhf_t_accum_tile(v, a0, na, 4, w, out + v, two_v);
    }
}

static double rhf_t_contract_cube(int64_t v, double eijk, const double *restrict eps_v,
    const double *restrict t1_i, const double *restrict t1_j, const double *restrict t1_k,
    const double *restrict g_ij, const double *restrict g_ji,
    const double *restrict g_ik, const double *restrict g_ki,
    const double *restrict g_jk, const double *restrict g_kj,
    const double *restrict w3, int64_t a0, int64_t b0, int64_t c0, int64_t na, int64_t nb, int64_t nc) {
    enum { _B = 8 };
    const int64_t v2 = v * v;
    double p1[_B][_B][_B], p3[_B][_B][_B], p4[_B][_B][_B], p5[_B][_B][_B];
    for (int64_t da = 0; da < na; da++) {
        const double *restrict wa = w3 + (a0 + da) * v2;
        for (int64_t dc = 0; dc < nc; dc++) {
            const double *restrict wac = wa + (c0 + dc) * v + b0;
            for (int64_t db = 0; db < nb; db++) p1[da][db][dc] = wac[db];
        }
    }
    for (int64_t db = 0; db < nb; db++) {
        const double *restrict wb = w3 + (b0 + db) * v2;
        for (int64_t dc = 0; dc < nc; dc++) {
            const double *restrict wbc = wb + (c0 + dc) * v + a0;
            for (int64_t da = 0; da < na; da++) p3[da][db][dc] = wbc[da];
        }
    }
    for (int64_t dc = 0; dc < nc; dc++) {
        const double *restrict wc = w3 + (c0 + dc) * v2;
        for (int64_t da = 0; da < na; da++) {
            const double *restrict wca = wc + (a0 + da) * v + b0;
            for (int64_t db = 0; db < nb; db++) p4[da][db][dc] = wca[db];
        }
        for (int64_t db = 0; db < nb; db++) {
            const double *restrict wcb = wc + (b0 + db) * v + a0;
            for (int64_t da = 0; da < na; da++) p5[da][db][dc] = wcb[da];
        }
    }
    double loc_e = 0.0;
    for (int64_t da = 0; da < na; da++) {
        const int64_t a = a0 + da;
        const double ea = eijk - eps_v[a];
        const double tia = t1_i[a], tja = t1_j[a], tka = t1_k[a];
        const double *restrict g_ij_a = g_ij + a * v + c0;
        const double *restrict g_ji_a = g_ji + a * v + c0;
        const double *restrict g_ik_a = g_ik + a * v + c0;
        const double *restrict g_ki_a = g_ki + a * v + c0;
        const double *restrict g_jk_a = g_jk + a * v + c0;
        const double *restrict g_kj_a = g_kj + a * v + c0;
        const double *restrict w_a = w3 + a * v2;
        for (int64_t db = 0; db < nb; db++) {
            const int64_t b = b0 + db;
            const double eab = ea - eps_v[b];
            const double tib = t1_i[b], tjb = t1_j[b], tkb = t1_k[b];
            const double gij_ab = g_ij[a * v + b], gij_ba = g_ij[b * v + a];
            const double gik_ab = g_ik[a * v + b], gik_ba = g_ik[b * v + a];
            const double gjk_ab = g_jk[a * v + b], gkj_ab = g_kj[a * v + b];
            const double *restrict g_ij_b = g_ij + b * v + c0;
            const double *restrict g_ji_b = g_ji + b * v + c0;
            const double *restrict g_ik_b = g_ik + b * v + c0;
            const double *restrict g_ki_b = g_ki + b * v + c0;
            const double *restrict g_jk_b = g_jk + b * v + c0;
            const double *restrict g_kj_b = g_kj + b * v + c0;
            const double *restrict r0 = w_a + b * v + c0;
            const double *restrict r2 = w3 + (b * v + a) * v + c0;
            const double *restrict r1 = p1[da][db];
            const double *restrict r3 = p3[da][db];
            const double *restrict r4 = p4[da][db];
            const double *restrict r5 = p5[da][db];
            const double *restrict evc = eps_v + c0;
            const double *restrict ti_c = t1_i + c0, *restrict tj_c = t1_j + c0, *restrict tk_c = t1_k + c0;
            int64_t dc = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float64x2_t v_acc = vdupq_n_f64(0.0);
            const float64x2_t v_eab = vdupq_n_f64(eab);
            const float64x2_t v_tia = vdupq_n_f64(tia), v_tib = vdupq_n_f64(tib);
            const float64x2_t v_tja = vdupq_n_f64(tja), v_tjb = vdupq_n_f64(tjb);
            const float64x2_t v_tka = vdupq_n_f64(tka), v_tkb = vdupq_n_f64(tkb);
            const float64x2_t v_gij_ab = vdupq_n_f64(gij_ab), v_gij_ba = vdupq_n_f64(gij_ba);
            const float64x2_t v_gik_ab = vdupq_n_f64(gik_ab), v_gik_ba = vdupq_n_f64(gik_ba);
            const float64x2_t v_gjk_ab = vdupq_n_f64(gjk_ab), v_gkj_ab = vdupq_n_f64(gkj_ab);
            const float64x2_t v_two = vdupq_n_f64(2.0), v_three = vdupq_n_f64(3.0);
            for (; dc + 1 < nc; dc += 2) {
                const float64x2_t den = vsubq_f64(v_eab, vld1q_f64(evc + dc));
                const float64x2_t tic = vld1q_f64(ti_c + dc), tjc = vld1q_f64(tj_c + dc), tkc = vld1q_f64(tk_c + dc);
                const float64x2_t w0 = vld1q_f64(r0 + dc), w1 = vld1q_f64(r1 + dc);
                const float64x2_t w2 = vld1q_f64(r2 + dc), w3v = vld1q_f64(r3 + dc);
                const float64x2_t w4 = vld1q_f64(r4 + dc), w5 = vld1q_f64(r5 + dc);
                const float64x2_t s_ev = vaddq_f64(vaddq_f64(w0, w3v), w4);
                const float64x2_t s_od = vaddq_f64(vaddq_f64(w1, w2), w5);
                const float64x2_t c_ev = vfmsq_f64(s_ev, v_two, s_od);
                const float64x2_t c_od = vfmsq_f64(s_od, v_two, s_ev);
                const float64x2_t v0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w0, v_tia, vld1q_f64(g_jk_b + dc)), v_tjb, vld1q_f64(g_ik_a + dc)), tkc, v_gij_ab);
                const float64x2_t v1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w1, v_tia, vld1q_f64(g_kj_b + dc)), tjc, v_gik_ab), v_tkb, vld1q_f64(g_ij_a + dc));
                const float64x2_t v2 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w2, v_tib, vld1q_f64(g_jk_a + dc)), v_tja, vld1q_f64(g_ik_b + dc)), tkc, v_gij_ba);
                const float64x2_t v3 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w3v, v_tib, vld1q_f64(g_kj_a + dc)), tjc, v_gik_ba), v_tka, vld1q_f64(g_ij_b + dc));
                const float64x2_t v4 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w4, tic, v_gjk_ab), v_tja, vld1q_f64(g_ki_b + dc)), v_tkb, vld1q_f64(g_ji_a + dc));
                const float64x2_t v5 = vfmaq_f64(vfmaq_f64(vfmaq_f64(w5, tic, v_gkj_ab), v_tjb, vld1q_f64(g_ki_a + dc)), v_tka, vld1q_f64(g_ji_b + dc));
                float64x2_t num = vmulq_f64(vfmaq_f64(c_ev, v_three, w0), v0);
                num = vfmaq_f64(num, vfmaq_f64(c_od, v_three, w1), v1);
                num = vfmaq_f64(num, vfmaq_f64(c_od, v_three, w2), v2);
                num = vfmaq_f64(num, vfmaq_f64(c_ev, v_three, w3v), v3);
                num = vfmaq_f64(num, vfmaq_f64(c_ev, v_three, w4), v4);
                num = vfmaq_f64(num, vfmaq_f64(c_od, v_three, w5), v5);
                v_acc = vaddq_f64(v_acc, vdivq_f64(num, den));
            }
            loc_e += vaddvq_f64(v_acc);
#elif defined(__AVX2__) && defined(__FMA__)
            __m256d v_acc = _mm256_setzero_pd();
            const __m256d v_eab = _mm256_set1_pd(eab);
            const __m256d v_tia = _mm256_set1_pd(tia), v_tib = _mm256_set1_pd(tib);
            const __m256d v_tja = _mm256_set1_pd(tja), v_tjb = _mm256_set1_pd(tjb);
            const __m256d v_tka = _mm256_set1_pd(tka), v_tkb = _mm256_set1_pd(tkb);
            const __m256d v_gij_ab = _mm256_set1_pd(gij_ab), v_gij_ba = _mm256_set1_pd(gij_ba);
            const __m256d v_gik_ab = _mm256_set1_pd(gik_ab), v_gik_ba = _mm256_set1_pd(gik_ba);
            const __m256d v_gjk_ab = _mm256_set1_pd(gjk_ab), v_gkj_ab = _mm256_set1_pd(gkj_ab);
            const __m256d v_two = _mm256_set1_pd(2.0), v_three = _mm256_set1_pd(3.0);
            for (; dc + 3 < nc; dc += 4) {
                const __m256d den = _mm256_sub_pd(v_eab, _mm256_loadu_pd(evc + dc));
                const __m256d tic = _mm256_loadu_pd(ti_c + dc), tjc = _mm256_loadu_pd(tj_c + dc), tkc = _mm256_loadu_pd(tk_c + dc);
                const __m256d w0 = _mm256_loadu_pd(r0 + dc), w1 = _mm256_loadu_pd(r1 + dc);
                const __m256d w2 = _mm256_loadu_pd(r2 + dc), w3v = _mm256_loadu_pd(r3 + dc);
                const __m256d w4 = _mm256_loadu_pd(r4 + dc), w5 = _mm256_loadu_pd(r5 + dc);
                const __m256d s_ev = _mm256_add_pd(_mm256_add_pd(w0, w3v), w4);
                const __m256d s_od = _mm256_add_pd(_mm256_add_pd(w1, w2), w5);
                const __m256d c_ev = _mm256_fnmadd_pd(v_two, s_od, s_ev);
                const __m256d c_od = _mm256_fnmadd_pd(v_two, s_ev, s_od);
                const __m256d v0 = _mm256_fmadd_pd(tkc, v_gij_ab, _mm256_fmadd_pd(v_tjb, _mm256_loadu_pd(g_ik_a + dc), _mm256_fmadd_pd(v_tia, _mm256_loadu_pd(g_jk_b + dc), w0)));
                const __m256d v1 = _mm256_fmadd_pd(v_tkb, _mm256_loadu_pd(g_ij_a + dc), _mm256_fmadd_pd(tjc, v_gik_ab, _mm256_fmadd_pd(v_tia, _mm256_loadu_pd(g_kj_b + dc), w1)));
                const __m256d v2 = _mm256_fmadd_pd(tkc, v_gij_ba, _mm256_fmadd_pd(v_tja, _mm256_loadu_pd(g_ik_b + dc), _mm256_fmadd_pd(v_tib, _mm256_loadu_pd(g_jk_a + dc), w2)));
                const __m256d v3 = _mm256_fmadd_pd(v_tka, _mm256_loadu_pd(g_ij_b + dc), _mm256_fmadd_pd(tjc, v_gik_ba, _mm256_fmadd_pd(v_tib, _mm256_loadu_pd(g_kj_a + dc), w3v)));
                const __m256d v4 = _mm256_fmadd_pd(v_tkb, _mm256_loadu_pd(g_ji_a + dc), _mm256_fmadd_pd(v_tja, _mm256_loadu_pd(g_ki_b + dc), _mm256_fmadd_pd(tic, v_gjk_ab, w4)));
                const __m256d v5 = _mm256_fmadd_pd(v_tka, _mm256_loadu_pd(g_ji_b + dc), _mm256_fmadd_pd(v_tjb, _mm256_loadu_pd(g_ki_a + dc), _mm256_fmadd_pd(tic, v_gkj_ab, w5)));
                __m256d num = _mm256_mul_pd(_mm256_fmadd_pd(v_three, w0, c_ev), v0);
                num = _mm256_fmadd_pd(_mm256_fmadd_pd(v_three, w1, c_od), v1, num);
                num = _mm256_fmadd_pd(_mm256_fmadd_pd(v_three, w2, c_od), v2, num);
                num = _mm256_fmadd_pd(_mm256_fmadd_pd(v_three, w3v, c_ev), v3, num);
                num = _mm256_fmadd_pd(_mm256_fmadd_pd(v_three, w4, c_ev), v4, num);
                num = _mm256_fmadd_pd(_mm256_fmadd_pd(v_three, w5, c_od), v5, num);
                v_acc = _mm256_add_pd(v_acc, _mm256_div_pd(num, den));
            }
            double lane[4];
            _mm256_storeu_pd(lane, v_acc);
            loc_e += (lane[0] + lane[1]) + (lane[2] + lane[3]);
#endif
            for (; dc < nc; dc++) {
                const double inv_d = 1.0 / (eab - evc[dc]);
                const double tic = ti_c[dc], tjc = tj_c[dc], tkc = tk_c[dc];
                const double w0 = r0[dc], w1 = r1[dc], w2 = r2[dc], w3v = r3[dc], w4 = r4[dc], w5 = r5[dc];
                const double s_ev = w0 + w3v + w4, s_od = w1 + w2 + w5;
                const double c_ev = s_ev - 2.0 * s_od, c_od = s_od - 2.0 * s_ev;
                const double v0 = w0 + tia * g_jk_b[dc] + tjb * g_ik_a[dc] + tkc * gij_ab;
                const double v1 = w1 + tia * g_kj_b[dc] + tjc * gik_ab + tkb * g_ij_a[dc];
                const double v2 = w2 + tib * g_jk_a[dc] + tja * g_ik_b[dc] + tkc * gij_ba;
                const double v3 = w3v + tib * g_kj_a[dc] + tjc * gik_ba + tka * g_ij_b[dc];
                const double v4 = w4 + tic * gjk_ab + tja * g_ki_b[dc] + tkb * g_ji_a[dc];
                const double v5 = w5 + tic * gkj_ab + tjb * g_ki_a[dc] + tka * g_ji_b[dc];
                loc_e += ((3.0 * w0 + c_ev) * v0 + (3.0 * w1 + c_od) * v1 + (3.0 * w2 + c_od) * v2
                        + (3.0 * w3v + c_ev) * v3 + (3.0 * w4 + c_ev) * v4 + (3.0 * w5 + c_od) * v5) * inv_d;
            }
        }
    }
    return loc_e;
}

static inline double rhf_t_contract_ijk(int64_t v, double eijk, const double *restrict eps_v,
    const double *restrict t1_i, const double *restrict t1_j, const double *restrict t1_k,
    const double *restrict g_ij, const double *restrict g_ji,
    const double *restrict g_ik, const double *restrict g_ki,
    const double *restrict g_jk, const double *restrict g_kj,
    const double *restrict w3) {
    enum { _B = 8 };
    const int64_t v2 = v * v;
    double loc_e = 0.0;
    for (int64_t a0 = 0; a0 < v; a0 += _B) {
        const int64_t na = (a0 + _B <= v) ? _B : (v - a0);
        for (int64_t b0 = a0; b0 < v; b0 += _B) {
            const int64_t nb = (b0 + _B <= v) ? _B : (v - b0);
            for (int64_t c0 = b0; c0 < v; c0 += _B) {
                const int64_t nc = (c0 + _B <= v) ? _B : (v - c0);
                if (a0 < b0 && b0 < c0) {
                    loc_e += rhf_t_contract_cube(v, eijk, eps_v, t1_i, t1_j, t1_k,
                        g_ij, g_ji, g_ik, g_ki, g_jk, g_kj, w3, a0, b0, c0, na, nb, nc);
                    continue;
                }
                for (int64_t a = a0; a < a0 + na; a++) {
                    const double ea = eijk - eps_v[a];
                    const double tia = t1_i[a], tja = t1_j[a], tka = t1_k[a];
                    const double *restrict g_ij_a = g_ij + a * v, *restrict g_ji_a = g_ji + a * v;
                    const double *restrict g_ik_a = g_ik + a * v, *restrict g_ki_a = g_ki + a * v;
                    const double *restrict g_jk_a = g_jk + a * v, *restrict g_kj_a = g_kj + a * v;
                    const double *restrict w_a = w3 + a * v2;
                    const int64_t b_start = (b0 > a) ? b0 : a;
                    for (int64_t b = b_start; b < b0 + nb; b++) {
                        const double eab = ea - eps_v[b];
                        const double tib = t1_i[b], tjb = t1_j[b], tkb = t1_k[b];
                        const double gij_ab = g_ij_a[b], gij_ba = g_ij[b * v + a];
                        const double gik_ab = g_ik_a[b], gik_ba = g_ik[b * v + a];
                        const double gjk_ab = g_jk_a[b], gkj_ab = g_kj_a[b];
                        const double *restrict g_ij_b = g_ij + b * v, *restrict g_ji_b = g_ji + b * v;
                        const double *restrict g_ik_b = g_ik + b * v, *restrict g_ki_b = g_ki + b * v;
                        const double *restrict g_jk_b = g_jk + b * v, *restrict g_kj_b = g_kj + b * v;
                        const double *restrict w_ab = w_a + b * v;
                        const double *restrict w_ba = w3 + (b * v + a) * v;
                        const int64_t c_start = (c0 > b) ? c0 : b;
                        for (int64_t c = c_start; c < c0 + nc; c++) {
                            if (a == b && b == c) continue;
                            const double inv_d = 1.0 / (eab - eps_v[c]);
                            const double tic = t1_i[c], tjc = t1_j[c], tkc = t1_k[c];
                            if (a == b) {
                                const double w0 = w_ab[c];
                                const double w1 = w_a[c * v + a];
                                const double w4 = w3[(c * v + a) * v + a];
                                const double c_ev = (w0 + w1 + w4) * (-1.0);
                                const double v0 = w0 + tia * g_jk_a[c] + tja * g_ik_a[c] + tkc * gij_ab;
                                const double v1 = w1 + tia * g_kj_a[c] + tjc * gik_ab + tka * g_ij_a[c];
                                const double v4 = w4 + tic * gjk_ab + tja * g_ki_a[c] + tka * g_ji_a[c];
                                loc_e += ((3.0 * w0 + c_ev) * v0 + (3.0 * w1 + c_ev) * v1 + (3.0 * w4 + c_ev) * v4) * inv_d;
                            } else if (b == c) {
                                const double w0 = w_ab[b];
                                const double w2 = w_ba[b];
                                const double w3v = w3[(b * v + b) * v + a];
                                const double c_ev = (w0 + w2 + w3v) * (-1.0);
                                const double v0 = w0 + tia * g_jk_b[b] + tjb * g_ik_a[b] + tkb * gij_ab;
                                const double v2 = w2 + tib * g_jk_a[b] + tja * g_ik_b[b] + tkb * gij_ba;
                                const double v3 = w3v + tib * g_kj_a[b] + tjb * gik_ba + tka * g_ij_b[b];
                                loc_e += ((3.0 * w0 + c_ev) * v0 + (3.0 * w2 + c_ev) * v2 + (3.0 * w3v + c_ev) * v3) * inv_d;
                            } else {
                                const double w0 = w_ab[c];
                                const double w1 = w_a[c * v + b];
                                const double w2 = w_ba[c];
                                const double w3v = w3[(b * v + c) * v + a];
                                const double w4 = w3[(c * v + a) * v + b];
                                const double w5 = w3[(c * v + b) * v + a];
                                const double s_ev = w0 + w3v + w4, s_od = w1 + w2 + w5;
                                const double c_ev = s_ev - 2.0 * s_od, c_od = s_od - 2.0 * s_ev;
                                const double v0 = w0 + tia * g_jk_b[c] + tjb * g_ik_a[c] + tkc * gij_ab;
                                const double v1 = w1 + tia * g_kj_b[c] + tjc * gik_ab + tkb * g_ij_a[c];
                                const double v2 = w2 + tib * g_jk_a[c] + tja * g_ik_b[c] + tkc * gij_ba;
                                const double v3 = w3v + tib * g_kj_a[c] + tjc * gik_ba + tka * g_ij_b[c];
                                const double v4 = w4 + tic * gjk_ab + tja * g_ki_b[c] + tkb * g_ji_a[c];
                                const double v5 = w5 + tic * gkj_ab + tjb * g_ki_a[c] + tka * g_ji_b[c];
                                loc_e += ((3.0 * w0 + c_ev) * v0 + (3.0 * w1 + c_od) * v1 + (3.0 * w2 + c_od) * v2
                                        + (3.0 * w3v + c_ev) * v3 + (3.0 * w4 + c_ev) * v4 + (3.0 * w5 + c_od) * v5) * inv_d;
                            }
                        }
                    }
                }
            }
        }
    }
    return loc_e;
}
static int rhf_triples_prep(rhf_ctx *c, const double *t2, int pthr,
    double *g_k, double *t2_abm, double *ooov_jk, double *ovov_ij,
    double *ws_all, size_t ws_stride, double *bk_all) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth; (void)nth;
    const int64_t o = c->o, v = c->v, v2 = c->v2, v3 = v2 * v, ov = c->ov;
    const int64_t nfit = c->nfit;

#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        double *restrict dst_i = t2_abm + i * v2 * o;
        for (int64_t m = 0; m < o; m++) {
            const double *restrict src = t2 + (i * o + m) * v2;
            for (int64_t ab = 0; ab < v2; ab++) dst_i[ab * o + m] = src[ab];
        }
        for (int64_t j = 0; j < o; j++) {
            double *restrict ojk = ooov_jk + (i * o + j) * ov;
            for (int64_t m = 0; m < o; m++) {
                const double *restrict src = c->e_ooov + (m * o + i) * ov + j * v;
                memcpy(ojk + m * v, src, (size_t)v * sizeof(double));
            }
            double *restrict gij = ovov_ij + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double *restrict src = c->e_ovov + (i * v + a) * ov + j * v;
                memcpy(gij + a * v, src, (size_t)v * sizeof(double));
            }
        }
    }

    if (!c->use_exact) {
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            const int tid = gdft_tid();
            double *bk = bk_all + (size_t)tid * (size_t)(nfit * v);
            double *tmp = ws_all + (size_t)tid * ws_stride;
#pragma omp for schedule(dynamic, 1)
            for (int64_t k = 0; k < o; k++) {
                for (int64_t p = 0; p < nfit; p++)
                    memcpy(bk + p * v, c->b_ov + p * ov + k * v, (size_t)v * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, nfit, 1.0, c->b_vv, v2, bk, v, 0.0, tmp, v);
                double *restrict gk = g_k + k * v3;
                for (int64_t a = 0; a < v; a++) {
                    const double *restrict sa = tmp + a * v2;
                    double *restrict da = gk + a * v2;
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t d = 0; d < v; d++)
                            da[b * v + d] = sa[d * v + b];
                }
            }
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    } else {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t k = 0; k < o; k++) {
            double *restrict gk = g_k + k * v3;
            for (int64_t a = 0; a < v; a++) {
                double *restrict da = gk + a * v2;
                for (int64_t d = 0; d < v; d++) {
                    const double *restrict src = c->e_vvov + ((a * v + d) * o + k) * v;
                    for (int64_t b = 0; b < v; b++)
                        da[b * v + d] = src[b];
                }
            }
        }
    }
    return 0;
}

static int rhf_triples_t(rhf_ctx *c, const double *t1, const double *t2,
    const double *eps_o, const double *eps_v, double *et_out) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t o = c->o, v = c->v, o2 = c->o2, o3 = o2 * o, v2 = c->v2, v3 = v2 * v;
    *et_out = 0.0;
    if (o < 2 || v < 2) return 0;

    if (!c->use_exact && c->e_vvov) {
        gdft_big_free(c->e_vvov);
        c->e_vvov = NULL;
    }

    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int64_t ntask_max = o * (o + 1) * (o + 2) / 6;
    const int64_t na_cap = (v < _CC_T_ABLK) ? v : _CC_T_ABLK;
    const size_t out_n = (size_t)(2 * na_cap * v2 + 6 * v2);
    const size_t ws_stride = (size_t)v3 + out_n;
    const gdft_mark tm = gdft_arena_mark();
    int64_t *ti_a = gdft_take((size_t)(3 * ntask_max) * sizeof(int64_t));
    double *t2_abm = gdft_take((size_t)(o * v2 * o) * sizeof(double));
    double *ooov_jk = gdft_take((size_t)(o3 * v) * sizeof(double));
    double *ovov_ij = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *ws_all = gdft_take((size_t)pthr * ws_stride * sizeof(double));
    double *bk_all = (!c->use_exact) ? gdft_take((size_t)pthr * (size_t)(c->nfit * v) * sizeof(double)) : NULL;
    double *g_k = gdft_big_alloc((size_t)(o * v3) * sizeof(double));
    if (!ti_a || !t2_abm || !ooov_jk || !ovov_ij || !ws_all || (!c->use_exact && !bk_all) || !g_k) {
        gdft_big_free(g_k);
        gdft_arena_free(tm);
        return -1;
    }
    int64_t *tj_a = ti_a + ntask_max;
    int64_t *tk_a = ti_a + 2 * ntask_max;
    int64_t ntask = 0;
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < i; j++)
            for (int64_t k = 0; k < j; k++) {
                ti_a[ntask] = i; tj_a[ntask] = j; tk_a[ntask] = k;
                ntask++;
            }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j <= i; j++)
            for (int64_t k = 0; k <= j; k++) {
                if ((i == j && j == k) || (i > j && j > k)) continue;
                ti_a[ntask] = i; tj_a[ntask] = j; tk_a[ntask] = k;
                ntask++;
            }

    if (rhf_triples_prep(c, t2, pthr, g_k, t2_abm, ooov_jk, ovov_ij, ws_all, ws_stride, bk_all) != 0) {
        gdft_big_free(g_k);
        gdft_arena_free(tm);
        return -1;
    }

    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);

    double et = 0.0;
#pragma omp parallel num_threads(pthr) reduction(+ : et)
    {
        const int tid = gdft_tid();
        double *w3 = ws_all + (size_t)tid * ws_stride;
        double *out = w3 + (size_t)v3;
#pragma omp for schedule(dynamic, 1)
        for (int64_t idx = 0; idx < ntask; idx++) {
            const int64_t i = ti_a[idx], j = tj_a[idx], k = tk_a[idx];
            if (i > j && j > k) {
                rhf_t_build_w3(bl, o, v, i, j, k, g_k, t2, t2_abm, ooov_jk, w3, out);
                et += 2.0 * rhf_t_contract_ijk(v, eps_o[i] + eps_o[j] + eps_o[k], eps_v,
                    t1 + i * v, t1 + j * v, t1 + k * v,
                    ovov_ij + (i * o + j) * v2, ovov_ij + (j * o + i) * v2,
                    ovov_ij + (i * o + k) * v2, ovov_ij + (k * o + i) * v2,
                    ovov_ij + (j * o + k) * v2, ovov_ij + (k * o + j) * v2, w3);
            } else {
                rhf_t_build_w3_deg(bl, o, v, i, j, k, g_k, t2, t2_abm, ooov_jk, w3, out);
                et += rhf_t_contract_ijk(v, eps_o[i] + eps_o[j] + eps_o[k], eps_v,
                    t1 + i * v, t1 + j * v, t1 + k * v,
                    ovov_ij + (i * o + j) * v2, ovov_ij + (j * o + i) * v2,
                    ovov_ij + (i * o + k) * v2, ovov_ij + (k * o + i) * v2,
                    ovov_ij + (j * o + k) * v2, ovov_ij + (k * o + j) * v2, w3);
            }
        }
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    gdft_big_free(g_k);
    gdft_arena_free(tm);
    *et_out = et;
    return 0;
}

typedef struct {
    int cap, cnt, has_c;
    int64_t n;
    double *x[CC_DIIS_CAP + 1];
    double m_coef[CC_DIIS_CAP][CC_DIIS_CAP + 1];
    double g_mat[(CC_DIIS_CAP + 1) * (CC_DIIS_CAP + 1)];
    double last_c[CC_DIIS_CAP];
} rhf_xdiis;

static double rhf_dot_mt(int nth, int64_t n, const double *restrict a, const double *restrict b) {
    (void)nth;
    double sum = 0.0;
#pragma omp parallel for reduction(+ : sum) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void rhf_pack_sym_amp(int64_t o, int64_t v, const double *t1, const double *t2, double *dst) {
    const int64_t ov = o * v, v2 = v * v;
    memcpy(dst, t1, (size_t)ov * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            memcpy(dst + ov + ij_p * v2, t2 + (i * o + j) * v2, (size_t)v2 * sizeof(double));
        }
}

static void rhf_unpack_sym_amp(int nth, int64_t o, int64_t v, const double *src, double *t1, double *t2) {
    (void)nth;
    const int64_t ov = o * v, v2 = v * v;
    memcpy(t1, src, (size_t)ov * sizeof(double));
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double *sp = src + ov + ij_p * v2;
            memcpy(t2 + (i * o + j) * v2, sp, (size_t)v2 * sizeof(double));
            if (j > i) {
                double *dst_ji = t2 + (j * o + i) * v2;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) dst_ji[b * v + a] = sp[a * v + b];
            }
        }
}

static void rhf_xdiis_reset(rhf_xdiis *d, int nth, const double *x0) {
    d->cnt = 0;
    d->has_c = 0;
    memcpy(d->x[0], x0, (size_t)d->n * sizeof(double));
    d->g_mat[0] = rhf_dot_mt(nth, d->n, d->x[0], d->x[0]);
}

static void rhf_xdiis_step(rhf_xdiis *d, int nth, int64_t o, int64_t v, double *tmp_x, double *t1, double *t2) {
    const int stride = CC_DIIS_CAP + 1;
    const int k = d->cnt;
    rhf_pack_sym_amp(o, v, t1, t2, d->x[k + 1]);
    for (int p = 0; p <= k + 1; p++) {
        const double g = rhf_dot_mt(nth, d->n, d->x[p], d->x[k + 1]);
        d->g_mat[p * stride + (k + 1)] = g;
        d->g_mat[(k + 1) * stride + p] = g;
    }
    memset(d->m_coef[k], 0, (size_t)stride * sizeof(double));
    d->m_coef[k][k + 1] = 1.0;
    if (!d->has_c) d->m_coef[k][k] = -1.0;
    else for (int j = 0; j < k; j++) d->m_coef[k][j + 1] -= d->last_c[j];
    d->cnt = k + 1;
    const int m = d->cnt;
    if (m < 2) { d->has_c = 0; return; }
    double a[(CC_DIIS_CAP + 1) * (CC_DIIS_CAP + 1)], rhs[CC_DIIS_CAP + 1];
    int solved = 0;
    for (int start = 0; start < m - 1 && !solved; start++) {
        const int sz = m - start, dim = sz + 1;
        for (int i = 0; i < sz; i++) {
            for (int j = 0; j <= i; j++) {
                double bij = 0.0;
                for (int p = 0; p <= m; p++) {
                    const double mip = d->m_coef[start + i][p];
                    if (mip == 0.0) continue;
                    const double *gp = d->g_mat + p * stride;
                    double s = 0.0;
                    for (int q = 0; q <= m; q++) s += gp[q] * d->m_coef[start + j][q];
                    bij += mip * s;
                }
                a[i * dim + j] = bij; a[j * dim + i] = bij;
            }
            a[i * dim + sz] = -1.0; a[sz * dim + i] = -1.0; rhs[i] = 0.0;
        }
        a[sz * dim + sz] = 0.0; rhs[sz] = -1.0;
        int ok = 1;
        for (int col = 0; col < dim; col++) {
            int piv = col;
            double best = fabs(a[col * dim + col]);
            for (int r = col + 1; r < dim; r++) {
                const double val = fabs(a[r * dim + col]);
                if (val > best) { best = val; piv = r; }
            }
            if (best < 1e-18) { ok = 0; break; }
            if (piv != col) {
                for (int c = col; c < dim; c++) { const double t = a[col * dim + c]; a[col * dim + c] = a[piv * dim + c]; a[piv * dim + c] = t; }
                const double t = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = t;
            }
            const double inv = 1.0 / a[col * dim + col];
            for (int r = col + 1; r < dim; r++) {
                const double f = a[r * dim + col] * inv;
                for (int c = col + 1; c < dim; c++) a[r * dim + c] -= f * a[col * dim + c];
                rhs[r] -= f * rhs[col];
            }
        }
        if (!ok) continue;
        for (int r = dim - 1; r >= 0; r--) {
            double s = rhs[r];
            for (int c = r + 1; c < dim; c++) s -= a[r * dim + c] * rhs[c];
            rhs[r] = s / a[r * dim + r];
        }
        for (int i = 0; i < sz; i++) if (!isfinite(rhs[i])) { ok = 0; break; }
        if (!ok) continue;
        memset(d->last_c, 0, (size_t)m * sizeof(double));
        for (int i = 0; i < sz; i++) d->last_c[start + i] = rhs[i];
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t idx = 0; idx < d->n; idx++) {
            double val = 0.0;
            for (int i = 0; i < sz; i++) val += rhs[i] * d->x[start + i + 1][idx];
            tmp_x[idx] = val;
        }
        rhf_unpack_sym_amp(nth, o, v, tmp_x, t1, t2);
        d->has_c = 1;
        solved = 1;
    }
    if (!solved) d->has_c = 0;
    if (d->cnt >= d->cap) {
        if (!solved) rhf_pack_sym_amp(o, v, t1, t2, tmp_x);
        rhf_xdiis_reset(d, nth, tmp_x);
    }
}

static void rhf_diis_step(int nth, int64_t o, int64_t v, int64_t namp_sym, int n_diis, int *diis_cnt,
    double **d_x, double **d_e, double *tmp_x, double *t1, double *t2) {
    (void)nth;
    const int64_t ov = o * v, v2 = v * v;
    int slot;
    if (*diis_cnt < n_diis) {
        slot = (*diis_cnt)++;
    } else {
        double *tx = d_x[0], *te = d_e[0];
        for (int k = 0; k < n_diis - 1; k++) { d_x[k] = d_x[k + 1]; d_e[k] = d_e[k + 1]; }
        d_x[n_diis - 1] = tx; d_e[n_diis - 1] = te;
        slot = n_diis - 1;
    }
    memcpy(d_x[slot], t1, (size_t)ov * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            memcpy(d_x[slot] + ov + ij_p * v2, t2 + (i * o + j) * v2, (size_t)v2 * sizeof(double));
        }
    memcpy(d_e[slot], tmp_x, (size_t)namp_sym * sizeof(double));
    if (*diis_cnt >= 2) {
        cc_diis(*diis_cnt, namp_sym, d_x, d_e, tmp_x);
        memcpy(t1, tmp_x, (size_t)ov * sizeof(double));
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++) {
                const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
                const double *src = tmp_x + ov + ij_p * v2;
                double *dst_ij = t2 + (i * o + j) * v2;
                memcpy(dst_ij, src, (size_t)v2 * sizeof(double));
                if (j > i) {
                    double *dst_ji = t2 + (j * o + i) * v2;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            dst_ji[b * v + a] = src[a * v + b];
                }
            }
    }
}

typedef enum {
    CC_RHF_CCSD = 0,
    CC_RHF_CCSD_T = 1,
    CC_RHF_QCISD = 2,
    CC_RHF_QCISD_T = 3,
    CC_RHF_CISD = 4,
    CC_RHF_MP3 = 5,
    CC_RHF_MP4SDQ = 6,
    CC_RHF_MP4 = 7,
} cc_rhf_kind;

int cc_rhf_solve(const gdft_blas *bl, const gdft_job *job, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv,
    const double *ex_oooo, const double *ex_ooov, const double *ex_ovov,
    const double *ex_oovv, const double *ex_vvov, const double *ex_vvvv,
    const double *eps_o, const double *eps_v, int kind, int maxit, int diis_max, double tol,
    double *e_corr, double **out_t1, double **out_t2) {
    GDFT_SPAN_FN("cc");
    (void)job;
    const int triples = (kind == CC_RHF_CCSD_T);
    const int cisd = (kind == CC_RHF_QCISD);
    const int mp_mode = (kind == CC_RHF_QCISD_T || kind == CC_RHF_CISD || kind == CC_RHF_MP3);
    const int use_exact = (ex_oooo != NULL);
    const int n_diis = (diis_max > 0 && diis_max <= CC_DIIS_CAP) ? diis_max : (diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : CC_DIIS);
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int64_t op = o * (o + 1) / 2, om = o * (o - 1) / 2, namp_sym = ov + op * v2;
    const int64_t vp = v * (v + 1) / 2, vm = v * (v - 1) / 2;
    const gdft_mark am = gdft_arena_mark();

    rhf_ctx c = {
        .bl = bl, .nth = nth, .use_exact = use_exact, .cisd = cisd,
        .o = o, .v = v, .o2 = o2, .v2 = v2, .ov = ov, .o2v2 = o2v2,
        .op = op, .om = om, .vp = vp, .vm = vm, .nfit = nfit,
        .b_ov = b_ov, .b_vv = b_vv,
        .e_oooo = use_exact ? (double *)ex_oooo : gdft_take((size_t)(o2 * o2) * sizeof(double)),
        .e_ooov = use_exact ? (double *)ex_ooov : gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ovov = use_exact ? (double *)ex_ovov : gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_oovv_c = use_exact ? (double *)ex_oovv : gdft_take((size_t)o2v2 * sizeof(double)),
        .e_vvov = use_exact ? (double *)ex_vvov : NULL,
        .ex_vvvv = use_exact ? ex_vvvv : NULL,
    };

    double *t1 = gdft_take((size_t)ov * sizeof(double));
    double *t2 = gdft_take((size_t)o2v2 * sizeof(double));
    /* Inner arena mark for CCSD iteration buffers freed before (T) triples */
    const gdft_mark itm = gdft_arena_mark();
    c.e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double));
    c.e_oovv_cd = NULL;
    c.l_oovv_cd = gdft_take((size_t)o2v2 * sizeof(double));
    c.l_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    c.e_ooov_mi = gdft_take((size_t)(o2 * ov) * sizeof(double));
    c.e_ooov_lc = gdft_take((size_t)(o2 * ov) * sizeof(double));
    c.e_ooov_ki = gdft_take((size_t)(o2 * ov) * sizeof(double));
    c.m_r1 = NULL;

    double *r1 = gdft_take((size_t)ov * sizeof(double));
    double *r2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    double *ltau = r2;
    double *fov = gdft_take((size_t)ov * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double));
    double *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_x = gdft_take((size_t)namp_sym * sizeof(double));
    double *tau_p = gdft_take((size_t)(op * vp) * sizeof(double));
    double *tau_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    rhf_xdiis xdiis = { .cap = n_diis, .cnt = 0, .has_c = 0, .n = namp_sym };
    double *diis_slab = !mp_mode ? gdft_take((size_t)(n_diis + 1) * (size_t)namp_sym * sizeof(double)) : NULL;
    int diis_ok = mp_mode ? 1 : (diis_slab != NULL);
    for (int i = 0; i <= n_diis; i++)
        xdiis.x[i] = diis_slab ? (diis_slab + (size_t)i * (size_t)namp_sym) : NULL;

    if (!c.e_oooo || !c.e_ooov || !c.e_ovov || !c.e_oovv_c || (use_exact && !c.e_vvov)
        || !c.e_ovov_k || !c.l_oovv_cd || !c.l_ooov
        || !c.e_ooov_mi || !c.e_ooov_lc || !c.e_ooov_ki || !t1 || !t2 || !r1 || !r2 || !tau || !ltau || !fov || !foo || !fvv
        || !woo || !tmp_o4 || !tmp_x
        || !tau_p || (om > 0 && vm > 0 && !tau_m)
        || !diis_ok) {
        if (!use_exact) gdft_big_free(c.e_vvov);
        gdft_arena_free(am);
        return -1;
    }
    rhf_build_ints(&c, b_oo, b_ov, ex_vvvv);

    memset(t1, 0, (size_t)ov * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double eij = eps_o[i] + eps_o[j];
            double *tij = t2 + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = _OVOV(&c, i, a, j, b) / (eija - eps_v[b]);
            }
        }

    if (!mp_mode) {
        rhf_pack_sym_amp(o, v, t1, t2, tmp_x);
        rhf_xdiis_reset(&xdiis, nth, tmp_x);
    }
    double ec = 0.0, prev_r = 1e9;
    const int n_iter = mp_mode ? (kind == CC_RHF_MP3 ? 1 : 2) : maxit;
    if (mp_mode) {
        for (int64_t i = 0; i < o2v2; i++) ec += c.l_oovv_cd[i] * t2[i];
    }

    for (int it = 0; it < n_iter; it++) {
        rhf_pack_tau(&c, t1, t2, tau, ltau, tau_p, tau_m);
        {
            const gdft_mark wm = gdft_arena_mark();
            double *w1 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
            double *a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *a2 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
            double *tmp_ov = gdft_take((size_t)(o2v2 > ov * ov ? o2v2 : ov * ov) * sizeof(double));
            double *w2 = w1 ? (w1 + ov * ov) : NULL;
            double *a3 = a2 ? (a2 + ov * ov) : NULL;
            int step_err = (!w1 || !a1 || !a2 || !tmp_ov) ? -1 : 0;
            if (!step_err)
                step_err = rhf_build_intermediates(&c, t1, t2, tau, fov, foo, fvv, woo, w1, w2, a1, a2, a3, tmp_o4, tmp_ov);
            if (!step_err)
                step_err = rhf_build_r1(&c, t1, t2, ltau, fov, foo, fvv, tmp_ov, r1);
            if (!step_err)
                step_err = rhf_build_r2(&c, t1, t2, tau, tau_p, tau_m, fov, foo, fvv, woo, w1, w2, a1, a2, a3, tmp_ov, r2);
            gdft_arena_free(wm);
            if (!step_err)
                step_err = rhf_vvvv_ladder(&c, tau_p, tau_m, r2);
            if (step_err != 0) {
                if (!use_exact && c.e_vvov) gdft_big_free(c.e_vvov);
                gdft_arena_free(am);
                return -1;
            }
        }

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
        const double sqrt2 = 1.4142135623730950488;
#pragma omp parallel for reduction(max : rmax) num_threads(nth) schedule(dynamic, 1)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++) {
                const double eij = eps_o[i] + eps_o[j];
                const double wt_e = (j > i) ? sqrt2 : 1.0;
                const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
                double *t2ij = t2 + (i * o + j) * v2;
                double *t2ji = t2 + (j * o + i) * v2;
                double *dtij = tmp_x + ov + ij_p * v2;
                const double *r2ij = r2 + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double t2n = r2ij[a * v + b] / (eija - eps_v[b]);
                        const double dt = t2n - t2ij[a * v + b];
                        if (fabs(dt) > rmax) rmax = fabs(dt);
                        dtij[a * v + b] = wt_e * dt;
                        t2ij[a * v + b] = t2n;
                        if (j > i) t2ji[b * v + a] = t2n;
                    }
                }
            }

        if (mp_mode && kind == CC_RHF_MP3) {
            ec = 0.0;
            for (int64_t i = 0; i < o2v2; i++) ec += c.l_oovv_cd[i] * t2[i];
            break;
        }
        if (!mp_mode) {
            if (rmax > 5.0 * prev_r && it > 2) {
                rhf_pack_sym_amp(o, v, t1, t2, tmp_x);
                rhf_xdiis_reset(&xdiis, nth, tmp_x);
            } else {
                rhf_xdiis_step(&xdiis, nth, o, v, tmp_x, t1, t2);
            }
            prev_r = rmax;
        }

        double e_new = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : e_new) num_threads(nth) schedule(static)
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

    gdft_arena_free(itm);

    if (triples && o >= 1 && v >= 1) {
        double et = 0.0;
        if (rhf_triples_t(&c, t1, t2, eps_o, eps_v, &et) != 0) {
            if (!use_exact && c.e_vvov) gdft_big_free(c.e_vvov);
            gdft_arena_free(am);
            return -1;
        }
        ec += et;
    }

    *e_corr = ec;
    if (out_t1) {
        *out_t1 = malloc((size_t)ov * sizeof(double));
        if (*out_t1) memcpy(*out_t1, t1, (size_t)ov * sizeof(double));
    }
    if (out_t2) {
        *out_t2 = malloc((size_t)o2v2 * sizeof(double));
        if (*out_t2) memcpy(*out_t2, t2, (size_t)o2v2 * sizeof(double));
    }

    if (!use_exact && c.e_vvov) gdft_big_free(c.e_vvov);
    gdft_arena_free(am);
    return 0;
}

#undef _OOOO
#undef _OOOV
#undef _OVOV
#undef _OOVV_C
#undef _VVOV

typedef struct {
    int64_t npno;
    size_t q_off;
    uint8_t strong;
} dlpno_cc_pair;

static int dlpno_cc_build_pnos(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_ov, const double *f_oo, const double *eps_v,
    double t_cut_pno, double t_cut_pairs,
    dlpno_cc_pair *pairs, double *q_slab, double *e_weak_out, double *e_pno_out,
    int64_t *n_str_out, int64_t *n_weak_out, double *avg_pno_out) {
    GDFT_SPAN_STAGE(sp_pno, "cc", "dlpno_pno");
    const int64_t v2 = v * v, npair = o * (o + 1) / 2;
    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? (nth > 1 ? nth : 1) : 1;
    const gdft_mark pm = gdft_arena_mark();
    double *b_ov_t = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    const size_t t_stride = (size_t)(8 * v2 + 2 * v);
    double *t_scr = gdft_take((size_t)pthr * t_stride * sizeof(double));
    if (!b_ov_t || !t_scr) {
        gdft_arena_free(pm);
        return -1;
    }
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++) {
        double *bi = b_ov_t + i * nfit * v;
        for (int64_t p = 0; p < nfit; p++)
            memcpy(bi + p * v, b_ov + (p * o + i) * v, (size_t)v * sizeof(double));
    }
    double e_weak = 0.0, e_pno = 0.0, sum_pno = 0.0;
    int64_t n_str = 0, n_weak = 0;
    int err = 0;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(dynamic, 1) \
    reduction(+ : e_weak, e_pno, sum_pno, n_str, n_weak) reduction(| : err)
    for (int64_t ij = 0; ij < npair; ij++) {
        if (err) continue;
        int64_t j = (int64_t)(0.5 * (sqrt(1.0 + 8.0 * (double)ij) - 1.0));
        while (j * (j + 1) / 2 > ij) j--;
        while ((j + 1) * (j + 2) / 2 <= ij) j++;
        const int64_t i = ij - j * (j + 1) / 2;
        const int tid = gdft_tid();
        double *base = t_scr + (size_t)tid * t_stride;
        double *kij = base, *tij = kij + v2, *ttij = tij + v2, *dij = ttij + v2;
        double *tmp = dij + v2, *kp = tmp + v2, *fp = kp + v2;
        double *occ = fp + v2 + v2, *ep = occ + v;
        const double *bi = b_ov_t + i * nfit * v;
        const double *bj = b_ov_t + j * nfit * v;
        const double sym_wt = (i == j) ? 1.0 : 2.0;
        if (i == j) {
            bl->dsyrk(ROW_MAJOR, UPPER, TRANS, v, nfit, 1.0, bi, v, 0.0, kij, v);
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = a + 1; b < v; b++)
                    kij[b * v + a] = kij[a * v + b];
        } else {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, kij, v);
        }
        const double fij = f_oo[i * o + i] + f_oo[j * o + j];
        double e_full = 0.0;
        for (int64_t a = 0; a < v; a++) {
            const double da = eps_v[a] - fij;
            for (int64_t b = 0; b < v; b++)
                tij[a * v + b] = -kij[a * v + b] / (da + eps_v[b]);
        }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++) {
                const double tt = 2.0 * tij[a * v + b] - tij[b * v + a];
                ttij[a * v + b] = tt;
                e_full += tt * kij[a * v + b];
            }
        if (i != j && fabs(sym_wt * e_full) < t_cut_pairs && fabs(f_oo[i * o + j]) < 1.0e-4) {
            e_weak += sym_wt * e_full;
            n_weak++;
            pairs[i * o + j] = (dlpno_cc_pair) { 0, 0, 0 };
            pairs[j * o + i] = (dlpno_cc_pair) { 0, 0, 0 };
            continue;
        }
        const double dfac = (i == j) ? 1.0 : 2.0;
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, dfac, ttij, v, tij, v, 0.0, dij, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, dfac, ttij, v, tij, v, 1.0, dij, v);
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = a + 1; b < v; b++) {
                const double avg = 0.5 * (dij[a * v + b] + dij[b * v + a]);
                dij[a * v + b] = dij[b * v + a] = avg;
            }
        if (gdft_eigh(bl, v, dij, occ) != 0) {
            err = 1;
            continue;
        }
        int64_t npno = 0;
        if (t_cut_pno <= 0.0) {
            npno = v;
        } else {
            for (int64_t k = 0; k < v; k++)
                if (occ[k] >= t_cut_pno)
                    npno++;
            if (npno <= 0)
                npno = 1;
        }
        const size_t q_off = (size_t)ij * (size_t)v2;
        double *qij = q_slab + q_off;
        for (int64_t c = 0; c < npno; c++) {
            const int64_t k = v - 1 - c;
            for (int64_t a = 0; a < v; a++)
                qij[a * npno + c] = dij[k * v + a];
        }
        if (npno < v) {
            for (int64_t a = 0; a < v; a++)
                for (int64_t c = 0; c < npno; c++)
                    tmp[a * npno + c] = eps_v[a] * qij[a * npno + c];
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, v, 1.0, qij, npno, tmp, npno, 0.0, fp, npno);
            for (int64_t r = 0; r < npno; r++)
                for (int64_t c = r + 1; c < npno; c++) {
                    const double avg = 0.5 * (fp[r * npno + c] + fp[c * npno + r]);
                    fp[r * npno + c] = fp[c * npno + r] = avg;
                }
            if (gdft_eigh(bl, npno, fp, ep) == 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, npno, npno, 1.0, qij, npno, fp, npno, 0.0, tmp, npno);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, v, v, 1.0, tmp, npno, kij, v, 0.0, fp, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npno, npno, v, 1.0, fp, v, tmp, npno, 0.0, kp, npno);
                double e_sub = 0.0;
                for (int64_t r = 0; r < npno; r++) {
                    const double dr = ep[r] - fij;
                    for (int64_t c = 0; c < npno; c++) {
                        const double t_rc = -kp[r * npno + c] / (dr + ep[c]);
                        const double t_cr = -kp[c * npno + r] / (ep[c] - fij + ep[r]);
                        e_sub += (2.0 * t_rc - t_cr) * kp[r * npno + c];
                    }
                }
                e_pno += sym_wt * (e_full - e_sub);
            }
        }
        pairs[i * o + j] = (dlpno_cc_pair) { npno, q_off, 1 };
        pairs[j * o + i] = (dlpno_cc_pair) { npno, q_off, 1 };
        n_str++;
        sum_pno += (double)npno;
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    gdft_arena_free(pm);
    if (err) return -1;
    *e_weak_out = e_weak;
    *e_pno_out = e_pno;
    *n_str_out = n_str;
    *n_weak_out = n_weak;
    *avg_pno_out = n_str > 0 ? sum_pno / (double)n_str : 0.0;
    return 0;
}

static void dlpno_cc_project_t2(const gdft_blas *bl, int nth, int64_t o, int64_t v,
    const dlpno_cc_pair *pairs, const double *q_slab, double *t2, double *t_scr) {
    const int64_t v2 = v * v, npair = o * (o + 1) / 2;
    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? (nth > 1 ? nth : 1) : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(dynamic, 1)
    for (int64_t ij = 0; ij < npair; ij++) {
        int64_t j = (int64_t)(0.5 * (sqrt(1.0 + 8.0 * (double)ij) - 1.0));
        while (j * (j + 1) / 2 > ij) j--;
        while ((j + 1) * (j + 2) / 2 <= ij) j++;
        const int64_t i = ij - j * (j + 1) / 2;
        const dlpno_cc_pair *pr = &pairs[i * o + j];
        double *tij = t2 + (i * o + j) * v2;
        double *tji = t2 + (j * o + i) * v2;
        if (!pr->strong) {
            memset(tij, 0, (size_t)v2 * sizeof(double));
            if (j > i) memset(tji, 0, (size_t)v2 * sizeof(double));
            continue;
        }
        const int64_t np = pr->npno;
        if (np < v) {
            const int tid = gdft_tid();
            double *scr1 = t_scr + (size_t)tid * (size_t)(2 * v2);
            double *scr2 = scr1 + v2;
            const double *q = q_slab + pr->q_off;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, v, v, 1.0, q, np, tij, v, 0.0, scr1, v);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, v, 1.0, scr1, v, q, np, 0.0, scr2, np);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, np, 1.0, q, np, scr2, np, 0.0, scr1, np);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, np, 1.0, scr1, np, q, np, 0.0, tij, v);
            if (j > i) {
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        tji[b * v + a] = tij[a * v + b];
            }
        }
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
}

static double dlpno_cc_update_diis(const gdft_blas *bl, int nth, int64_t o, int64_t v,
    const double *f_oo, const double *eps_v, const dlpno_cc_pair *pairs, const double *q_slab,
    const double *r1, const double *r2, double *t1, double *t2, double *tmp_x,
    double *t_scr, double **d_x, double **d_e, int n_diis, int it,
    int *diis_cnt, double *prev_r) {
    const int64_t v2 = v * v, ov = o * v, op = o * (o + 1) / 2, namp_sym = ov + op * v2;
    const double sqrt2 = 1.4142135623730950488;
    double rmax = 0.0;
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            const double t1n = r1[ia] / (f_oo[i * o + i] - eps_v[a]);
            const double dt = t1n - t1[ia];
            if (fabs(dt) > rmax) rmax = fabs(dt);
            tmp_x[ia] = dt;
            t1[ia] = t1n;
        }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            double *old_ij = tmp_x + ov + ij_p * v2;
            double *t2ij = t2 + (i * o + j) * v2;
            double *t2ji = t2 + (j * o + i) * v2;
            memcpy(old_ij, t2ij, (size_t)v2 * sizeof(double));
            if (!pairs[i * o + j].strong) {
                memset(t2ij, 0, (size_t)v2 * sizeof(double));
                if (j > i) memset(t2ji, 0, (size_t)v2 * sizeof(double));
                continue;
            }
            const double eij = f_oo[i * o + i] + f_oo[j * o + j];
            const double *r2ij = r2 + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++) {
                    const double val = r2ij[a * v + b] / (eija - eps_v[b]);
                    t2ij[a * v + b] = val;
                    if (j > i) t2ji[b * v + a] = val;
                }
            }
        }
    dlpno_cc_project_t2(bl, nth, o, v, pairs, q_slab, t2, t_scr);
#pragma omp parallel for reduction(max : rmax) num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
            const double wt_e = (j > i) ? sqrt2 : 1.0;
            const double *t2ij = t2 + (i * o + j) * v2;
            double *dtij = tmp_x + ov + ij_p * v2;
            for (int64_t ab = 0; ab < v2; ab++) {
                const double dt = t2ij[ab] - dtij[ab];
                if (fabs(dt) > rmax) rmax = fabs(dt);
                dtij[ab] = wt_e * dt;
            }
        }
    if (rmax > 5.0 * (*prev_r) && it > 2) *diis_cnt = 0;
    *prev_r = rmax;
    rhf_diis_step(nth, o, v, namp_sym, n_diis, diis_cnt, d_x, d_e, tmp_x, t1, t2);
    return rmax;
}

static int dlpno_cc_solve(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv,
    const double *f_oo, const double *eps_v, const dlpno_cc_pair *pairs, const double *q_slab,
    int maxit, int diis_max, double tol, double *t1, double *t2, double *e_ccsd_str, int *iters_out) {
    GDFT_SPAN_STAGE(sp_sol, "cc", "dlpno_solve");
    const int n_diis = (diis_max > 0 && diis_max <= CC_DIIS_CAP) ? diis_max : CC_DIIS;
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int64_t op = o * (o + 1) / 2, om = o * (o - 1) / 2;
    const int64_t vp = v * (v + 1) / 2, vm = v * (v - 1) / 2;
    const int64_t namp_sym = ov + op * v2;
    const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? (nth > 1 ? nth : 1) : 1;
    const gdft_mark am = gdft_arena_mark();
    rhf_ctx c = {
        .bl = bl, .nth = nth, .use_exact = 0, .cisd = 0,
        .o = o, .v = v, .o2 = o2, .v2 = v2, .ov = ov, .o2v2 = o2v2,
        .op = op, .om = om, .vp = vp, .vm = vm, .nfit = nfit,
        .b_ov = b_ov, .b_vv = b_vv,
        .e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double)),
        .e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_oovv_c = gdft_take((size_t)o2v2 * sizeof(double)),
        .e_vvov = NULL,
        .e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_oovv_cd = gdft_take((size_t)o2v2 * sizeof(double)),
        .l_oovv_cd = gdft_take((size_t)o2v2 * sizeof(double)),
        .l_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ooov_mi = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ooov_lc = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ooov_ki = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .m_r1 = gdft_take((size_t)(ov * ov) * sizeof(double)),
    };
    double *r1 = gdft_take((size_t)ov * sizeof(double));
    double *r2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    double *ltau = gdft_take((size_t)o2v2 * sizeof(double));
    double *fov = gdft_take((size_t)ov * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double));
    double *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_x = gdft_take((size_t)namp_sym * sizeof(double));
    double *tau_p = gdft_take((size_t)(op * vp) * sizeof(double));
    double *tau_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    double *f_off = gdft_take((size_t)o2 * sizeof(double));
    double *t_scr = gdft_take((size_t)pthr * (size_t)(2 * v2) * sizeof(double));
    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
    int diis_ok = 1;
    for (int i = 0; i < n_diis; i++) {
        d_x[i] = gdft_take((size_t)namp_sym * sizeof(double));
        d_e[i] = gdft_take((size_t)namp_sym * sizeof(double));
        if (!d_x[i] || !d_e[i]) diis_ok = 0;
    }
    if (!c.e_oooo || !c.e_ooov || !c.e_ovov || !c.e_oovv_c
        || !c.e_ovov_k || !c.e_oovv_cd || !c.l_oovv_cd || !c.l_ooov
        || !c.e_ooov_mi || !c.e_ooov_lc || !c.e_ooov_ki
        || !c.m_r1 || !r1 || !r2 || !tau || !ltau || !fov || !foo || !fvv || !woo
        || !tmp_x || !tau_p || (om > 0 && vm > 0 && !tau_m) || !f_off || !t_scr || !diis_ok) {
        gdft_arena_free(am);
        return -1;
    }
    rhf_build_ints(&c, b_oo, b_ov, NULL);
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            f_off[i * o + j] = (i == j) ? 0.0 : f_oo[i * o + j];

    memset(t1, 0, (size_t)ov * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double eij = f_oo[i * o + i] + f_oo[j * o + j];
            double *tij = t2 + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = c.e_ovov[(i * v + a) * ov + j * v + b] / (eija - eps_v[b]);
            }
        }
    dlpno_cc_project_t2(bl, nth, o, v, pairs, q_slab, t2, t_scr);

    int diis_cnt = 0, it = 0;
    double ec = 0.0, prev_r = 1e9;
    for (it = 0; it < maxit; it++) {
        rhf_pack_tau(&c, t1, t2, tau, ltau, tau_p, tau_m);
        const gdft_mark wm = gdft_arena_mark();
        double *w1 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
        double *w2 = w1 ? (w1 + ov * ov) : NULL;
        double *a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *a2 = gdft_take((size_t)(2 * ov * ov) * sizeof(double));
        double *a3 = a2 ? (a2 + ov * ov) : NULL;
        double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *tmp_ov = gdft_take((size_t)(o2v2 > ov * ov ? o2v2 : ov * ov) * sizeof(double));
        int step_err = (!w1 || !w2 || !a1 || !a2 || !tmp_o4 || !tmp_ov) ? -1 : 0;
        if (!step_err)
            step_err = rhf_build_intermediates(&c, t1, t2, tau, fov, foo, fvv, woo, w1, w2, a1, a2, a3, tmp_o4, tmp_ov);
        if (!step_err) {
            for (int64_t k = 0; k < o2; k++)
                foo[k] += f_off[k];
            step_err = rhf_build_r1(&c, t1, t2, ltau, fov, foo, fvv, tmp_ov, r1);
        }
        if (!step_err)
            step_err = rhf_build_r2(&c, t1, t2, tau, tau_p, tau_m, fov, foo, fvv, woo, w1, w2, a1, a2, a3, tmp_ov, r2);
        gdft_arena_free(wm);
        if (!step_err)
            step_err = rhf_vvvv_ladder(&c, tau_p, tau_m, r2);
        if (step_err != 0) {
            gdft_arena_free(am);
            return -1;
        }
        dlpno_cc_project_t2(bl, nth, o, v, pairs, q_slab, r2, t_scr);

        const double rmax = dlpno_cc_update_diis(bl, nth, o, v, f_oo, eps_v, pairs, q_slab, r1, r2, t1, t2, tmp_x,
            t_scr, d_x, d_e, n_diis, it, &diis_cnt, &prev_r);

        ec = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : ec) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                if (!pairs[i * o + j].strong) continue;
                const double *t2ij = t2 + (i * o + j) * v2;
                const double *lij = c.l_oovv_cd + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double tia = t1[i * v + a];
                    for (int64_t b = 0; b < v; b++)
                        ec += lij[a * v + b] * (t2ij[a * v + b] + tia * t1[j * v + b]);
                }
            }
        if (rmax < tol) { it++; break; }
    }

    gdft_arena_free(am);
    *e_ccsd_str = ec;
    if (iters_out) *iters_out = it;
    return 0;
}

static int dlpno_cc_eval_triples(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo_can, const double *b_ov_can, const double *b_vv,
    const double *u_occ, const double *t1_lmo, const double *t2_lmo,
    const double *eps_o, const double *eps_v, double *et_out) {
    GDFT_SPAN_STAGE(sp_tri, "cc", "dlpno_triples");
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const gdft_mark tm = gdft_arena_mark();
    double *t1_c = gdft_take((size_t)ov * sizeof(double));
    double *t2_tmp = gdft_take((size_t)o2v2 * sizeof(double));
    double *t2_c = gdft_take((size_t)o2v2 * sizeof(double));
    rhf_ctx c = {
        .bl = bl, .nth = nth, .use_exact = 0, .cisd = 0,
        .o = o, .v = v, .o2 = o2, .v2 = v2, .ov = ov, .o2v2 = o2v2, .nfit = nfit,
        .b_ov = b_ov_can, .b_vv = b_vv,
        .e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double)),
        .e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double)),
        .e_vvov = NULL,
    };
    *et_out = 0.0;
    if (!t1_c || !t2_tmp || !t2_c || !c.e_ooov || !c.e_ovov) {
        gdft_arena_free(tm);
        return -1;
    }
    /* Rotate amplitudes from LMO back to canonical occupied basis: t1_c = U * t1_lmo, t2_c = U * t2_lmo * U^T. */
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v, o, 1.0, u_occ, o, t1_lmo, v, 0.0, t1_c, v);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, o * v2, o, 1.0, u_occ, o, t2_lmo, o * v2, 0.0, t2_tmp, o * v2);
    for (int64_t i = 0; i < o; i++)
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o, v2, o, 1.0, u_occ, o, t2_tmp + i * o * v2, v2, 0.0,
            t2_c + i * o * v2, v2);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo_can, o2, b_ov_can, ov, 0.0, c.e_ooov, ov);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov_can, ov, b_ov_can, ov, 0.0, c.e_ovov, ov);
    const int rc = rhf_triples_t(&c, t1_c, t2_c, eps_o, eps_v, et_out);
    gdft_arena_free(tm);
    return rc;
}

int gdft_dlpno_cc_mo(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo_can, const double *b_ov_can, const double *b_vv,
    const double *u_occ, const double *eps_o, const double *eps_v,
    int triples, const gdft_dlpno_cc_opts *opts, double *e_corr, gdft_dlpno_cc_stats *stats) {
    GDFT_SPAN_STAGE(sp_dlpno_mo, "cc", "dlpno_cc_mo");
    if (!bl || !bl->dgemm || !bl->dsyrk || !bl->dsyevd || !b_oo_can || !b_ov_can || !b_vv || !eps_o || !eps_v || !e_corr)
        return -1;
    if (o <= 0 || v <= 0 || nfit <= 0) {
        *e_corr = 0.0;
        if (stats) memset(stats, 0, sizeof(*stats));
        return 0;
    }
    const int nthr = nth > 1 ? nth : 1;
    const int pthr = (bl->set_threads || nthr <= 1 || gdft_blas_single_thr()) ? nthr : 1;
    const double t_cut_pno = (opts && opts->t_cut_pno >= 0.0) ? opts->t_cut_pno : 3.33e-7;
    const double t_cut_pairs = (opts && opts->t_cut_pairs >= 0.0) ? opts->t_cut_pairs : 1.0e-4;
    const int maxit = (opts && opts->max_iter > 0) ? opts->max_iter : CC_MAXIT;
    const double tol = (opts && opts->conv > 0.0) ? opts->conv : CC_TOL;

    const gdft_mark am = gdft_arena_mark();
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
    double *u_loc = gdft_take_zeros((size_t)o2 * sizeof(double));
    double *f_oo = gdft_take_zeros((size_t)o2 * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *tmp_oo = gdft_take((size_t)pthr * (size_t)o2 * sizeof(double));
    dlpno_cc_pair *pairs = gdft_take_zeros((size_t)o2 * sizeof(dlpno_cc_pair));
    double *q_slab = gdft_big_alloc((size_t)((o * (o + 1) / 2) * v2) * sizeof(double));
    double *t1 = gdft_take((size_t)ov * sizeof(double));
    double *t2 = gdft_take((size_t)(o2 * v2) * sizeof(double));
    if (!u_loc || !f_oo || !b_oo || !b_ov || !tmp_oo || !pairs || !q_slab || !t1 || !t2) {
        gdft_big_free(q_slab);
        gdft_arena_free(am);
        return -1;
    }
    if (u_occ)
        memcpy(u_loc, u_occ, (size_t)o2 * sizeof(double));
    else
        for (int64_t i = 0; i < o; i++) u_loc[i * o + i] = 1.0;

    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i; j < o; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                s += u_loc[k * o + i] * eps_o[k] * u_loc[k * o + j];
            f_oo[i * o + j] = f_oo[j * o + i] = s;
        }
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
    for (int64_t p = 0; p < nfit; p++) {
        double *tp = tmp_oo + (size_t)gdft_tid() * (size_t)o2;
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, o, 1.0, u_loc, o, b_oo_can + p * o2, o, 0.0, tp, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, o, 1.0, tp, o, u_loc, o, 0.0, b_oo + p * o2, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, 1.0, u_loc, o, b_ov_can + p * ov, v, 0.0, b_ov + p * ov, v);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);

    double e_weak = 0.0, e_pno = 0.0, avg_pno = 0.0, e_ccsd_str = 0.0, e_triples = 0.0;
    int64_t n_str = 0, n_weak = 0;
    int iters = 0;
    int st = dlpno_cc_build_pnos(bl, nthr, o, v, nfit, b_ov, f_oo, eps_v,
        t_cut_pno, t_cut_pairs, pairs, q_slab, &e_weak, &e_pno, &n_str, &n_weak, &avg_pno);
    if (st == 0)
        st = dlpno_cc_solve(bl, nthr, o, v, nfit, b_oo, b_ov, b_vv, f_oo, eps_v,
            pairs, q_slab, maxit, CC_DIIS, tol, t1, t2, &e_ccsd_str, &iters);
    if (st == 0 && triples && o >= 1 && v >= 1)
        st = dlpno_cc_eval_triples(bl, nthr, o, v, nfit, b_oo_can, b_ov_can, b_vv,
            u_loc, t1, t2, eps_o, eps_v, &e_triples);
    gdft_big_free(q_slab);
    gdft_arena_free(am);
    if (st != 0)
        return st;

    const double e_ccsd = e_ccsd_str + e_weak + e_pno;
    *e_corr = e_ccsd + e_triples;
    if (stats) {
        stats->e_ccsd = e_ccsd;
        stats->e_triples = e_triples;
        stats->e_corr = *e_corr;
        stats->e_weak = e_weak;
        stats->e_pno_corr = e_pno;
        stats->avg_pno = avg_pno;
        stats->n_pairs_tot = o * (o + 1) / 2;
        stats->n_pairs_str = n_str;
        stats->n_pairs_weak = n_weak;
        stats->iters = iters;
    }
    return 0;
}

int gdft_dlpno_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int triples,
    const gdft_dlpno_cc_opts *opts, double *e_corr, gdft_dlpno_cc_stats *stats) {
    GDFT_SPAN_STAGE(sp_dlpno, "cc", "dlpno_cc");
    if (!w || !job || !m || !e_corr || m->nspin != 1 || !job->bl || !job->ci || !job->ci->r)
        return -1;
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const gdft_df_store *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = m->nel[0] - core, v = nmo - m->nel[0], mo = o + v;
    if (o <= 0 || v <= 0) {
        *e_corr = 0.0;
        if (stats) memset(stats, 0, sizeof(*stats));
        return 0;
    }
    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nth);
    if (!dip)
        return -1;
    const gdft_mark am = gdft_arena_mark();
    const int64_t m2 = mo * mo, o2 = o * o, v2 = v * v, ov = o * v;
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *l_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)o2 * sizeof(double));
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!c_occ || !l_occ || !u_occ || !bpq || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(am);
        free(dip);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C_f[mu * nmo + core + i];
    int boys_it = 0;
    gdft_boys_localize(job->bl, n, o, c_occ, dip, 500, 1.0e-8, l_occ, u_occ, NULL, &boys_it);
    free(dip);
    if (gdft_df_bpq(job->bl, job, nfit, n, nmo, core, mo, dfb_cc, w->C_f, bpq) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    for (int64_t p = 0; p < nfit; p++) {
        const double *sp = bpq + p * m2;
        double *doo = b_oo + p * o2, *dov = b_ov + p * ov, *dvv = b_vv + p * v2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(doo + i * o, sp + i * mo, (size_t)o * sizeof(double));
            memcpy(dov + i * v, sp + i * mo + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(dvv + a * v, sp + (o + a) * mo + o, (size_t)v * sizeof(double));
    }
    const int rc = gdft_dlpno_cc_mo(job->bl, nth, o, v, nfit, b_oo, b_ov, b_vv, u_occ,
        w->eps + core, w->eps + core + o, triples, opts, e_corr, stats);
    gdft_arena_free(am);
    return rc;
}

int gdft_dlpno_cc_sp(const gdft_job *job, int triples, const gdft_dlpno_cc_opts *opts,
    double *e_hf, double *e_corr, gdft_dlpno_cc_stats *stats) {
    GDFT_SPAN_STAGE(sp_dlpno_sp, "cc", "dlpno_cc_sp");
    if (!job || !e_corr)
        return -1;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res sres = { 0 };
    double mark_t = 0.0;
    int rc = gdft_mol_init(&m, job);
    if (!rc)
        rc = gdft_scf_run(&w, job, &m, NULL, NULL, 0, &sres, &mark_t);
    if (!rc && !sres.scf_unconv)
        rc = gdft_dlpno_cc_run(&w, job, &m, triples, opts, e_corr, stats);
    else if (!rc)
        rc = -1;
    if (!rc && e_hf)
        *e_hf = sres.energy;
    gdft_wfn_free(&w, job);
    gdft_mol_free(&m);
    return rc;
}
