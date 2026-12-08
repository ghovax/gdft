#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int64_t tri_idx(int64_t p, int64_t q) {
    return p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
}

typedef struct {
    const gdft_blas *bl;
    int nth;
    int64_t no, nv, no2, nv2, nov, n2, om, vm;
    const double *g_oooo, *g_ooov, *g_ovov, *g_oovv, *g_vovv, *g_ejab, *g_vvvv;
    double *g_vovv_am, *g_vovv_me, *g_ovov_T, *g_oovv_mn, *g_vovv_a_e, *g_ooov_mi, *g_ovov_ia, *vm_pk;
} uhf_ctx;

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
    } else {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

static void uhf_build_views(uhf_ctx *c) {
    const int nth = c->nth;
    const int64_t no = c->no, nv = c->nv, nv2 = c->nv2, nov = c->nov, vm = c->vm;
    if (vm > 0) {
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
        for (int64_t a = 0; a < nv; a++)
            for (int64_t b = a + 1; b < nv; b++) {
                const int64_t ab = a * (nv - 1) - a * (a - 1) / 2 + (b - a - 1);
                const double *src = c->g_vvvv + (a * nv + b) * nv2;
                double *dst = c->vm_pk + ab * vm;
                int64_t ef = 0;
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t f = e + 1; f < nv; f++)
                        dst[ef++] = src[e * nv + f];
            }
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t a = 0; a < nv; a++)
        for (int64_t m = 0; m < no; m++) {
            double *dst = c->g_vovv_am + (a * no + m) * nv2;
            for (int64_t e = 0; e < nv; e++)
                for (int64_t f = 0; f < nv; f++) {
                    const double val = -c->g_vovv[(m * nv + a) * nv2 + e * nv + f];
                    dst[e * nv + f] = val;
                    c->g_vovv_a_e[(a * nv + e) * nov + m * nv + f] = val;
                }
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t m = 0; m < no; m++)
        for (int64_t e = 0; e < nv; e++)
            for (int64_t a = 0; a < nv; a++)
                for (int64_t f = 0; f < nv; f++)
                    c->g_vovv_me[(m * nv + e) * nv2 + a * nv + f] = -c->g_vovv[(m * nv + e) * nv2 + f * nv + a];
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t m = 0; m < no; m++)
        for (int64_t b = 0; b < nv; b++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t e = 0; e < nv; e++) {
                    c->g_ovov_T[(m * nv + e) * nov + j * nv + b] = -c->g_ovov[(m * nv + b) * nov + j * nv + e];
                    c->g_oovv_mn[(m * nv + e) * nov + j * nv + b] = c->g_oovv[(m * no + j) * nv2 + e * nv + b];
                    c->g_ovov_ia[(j * nv + b) * nov + m * nv + e] = c->g_ovov[(m * nv + b) * nov + j * nv + e];
                }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t m = 0; m < no; m++)
        for (int64_t i = 0; i < no; i++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t e = 0; e < nv; e++)
                    c->g_ooov_mi[(m * no + i) * nov + n0 * nv + e] = c->g_ooov[(m * no + n0) * nov + i * nv + e];
}

static void uhf_build_intermediates(const uhf_ctx *c, const double *t1, const double *t2,
    double *tau, double *taut, double *f_me, double *f_ae, double *f_mi, double *w_mnij, double *w_mbej) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t no = c->no, nv = c->nv, no2 = c->no2, nv2 = c->nv2, nov = c->nov, n2 = c->n2;

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++)
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++) {
                    const double t1_ab = t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a];
                    const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                    tau[idx] = t2[idx] + t1_ab;
                    taut[idx] = t2[idx] + 0.5 * t1_ab;
                }

    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, 1, nov, 1.0, c->g_oovv_mn, nov, t1, 1, 0.0, f_me, 1);

    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nv, nv, no, -0.5, t1, nv, f_me, nv, 0.0, f_ae, nv);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nv2, 1, nov, 1.0, c->g_vovv_a_e, nov, t1, 1, 1.0, f_ae, 1);
    {
        const gdft_mark fm = gdft_arena_mark();
        double *ta_a = gdft_take((size_t)n2 * sizeof(double));
        double *gv_e = gdft_take((size_t)n2 * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t mn = 0; mn < no2; mn++)
            for (int64_t a = 0; a < nv; a++) {
                memcpy(ta_a + (a * no2 + mn) * nv, taut + (mn * nv + a) * nv, (size_t)nv * sizeof(double));
                memcpy(gv_e + (a * no2 + mn) * nv, c->g_oovv + (mn * nv + a) * nv, (size_t)nv * sizeof(double));
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nv, nv, no2 * nv, -0.5, ta_a, no2 * nv, gv_e, no2 * nv, 1.0, f_ae, nv);
        gdft_arena_free(fm);
    }

    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, no, nv, 0.5, f_me, nv, t1, nv, 0.0, f_mi, no);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, no2, 1, nov, 1.0, c->g_ooov_mi, nov, t1, 1, 1.0, f_mi, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, no, no * nv2, 0.5, c->g_oovv, no * nv2, taut, no * nv2, 1.0, f_mi, no);

    memcpy(w_mnij, c->g_oooo, (size_t)(no2 * no2) * sizeof(double));
    {
        const gdft_mark wm = gdft_arena_mark();
        double *tmp_o4 = gdft_take((size_t)(no2 * no2) * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no2 * no, no, nv, 1.0, c->g_ooov, nv, t1, nv, 0.0, tmp_o4, no);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t m = 0; m < no; m++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t i = 0; i < no; i++)
                    for (int64_t j = 0; j < no; j++)
                        w_mnij[(m * no + n0) * no2 + i * no + j] +=
                            tmp_o4[((m * no + n0) * no + i) * no + j] - tmp_o4[((m * no + n0) * no + j) * no + i];
        gdft_arena_free(wm);
    }
    /* Factor 0.5 combines 0.25 from W_mnij and 0.25 from W_abef into one DGEMM */
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no2, no2, nv2, 0.5, c->g_oovv, nv2, tau, nv2, 1.0, w_mnij, no2);

    memcpy(w_mbej, c->g_ovov_T, (size_t)(nov * nov) * sizeof(double));
    {
        const gdft_mark wm = gdft_arena_mark();
        double *t_jn_fb = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *tv = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *to = gdft_take((size_t)(nov * nov) * sizeof(double));
        double *gv_mbe_f = gdft_take((size_t)(nov * nv2) * sizeof(double));
        double *go_mje_n = gdft_take((size_t)(no2 * nov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t n0 = 0; n0 < no; n0++)
            for (int64_t f = 0; f < nv; f++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t b = 0; b < nv; b++)
                        t_jn_fb[(n0 * nv + f) * nov + j * nv + b] =
                            0.5 * t2[(j * no + n0) * nv2 + f * nv + b] + t1[j * nv + f] * t1[n0 * nv + b];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, nov, nov, -1.0, c->g_oovv_mn, nov, t_jn_fb, nov, 1.0, w_mbej, nov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t m = 0; m < no; m++)
            for (int64_t b = 0; b < nv; b++)
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t f = 0; f < nv; f++)
                        gv_mbe_f[((m * nv + b) * nv + e) * nv + f] = c->g_vovv_me[(m * nv + b) * nv2 + f * nv + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nov * nv, no, nv, -1.0, gv_mbe_f, nv, t1, nv, 0.0, tv, no);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t m = 0; m < no; m++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t n0 = 0; n0 < no; n0++)
                        go_mje_n[((m * no + j) * nv + e) * no + n0] = c->g_ooov[(m * no + n0) * nov + j * nv + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, no2 * nv, nv, no, 1.0, go_mje_n, no, t1, nv, 0.0, to, nv);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t m = 0; m < no; m++)
            for (int64_t e = 0; e < nv; e++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t b = 0; b < nv; b++)
                        w_mbej[(m * nv + e) * nov + j * nv + b] +=
                            tv[((m * nv + b) * nv + e) * no + j] + to[((m * no + j) * nv + e) * nv + b];
        gdft_arena_free(wm);
    }
}

static void uhf_build_r1(const uhf_ctx *c, const double *t1, const double *t2,
    const double *f_me, const double *f_ae, const double *f_mi, double *t2_im_ae, double *r1) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t no = c->no, nv = c->nv, no2 = c->no2, nv2 = c->nv2, nov = c->nov, n2 = c->n2;
    memset(r1, 0, (size_t)nov * sizeof(double));
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, nv, nv, 1.0, t1, nv, f_ae, nv, 1.0, r1, nv);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, no, nv, no, -1.0, f_mi, no, t1, nv, 1.0, r1, nv);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, 1, nov, -1.0, c->g_ovov_ia, nov, t1, 1, 1.0, r1, 1);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = 0; a < nv; a++)
            for (int64_t m = 0; m < no; m++)
                for (int64_t e = 0; e < nv; e++)
                    t2_im_ae[(i * nv + a) * nov + m * nv + e] = t2[(i * no + m) * nv2 + a * nv + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, 1, nov, 1.0, t2_im_ae, nov, f_me, 1, 1.0, r1, 1);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, nv, no * nv2, 0.5, t2, no * nv2, c->g_vovv_am, no * nv2, 1.0, r1, nv);
    const gdft_mark r1m = gdft_arena_mark();
    double *t2_a = gdft_take((size_t)n2 * sizeof(double));
    double *go_i = gdft_take((size_t)(no * no2 * nv) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t mn = 0; mn < no2; mn++)
        for (int64_t a = 0; a < nv; a++)
            memcpy(t2_a + (a * no2 + mn) * nv, t2 + (mn * nv + a) * nv, (size_t)nv * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t m = 0; m < no; m++)
            for (int64_t n0 = 0; n0 < no; n0++)
                for (int64_t e = 0; e < nv; e++)
                    go_i[i * (no2 * nv) + (m * no + n0) * nv + e] = c->g_ooov[(n0 * no + m) * nov + i * nv + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, nv, no2 * nv, 0.5, go_i, no2 * nv, t2_a, no2 * nv, 1.0, r1, nv);
    gdft_arena_free(r1m);
}

static void uhf_build_r2(const uhf_ctx *c, const double *t1, const double *t2, const double *tau,
    const double *f_me, const double *f_ae, const double *f_mi, const double *w_mnij, const double *w_mbej,
    const double *t2_im_ae, double *tw_ia_jb, double *tmp_r2, double *tau_m, double *r2_m, double *r2) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t no = c->no, nv = c->nv, no2 = c->no2, nv2 = c->nv2, nov = c->nov, n2 = c->n2;
    const int64_t om = c->om, vm = c->vm;

    memcpy(r2, c->g_oovv, (size_t)n2 * sizeof(double));
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, no2, nv2, no2, 0.5, w_mnij, no2, tau, nv2, 1.0, r2, nv2);

    if (om > 0 && vm > 0) {
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = i + 1; j < no; j++) {
                const int64_t ij = i * (no - 1) - i * (i - 1) / 2 + (j - i - 1);
                const double *src = tau + (i * no + j) * nv2;
                double *dst = tau_m + ij * vm;
                int64_t ef = 0;
                for (int64_t e = 0; e < nv; e++)
                    for (int64_t f = e + 1; f < nv; f++)
                        dst[ef++] = src[e * nv + f];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, om, vm, vm, 1.0, tau_m, vm, c->vm_pk, vm, 0.0, r2_m, vm);
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = i + 1; j < no; j++) {
                const int64_t ij = i * (no - 1) - i * (i - 1) / 2 + (j - i - 1);
                const double *src = r2_m + ij * vm;
                double *rij = r2 + (i * no + j) * nv2, *rji = r2 + (j * no + i) * nv2;
                int64_t ab = 0;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = a + 1; b < nv; b++) {
                        const double val = src[ab++];
                        rij[a * nv + b] += val; rij[b * nv + a] -= val;
                        rji[a * nv + b] -= val; rji[b * nv + a] += val;
                    }
            }
    }

    {
        const gdft_mark fm = gdft_arena_mark();
        double *faep = gdft_take((size_t)nv2 * sizeof(double));
        double *fmip = gdft_take((size_t)no2 * sizeof(double));
        memcpy(faep, f_ae, (size_t)nv2 * sizeof(double));
        memcpy(fmip, f_mi, (size_t)no2 * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nv, nv, no, -0.5, t1, nv, f_me, nv, 1.0, faep, nv);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no, no, nv, 0.5, f_me, nv, t1, nv, 1.0, fmip, no);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no2 * nv, nv, nv, 1.0, t2, nv, faep, nv, 0.0, tmp_r2, nv);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                double *rij = r2 + (i * no + j) * nv2;
                const double *tij = tmp_r2 + (i * no + j) * nv2;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        rij[a * nv + b] += tij[a * nv + b] - tij[b * nv + a];
            }
        double *t2_m = gdft_take((size_t)n2 * sizeof(double));
        double *tr_m = gdft_take((size_t)n2 * sizeof(double));
        for (int64_t m = 0; m < no; m++)
            for (int64_t i = 0; i < no; i++)
                memcpy(t2_m + (m * no + i) * nv2, t2 + (i * no + m) * nv2, (size_t)nv2 * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, no, no * nv2, no, 1.0, fmip, no, t2_m, no * nv2, 0.0, tr_m, no * nv2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                double *rij = r2 + (i * no + j) * nv2;
                const double *mij = tr_m + (j * no + i) * nv2, *mji = tr_m + (i * no + j) * nv2;
                for (int64_t ab = 0; ab < nv2; ab++)
                    rij[ab] -= mij[ab] - mji[ab];
            }
        gdft_arena_free(fm);
    }

    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nov, nov, nov, 1.0, t2_im_ae, nov, w_mbej, nov, 0.0, tw_ia_jb, nov);
    {
        const gdft_mark rm = gdft_arena_mark();
        double *t1_g = gdft_take((size_t)(no2 * nov) * sizeof(double));
        double *g_e_mjb = gdft_take((size_t)(nv * no * nov) * sizeof(double));
        for (int64_t e = 0; e < nv; e++)
            for (int64_t m = 0; m < no; m++)
                for (int64_t jb = 0; jb < nov; jb++)
                    g_e_mjb[(e * no + m) * nov + jb] = c->g_ovov_T[(m * nv + e) * nov + jb];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, no, no * nov, nv, 1.0, t1, nv, g_e_mjb, no * nov, 0.0, t1_g, no * nov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        double s = tw_ia_jb[(i * nv + a) * nov + j * nv + b]
                                 - tw_ia_jb[(j * nv + a) * nov + i * nv + b]
                                 - tw_ia_jb[(i * nv + b) * nov + j * nv + a]
                                 + tw_ia_jb[(j * nv + b) * nov + i * nv + a];
                        double s2 = 0.0;
                        for (int64_t m = 0; m < no; m++)
                            s2 += t1[m * nv + a] * t1_g[(i * no + m) * nov + j * nv + b]
                                - t1[m * nv + a] * t1_g[(j * no + m) * nov + i * nv + b]
                                - t1[m * nv + b] * t1_g[(i * no + m) * nov + j * nv + a]
                                + t1[m * nv + b] * t1_g[(j * no + m) * nov + i * nv + a];
                        r2[(i * no + j) * nv2 + a * nv + b] += s - s2;
                    }
        gdft_arena_free(rm);
    }

    {
        const gdft_mark tm = gdft_arena_mark();
        double *p_ijab = gdft_take((size_t)n2 * sizeof(double));
        double *m_ijab = gdft_take((size_t)n2 * sizeof(double));
        double *tau_v = gdft_take((size_t)(no2 * nov) * sizeof(double));
        double *t1_tau = gdft_take((size_t)n2 * sizeof(double));
        double *go_m_ijb = gdft_take((size_t)(no * no2 * nv) * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, no, no * nv2, nv, 1.0, t1, nv, c->g_ejab, no * nv2, 0.0, p_ijab, no * nv2);
        for (int64_t m = 0; m < no; m++)
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t b = 0; b < nv; b++)
                        go_m_ijb[m * (no2 * nv) + (i * no + j) * nv + b] = c->g_ooov[(i * no + j) * nov + m * nv + b];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nv, no2 * nv, no, 1.0, t1, nv, go_m_ijb, no2 * nv, 0.0, m_ijab, no2 * nv);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, no2, nov, nv2, 1.0, tau, nv2, c->g_vovv, nv2, 0.0, tau_v, nov);
        {
            const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth > 1) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
            for (int64_t ij = 0; ij < no2; ij++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, no, 1.0, t1, nv, tau_v + ij * nov, nv, 0.0, t1_tau + ij * nv2, nv);
            if (bl->set_threads && nth > 1) bl->set_threads(saved_bl);
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                double *rij = r2 + (i * no + j) * nv2;
                const double *tt = t1_tau + (i * no + j) * nv2;
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++)
                        rij[a * nv + b] +=
                            (p_ijab[(i * no + j) * nv2 + a * nv + b] - p_ijab[(j * no + i) * nv2 + a * nv + b])
                            - (m_ijab[a * (no2 * nv) + (i * no + j) * nv + b] - m_ijab[b * (no2 * nv) + (i * no + j) * nv + a])
                            - 0.5 * (tt[a * nv + b] - tt[b * nv + a]);
            }
        gdft_arena_free(tm);
    }
}

static double uhf_triples_t(const uhf_ctx *c, const double *t1, const double *t2,
    const double *eps_o, const double *eps_v) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t no = c->no, nv = c->nv, no2 = no * no, no3 = no2 * no, nv2 = c->nv2, nov = no * nv;
    if (no < 3 || nv < 3) return 0.0;
    const int64_t npair = nv * (nv - 1) / 2;
    const gdft_mark tm = gdft_arena_mark();
    int64_t *pa_a = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pb_a = gdft_take((size_t)npair * sizeof(int64_t));
    double *t2_v = gdft_take((size_t)(nv * no2 * nv) * sizeof(double));
    double *t2_oo = gdft_take((size_t)(nv2 * no2) * sizeof(double));
    double *go_z = gdft_take((size_t)(nv * no3) * sizeof(double));
    double *t1_vo = gdft_take((size_t)nov * sizeof(double));
    double *g_oovv_ab = gdft_take((size_t)(nv2 * no2) * sizeof(double));
    double *ge_yz = gdft_big_alloc((size_t)(nv * nv2 * no) * sizeof(double));
    double et = 0.0;
    if (pa_a && pb_a && t2_v && t2_oo && go_z && t1_vo && g_oovv_ab && ge_yz) {
        int64_t pidx = 0;
        for (int64_t b = 1; b < nv - 1; b++)
            for (int64_t a = 0; a < b; a++) {
                pa_a[pidx] = a;
                pb_a[pidx] = b;
                pidx++;
            }
        const int64_t nactive = pidx;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t a = 0; a < nv; a++) {
            for (int64_t i = 0; i < no; i++)
                t1_vo[a * no + i] = t1[i * nv + a];
            double *ta = t2_v + a * no2 * nv;
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++)
                    memcpy(ta + (i * no + j) * nv, t2 + ((i * no + j) * nv + a) * nv, (size_t)nv * sizeof(double));
            for (int64_t b = 0; b < nv; b++) {
                double *tab = t2_oo + (a * nv + b) * no2;
                double *gab = g_oovv_ab + (a * nv + b) * no2;
                for (int64_t i = 0; i < no; i++)
                    for (int64_t m = 0; m < no; m++) {
                        tab[i * no + m] = t2[((i * no + m) * nv + a) * nv + b];
                        gab[i * no + m] = c->g_oovv[(i * no + m) * nv2 + a * nv + b];
                    }
            }
            double *ga = go_z + a * no3;
            for (int64_t m = 0; m < no; m++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t k = 0; k < no; k++)
                        ga[(m * no + j) * no + k] = c->g_ooov[(j * no + k) * nov + m * nv + a];
            double *gea = ge_yz + a * nv * nov;
            for (int64_t e = 0; e < nv; e++) {
                double *gee = gea + e * nov;
                for (int64_t ci = 0; ci < nv; ci++)
                    for (int64_t k = 0; k < no; k++)
                        gee[ci * no + k] = -c->g_vovv[(k * nv + e) * nv2 + a * nv + ci];
            }
        }

        int64_t nc_blk = 8;
        if (no3 > 0 && nc_blk * no3 > 131072) nc_blk = 131072 / no3;
        if (nc_blk < 1) nc_blk = 1;
        if (nc_blk > nv) nc_blk = nv;

        const int pthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);

#pragma omp parallel num_threads(pthr) reduction(+ : et) if (pthr > 1)
        {
            const gdft_mark lm = gdft_arena_mark();
            double *m1 = gdft_take((size_t)(no2 * nc_blk * no) * sizeof(double));
            double *m2 = gdft_take((size_t)(no2 * nc_blk * no) * sizeof(double));
            double *m3 = gdft_take((size_t)(nc_blk * no2 * no) * sizeof(double));
            double *vc_a = gdft_take((size_t)(nv * nc_blk * no) * sizeof(double));
            double *vab = gdft_take((size_t)(nv * no) * sizeof(double));
            double *t2_stk = gdft_take((size_t)(nc_blk * no2) * sizeof(double));
            double *o_a = gdft_take((size_t)(nc_blk * no3) * sizeof(double));
            double *o_b = gdft_take((size_t)(nc_blk * no3) * sizeof(double));
            double *o_c = gdft_take((size_t)no3 * sizeof(double));
            double *w3 = gdft_take((size_t)no3 * sizeof(double));

#pragma omp for schedule(dynamic, 1)
            for (int64_t p = 0; p < nactive; p++) {
                const int64_t a = pa_a[p], b = pb_a[p];
                const double eab = eps_v[a] + eps_v[b];
                const double *t2a = t2_v + a * no2 * nv;
                const double *t2b = t2_v + b * no2 * nv;
                const double *ge_b = ge_yz + b * nv * nov;
                const double *ge_a = ge_yz + a * nv * nov;
                const double *go_a = go_z + a * no3;
                const double *go_b = go_z + b * no3;
                const double *t2_ab = t2_oo + (a * nv + b) * no2;
                const double *gab = g_oovv_ab + (a * nv + b) * no2;

                for (int64_t e = 0; e < nv; e++)
                    memcpy(vab + e * no, ge_a + e * nov + b * no, (size_t)no * sizeof(double));

                for (int64_t c0 = b + 1; c0 < nv; c0 += nc_blk) {
                    const int64_t nc = (nv - c0 < nc_blk) ? (nv - c0) : nc_blk;
                    const int64_t nco = nc * no;
                    for (int64_t ci = 0; ci < nc; ci++) {
                        const double *gec = ge_yz + (c0 + ci) * nv * nov;
                        for (int64_t e = 0; e < nv; e++)
                            memcpy(vc_a + e * nco + ci * no, gec + e * nov + a * no, (size_t)no * sizeof(double));
                    }

                    /* m1: M_{a,b,c}, m2: M_{b,c,a}, m3: M_{c,a,b} */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no2, nco, nv, 1.0,
                        t2a, nv, ge_b + c0 * no, nov, 0.0, m1, nco);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no2, nco, nv, 1.0,
                        t2b, nv, vc_a, nco, 0.0, m2, nco);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nc * no2, no, nv, 1.0,
                        t2_v + c0 * no2 * nv, nv, vab, no, 0.0, m3, no);

                    for (int64_t ci = 0; ci < nc; ci++)
                        memcpy(t2_stk + ci * no2, t2_oo + (b * nv + c0 + ci) * no2, (size_t)no2 * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nc * no, no2, no, -1.0,
                        t2_stk, no, go_a, no2, 0.0, o_a, no2);
                    for (int64_t ci = 0; ci < nc; ci++)
                        memcpy(t2_stk + ci * no2, t2_oo + ((c0 + ci) * nv + a) * no2, (size_t)no2 * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nc * no, no2, no, -1.0,
                        t2_stk, no, go_b, no2, 0.0, o_b, no2);

                    for (int64_t ci = 0; ci < nc; ci++) {
                        const int64_t c_orb = c0 + ci;
                        const double eabc = eab + eps_v[c_orb];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, no2, no, -1.0,
                            t2_ab, no, go_z + c_orb * no3, no2, 0.0, o_c, no2);

                        const double *restrict oa_c = o_a + ci * no3;
                        const double *restrict ob_c = o_b + ci * no3;
                        const double *restrict m3_c = m3 + ci * no3;
                        for (int64_t ij = 0; ij < no2; ij++) {
                            const double *restrict r1 = m1 + ij * nco + ci * no;
                            const double *restrict r2 = m2 + ij * nco + ci * no;
                            const double *restrict r3 = m3_c + ij * no;
                            const double *restrict ro1 = o_c + ij * no;
                            const double *restrict ro2 = oa_c + ij * no;
                            const double *restrict ro3 = ob_c + ij * no;
                            double *restrict wd = w3 + ij * no;
#pragma omp simd
                            for (int64_t k = 0; k < no; k++)
                                wd[k] = r1[k] + r2[k] + r3[k] + ro1[k] + ro2[k] + ro3[k];
                        }

                        const double *t1a = t1_vo + a * no;
                        const double *t1b = t1_vo + b * no;
                        const double *t1c = t1_vo + c_orb * no;
                        const double *gbc = g_oovv_ab + (b * nv + c_orb) * no2;
                        const double *gca = g_oovv_ab + (c_orb * nv + a) * no2;
                        double loc_e = 0.0;
                        for (int64_t i = 0; i < no; i++) {
                            const double ei = eps_o[i] - eabc;
                            const double tia = t1a[i], tib = t1b[i], tic = t1c[i];
                            for (int64_t j = i + 1; j < no; j++) {
                                const double eij = ei + eps_o[j];
                                const double tja = t1a[j], tjb = t1b[j], tjc = t1c[j];
                                const double gbc_ij = gbc[i * no + j];
                                const double gca_ij = gca[i * no + j];
                                const double gab_ij = gab[i * no + j];
                                for (int64_t k = j + 1; k < no; k++) {
                                    const double tc = w3[(i * no + j) * no + k]
                                        + w3[(j * no + k) * no + i]
                                        + w3[(k * no + i) * no + j];
                                    const double td =
                                          tia * gbc[j * no + k] + tib * gca[j * no + k] + tic * gab[j * no + k]
                                        + tja * gbc[k * no + i] + tjb * gca[k * no + i] + tjc * gab[k * no + i]
                                        + t1a[k] * gbc_ij + t1b[k] * gca_ij + t1c[k] * gab_ij;
                                    loc_e += tc * (tc + td) / (eij + eps_o[k]);
                                }
                            }
                        }
                        et += loc_e;
                    }
                }
            }
            gdft_arena_free(lm);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    }
    gdft_big_free(ge_yz);
    gdft_arena_free(tm);
    return et;
}

static int uhf_solve(const gdft_blas *bl, int nth, int64_t no, int64_t nv,
    const double *g_oooo, const double *g_ooov, const double *g_ovov,
    const double *g_oovv, const double *g_vovv, const double *g_ejab,
    const double *g_vvvv, const double *eps_o, const double *eps_v,
    int triples, int maxit, int diis_max, double tol, double *e_corr) {
    const int n_diis = (diis_max > 0 && diis_max <= CC_DIIS_CAP) ? diis_max : (diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : CC_DIIS);
    GDFT_SPAN_FN("cc");
    const int64_t no2 = no * no, nv2 = nv * nv, nov = no * nv, n2 = no2 * nv2;
    const int64_t om = no * (no - 1) / 2, vm = nv * (nv - 1) / 2, namp = nov + n2;
    const gdft_mark am = gdft_arena_mark();

    uhf_ctx c = {
        .bl = bl, .nth = nth, .no = no, .nv = nv, .no2 = no2, .nv2 = nv2, .nov = nov, .n2 = n2, .om = om, .vm = vm,
        .g_oooo = g_oooo, .g_ooov = g_ooov, .g_ovov = g_ovov, .g_oovv = g_oovv,
        .g_vovv = g_vovv, .g_ejab = g_ejab, .g_vvvv = g_vvvv,
        .g_vovv_am = gdft_take((size_t)(nov * nv2) * sizeof(double)),
        .g_vovv_me = gdft_take((size_t)(nov * nv2) * sizeof(double)),
        .g_ovov_T = gdft_take((size_t)(nov * nov) * sizeof(double)),
        .g_oovv_mn = gdft_take((size_t)(nov * nov) * sizeof(double)),
        .g_vovv_a_e = gdft_take((size_t)(nv2 * nov) * sizeof(double)),
        .g_ooov_mi = gdft_take((size_t)(no2 * nov) * sizeof(double)),
        .g_ovov_ia = gdft_take((size_t)(nov * nov) * sizeof(double)),
        .vm_pk = vm > 0 ? gdft_big_alloc((size_t)(vm * vm) * sizeof(double)) : NULL,
    };

    double *t1 = gdft_take((size_t)nov * sizeof(double));
    double *t2 = gdft_take((size_t)n2 * sizeof(double));
    double *r1 = gdft_take((size_t)nov * sizeof(double));
    double *r2 = gdft_take((size_t)n2 * sizeof(double));
    double *tau = gdft_take((size_t)n2 * sizeof(double));
    double *taut = gdft_take((size_t)n2 * sizeof(double));
    double *f_me = gdft_take((size_t)nov * sizeof(double));
    double *f_ae = gdft_take((size_t)nv2 * sizeof(double));
    double *f_mi = gdft_take((size_t)no2 * sizeof(double));
    double *w_mnij = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *w_mbej = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *t2_im_ae = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *tw_ia_jb = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *tmp_r2 = gdft_take((size_t)n2 * sizeof(double));
    double *tmp_x = gdft_take((size_t)namp * sizeof(double));
    double *tau_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    double *r2_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
    int diis_ok = 1;
    for (int i = 0; i < n_diis; i++) {
        d_x[i] = gdft_take((size_t)namp * sizeof(double));
        d_e[i] = gdft_take((size_t)namp * sizeof(double));
        if (!d_x[i] || !d_e[i]) diis_ok = 0;
    }

    if (!t1 || !t2 || !r1 || !r2 || !tau || !taut || !f_me || !f_ae || !f_mi
        || !w_mnij || !w_mbej || !t2_im_ae || !tw_ia_jb || !tmp_r2 || !tmp_x
        || !c.g_vovv_am || !c.g_vovv_me || !c.g_ovov_T || !c.g_oovv_mn || !c.g_vovv_a_e
        || !c.g_ooov_mi || !c.g_ovov_ia || (vm > 0 && !c.vm_pk)
        || (om > 0 && vm > 0 && (!tau_m || !r2_m)) || !diis_ok) {
        gdft_big_free(c.vm_pk);
        gdft_arena_free(am);
        return -1;
    }

    uhf_build_views(&c);

    memset(t1, 0, (size_t)nov * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++) {
            const double eij = eps_o[i] + eps_o[j];
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++)
                    t2[(i * no + j) * nv2 + a * nv + b] =
                        g_oovv[(i * no + j) * nv2 + a * nv + b] / (eij - eps_v[a] - eps_v[b]);
        }

    int diis_cnt = 0;
    double prev_r = 1e9, e_cc = 0.0;
    for (int iter = 0; iter < maxit; iter++) {
        uhf_build_intermediates(&c, t1, t2, tau, taut, f_me, f_ae, f_mi, w_mnij, w_mbej);
        uhf_build_r1(&c, t1, t2, f_me, f_ae, f_mi, t2_im_ae, r1);
        uhf_build_r2(&c, t1, t2, tau, f_me, f_ae, f_mi, w_mnij, w_mbej, t2_im_ae, tw_ia_jb, tmp_r2, tau_m, r2_m, r2);

        double rmax = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                const int64_t ia = i * nv + a;
                const double t1n = r1[ia] / (eps_o[i] - eps_v[a]);
                const double dt = t1n - t1[ia];
                if (fabs(dt) > rmax) rmax = fabs(dt);
                tmp_x[ia] = dt;
                t1[ia] = t1n;
            }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++) {
                const double eij = eps_o[i] + eps_o[j];
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        const double t2n = r2[idx] / (eij - eps_v[a] - eps_v[b]);
                        const double dt = t2n - t2[idx];
                        if (fabs(dt) > rmax) rmax = fabs(dt);
                        tmp_x[nov + idx] = dt;
                        t2[idx] = t2n;
                    }
            }

        if (rmax > 5.0 * prev_r && iter > 2) diis_cnt = 0;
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
        memcpy(d_x[slot], t1, (size_t)nov * sizeof(double));
        memcpy(d_x[slot] + nov, t2, (size_t)n2 * sizeof(double));
        memcpy(d_e[slot], tmp_x, (size_t)namp * sizeof(double));
        if (diis_cnt >= 2) {
            cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
            memcpy(t1, tmp_x, (size_t)nov * sizeof(double));
            memcpy(t2, tmp_x + nov, (size_t)n2 * sizeof(double));
        }

        double en = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : en) num_threads(nth) schedule(static) if (nth > 1)
        for (int64_t i = 0; i < no; i++)
            for (int64_t j = 0; j < no; j++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t idx = (i * no + j) * nv2 + a * nv + b;
                        en += 0.25 * g_oovv[idx] * (t2[idx] + 2.0 * t1[i * nv + a] * t1[j * nv + b]);
                    }
        e_cc = en;
        if (rmax < tol) break;
    }

    if (triples && no >= 3 && nv >= 3)
        e_cc += uhf_triples_t(&c, t1, t2, eps_o, eps_v);

    *e_corr = e_cc;
    gdft_big_free(c.vm_pk);
    gdft_arena_free(am);
    return 0;
}

static int cc_uhf_assemble_and_solve(const gdft_blas *bl, int nth,
    int64_t oa, int64_t ob, int64_t va, int64_t vb,
    const double *mo_aa, const double *mo_bb, const double *mo_ab,
    const double *eps_o, const double *eps_v, int triples, int maxit, int diis_max, double tol, double *e_corr) {
    const int64_t no = oa + ob, nv = va + vb;
    const int64_t no2 = no * no, nv2 = nv * nv, nov = no * nv;
    const int64_t ma = oa + va, mb = ob + vb;
    const int64_t mpa = ma * (ma + 1) / 2, mpb = mb * (mb + 1) / 2;
    const gdft_mark am = gdft_arena_mark();

    double *g_oooo = gdft_take((size_t)(no2 * no2) * sizeof(double));
    double *g_ooov = gdft_take((size_t)(no2 * nov) * sizeof(double));
    double *g_ovov = gdft_take((size_t)(nov * nov) * sizeof(double));
    double *g_oovv = gdft_take((size_t)(no2 * nv2) * sizeof(double));
    double *g_vovv = gdft_take((size_t)(nov * nv2) * sizeof(double));
    double *g_ejab = gdft_take((size_t)(nov * nv2) * sizeof(double));
    double *g_vvvv = gdft_big_alloc((size_t)(nv2 * nv2) * sizeof(double));
    if (!g_oooo || !g_ooov || !g_ovov || !g_oovv || !g_vovv || !g_ejab || !g_vvvv) {
        gdft_big_free(g_vvvv); gdft_arena_free(am);
        return -1;
    }

    #define CHEM(sp, p, sq, q, sr, r, ss, s) ( \
        ((sp) != (sq) || (sr) != (ss)) ? 0.0 : \
        ((sp) == 0 && (sr) == 0) ? mo_aa[tri_idx(p, q) * mpa + tri_idx(r, s)] : \
        ((sp) == 1 && (sr) == 1) ? mo_bb[tri_idx(p, q) * mpb + tri_idx(r, s)] : \
        ((sp) == 0) ? mo_ab[tri_idx(p, q) * mpb + tri_idx(r, s)] : \
                      mo_ab[tri_idx(r, s) * mpb + tri_idx(p, q)] )
    #define O_SP(x) ((x) >= oa)
    #define O_IDX(x) ((x) < oa ? (x) : (x) - oa)
    #define V_SP(x) ((x) >= va)
    #define V_IDX(x) ((x) < va ? oa + (x) : ob + ((x) - va))
    #define ASYM(sp, p, sq, q, sr, r, ss, s) (CHEM(sp, p, sr, r, sq, q, ss, s) - CHEM(sp, p, ss, s, sq, q, sr, r))

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++) {
            const int si = O_SP(i), sj = O_SP(j);
            const int64_t pi = O_IDX(i), pj = O_IDX(j);
            for (int64_t k = 0; k < no; k++)
                for (int64_t l = 0; l < no; l++)
                    g_oooo[(i * no + j) * no2 + k * no + l] = ASYM(si, pi, sj, pj, O_SP(k), O_IDX(k), O_SP(l), O_IDX(l));
            for (int64_t k = 0; k < no; k++)
                for (int64_t a = 0; a < nv; a++)
                    g_ooov[(i * no + j) * nov + k * nv + a] = ASYM(si, pi, sj, pj, O_SP(k), O_IDX(k), V_SP(a), V_IDX(a));
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++)
                    g_oovv[(i * no + j) * nv2 + a * nv + b] = ASYM(si, pi, sj, pj, V_SP(a), V_IDX(a), V_SP(b), V_IDX(b));
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = 0; a < nv; a++) {
            const int si = O_SP(i), sa = V_SP(a);
            const int64_t pi = O_IDX(i), pa = V_IDX(a);
            for (int64_t j = 0; j < no; j++)
                for (int64_t b = 0; b < nv; b++)
                    g_ovov[(i * nv + a) * nov + j * nv + b] = ASYM(si, pi, sa, pa, O_SP(j), O_IDX(j), V_SP(b), V_IDX(b));
            for (int64_t b = 0; b < nv; b++)
                for (int64_t ci = 0; ci < nv; ci++) {
                    const double val = ASYM(si, pi, sa, pa, V_SP(b), V_IDX(b), V_SP(ci), V_IDX(ci));
                    g_vovv[(i * nv + a) * nv2 + b * nv + ci] = val;
                    g_ejab[(a * no + i) * nv2 + b * nv + ci] = -val;
                }
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t a = 0; a < nv; a++)
        for (int64_t b = 0; b < nv; b++) {
            const int sa = V_SP(a), sb = V_SP(b);
            const int64_t pa = V_IDX(a), pb = V_IDX(b);
            for (int64_t ci = 0; ci < nv; ci++)
                for (int64_t d = 0; d < nv; d++)
                    g_vvvv[(a * nv + b) * nv2 + ci * nv + d] = ASYM(sa, pa, sb, pb, V_SP(ci), V_IDX(ci), V_SP(d), V_IDX(d));
        }

    #undef CHEM
    #undef O_SP
    #undef O_IDX
    #undef V_SP
    #undef V_IDX
    #undef ASYM

    const int st = uhf_solve(bl, nth, no, nv, g_oooo, g_ooov, g_ovov, g_oovv, g_vovv, g_ejab,
        g_vvvv, eps_o, eps_v, triples, maxit, diis_max, tol, e_corr);
    gdft_big_free(g_vvvv);
    gdft_arena_free(am);
    return st;
}

int cc_uhf_df_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr) {
    GDFT_SPAN_FN("cc");
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const double *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t oa = mol->nel[0] - core, ob = mol->nel[1] - core;
    const int64_t va = nmo - mol->nel[0], vb = nmo - mol->nel[1];
    const int64_t ma = oa + va, mb = ob + vb;
    if (oa + ob <= 1 || va + vb <= 1) return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t mpa = ma * (ma + 1) / 2, mpb = mb * (mb + 1) / 2;
    const gdft_mark am = gdft_arena_mark();

    double *bpq_a = gdft_take((size_t)(nfit * ma * ma) * sizeof(double));
    double *bpq_b = gdft_take((size_t)(nfit * mb * mb) * sizeof(double));
    double *ba_pk = gdft_take((size_t)(nfit * mpa) * sizeof(double));
    double *bb_pk = gdft_take((size_t)(nfit * mpb) * sizeof(double));
    double *mo_aa = gdft_big_alloc((size_t)(mpa * mpa) * sizeof(double));
    double *mo_bb = gdft_big_alloc((size_t)(mpb * mpb) * sizeof(double));
    double *mo_ab = gdft_big_alloc((size_t)(mpa * mpb) * sizeof(double));
    double *eps_o = gdft_take((size_t)(oa + ob) * sizeof(double));
    double *eps_v = gdft_take((size_t)(va + vb) * sizeof(double));
    if (!bpq_a || !bpq_b || !ba_pk || !bb_pk || !mo_aa || !mo_bb || !mo_ab || !eps_o || !eps_v) {
        gdft_big_free(mo_aa); gdft_big_free(mo_bb); gdft_big_free(mo_ab); gdft_arena_free(am);
        return -1;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, ma, dfb_cc, w->C_f, bpq_a);
    gdft_df_bpq(bl, nfit, n, nmo, core, mb, dfb_cc, w->C_f + n * nmo, bpq_b);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1)
    for (int64_t P = 0; P < nfit; P++) {
        const double *sa = bpq_a + P * ma * ma;
        double *da = ba_pk + P * mpa;
        for (int64_t p = 0; p < ma; p++)
            memcpy(da + p * (p + 1) / 2, sa + p * ma, (size_t)(p + 1) * sizeof(double));
        const double *sb = bpq_b + P * mb * mb;
        double *db = bb_pk + P * mpb;
        for (int64_t p = 0; p < mb; p++)
            memcpy(db + p * (p + 1) / 2, sb + p * mb, (size_t)(p + 1) * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mpa, mpa, nfit, 1.0, ba_pk, mpa, ba_pk, mpa, 0.0, mo_aa, mpa);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mpb, mpb, nfit, 1.0, bb_pk, mpb, bb_pk, mpb, 0.0, mo_bb, mpb);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mpa, mpb, nfit, 1.0, ba_pk, mpa, bb_pk, mpb, 0.0, mo_ab, mpb);

    const double *ea = w->eps, *eb = w->eps + nmo;
    for (int64_t i = 0; i < oa; i++) eps_o[i] = ea[core + i];
    for (int64_t i = 0; i < ob; i++) eps_o[oa + i] = eb[core + i];
    for (int64_t a = 0; a < va; a++) eps_v[a] = ea[core + oa + a];
    for (int64_t a = 0; a < vb; a++) eps_v[va + a] = eb[core + ob + a];

    const int st = cc_uhf_assemble_and_solve(bl, nth, oa, ob, va, vb, mo_aa, mo_bb, mo_ab,
        eps_o, eps_v, triples, maxit, job->cc_diis_max > 0 ? job->cc_diis_max : CC_DIIS, tol, e_corr);
    gdft_big_free(mo_aa); gdft_big_free(mo_bb); gdft_big_free(mo_ab);
    gdft_arena_free(am);
    return st;
}

int cc_uhf_exact_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, np_ao = n * (n + 1) / 2;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t oa = mol->nel[0] - core, ob = mol->nel[1] - core;
    const int64_t va = nmo - mol->nel[0], vb = nmo - mol->nel[1];
    const int64_t ma = oa + va, mb = ob + vb;
    if (oa + ob <= 1 || va + vb <= 1) return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t mpa = ma * (ma + 1) / 2, mpb = mb * (mb + 1) / 2;
    const gdft_mark am = gdft_arena_mark();

    double *eri_pk = gdft_big_alloc((size_t)(np_ao * np_ao) * sizeof(double));
    double *ca = gdft_take((size_t)(n * ma) * sizeof(double));
    double *cb = gdft_take((size_t)(n * mb) * sizeof(double));
    double *mo_aa = gdft_big_alloc((size_t)(mpa * mpa) * sizeof(double));
    double *mo_bb = gdft_big_alloc((size_t)(mpb * mpb) * sizeof(double));
    double *mo_ab = gdft_big_alloc((size_t)(mpa * mpb) * sizeof(double));
    double *eps_o = gdft_take((size_t)(oa + ob) * sizeof(double));
    double *eps_v = gdft_take((size_t)(va + vb) * sizeof(double));
    if (!eri_pk || !ca || !cb || !mo_aa || !mo_bb || !mo_ab || !eps_o || !eps_v) {
        gdft_big_free(eri_pk); gdft_big_free(mo_aa); gdft_big_free(mo_bb); gdft_big_free(mo_ab);
        gdft_arena_free(am);
        return -1;
    }
    const double *Ca = w->C_f, *Cb = w->C_f + n * nmo;
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t p = 0; p < ma; p++) ca[mu * ma + p] = Ca[mu * nmo + core + p];
        for (int64_t p = 0; p < mb; p++) cb[mu * mb + p] = Cb[mu * nmo + core + p];
    }
    int st = cc_eri_build_packed(w, job, mol, eri_pk);
    if (st == 0) st = cc_eri_ao2mo_sym(bl, n, ma, eri_pk, ca, mo_aa, nth);
    if (st == 0) st = cc_eri_ao2mo_sym(bl, n, mb, eri_pk, cb, mo_bb, nth);
    if (st == 0) st = cc_eri_ao2mo_cross(bl, n, ma, mb, eri_pk, ca, cb, mo_ab, nth);
    gdft_big_free(eri_pk);

    const double *ea = w->eps, *eb = w->eps + nmo;
    for (int64_t i = 0; i < oa; i++) eps_o[i] = ea[core + i];
    for (int64_t i = 0; i < ob; i++) eps_o[oa + i] = eb[core + i];
    for (int64_t a = 0; a < va; a++) eps_v[a] = ea[core + oa + a];
    for (int64_t a = 0; a < vb; a++) eps_v[va + a] = eb[core + ob + a];

    if (st == 0)
        st = cc_uhf_assemble_and_solve(bl, nth, oa, ob, va, vb, mo_aa, mo_bb, mo_ab,
            eps_o, eps_v, triples, maxit, job->cc_diis_max > 0 ? job->cc_diis_max : CC_DIIS, tol, e_corr);
    gdft_big_free(mo_aa); gdft_big_free(mo_bb); gdft_big_free(mo_ab);
    gdft_arena_free(am);
    return st;
}
