#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../../../include/gdft/gdft_parallel.h"
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum { _UHF_VVVV_PBLK = 512, _CC_UHF_DIIS = 5, _UHF_OV_BLK = 4, _UHF_M_BLK = 4 };

static inline int64_t tri_idx(int64_t p, int64_t q) {
    return p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
}

static inline int64_t pair_lt(int64_t i, int64_t j, int64_t n) {
    return i * (n - 1) - i * (i - 1) / 2 + (j - i - 1);
}

typedef struct {
    const gdft_blas *bl;
    int nth;
    int64_t oa, ob, va, vb, oa2, ob2, va2, vb2, oam, obm, vam, vbm, nova, novb, nfit;
    const double *b_oo_a, *b_ov_a, *b_vv_a, *b_oo_b, *b_ov_b, *b_vv_b;
    const double *mo_aa, *mo_bb, *mo_ab;
    int64_t mpa, mpb;
    double *g_oooo_aa, *g_oooo_bb, *g_oooo_ab;
    double *g_ooov_aa, *g_ooov_bb, *g_ooov_ab, *g_ooov_ba;
    double *g_oovv_aa, *g_oovv_bb, *g_oovv_ab;
    double *g_ovov_aa, *g_ovov_bb, *g_ovov_ab, *g_ovov_ba;
    double *g_ovvv_aa, *g_ovvv_bb, *g_ovvv_ab, *g_ovvv_ba;
} uhf_ctx;

static void cc_dgemm_mt(const gdft_blas *bl, int nth, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) {
        if (beta == 0.0) {
            for (int64_t i = 0; i < m; i++)
                memset(c + i * ldc, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t i = 0; i < m; i++)
                for (int64_t j = 0; j < n; j++) c[i * ldc + j] *= beta;
        }
        return;
    }
    if (nth <= 1 || !gdft_blas_single_thr()) {
        bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if (m >= n && m >= (int64_t)nth * 32) {
#pragma omp parallel num_threads(nth)
        {
            const int tid = gdft_tid();
#ifdef _OPENMP
            const int nt = omp_get_num_threads();
#else
            const int nt = 1;
#endif
            const int64_t r0 = (m * tid) / nt, r1 = (m * (tid + 1)) / nt;
            if (r1 > r0) {
                const double *ap = (ta == NO_TRANS) ? (a + r0 * lda) : (a + r0);
                bl->dgemm(ROW_MAJOR, ta, tb, r1 - r0, n, k, alpha, ap, lda, b, ldb, beta, c + r0 * ldc, ldc);
            }
        }
    } else if (n >= (int64_t)nth * 32) {
#pragma omp parallel num_threads(nth)
        {
            const int tid = gdft_tid();
#ifdef _OPENMP
            const int nt = omp_get_num_threads();
#else
            const int nt = 1;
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

static int uhf_init_ints_df(uhf_ctx *c) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb;
    {
        const gdft_mark am = gdft_arena_mark();
        double *tmp_aa = gdft_take((size_t)(oa2 * oa2 + oa2 * nova + nova * nova) * sizeof(double));
        if (!tmp_aa) { gdft_arena_free(am); return -1; }
        double *c_oooo_aa = tmp_aa;
        double *c_ooov_aa = c_oooo_aa + oa2 * oa2;
        double *c_ovov_aa = c_ooov_aa + oa2 * nova;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, oa2, nf, 1.0, c->b_oo_a, oa2, c->b_oo_a, oa2, 0.0, c_oooo_aa, oa2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, nova, nf, 1.0, c->b_oo_a, oa2, c->b_ov_a, nova, 0.0, c_ooov_aa, nova);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, nova, nf, 1.0, c->b_ov_a, nova, c->b_ov_a, nova, 0.0, c_ovov_aa, nova);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < oa; j++) {
                for (int64_t k = 0; k < oa; k++)
                    for (int64_t l = 0; l < oa; l++)
                        c->g_oooo_aa[(i * oa + j) * oa2 + k * oa + l] =
                            c_oooo_aa[(i * oa + k) * oa2 + j * oa + l] - c_oooo_aa[(i * oa + l) * oa2 + j * oa + k];
                for (int64_t k = 0; k < oa; k++)
                    for (int64_t a = 0; a < va; a++)
                        c->g_ooov_aa[(i * oa + j) * nova + k * va + a] =
                            c_ooov_aa[(i * oa + k) * nova + j * va + a] - c_ooov_aa[(j * oa + k) * nova + i * va + a];
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < va; b++)
                        c->g_oovv_aa[(i * oa + j) * va2 + a * va + b] =
                            c_ovov_aa[(i * va + a) * nova + j * va + b] - c_ovov_aa[(i * va + b) * nova + j * va + a];
            }
        gdft_arena_free(am);
    }
    {
        const gdft_mark am = gdft_arena_mark();
        double *tmp_bb = gdft_take((size_t)(ob2 * ob2 + ob2 * novb + novb * novb) * sizeof(double));
        if (!tmp_bb) { gdft_arena_free(am); return -1; }
        double *c_oooo_bb = tmp_bb;
        double *c_ooov_bb = c_oooo_bb + ob2 * ob2;
        double *c_ovov_bb = c_ooov_bb + ob2 * novb;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, ob2, nf, 1.0, c->b_oo_b, ob2, c->b_oo_b, ob2, 0.0, c_oooo_bb, ob2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, novb, nf, 1.0, c->b_oo_b, ob2, c->b_ov_b, novb, 0.0, c_ooov_bb, novb);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, novb, nf, 1.0, c->b_ov_b, novb, c->b_ov_b, novb, 0.0, c_ovov_bb, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < ob; j++) {
                for (int64_t k = 0; k < ob; k++)
                    for (int64_t l = 0; l < ob; l++)
                        c->g_oooo_bb[(i * ob + j) * ob2 + k * ob + l] =
                            c_oooo_bb[(i * ob + k) * ob2 + j * ob + l] - c_oooo_bb[(i * ob + l) * ob2 + j * ob + k];
                for (int64_t k = 0; k < ob; k++)
                    for (int64_t a = 0; a < vb; a++)
                        c->g_ooov_bb[(i * ob + j) * novb + k * vb + a] =
                            c_ooov_bb[(i * ob + k) * novb + j * vb + a] - c_ooov_bb[(j * ob + k) * novb + i * vb + a];
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < vb; b++)
                        c->g_oovv_bb[(i * ob + j) * vb2 + a * vb + b] =
                            c_ovov_bb[(i * vb + a) * novb + j * vb + b] - c_ovov_bb[(i * vb + b) * novb + j * vb + a];
            }
        gdft_arena_free(am);
    }
    {
        const gdft_mark am = gdft_arena_mark();
        double *tmp_ab = gdft_take((size_t)(oa2 * ob2 + oa2 * novb + ob2 * nova + nova * novb) * sizeof(double));
        if (!tmp_ab) { gdft_arena_free(am); return -1; }
        double *c_oooo_ab = tmp_ab;
        double *c_ooov_ab = c_oooo_ab + oa2 * ob2;
        double *c_ooov_ba = c_ooov_ab + oa2 * novb;
        double *c_ovov_ab = c_ooov_ba + ob2 * nova;
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, ob2, nf, 1.0, c->b_oo_a, oa2, c->b_oo_b, ob2, 0.0, c_oooo_ab, ob2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, novb, nf, 1.0, c->b_oo_a, oa2, c->b_ov_b, novb, 0.0, c_ooov_ab, novb);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, nova, nf, 1.0, c->b_oo_b, ob2, c->b_ov_a, nova, 0.0, c_ooov_ba, nova);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, novb, nf, 1.0, c->b_ov_a, nova, c->b_ov_b, novb, 0.0, c_ovov_ab, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++) {
                for (int64_t k = 0; k < oa; k++)
                    for (int64_t l = 0; l < ob; l++)
                        c->g_oooo_ab[(i * ob + j) * (oa * ob) + k * ob + l] = c_oooo_ab[(i * oa + k) * ob2 + j * ob + l];
                for (int64_t k = 0; k < oa; k++)
                    for (int64_t b = 0; b < vb; b++)
                        c->g_ooov_ab[(i * ob + j) * (oa * vb) + k * vb + b] = c_ooov_ab[(i * oa + k) * novb + j * vb + b];
                for (int64_t k = 0; k < ob; k++)
                    for (int64_t a = 0; a < va; a++)
                        c->g_ooov_ba[(j * oa + i) * (ob * va) + k * va + a] = c_ooov_ba[(j * ob + k) * nova + i * va + a];
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++)
                        c->g_oovv_ab[(i * ob + j) * (va * vb) + a * vb + b] = c_ovov_ab[(i * va + a) * novb + j * vb + b];
            }
        gdft_arena_free(am);
    }
    return 0;
}

static void uhf_init_ints_exact(uhf_ctx *c) {
    const int nth = c->nth;
    (void)nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, mpa = c->mpa, mpb = c->mpb;
    const double *maa = c->mo_aa, *mbb = c->mo_bb, *mab = c->mo_ab;

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < oa; j++) {
            for (int64_t k = 0; k < oa; k++)
                for (int64_t l = 0; l < oa; l++)
                    c->g_oooo_aa[(i * oa + j) * oa2 + k * oa + l] =
                        maa[tri_idx(i, k) * mpa + tri_idx(j, l)] - maa[tri_idx(i, l) * mpa + tri_idx(j, k)];
            for (int64_t k = 0; k < oa; k++)
                for (int64_t a = 0; a < va; a++)
                    c->g_ooov_aa[(i * oa + j) * nova + k * va + a] =
                        maa[tri_idx(i, k) * mpa + tri_idx(j, oa + a)] - maa[tri_idx(i, oa + a) * mpa + tri_idx(j, k)];
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    c->g_oovv_aa[(i * oa + j) * va2 + a * va + b] =
                        maa[tri_idx(i, oa + a) * mpa + tri_idx(j, oa + b)] - maa[tri_idx(i, oa + b) * mpa + tri_idx(j, oa + a)];
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = 0; j < ob; j++) {
            for (int64_t k = 0; k < ob; k++)
                for (int64_t l = 0; l < ob; l++)
                    c->g_oooo_bb[(i * ob + j) * ob2 + k * ob + l] =
                        mbb[tri_idx(i, k) * mpb + tri_idx(j, l)] - mbb[tri_idx(i, l) * mpb + tri_idx(j, k)];
            for (int64_t k = 0; k < ob; k++)
                for (int64_t a = 0; a < vb; a++)
                    c->g_ooov_bb[(i * ob + j) * novb + k * vb + a] =
                        mbb[tri_idx(i, k) * mpb + tri_idx(j, ob + a)] - mbb[tri_idx(i, ob + a) * mpb + tri_idx(j, k)];
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    c->g_oovv_bb[(i * ob + j) * vb2 + a * vb + b] =
                        mbb[tri_idx(i, ob + a) * mpb + tri_idx(j, ob + b)] - mbb[tri_idx(i, ob + b) * mpb + tri_idx(j, ob + a)];
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++) {
            for (int64_t k = 0; k < oa; k++)
                for (int64_t l = 0; l < ob; l++)
                    c->g_oooo_ab[(i * ob + j) * (oa * ob) + k * ob + l] = mab[tri_idx(i, k) * mpb + tri_idx(j, l)];
            for (int64_t k = 0; k < oa; k++)
                for (int64_t b = 0; b < vb; b++)
                    c->g_ooov_ab[(i * ob + j) * (oa * vb) + k * vb + b] = mab[tri_idx(i, k) * mpb + tri_idx(j, ob + b)];
            for (int64_t k = 0; k < ob; k++)
                for (int64_t a = 0; a < va; a++)
                    c->g_ooov_ba[(j * oa + i) * (ob * va) + k * va + a] = mab[tri_idx(i, oa + a) * mpb + tri_idx(j, k)];
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    c->g_oovv_ab[(i * ob + j) * (va * vb) + a * vb + b] = mab[tri_idx(i, oa + a) * mpb + tri_idx(j, ob + b)];
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t e = 0; e < va; e++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t b = 0; b < va; b++)
                    c->g_ovov_aa[(i * va + e) * nova + j * va + b] =
                        maa[tri_idx(i, oa + e) * mpa + tri_idx(j, oa + b)] - maa[tri_idx(i, j) * mpa + tri_idx(oa + b, oa + e)];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t b = 0; b < vb; b++)
                    c->g_ovov_bb[(i * vb + e) * novb + j * vb + b] =
                        mbb[tri_idx(i, ob + e) * mpb + tri_idx(j, ob + b)] - mbb[tri_idx(i, j) * mpb + tri_idx(ob + b, ob + e)];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t b = 0; b < vb; b++)
                    c->g_ovov_ab[(i * vb + e) * (oa * vb) + j * vb + b] = -mab[tri_idx(i, j) * mpb + tri_idx(ob + b, ob + e)];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t e = 0; e < va; e++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t b = 0; b < va; b++)
                    c->g_ovov_ba[(i * va + e) * (ob * va) + j * va + b] = -mab[tri_idx(oa + b, oa + e) * mpb + tri_idx(i, j)];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t a = 0; a < va; a++) {
            const int64_t t_ma = tri_idx(m, oa + a);
            for (int64_t e = 0; e < va; e++) {
                const int64_t t_me = tri_idx(m, oa + e);
                const double *rm = maa + t_me * mpa;
                for (int64_t f = 0; f < va; f++)
                    c->g_ovvv_aa[(m * va + a) * va2 + e * va + f] =
                        rm[tri_idx(oa + a, oa + f)] - maa[tri_idx(m, oa + f) * mpa + tri_idx(oa + a, oa + e)];
            }
            const double *rab = mab + t_ma * mpb;
            for (int64_t b = 0; b < vb; b++)
                for (int64_t f = 0; f < vb; f++)
                    c->g_ovvv_ab[(m * va + a) * vb2 + b * vb + f] = rab[tri_idx(ob + b, ob + f)];
        }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t a = 0; a < vb; a++) {
            const int64_t t_ma = tri_idx(m, ob + a);
            for (int64_t e = 0; e < vb; e++) {
                const int64_t t_me = tri_idx(m, ob + e);
                const double *rm = mbb + t_me * mpb;
                for (int64_t f = 0; f < vb; f++)
                    c->g_ovvv_bb[(m * vb + a) * vb2 + e * vb + f] =
                        rm[tri_idx(ob + a, ob + f)] - mbb[tri_idx(m, ob + f) * mpb + tri_idx(ob + a, ob + e)];
            }
            for (int64_t b = 0; b < va; b++)
                for (int64_t f = 0; f < va; f++)
                    c->g_ovvv_ba[(m * vb + a) * va2 + b * va + f] = mab[tri_idx(oa + b, oa + f) * mpb + t_ma];
        }
}

static void uhf_build_tau(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    double *tau_aa, double *tau_bb, double *tau_ab, double *taut_aa, double *taut_bb, double *taut_ab) {
    const int nth = c->nth;
    (void)nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, va2 = c->va2, vb2 = c->vb2;
    if (tau_aa || taut_aa) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < va; b++) {
                        const double s = t1a[i * va + a] * t1a[j * va + b] - t1a[i * va + b] * t1a[j * va + a];
                        const int64_t idx = (i * oa + j) * va2 + a * va + b;
                        if (tau_aa) tau_aa[idx] = t2aa[idx] + s;
                        if (taut_aa) taut_aa[idx] = t2aa[idx] + 0.5 * s;
                    }
    }
    if (tau_bb || taut_bb) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const double s = t1b[i * vb + a] * t1b[j * vb + b] - t1b[i * vb + b] * t1b[j * vb + a];
                        const int64_t idx = (i * ob + j) * vb2 + a * vb + b;
                        if (tau_bb) tau_bb[idx] = t2bb[idx] + s;
                        if (taut_bb) taut_bb[idx] = t2bb[idx] + 0.5 * s;
                    }
    }
    if (tau_ab || taut_ab) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const double s = t1a[i * va + a] * t1b[j * vb + b];
                        const int64_t idx = (i * ob + j) * (va * vb) + a * vb + b;
                        if (tau_ab) tau_ab[idx] = t2ab[idx] + s;
                        if (taut_ab) taut_ab[idx] = t2ab[idx] + 0.5 * s;
                    }
    }
}

static int uhf_df_bvv_t1(const gdft_blas *bl, int nth, int64_t nf, int64_t o, int64_t v,
    const double *b_vv, const double *t1, double *out) {
    if (nf <= 0 || o <= 0 || v <= 0) return 0;
    const gdft_mark tm = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(nf * v * o) * sizeof(double));
    if (!tmp) { gdft_arena_free(tm); return -1; }
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf * v, o, v, 1.0, b_vv, v, t1, v, 0.0, tmp, o);
    const int64_t ov = o * v;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t p = 0; p < nf; p++) {
        const double *src = tmp + p * ov;
        double *dst = out + p * ov;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) dst[i * v + a] = src[a * o + i];
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_f_ae_t2_acc(const gdft_blas *bl, int nth, int64_t nmn, int64_t v1, int64_t v2,
    double alpha, const double *taut, const double *govv, double *f_ae) {
    if (nmn <= 0 || v1 <= 0 || v2 <= 0) return 0;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const gdft_mark tm = gdft_arena_mark();
    const int64_t v1_2 = v1 * v1, v12 = v1 * v2;
    double *acc = gdft_take_zeros((size_t)pthr * (size_t)v1_2 * sizeof(double));
    if (!acc) {
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        gdft_arena_free(tm);
        return -1;
    }
#pragma omp parallel num_threads(pthr)
    {
        double *loc = acc + (size_t)gdft_tid() * (size_t)v1_2;
#pragma omp for schedule(static)
        for (int64_t mn = 0; mn < nmn; mn++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v1, v1, v2, alpha,
                taut + mn * v12, v2, govv + mn * v12, v2, 1.0, loc, v1);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    for (int t = 0; t < pthr; t++) {
        const double *loc = acc + (size_t)t * (size_t)v1_2;
        for (int64_t k = 0; k < v1_2; k++) f_ae[k] += loc[k];
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_f_mi_ab_acc(const gdft_blas *bl, int nth, int64_t oa, int64_t ob, int64_t vab,
    const double *govv_ab, const double *taut_ab, double *f_mi_b) {
    if (oa <= 0 || ob <= 0 || vab <= 0) return 0;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const gdft_mark tm = gdft_arena_mark();
    const int64_t ob2 = ob * ob;
    double *acc = gdft_take_zeros((size_t)pthr * (size_t)ob2 * sizeof(double));
    if (!acc) {
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        gdft_arena_free(tm);
        return -1;
    }
#pragma omp parallel num_threads(pthr)
    {
        double *loc = acc + (size_t)gdft_tid() * (size_t)ob2;
#pragma omp for schedule(static)
        for (int64_t n0 = 0; n0 < oa; n0++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, 1.0,
                govv_ab + n0 * ob * vab, vab, taut_ab + n0 * ob * vab, vab, 1.0, loc, ob);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    for (int t = 0; t < pthr; t++) {
        const double *loc = acc + (size_t)t * (size_t)ob2;
        for (int64_t k = 0; k < ob2; k++) f_mi_b[k] += loc[k];
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_r1_ooov_acc(const gdft_blas *bl, int nth, int64_t nmn, int64_t o_out, int64_t v_out,
    int64_t v_in, double alpha, const double *gooov, const double *t2, double *r1) {
    if (nmn <= 0 || o_out <= 0 || v_out <= 0 || v_in <= 0) return 0;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const gdft_mark tm = gdft_arena_mark();
    const int64_t nov = o_out * v_out, g_str = o_out * v_in, t_str = v_out * v_in;
    double *acc = gdft_take_zeros((size_t)pthr * (size_t)nov * sizeof(double));
    if (!acc) {
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        gdft_arena_free(tm);
        return -1;
    }
#pragma omp parallel num_threads(pthr)
    {
        double *loc = acc + (size_t)gdft_tid() * (size_t)nov;
#pragma omp for schedule(static)
        for (int64_t mn = 0; mn < nmn; mn++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o_out, v_out, v_in, alpha,
                gooov + mn * g_str, v_in, t2 + mn * t_str, v_in, 1.0, loc, v_out);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    for (int t = 0; t < pthr; t++) {
        const double *loc = acc + (size_t)t * (size_t)nov;
        for (int64_t k = 0; k < nov; k++) r1[k] += loc[k];
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_r1_ooov_ba_acc(const gdft_blas *bl, int nth, int64_t oa, int64_t ob, int64_t va,
    int64_t vb, const double *gooov_ba, const double *t2ab, double *r1b) {
    if (oa <= 0 || ob <= 0 || va <= 0 || vb <= 0) return 0;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const gdft_mark tm = gdft_arena_mark();
    const int64_t novb = ob * vb, obva = ob * va, vab = va * vb, oab = oa * ob;
    double *acc = gdft_take_zeros((size_t)pthr * (size_t)novb * sizeof(double));
    if (!acc) {
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        gdft_arena_free(tm);
        return -1;
    }
#pragma omp parallel num_threads(pthr)
    {
        double *loc = acc + (size_t)gdft_tid() * (size_t)novb;
#pragma omp for schedule(static)
        for (int64_t mn = 0; mn < oab; mn++) {
            const int64_t m = mn / oa, n0 = mn % oa;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ob, vb, va, -1.0,
                gooov_ba + mn * obva, va, t2ab + (n0 * ob + m) * vab, vb, 1.0, loc, vb);
        }
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    for (int t = 0; t < pthr; t++) {
        const double *loc = acc + (size_t)t * (size_t)novb;
        for (int64_t k = 0; k < novb; k++) r1b[k] += loc[k];
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_r1_ovvv_df(const uhf_ctx *c, const double *t2aa, const double *t2bb,
    const double *t2ab, double *r1a, double *r1b) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2, nova = c->nova, novb = c->novb, vab = va * vb;
    const gdft_mark tm = gdft_arena_mark();
    const int64_t bmax = _UHF_OV_BLK * (va > vb ? va : vb);
    const int64_t novm = nova > novb ? nova : novb;
    double *xblk = gdft_take((size_t)(nf * bmax) * sizeof(double));
    double *t2_s = gdft_take((size_t)(bmax * novm) * sizeof(double));
    double *t2_x = gdft_take((size_t)(bmax * novm) * sizeof(double));
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    double *r_loc = gdft_take((size_t)pthr * (size_t)bmax * sizeof(double));
    if (!xblk || !t2_s || !t2_x || !r_loc) { gdft_arena_free(tm); return -1; }
    for (int64_t i0 = 0; i0 < oa; i0 += _UHF_OV_BLK) {
        const int64_t ti = (i0 + _UHF_OV_BLK <= oa) ? _UHF_OV_BLK : (oa - i0);
        const int64_t tva = ti * va;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t di = 0; di < ti; di++)
            for (int64_t e = 0; e < va; e++) {
                const int64_t i = i0 + di;
                for (int64_t m = 0; m < oa; m++)
                    memcpy(t2_s + (di * va + e) * nova + m * va, t2aa + ((i * oa + m) * va + e) * va, (size_t)va * sizeof(double));
                for (int64_t m = 0; m < ob; m++)
                    memcpy(t2_x + (di * va + e) * novb + m * vb, t2ab + ((i * ob + m) * va + e) * vb, (size_t)vb * sizeof(double));
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf, tva, nova, 1.0, c->b_ov_a, nova, t2_s, nova, 0.0, xblk, tva);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf, tva, novb, 1.0, c->b_ov_b, novb, t2_x, novb, 1.0, xblk, tva);
        memset(r_loc, 0, (size_t)pthr * (size_t)tva * sizeof(double));
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            double *la = r_loc + (size_t)gdft_tid() * (size_t)tva;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nf; p++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ti, va, va, 1.0, xblk + p * tva, va, c->b_vv_a + p * va2, va, 1.0, la, va);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        for (int t = 0; t < pthr; t++) {
            const double *la = r_loc + (size_t)t * (size_t)tva;
            for (int64_t k = 0; k < tva; k++) r1a[i0 * va + k] += la[k];
        }
    }
    for (int64_t i0 = 0; i0 < ob; i0 += _UHF_OV_BLK) {
        const int64_t ti = (i0 + _UHF_OV_BLK <= ob) ? _UHF_OV_BLK : (ob - i0);
        const int64_t tvb = ti * vb;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t di = 0; di < ti; di++)
            for (int64_t e = 0; e < vb; e++) {
                const int64_t i = i0 + di;
                for (int64_t m = 0; m < ob; m++)
                    memcpy(t2_s + (di * vb + e) * novb + m * vb, t2bb + ((i * ob + m) * vb + e) * vb, (size_t)vb * sizeof(double));
                for (int64_t m = 0; m < oa; m++)
                    for (int64_t f = 0; f < va; f++)
                        t2_x[(di * vb + e) * nova + m * va + f] = t2ab[(m * ob + i) * vab + f * vb + e];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf, tvb, novb, 1.0, c->b_ov_b, novb, t2_s, novb, 0.0, xblk, tvb);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf, tvb, nova, 1.0, c->b_ov_a, nova, t2_x, nova, 1.0, xblk, tvb);
        memset(r_loc, 0, (size_t)pthr * (size_t)tvb * sizeof(double));
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            double *lb = r_loc + (size_t)gdft_tid() * (size_t)tvb;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nf; p++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ti, vb, vb, 1.0, xblk + p * tvb, vb, c->b_vv_b + p * vb2, vb, 1.0, lb, vb);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        for (int t = 0; t < pthr; t++) {
            const double *lb = r_loc + (size_t)t * (size_t)tvb;
            for (int64_t k = 0; k < tvb; k++) r1b[i0 * vb + k] += lb[k];
        }
    }
    gdft_arena_free(tm);
    return 0;
}

static int uhf_build_f_inter(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *taut_aa, const double *taut_bb, const double *taut_ab,
    double *f_me_a, double *f_me_b, double *f_ae_a, double *f_ae_b, double *f_mi_a, double *f_mi_b) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, nf = c->nfit;
    const gdft_mark fm = gdft_arena_mark();

    /* F_me */
    memset(f_me_a, 0, (size_t)nova * sizeof(double));
    memset(f_me_b, 0, (size_t)novb * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t e = 0; e < va; e++) {
            double s = 0.0;
            for (int64_t n0 = 0; n0 < oa; n0++) {
                const double *g = c->g_oovv_aa + (m * oa + n0) * va2 + e * va;
                const double *t = t1a + n0 * va;
                for (int64_t f = 0; f < va; f++) s += g[f] * t[f];
            }
            for (int64_t n0 = 0; n0 < ob; n0++) {
                const double *g = c->g_oovv_ab + (m * ob + n0) * (va * vb) + e * vb;
                const double *t = t1b + n0 * vb;
                for (int64_t f = 0; f < vb; f++) s += g[f] * t[f];
            }
            f_me_a[m * va + e] = s;
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t e = 0; e < vb; e++) {
            double s = 0.0;
            for (int64_t n0 = 0; n0 < ob; n0++) {
                const double *g = c->g_oovv_bb + (m * ob + n0) * vb2 + e * vb;
                const double *t = t1b + n0 * vb;
                for (int64_t f = 0; f < vb; f++) s += g[f] * t[f];
            }
            for (int64_t n0 = 0; n0 < oa; n0++) {
                const double *g = c->g_oovv_ab + (n0 * ob + m) * (va * vb);
                const double *t = t1a + n0 * va;
                for (int64_t f = 0; f < va; f++) s += g[f * vb + e] * t[f];
            }
            f_me_b[m * vb + e] = s;
        }

    /* F_ae */
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va, va, oa, -0.5, t1a, va, f_me_a, va, 0.0, f_ae_a, va);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, vb, ob, -0.5, t1b, vb, f_me_b, vb, 0.0, f_ae_b, vb);
    if (nf > 0) {
        double *vt = gdft_take((size_t)nf * sizeof(double));
        double *xa = gdft_take((size_t)(nf * nova) * sizeof(double));
        double *xb = gdft_take((size_t)(nf * novb) * sizeof(double));
        if (!vt || !xa || !xb) { gdft_arena_free(fm); return -1; }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, 1, nova, 1.0, c->b_ov_a, nova, t1a, 1, 0.0, vt, 1);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, 1, novb, 1.0, c->b_ov_b, novb, t1b, 1, 1.0, vt, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va2, 1, nf, 1.0, c->b_vv_a, va2, vt, 1, 1.0, f_ae_a, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb2, 1, nf, 1.0, c->b_vv_b, vb2, vt, 1, 1.0, f_ae_b, 1);
        if (uhf_df_bvv_t1(bl, nth, nf, oa, va, c->b_vv_a, t1a, xa) != 0
            || uhf_df_bvv_t1(bl, nth, nf, ob, vb, c->b_vv_b, t1b, xb) != 0) {
            gdft_arena_free(fm); return -1;
        }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va, va, nf * oa, -1.0, xa, va, c->b_ov_a, va, 1.0, f_ae_a, va);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, vb, nf * ob, -1.0, xb, vb, c->b_ov_b, vb, 1.0, f_ae_b, vb);
    } else {
        double *ov_ae = gdft_take((size_t)(va2 * nova) * sizeof(double));
        double *ov_be = gdft_take((size_t)(vb2 * novb) * sizeof(double));
        if (!ov_ae || !ov_be) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < va; a++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t m = 0; m < oa; m++)
                    for (int64_t f = 0; f < va; f++)
                        ov_ae[(a * va + e) * nova + m * va + f] = -c->g_ovvv_aa[(m * va + a) * va2 + e * va + f];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, va2, 1, nova, 1.0, ov_ae, nova, t1a, 1, 1.0, f_ae_a, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va2, 1, novb, 1.0, c->g_ovvv_ba, va2, t1b, 1, 1.0, f_ae_a, 1);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < vb; a++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t m = 0; m < ob; m++)
                    for (int64_t f = 0; f < vb; f++)
                        ov_be[(a * vb + e) * novb + m * vb + f] = -c->g_ovvv_bb[(m * vb + a) * vb2 + e * vb + f];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, vb2, 1, novb, 1.0, ov_be, novb, t1b, 1, 1.0, f_ae_b, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb2, 1, nova, 1.0, c->g_ovvv_ab, vb2, t1a, 1, 1.0, f_ae_b, 1);
    }

    /* F_ae -= 0.5 * taut_aa * g_oovv_aa + taut_ab * g_oovv_ab */
    {
        const int64_t oab = oa * ob;
        if (uhf_f_ae_t2_acc(bl, nth, oa2, va, va, -0.5, taut_aa, c->g_oovv_aa, f_ae_a) != 0
            || uhf_f_ae_t2_acc(bl, nth, ob2, vb, vb, -0.5, taut_bb, c->g_oovv_bb, f_ae_b) != 0
            || uhf_f_ae_t2_acc(bl, nth, oab, va, vb, -1.0, taut_ab, c->g_oovv_ab, f_ae_a) != 0) {
            gdft_arena_free(fm);
            return -1;
        }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, vb, oab * va, -1.0, taut_ab, vb, c->g_oovv_ab, vb, 1.0, f_ae_b, vb);
    }

    /* F_mi */
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, oa, va, 0.5, f_me_a, va, t1a, va, 0.0, f_mi_a, oa);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, ob, vb, 0.5, f_me_b, vb, t1b, vb, 0.0, f_mi_b, ob);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t i = 0; i < oa; i++) {
            double s = 0.0;
            for (int64_t n0 = 0; n0 < oa; n0++) {
                const double *g = c->g_ooov_aa + (m * oa + n0) * nova + i * va;
                const double *t = t1a + n0 * va;
                for (int64_t e = 0; e < va; e++) s += g[e] * t[e];
            }
            for (int64_t n0 = 0; n0 < ob; n0++) {
                const double *g = c->g_ooov_ab + (m * ob + n0) * (oa * vb) + i * vb;
                const double *t = t1b + n0 * vb;
                for (int64_t e = 0; e < vb; e++) s += g[e] * t[e];
            }
            f_mi_a[m * oa + i] += s;
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t i = 0; i < ob; i++) {
            double s = 0.0;
            for (int64_t n0 = 0; n0 < ob; n0++) {
                const double *g = c->g_ooov_bb + (m * ob + n0) * novb + i * vb;
                const double *t = t1b + n0 * vb;
                for (int64_t e = 0; e < vb; e++) s += g[e] * t[e];
            }
            for (int64_t n0 = 0; n0 < oa; n0++) {
                const double *g = c->g_ooov_ba + (m * oa + n0) * (ob * va) + i * va;
                const double *t = t1a + n0 * va;
                for (int64_t e = 0; e < va; e++) s += g[e] * t[e];
            }
            f_mi_b[m * ob + i] += s;
        }
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, oa, oa * va2, 0.5, c->g_oovv_aa, oa * va2, taut_aa, oa * va2, 1.0, f_mi_a, oa);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, ob, ob * vb2, 0.5, c->g_oovv_bb, ob * vb2, taut_bb, ob * vb2, 1.0, f_mi_b, ob);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, oa, ob * va * vb, 1.0, c->g_oovv_ab, ob * va * vb, taut_ab, ob * va * vb, 1.0, f_mi_a, oa);
    if (uhf_f_mi_ab_acc(bl, nth, oa, ob, va * vb, c->g_oovv_ab, taut_ab, f_mi_b) != 0) {
        gdft_arena_free(fm);
        return -1;
    }
    gdft_arena_free(fm);
    return 0;
}

static int uhf_build_w_mnij(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *tau_aa, const double *tau_bb, const double *tau_ab,
    double *w_aa, double *w_bb, double *w_ab, double *q_aa, double *q_bb) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2, oab = oa * ob;
    const gdft_mark wm = gdft_arena_mark();

    memcpy(w_aa, c->g_oooo_aa, (size_t)(oa2 * oa2) * sizeof(double));
    memcpy(w_bb, c->g_oooo_bb, (size_t)(ob2 * ob2) * sizeof(double));
    memcpy(w_ab, c->g_oooo_ab, (size_t)(oab * oab) * sizeof(double));

    double *ta = gdft_take((size_t)(oa2 * oa2) * sizeof(double));
    double *tb = gdft_take((size_t)(ob2 * ob2) * sizeof(double));
    double *tab1 = gdft_take((size_t)(oab * oab) * sizeof(double));
    double *tab2 = gdft_take((size_t)(oab * oab) * sizeof(double));
    if (!ta || !tb || !tab1 || !tab2) { gdft_arena_free(wm); return -1; }

    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa2 * oa, oa, va, 1.0, c->g_ooov_aa, va, t1a, va, 0.0, ta, oa);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t n0 = 0; n0 < oa; n0++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < oa; j++)
                    w_aa[(m * oa + n0) * oa2 + i * oa + j] +=
                        ta[((m * oa + n0) * oa + i) * oa + j] - ta[((m * oa + n0) * oa + j) * oa + i];
    if (q_aa) {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa2, oa2, va2, 0.5, c->g_oovv_aa, va2, tau_aa, va2, 0.0, q_aa, oa2);
        for (int64_t k = 0; k < oa2 * oa2; k++) w_aa[k] += q_aa[k];
    } else {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa2, oa2, va2, 0.5, c->g_oovv_aa, va2, tau_aa, va2, 1.0, w_aa, oa2);
    }

    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob2 * ob, ob, vb, 1.0, c->g_ooov_bb, vb, t1b, vb, 0.0, tb, ob);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t n0 = 0; n0 < ob; n0++)
            for (int64_t i = 0; i < ob; i++)
                for (int64_t j = 0; j < ob; j++)
                    w_bb[(m * ob + n0) * ob2 + i * ob + j] +=
                        tb[((m * ob + n0) * ob + i) * ob + j] - tb[((m * ob + n0) * ob + j) * ob + i];
    if (q_bb) {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob2, ob2, vb2, 0.5, c->g_oovv_bb, vb2, tau_bb, vb2, 0.0, q_bb, ob2);
        for (int64_t k = 0; k < ob2 * ob2; k++) w_bb[k] += q_bb[k];
    } else {
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob2, ob2, vb2, 0.5, c->g_oovv_bb, vb2, tau_bb, vb2, 1.0, w_bb, ob2);
    }

    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab * oa, ob, vb, 1.0, c->g_ooov_ab, vb, t1b, vb, 0.0, tab1, ob);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab * ob, oa, va, 1.0, c->g_ooov_ba, va, t1a, va, 0.0, tab2, oa);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t n0 = 0; n0 < ob; n0++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < ob; j++)
                    w_ab[(m * ob + n0) * oab + i * ob + j] +=
                        tab1[((m * ob + n0) * oa + i) * ob + j] + tab2[((n0 * oa + m) * ob + j) * oa + i];
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab, oab, va * vb, 1.0, c->g_oovv_ab, va * vb, tau_ab, va * vb, 1.0, w_ab, oab);
    gdft_arena_free(wm);
    return 0;
}

static int uhf_build_r1(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    const double *f_me_a, const double *f_me_b, const double *f_ae_a, const double *f_ae_b,
    const double *f_mi_a, const double *f_mi_b, double *r1a, double *r1b) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, oab = oa * ob, vab = va * vb;
    const gdft_mark rm = gdft_arena_mark();

    memset(r1a, 0, (size_t)nova * sizeof(double));
    memset(r1b, 0, (size_t)novb * sizeof(double));
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, va, va, 1.0, t1a, va, f_ae_a, va, 1.0, r1a, va);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa, va, oa, -1.0, f_mi_a, oa, t1a, va, 1.0, r1a, va);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, vb, vb, 1.0, t1b, vb, f_ae_b, vb, 1.0, r1b, vb);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob, vb, ob, -1.0, f_mi_b, ob, t1b, vb, 1.0, r1b, vb);

    /* +sum_{me} (-<ma||ie>) t1[m,e] + sum_{ME} (ia|ME) t1[M,E] */
    if (nf > 0) {
        const gdft_mark om = gdft_arena_mark();
        double *vt = gdft_take((size_t)nf * sizeof(double));
        double *zt = gdft_take((size_t)(nf * (nova > novb ? nova : novb)) * sizeof(double));
        if (!vt || !zt) { gdft_arena_free(rm); return -1; }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, 1, nova, 1.0, c->b_ov_a, nova, t1a, 1, 0.0, vt, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, 1, nf, 1.0, c->b_ov_a, nova, vt, 1, 1.0, r1a, 1);
        if (uhf_df_bvv_t1(bl, nth, nf, oa, va, c->b_vv_a, t1a, zt) != 0) { gdft_arena_free(rm); return -1; }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa, va, nf * oa, -1.0, c->b_oo_a, oa, zt, va, 1.0, r1a, va);
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, 1, novb, 1.0, c->b_ov_b, novb, t1b, 1, 0.0, vt, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, 1, nf, 1.0, c->b_ov_b, novb, vt, 1, 1.0, r1b, 1);
        if (uhf_df_bvv_t1(bl, nth, nf, ob, vb, c->b_vv_b, t1b, zt) != 0) { gdft_arena_free(rm); return -1; }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob, vb, nf * ob, -1.0, c->b_oo_b, ob, zt, vb, 1.0, r1b, vb);
        gdft_arena_free(om);
    } else {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, 1, nova, 1.0, c->g_ovov_aa, nova, t1a, 1, 1.0, r1a, 1);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, 1, novb, 1.0, c->g_ovov_bb, novb, t1b, 1, 1.0, r1b, 1);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t a = 0; a < va; a++) {
            double s = 0.0;
            for (int64_t m = 0; m < ob; m++) {
                const double *g = c->g_oovv_ab + (i * ob + m) * vab + a * vb;
                const double *t = t1b + m * vb;
                const double *t2 = t2ab + (i * ob + m) * vab + a * vb;
                const double *fm = f_me_b + m * vb;
                for (int64_t e = 0; e < vb; e++) s += g[e] * t[e] + t2[e] * fm[e];
            }
            for (int64_t m = 0; m < oa; m++) {
                const double *t2 = t2aa + (i * oa + m) * va2 + a * va;
                const double *fm = f_me_a + m * va;
                for (int64_t e = 0; e < va; e++) s += t2[e] * fm[e];
            }
            r1a[i * va + a] += s;
        }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t a = 0; a < vb; a++) {
            double s = 0.0;
            for (int64_t m = 0; m < oa; m++) {
                const double *g = c->g_oovv_ab + (m * ob + i) * vab;
                const double *t = t1a + m * va;
                const double *t2 = t2ab + (m * ob + i) * vab;
                const double *fm = f_me_a + m * va;
                for (int64_t e = 0; e < va; e++) s += g[e * vb + a] * t[e] + t2[e * vb + a] * fm[e];
            }
            for (int64_t m = 0; m < ob; m++) {
                const double *t2 = t2bb + (i * ob + m) * vb2 + a * vb;
                const double *fm = f_me_b + m * vb;
                for (int64_t e = 0; e < vb; e++) s += t2[e] * fm[e];
            }
            r1b[i * vb + a] += s;
        }

    /* +ovvv * t2 */
    if (nf > 0) {
        if (uhf_r1_ovvv_df(c, t2aa, t2bb, t2ab, r1a, r1b) != 0) { gdft_arena_free(rm); return -1; }
    } else {
        double *va_am = gdft_take((size_t)(va * oa * va2) * sizeof(double));
        double *vb_am = gdft_take((size_t)(vb * ob * vb2) * sizeof(double));
        double *vba_am = gdft_take((size_t)(va * ob * vab) * sizeof(double));
        double *vab_am = gdft_take((size_t)(vb * oa * vab) * sizeof(double));
        double *t2ab_b = gdft_take((size_t)(ob * oa * vab) * sizeof(double));
        if (!va_am || !vb_am || !vba_am || !vab_am || !t2ab_b) { gdft_arena_free(rm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < oa; m++) {
                const double *src = c->g_ovvv_aa + (m * va + a) * va2;
                double *dst = va_am + (a * oa + m) * va2;
                for (int64_t ef = 0; ef < va2; ef++) dst[ef] = -src[ef];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, va, oa * va2, 0.5, t2aa, oa * va2, va_am, oa * va2, 1.0, r1a, va);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < vb; a++)
            for (int64_t m = 0; m < ob; m++) {
                const double *src = c->g_ovvv_bb + (m * vb + a) * vb2;
                double *dst = vb_am + (a * ob + m) * vb2;
                for (int64_t ef = 0; ef < vb2; ef++) dst[ef] = -src[ef];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, vb, ob * vb2, 0.5, t2bb, ob * vb2, vb_am, ob * vb2, 1.0, r1b, vb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < ob; m++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < vb; f++)
                        vba_am[((a * ob + m) * va + e) * vb + f] = c->g_ovvv_ba[(m * vb + f) * va2 + a * va + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, va, ob * vab, 1.0, t2ab, ob * vab, vba_am, ob * vab, 1.0, r1a, va);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t a = 0; a < vb; a++)
            for (int64_t m = 0; m < oa; m++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < vb; f++)
                        vab_am[((a * oa + m) * va + e) * vb + f] = c->g_ovvv_ab[(m * va + e) * vb2 + a * vb + f];
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t m = 0; m < oa; m++)
                memcpy(t2ab_b + (i * oa + m) * vab, t2ab + (m * ob + i) * vab, (size_t)vab * sizeof(double));
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, vb, oa * vab, 1.0, t2ab_b, oa * vab, vab_am, oa * vab, 1.0, r1b, vb);
    }

    /* -ooov * t2 */
    if (uhf_r1_ooov_acc(bl, nth, oa2, oa, va, va, -0.5, c->g_ooov_aa, t2aa, r1a) != 0
        || uhf_r1_ooov_acc(bl, nth, ob2, ob, vb, vb, -0.5, c->g_ooov_bb, t2bb, r1b) != 0
        || uhf_r1_ooov_acc(bl, nth, oab, oa, va, vb, -1.0, c->g_ooov_ab, t2ab, r1a) != 0
        || uhf_r1_ooov_ba_acc(bl, nth, oa, ob, va, vb, c->g_ooov_ba, t2ab, r1b) != 0) {
        gdft_arena_free(rm);
        return -1;
    }
    gdft_arena_free(rm);
    return 0;
}

static int uhf_vvvv_same(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nf,
    const double *b_vv, const double *mo_ss, int64_t mp, const double *t1, const double *t2,
    const double *q_mnij, double *r2) {
    GDFT_SPAN_FN("cc");
    const int64_t om = o * (o - 1) / 2, vm = v * (v - 1) / 2, v2 = v * v;
    if (om <= 0 || vm <= 0) return 0;
    const gdft_mark pm = gdft_arena_mark();
    const int64_t pblk = (v > _UHF_VVVV_PBLK) ? v : _UHF_VVVV_PBLK;
    double *tau_m = gdft_take((size_t)(om * vm) * sizeof(double));
    double *r2_m = gdft_take((size_t)(om * vm) * sizeof(double));
    double *vm_row = gdft_take((size_t)(pblk * vm) * sizeof(double));
    double *rm_col = gdft_take((size_t)(om * pblk) * sizeof(double));
    double *va_buf = (nf > 0) ? gdft_take((size_t)(pblk * v2) * sizeof(double)) : NULL;
    int64_t *p_meta = gdft_take((size_t)(2 * pblk) * sizeof(int64_t));
    if (!tau_m || !r2_m || !vm_row || !rm_col || (nf > 0 && !va_buf) || !p_meta) {
        gdft_arena_free(pm);
        return -1;
    }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i + 1; j < o; j++) {
            const int64_t ij = pair_lt(i, j, o);
            const double *src = t2 + (i * o + j) * v2;
            const double *t1i = t1 + i * v, *t1j = t1 + j * v;
            double *dst = tau_m + ij * vm;
            int64_t ef = 0;
            for (int64_t e = 0; e < v; e++) {
                const double tie = t1i[e], tje = t1j[e];
                for (int64_t f = e + 1; f < v; f++)
                    dst[ef++] = src[e * v + f] + tie * t1j[f] - tje * t1i[f];
            }
        }
    int64_t *p_ai = p_meta, *p_br = p_meta + pblk;
    int64_t a0 = 0;
    while (a0 < v - 1) {
        const int64_t nb = v - a0;
        int64_t na = pblk / nb;
        if (na > 12 && nb > 16) na = 12;
        if (na < 1) na = 1;
        if (a0 + na > v - 1) na = (v - 1) - a0;
        const int64_t ab0 = a0 * (v - 1) - a0 * (a0 - 1) / 2;
        int64_t nm = 0;
        for (int64_t ai = 0; ai < na; ai++) {
            const int64_t aa = a0 + ai;
            for (int64_t b = aa + 1; b < v; b++) {
                p_ai[nm] = ai;
                p_br[nm] = b - a0;
                nm++;
            }
        }
        if (nf > 0) {
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nb * v, na * v, nf, 1.0,
                b_vv + a0 * v, v2, b_vv + a0 * v, v2, 0.0, va_buf, na * v);
            const int64_t ld = na * v;
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t k = 0; k < nm; k++) {
                const double *restrict vmat = va_buf + (p_br[k] * v) * ld + p_ai[k] * v;
                double *restrict dst = vm_row + k * vm;
                for (int64_t e0 = 0; e0 < v; e0 += 8) {
                    const int64_t e1 = (e0 + 8 < v) ? (e0 + 8) : v;
                    for (int64_t e = e0; e < e1; e++) {
                        const int64_t ef0 = e * (v - 1) - e * (e - 1) / 2;
                        const double *restrict row_e = vmat + e * ld;
                        for (int64_t f = e + 1; f < e1; f++)
                            dst[ef0 + (f - e - 1)] = vmat[f * ld + e] - row_e[f];
                    }
                    for (int64_t f0 = e1; f0 < v; f0 += 8) {
                        const int64_t f1 = (f0 + 8 < v) ? (f0 + 8) : v;
                        double tr[8][8];
                        for (int64_t f = f0; f < f1; f++) {
                            const double *restrict row_f = vmat + f * ld + e0;
                            for (int64_t de = 0; de < e1 - e0; de++)
                                tr[de][f - f0] = row_f[de];
                        }
                        for (int64_t e = e0; e < e1; e++) {
                            const int64_t ef0 = e * (v - 1) - e * (e - 1) / 2 + (f0 - e - 1);
                            const double *restrict row_e = vmat + e * ld + f0;
                            const double *restrict tr_e = tr[e - e0];
                            double *restrict dm_e = dst + ef0;
#pragma omp simd
                            for (int64_t df = 0; df < f1 - f0; df++)
                                dm_e[df] = tr_e[df] - row_e[df];
                        }
                    }
                }
            }
        } else {
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t k = 0; k < nm; k++) {
                const int64_t aa = o + a0 + p_ai[k], bb = o + a0 + p_br[k];
                double *dst = vm_row + k * vm;
                int64_t ef = 0;
                for (int64_t e = 0; e < v; e++) {
                    const int64_t t_ae = tri_idx(aa, o + e), t_be = tri_idx(bb, o + e);
                    const double *r_ae = mo_ss + t_ae * mp, *r_be = mo_ss + t_be * mp;
                    for (int64_t f = e + 1; f < v; f++)
                        dst[ef++] = r_ae[tri_idx(bb, o + f)] - r_be[tri_idx(aa, o + f)];
                }
            }
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, om, nm, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm_col, nm);
        for (int64_t ij = 0; ij < om; ij++)
            memcpy(r2_m + ij * vm + ab0, rm_col + ij * nm, (size_t)nm * sizeof(double));
        a0 += na;
    }
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i + 1; j < o; j++) {
            const double *src = r2_m + pair_lt(i, j, o) * vm;
            double *rij = r2 + (i * o + j) * v2, *rji = r2 + (j * o + i) * v2;
            int64_t ab = 0;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = a + 1; b < v; b++) {
                    const double val = src[ab++];
                    rij[a * v + b] += val; rij[b * v + a] -= val;
                    rji[a * v + b] -= val; rji[b * v + a] += val;
                }
        }
    if (q_mnij && o > 1) {
        const int64_t o2 = o * o;
        double *qt = gdft_take((size_t)(o * v) * sizeof(double));
        double *dd = gdft_take((size_t)v2 * sizeof(double));
        if (!qt || !dd) { gdft_arena_free(pm); return -1; }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i + 1; j < o; j++) {
                double *rij = r2 + (i * o + j) * v2;
                double *rji = r2 + (j * o + i) * v2;
                for (int64_t m = 0; m < o; m++) {
                    double *qm = qt + m * v;
                    memset(qm, 0, (size_t)v * sizeof(double));
                    for (int64_t n0 = 0; n0 < o; n0++) {
                        const double qval = q_mnij[(m * o + n0) * o2 + i * o + j];
                        const double *tn = t1 + n0 * v;
                        for (int64_t b = 0; b < v; b++) qm[b] += qval * tn[b];
                    }
                }
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, -1.0, t1, v, qt, v, 0.0, dd, v);
                for (int64_t ab = 0; ab < v2; ab++) {
                    rij[ab] += dd[ab];
                    rji[ab] -= dd[ab];
                }
            }
    }
    gdft_arena_free(pm);
    return 0;
}

static int uhf_vvvv_ab(const uhf_ctx *c, const double *b_vv_a_eff,
    const double *t1a, const double *t1b, const double *t2ab, double *r2_ab) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oab = oa * ob, vab = va * vb, va2 = c->va2, vb2 = c->vb2;
    if (oab <= 0 || vab <= 0) return 0;
    const int64_t vbp = vb * (vb + 1) / 2;
    const gdft_mark pm = gdft_arena_mark();
    int64_t na_blk = (vb > 0) ? (512 / vb) : 1;
    if (na_blk < 4) na_blk = 4;
    if (na_blk > va) na_blk = va;
    const int64_t pblk = na_blk * vb;
    double *tau_ab = gdft_take((size_t)(oab * vab) * sizeof(double));
    double *v_pack = gdft_take((size_t)(pblk * vab) * sizeof(double));
    double *r_col = gdft_take((size_t)(oab * pblk) * sizeof(double));
    double *b_tri_b = (nf > 0) ? gdft_take((size_t)(nf * vbp) * sizeof(double)) : NULL;
    double *v_raw = (nf > 0) ? gdft_take((size_t)(vbp * na_blk * va) * sizeof(double)) : NULL;
    if (!tau_ab || !v_pack || !r_col || (nf > 0 && (!b_tri_b || !v_raw))) { gdft_arena_free(pm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++) {
            const double *s = t2ab + (i * ob + j) * vab;
            double *d = tau_ab + (i * ob + j) * vab;
            const double *ta_i = t1a + i * va, *tb_j = t1b + j * vb;
            for (int64_t a = 0; a < va; a++) {
                const double tia = ta_i[a];
                for (int64_t b = 0; b < vb; b++) d[a * vb + b] = s[a * vb + b] + tia * tb_j[b];
            }
        }
    if (nf > 0) {
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t q = 0; q < nf; q++) {
            const double *restrict src = c->b_vv_b + q * vb2;
            double *restrict dst = b_tri_b + q * vbp;
            int64_t idx = 0;
            for (int64_t b = 0; b < vb; b++) {
                memcpy(dst + idx, src + b * vb + b, (size_t)(vb - b) * sizeof(double));
                idx += (vb - b);
            }
        }
    }
    for (int64_t a0 = 0; a0 < va; a0 += na_blk) {
        const int64_t na = (a0 + na_blk <= va) ? na_blk : (va - a0);
        const int64_t nab = na * vb;
        if (nf > 0) {
            const int64_t ld = na * va;
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vbp, ld, nf, 1.0,
                b_tri_b, vbp, b_vv_a_eff + a0 * va, va2, 0.0, v_raw, ld);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t ai = 0; ai < na; ai++)
                for (int64_t b = 0; b < vb; b++) {
                    double *restrict dst = v_pack + (ai * vb + b) * vab;
                    const int64_t row_b = b * vb - b * (b - 1) / 2;
                    for (int64_t e0 = 0; e0 < va; e0 += 8) {
                        const int64_t ne = (e0 + 8 <= va) ? 8 : (va - e0);
                        for (int64_t f0 = 0; f0 < vb; f0 += 8) {
                            const int64_t nf8 = (f0 + 8 <= vb) ? 8 : (vb - f0);
                            double tr[8][8];
                            for (int64_t df = 0; df < nf8; df++) {
                                const int64_t f = f0 + df;
                                const int64_t bf = (f < b) ? (f * vb - f * (f - 1) / 2 + (b - f)) : (row_b + (f - b));
                                const double *restrict s = v_raw + bf * ld + ai * va + e0;
                                for (int64_t de = 0; de < ne; de++) tr[de][df] = s[de];
                            }
                            for (int64_t de = 0; de < ne; de++)
                                memcpy(dst + (e0 + de) * vb + f0, tr[de], (size_t)nf8 * sizeof(double));
                        }
                    }
                }
        } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t ai = 0; ai < na; ai++)
                for (int64_t b = 0; b < vb; b++) {
                    const int64_t aa = oa + a0 + ai, bb = ob + b;
                    double *restrict dst = v_pack + (ai * vb + b) * vab;
                    for (int64_t e = 0; e < va; e++) {
                        const double *restrict row = c->mo_ab + tri_idx(aa, oa + e) * c->mpb;
                        double *restrict de = dst + e * vb;
                        for (int64_t f = 0; f < vb; f++) de[f] = row[tri_idx(bb, ob + f)];
                    }
                }
        }
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab, nab, vab, 1.0, tau_ab, vab, v_pack, vab, 0.0, r_col, nab);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oab; ij++) {
            double *restrict dst = r2_ab + ij * vab + a0 * vb;
            const double *restrict src = r_col + ij * nab;
            for (int64_t k = 0; k < nab; k++) dst[k] += src[k];
        }
    }
    gdft_arena_free(pm);
    return 0;
}

static void uhf_ring_t1_fold(const gdft_blas *bl, int nth, int64_t o1, int64_t v_l, int64_t v_r, int64_t o2, int64_t nr,
    const double *t1_l, const double *t1_r, const double *gscr, double *tscr, double *tw) {
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o1, o2 * nr, v_l, 1.0, t1_l, v_l, gscr, o2 * nr, 0.0, tscr, o2 * nr);
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
    for (int64_t i = 0; i < o1; i++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v_r, nr, o2, -1.0, t1_r, v_r, tscr + i * o2 * nr, nr, 1.0, tw + i * v_r * nr, nr);
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
}

typedef struct {
    double *za, *zb, *ya, *yb;
    double *x_b_taba, *x_a_tabb, *x_b_tb, *x_a_ta;
} uhf_w_df_aux;

static void uhf_w_add_ooov(const gdft_blas *bl, int nth, int64_t o1, int64_t o2, int64_t v1, int64_t v2,
    int64_t o3, double alpha, const double *g_ooov_tr, const double *t1, double *w_out) {
    const gdft_mark tm = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(o1 * o2 * v1 * v2) * sizeof(double));
    if (!tmp) { gdft_arena_free(tm); return; }
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, o1 * o2 * v1, v2, o3, alpha, g_ooov_tr, o3, t1, v2, 0.0, tmp, v2);
    const int64_t n2 = o2 * v2;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < o1; m++)
        for (int64_t e = 0; e < v1; e++)
            for (int64_t j = 0; j < o2; j++)
                for (int64_t b = 0; b < v2; b++)
                    w_out[(m * v1 + e) * n2 + j * v2 + b] += tmp[((m * o2 + j) * v1 + e) * v2 + b];
    gdft_arena_free(tm);
}

static int uhf_w_df_prep(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    double *tbuf, uhf_w_df_aux *aux) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2, nova = c->nova, novb = c->novb, vab = va * vb;
    aux->za = gdft_take((size_t)(nf * nova) * sizeof(double));
    aux->zb = gdft_take((size_t)(nf * novb) * sizeof(double));
    aux->ya = gdft_take((size_t)(nf * oa * oa) * sizeof(double));
    aux->yb = gdft_take((size_t)(nf * ob * ob) * sizeof(double));
    aux->x_b_taba = gdft_take((size_t)(nf * nova) * sizeof(double));
    aux->x_a_tabb = gdft_take((size_t)(nf * novb) * sizeof(double));
    aux->x_b_tb = gdft_take((size_t)(nf * novb) * sizeof(double));
    aux->x_a_ta = gdft_take((size_t)(nf * nova) * sizeof(double));
    if (!aux->za || !aux->zb || !aux->ya || !aux->yb
        || !aux->x_b_taba || !aux->x_a_tabb || !aux->x_b_tb || !aux->x_a_ta) return -1;
    if (uhf_df_bvv_t1(bl, nth, nf, oa, va, c->b_vv_a, t1a, aux->za) != 0
        || uhf_df_bvv_t1(bl, nth, nf, ob, vb, c->b_vv_b, t1b, aux->zb) != 0) return -1;
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf * oa, oa, va, 1.0, c->b_ov_a, va, t1a, va, 0.0, aux->ya, oa);
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf * ob, ob, vb, 1.0, c->b_ov_b, vb, t1b, vb, 0.0, aux->yb, ob);

    /* x_b_taba = B_ov_b * (0.5 * t2ab^T) [nf x nova], x_a_tabb = B_ov_a * (0.5 * t2ab) [nf x novb] */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t e = 0; e < va; e++)
            for (int64_t n0 = 0; n0 < ob; n0++)
                for (int64_t f = 0; f < vb; f++)
                    tbuf[(m * va + e) * novb + n0 * vb + f] = 0.5 * t2ab[(m * ob + n0) * vab + e * vb + f];
    cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nf, nova, novb, 1.0, c->b_ov_b, novb, tbuf, novb, 0.0, aux->x_b_taba, nova);
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, novb, nova, 1.0, c->b_ov_a, nova, tbuf, novb, 0.0, aux->x_a_tabb, novb);

    /* x_a_ta = B_ov_a * ta [nf x nova] */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t e = 0; e < va; e++)
            for (int64_t n0 = 0; n0 < oa; n0++)
                for (int64_t f = 0; f < va; f++)
                    tbuf[(n0 * va + f) * nova + m * va + e] =
                        0.5 * t2aa[(m * oa + n0) * va2 + f * va + e] + t1a[m * va + f] * t1a[n0 * va + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, nova, nova, 1.0, c->b_ov_a, nova, tbuf, nova, 0.0, aux->x_a_ta, nova);

    /* x_b_tb = B_ov_b * tb [nf x novb] */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t n0 = 0; n0 < ob; n0++)
                for (int64_t f = 0; f < vb; f++)
                    tbuf[(n0 * vb + f) * novb + m * vb + e] =
                        0.5 * t2bb[(m * ob + n0) * vb2 + f * vb + e] + t1b[m * vb + f] * t1b[n0 * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nf, novb, novb, 1.0, c->b_ov_b, novb, tbuf, novb, 0.0, aux->x_b_tb, novb);
    return 0;
}

static int uhf_w_sector_aa(const uhf_ctx *c, const uhf_w_df_aux *aux,
    const double *t1a, const double *t2aa, const double *t2ab,
    double *w_blk, double *tbuf, double *tw, double *tscr, double *r2aa, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, va2 = c->va2, nova = c->nova, novb = c->novb, vab = va * vb;
    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, nova, nf, 1.0, c->b_ov_a, nova, c->b_ov_a, nova, 0.0, w_blk, nova);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, va2, nf, -1.0, c->b_oo_a, oa2, c->b_vv_a, va2, 0.0, tbuf, va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * nova + j * va + b] += tbuf[(m * oa + j) * va2 + b * va + e];
    } else {
        memcpy(w_blk, c->g_ovov_aa, (size_t)(nova * nova) * sizeof(double));
    }
    /* Fold g_ovov_aa * t1a * t1a into tw (saved for r2aa) while w_blk == g_ovov_aa */
    memset(tw, 0, (size_t)(nova * nova) * sizeof(double));
    for (int64_t e = 0; e < va; e++)
        for (int64_t m = 0; m < oa; m++)
            memcpy(tbuf + (e * oa + m) * nova, w_blk + (m * va + e) * nova, (size_t)nova * sizeof(double));
    uhf_ring_t1_fold(bl, nth, oa, va, va, oa, nova, t1a, t1a, tbuf, tscr, tw);

    /* Finish building w_aaaa in w_blk */
    if (nf > 0) {
        const gdft_mark fm = gdft_arena_mark();
        double *zsum = gdft_take((size_t)(nf * nova) * sizeof(double));
        if (!zsum) { gdft_arena_free(fm); return -1; }
        for (int64_t k = 0; k < nf * nova; k++) zsum[k] = aux->za[k] + aux->x_b_taba[k];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, nova, nf, 1.0, c->b_ov_a, nova, zsum, nova, 1.0, w_blk, nova);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, va2, nf, -1.0, aux->ya, oa2, c->b_vv_a, va2, 0.0, tbuf, va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * nova + j * va + b] += tbuf[(m * oa + j) * va2 + b * va + e];
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g_ab = gdft_take((size_t)(nova * novb) * sizeof(double));
        double *tab_a = gdft_take((size_t)(novb * nova) * sizeof(double));
        if (!g_ab || !tab_a) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++) {
                        g_ab[(m * va + e) * novb + n0 * vb + f] = c->g_oovv_ab[(m * ob + n0) * vab + e * vb + f];
                        tab_a[(n0 * vb + f) * nova + m * va + e] = 0.5 * t2ab[(m * ob + n0) * vab + e * vb + f];
                    }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, nova, novb, 1.0, g_ab, novb, tab_a, nova, 1.0, w_blk, nova);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nova * va, oa, va, 1.0, c->g_ovvv_aa, va, t1a, va, 0.0, tbuf, oa);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * nova + j * va + b] += tbuf[((m * va + b) * va + e) * oa + j];
    }
    /* -g_oovv_aa * ta */
    {
        const gdft_mark fm = gdft_arena_mark();
        double *g_aa = gdft_take((size_t)(nova * nova) * sizeof(double));
        if (!g_aa) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    for (int64_t f = 0; f < va; f++) {
                        g_aa[(m * va + e) * nova + n0 * va + f] = c->g_oovv_aa[(m * oa + n0) * va2 + e * va + f];
                        tbuf[(n0 * va + f) * nova + m * va + e] =
                            0.5 * t2aa[(m * oa + n0) * va2 + f * va + e] + t1a[m * va + f] * t1a[n0 * va + e];
                    }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, nova, nova, -1.0, g_aa, nova, tbuf, nova, 1.0, w_blk, nova);
        gdft_arena_free(fm);
    }
    /* -g_ooov_aa * t1a */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    tbuf[((m * oa + j) * va + e) * oa + n0] = c->g_ooov_aa[(m * oa + n0) * nova + j * va + e];
    uhf_w_add_ooov(bl, nth, oa, oa, va, va, oa, 1.0, tbuf, t1a, w_blk);

    /* Contract w_aaaa into r2aa (tw already holds ring_t1_fold!) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < oa; m++)
                for (int64_t e = 0; e < va; e++)
                    tbuf[(i * va + a) * nova + m * va + e] = t2aa[(i * oa + m) * va2 + a * va + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, nova, nova, 1.0, tbuf, nova, w_blk, nova, 1.0, tw, nova);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    r2aa[(i * oa + j) * va2 + a * va + b] +=
                        tw[(i * va + a) * nova + j * va + b] - tw[(j * va + a) * nova + i * va + b]
                        - tw[(i * va + b) * nova + j * va + a] + tw[(j * va + b) * nova + i * va + a];

    /* Contract w_aaaa into r2ab (tw_bbaa second term: t2ab^T * w_aaaa) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t a = 0; a < va; a++)
                    tbuf[(m * vb + e) * nova + i * va + a] = t2ab[(i * ob + m) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, nova, nova, 1.0, tbuf, nova, w_blk, nova, 0.0, tw, nova);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] += tw[(j * vb + b) * nova + i * va + a];
    return 0;
}

static int uhf_w_sector_bb(const uhf_ctx *c, const uhf_w_df_aux *aux,
    const double *t1b, const double *t2bb, const double *t2ab,
    double *w_blk, double *tbuf, double *tw, double *tscr, double *r2bb, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t ob2 = c->ob2, vb2 = c->vb2, nova = c->nova, novb = c->novb, vab = va * vb;
    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, novb, nf, 1.0, c->b_ov_b, novb, c->b_ov_b, novb, 0.0, w_blk, novb);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, vb2, nf, -1.0, c->b_oo_b, ob2, c->b_vv_b, vb2, 0.0, tbuf, vb2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * novb + j * vb + b] += tbuf[(m * ob + j) * vb2 + b * vb + e];
    } else {
        memcpy(w_blk, c->g_ovov_bb, (size_t)(novb * novb) * sizeof(double));
    }
    memset(tw, 0, (size_t)(novb * novb) * sizeof(double));
    for (int64_t e = 0; e < vb; e++)
        for (int64_t m = 0; m < ob; m++)
            memcpy(tbuf + (e * ob + m) * novb, w_blk + (m * vb + e) * novb, (size_t)novb * sizeof(double));
    uhf_ring_t1_fold(bl, nth, ob, vb, vb, ob, novb, t1b, t1b, tbuf, tscr, tw);

    if (nf > 0) {
        const gdft_mark fm = gdft_arena_mark();
        double *zsum = gdft_take((size_t)(nf * novb) * sizeof(double));
        if (!zsum) { gdft_arena_free(fm); return -1; }
        for (int64_t k = 0; k < nf * novb; k++) zsum[k] = aux->zb[k] + aux->x_a_tabb[k];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, novb, nf, 1.0, c->b_ov_b, novb, zsum, novb, 1.0, w_blk, novb);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, vb2, nf, -1.0, aux->yb, ob2, c->b_vv_b, vb2, 0.0, tbuf, vb2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * novb + j * vb + b] += tbuf[(m * ob + j) * vb2 + b * vb + e];
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g_ab = gdft_take((size_t)(nova * novb) * sizeof(double));
        double *tab_b = gdft_take((size_t)(nova * novb) * sizeof(double));
        if (!g_ab || !tab_b) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++) {
                        g_ab[(m * va + e) * novb + n0 * vb + f] = c->g_oovv_ab[(m * ob + n0) * vab + e * vb + f];
                        tab_b[(m * va + e) * novb + n0 * vb + f] = 0.5 * t2ab[(m * ob + n0) * vab + e * vb + f];
                    }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, novb, nova, 1.0, g_ab, novb, tab_b, novb, 1.0, w_blk, novb);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, novb * vb, ob, vb, 1.0, c->g_ovvv_bb, vb, t1b, vb, 0.0, tbuf, ob);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * novb + j * vb + b] += tbuf[((m * vb + b) * vb + e) * ob + j];
    }
    {
        const gdft_mark fm = gdft_arena_mark();
        double *g_bb = gdft_take((size_t)(novb * novb) * sizeof(double));
        if (!g_bb) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++) {
                        g_bb[(m * vb + e) * novb + n0 * vb + f] = c->g_oovv_bb[(m * ob + n0) * vb2 + e * vb + f];
                        tbuf[(n0 * vb + f) * novb + m * vb + e] =
                            0.5 * t2bb[(m * ob + n0) * vb2 + f * vb + e] + t1b[m * vb + f] * t1b[n0 * vb + e];
                    }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, novb, novb, -1.0, g_bb, novb, tbuf, novb, 1.0, w_blk, novb);
        gdft_arena_free(fm);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    tbuf[((m * ob + j) * vb + e) * ob + n0] = c->g_ooov_bb[(m * ob + n0) * novb + j * vb + e];
    uhf_w_add_ooov(bl, nth, ob, ob, vb, vb, ob, 1.0, tbuf, t1b, w_blk);

    /* Contract w_bbbb into r2bb */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t a = 0; a < vb; a++)
            for (int64_t m = 0; m < ob; m++)
                for (int64_t e = 0; e < vb; e++)
                    tbuf[(i * vb + a) * novb + m * vb + e] = t2bb[(i * ob + m) * vb2 + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, novb, novb, 1.0, tbuf, novb, w_blk, novb, 1.0, tw, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2bb[(i * ob + j) * vb2 + a * vb + b] +=
                        tw[(i * vb + a) * novb + j * vb + b] - tw[(j * vb + a) * novb + i * vb + b]
                        - tw[(i * vb + b) * novb + j * vb + a] + tw[(j * vb + b) * novb + i * vb + a];

    /* Contract w_bbbb into r2ab (tw_aabb second term: t2ab * w_bbbb) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < ob; m++)
                for (int64_t e = 0; e < vb; e++)
                    tbuf[(i * va + a) * novb + m * vb + e] = t2ab[(i * ob + m) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, novb, novb, 1.0, tbuf, novb, w_blk, novb, 0.0, tw, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] += tw[(i * va + a) * novb + j * vb + b];
    return 0;
}

static int uhf_w_sector_aabb(const uhf_ctx *c, const uhf_w_df_aux *aux,
    const double *t1a, const double *t1b, const double *t2aa, const double *t2bb, const double *t2ab,
    double *w_blk, double *tbuf, double *tw, double *tscr, double *r2bb, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2, nova = c->nova, novb = c->novb, vab = va * vb, obva = ob * va;
    if (nf > 0) {
        const gdft_mark fm = gdft_arena_mark();
        double *zsum = gdft_take((size_t)(nf * novb) * sizeof(double));
        if (!zsum) { gdft_arena_free(fm); return -1; }
        for (int64_t k = 0; k < nf * novb; k++) zsum[k] = c->b_ov_b[k] + aux->zb[k] - aux->x_b_tb[k];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, novb, nf, 1.0, c->b_ov_a, nova, zsum, novb, 0.0, w_blk, novb);
        gdft_arena_free(fm);
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g_ab = gdft_take((size_t)(nova * novb) * sizeof(double));
        double *tb = gdft_take((size_t)(novb * novb) * sizeof(double));
        if (!g_ab || !tb) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++) {
                        const double v = c->g_oovv_ab[(m * ob + j) * vab + e * vb + b];
                        w_blk[(m * va + e) * novb + j * vb + b] = v;
                        g_ab[(m * va + e) * novb + j * vb + b] = v;
                    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++)
                        tb[(n0 * vb + f) * novb + m * vb + e] =
                            0.5 * t2bb[(m * ob + n0) * vb2 + f * vb + e] + t1b[m * vb + f] * t1b[n0 * vb + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, novb, novb, -1.0, g_ab, novb, tb, novb, 1.0, w_blk, novb);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, nova * vb, ob, vb, 1.0, c->g_ovvv_ab, vb, t1b, vb, 0.0, tbuf, ob);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * va + e) * novb + j * vb + b] += tbuf[((m * va + e) * vb + b) * ob + j];
    }
    /* +g_aa * tab_b */
    {
        const gdft_mark fm = gdft_arena_mark();
        double *g_aa = gdft_take((size_t)(nova * nova) * sizeof(double));
        if (!g_aa) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    for (int64_t f = 0; f < va; f++)
                        g_aa[(m * va + e) * nova + n0 * va + f] = c->g_oovv_aa[(m * oa + n0) * va2 + e * va + f];
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++)
                        tbuf[(m * va + e) * novb + n0 * vb + f] = 0.5 * t2ab[(m * ob + n0) * vab + e * vb + f];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, novb, nova, 1.0, g_aa, nova, tbuf, novb, 1.0, w_blk, novb);
        gdft_arena_free(fm);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    tbuf[((m * ob + j) * va + e) * ob + n0] = c->g_ooov_ba[(n0 * oa + m) * obva + j * va + e];
    uhf_w_add_ooov(bl, nth, oa, ob, va, vb, ob, -1.0, tbuf, t1b, w_blk);

    /* Contract w_aabb into r2bb (t2ab^T * w_aabb) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t a = 0; a < va; a++)
                    tbuf[(m * vb + e) * nova + i * va + a] = t2ab[(i * ob + m) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, novb, nova, 1.0, tbuf, nova, w_blk, novb, 0.0, tw, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2bb[(i * ob + j) * vb2 + a * vb + b] +=
                        tw[(i * vb + a) * novb + j * vb + b] - tw[(j * vb + a) * novb + i * vb + b]
                        - tw[(i * vb + b) * novb + j * vb + a] + tw[(j * vb + b) * novb + i * vb + a];

    /* Contract w_aabb into r2ab (t2aa * w_aabb + ring_t1_fold(g_oovv_ab)) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < oa; m++)
                for (int64_t e = 0; e < va; e++)
                    tbuf[(i * va + a) * nova + m * va + e] = t2aa[(i * oa + m) * va2 + a * va + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, novb, nova, 1.0, tbuf, nova, w_blk, novb, 0.0, tw, novb);
    for (int64_t e = 0; e < va; e++)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t b = 0; b < vb; b++)
                    tbuf[(e * oa + m) * novb + j * vb + b] = c->g_oovv_ab[(m * ob + j) * vab + e * vb + b];
    uhf_ring_t1_fold(bl, nth, oa, va, va, oa, novb, t1a, t1a, tbuf, tscr, tw);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] += tw[(i * va + a) * novb + j * vb + b];
    return 0;
}

static int uhf_w_sector_bbaa(const uhf_ctx *c, const uhf_w_df_aux *aux,
    const double *t1a, const double *t1b, const double *t2aa, const double *t2bb, const double *t2ab,
    double *w_blk, double *tbuf, double *tw, double *tscr, double *r2aa, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2, nova = c->nova, novb = c->novb, vab = va * vb, oavb = oa * vb;
    if (nf > 0) {
        const gdft_mark fm = gdft_arena_mark();
        double *zsum = gdft_take((size_t)(nf * nova) * sizeof(double));
        if (!zsum) { gdft_arena_free(fm); return -1; }
        for (int64_t k = 0; k < nf * nova; k++) zsum[k] = c->b_ov_a[k] + aux->za[k] - aux->x_a_ta[k];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, nova, nf, 1.0, c->b_ov_b, novb, zsum, nova, 0.0, w_blk, nova);
        gdft_arena_free(fm);
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g_ab = gdft_take((size_t)(nova * novb) * sizeof(double));
        double *ta = gdft_take((size_t)(nova * nova) * sizeof(double));
        if (!g_ab || !ta) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < vb; b++) {
                        const double v = c->g_oovv_ab[(m * ob + j) * vab + e * vb + b];
                        w_blk[(j * vb + b) * nova + m * va + e] = v;
                        g_ab[(m * va + e) * novb + j * vb + b] = v;
                    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    for (int64_t f = 0; f < va; f++)
                        ta[(n0 * va + f) * nova + m * va + e] =
                            0.5 * t2aa[(m * oa + n0) * va2 + f * va + e] + t1a[m * va + f] * t1a[n0 * va + e];
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, nova, nova, -1.0, g_ab, novb, ta, nova, 1.0, w_blk, nova);
        gdft_arena_free(fm);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, novb * va, oa, va, 1.0, c->g_ovvv_ba, va, t1a, va, 0.0, tbuf, oa);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * vb + e) * nova + j * va + b] += tbuf[((m * vb + e) * va + b) * oa + j];
    }
    /* +g_bb * tab_a */
    {
        const gdft_mark fm = gdft_arena_mark();
        double *g_bb = gdft_take((size_t)(novb * novb) * sizeof(double));
        if (!g_bb) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++)
                        g_bb[(m * vb + e) * novb + n0 * vb + f] = c->g_oovv_bb[(m * ob + n0) * vb2 + e * vb + f];
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < vb; f++)
                        tbuf[(n0 * vb + f) * nova + m * va + e] = 0.5 * t2ab[(m * ob + n0) * vab + e * vb + f];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, nova, novb, 1.0, g_bb, novb, tbuf, nova, 1.0, w_blk, nova);
        gdft_arena_free(fm);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    tbuf[((m * oa + j) * vb + e) * oa + n0] = c->g_ooov_ab[(n0 * ob + m) * oavb + j * vb + e];
    uhf_w_add_ooov(bl, nth, ob, oa, vb, va, oa, -1.0, tbuf, t1a, w_blk);

    /* Contract w_bbaa into r2aa (t2ab * w_bbaa) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < ob; m++)
                for (int64_t e = 0; e < vb; e++)
                    tbuf[(i * va + a) * novb + m * vb + e] = t2ab[(i * ob + m) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, nova, nova, novb, 1.0, tbuf, novb, w_blk, nova, 0.0, tw, nova);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    r2aa[(i * oa + j) * va2 + a * va + b] +=
                        tw[(i * va + a) * nova + j * va + b] - tw[(j * va + a) * nova + i * va + b]
                        - tw[(i * va + b) * nova + j * va + a] + tw[(j * va + b) * nova + i * va + a];

    /* Contract w_bbaa into r2ab (t2bb * w_bbaa + ring_t1_fold(g_oovv_ab^T)) */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t a = 0; a < vb; a++)
            for (int64_t m = 0; m < ob; m++)
                for (int64_t e = 0; e < vb; e++)
                    tbuf[(i * vb + a) * novb + m * vb + e] = t2bb[(i * ob + m) * vb2 + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, novb, nova, novb, 1.0, tbuf, novb, w_blk, nova, 0.0, tw, nova);
    for (int64_t e = 0; e < vb; e++)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t b = 0; b < va; b++)
                    tbuf[(e * ob + m) * nova + j * va + b] = c->g_oovv_ab[(j * ob + m) * vab + b * vb + e];
    uhf_ring_t1_fold(bl, nth, ob, vb, vb, ob, nova, t1b, t1b, tbuf, tscr, tw);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] += tw[(j * vb + b) * nova + i * va + a];
    return 0;
}

static int uhf_w_sector_abab_baba(const uhf_ctx *c, const uhf_w_df_aux *aux,
    const double *t1a, const double *t1b, const double *t2ab,
    double *w_blk, double *tbuf, double *tw, double *tscr, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t oavb = oa * vb, obva = ob * va, vab = va * vb;

    /* ---- W_abab -> r2ab ---- */
    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, vb2, nf, -1.0, c->b_oo_a, oa2, c->b_vv_b, vb2, 0.0, tbuf, vb2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * oavb + j * vb + b] = tbuf[(m * oa + j) * vb2 + b * vb + e];
    } else {
        memcpy(w_blk, c->g_ovov_ab, (size_t)(oavb * oavb) * sizeof(double));
    }
    memset(tw, 0, (size_t)(obva * oavb) * sizeof(double));
    for (int64_t e = 0; e < vb; e++)
        for (int64_t m = 0; m < oa; m++)
            memcpy(tbuf + (e * oa + m) * oavb, w_blk + (m * vb + e) * oavb, (size_t)oavb * sizeof(double));
    uhf_ring_t1_fold(bl, nth, ob, vb, va, oa, oavb, t1b, t1a, tbuf, tscr, tw);

    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, vb2, nf, -1.0, aux->ya, oa2, c->b_vv_b, vb2, 0.0, tbuf, vb2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * oavb + j * vb + b] += tbuf[(m * oa + j) * vb2 + b * vb + e];
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g3 = gdft_take((size_t)(vb2 * va) * sizeof(double));
        double *ex = gdft_take((size_t)(vb2 * oa) * sizeof(double));
        if (!g3 || !ex) { gdft_arena_free(fm); return -1; }
        for (int64_t m = 0; m < oa; m++) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t b = 0; b < vb; b++)
                for (int64_t e = 0; e < vb; e++)
                    for (int64_t f = 0; f < va; f++)
                        g3[(b * vb + e) * va + f] = c->g_ovvv_ab[((m * va + f) * vb + b) * vb + e];
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, vb2, oa, va, -1.0, g3, va, t1a, va, 0.0, ex, oa);
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t j = 0; j < oa; j++)
                    for (int64_t b = 0; b < vb; b++)
                        w_blk[(m * vb + e) * oavb + j * vb + b] += ex[(b * vb + e) * oa + j];
        }
        gdft_arena_free(fm);
    }
    {
        const gdft_mark fm = gdft_arena_mark();
        double *gm1 = gdft_take((size_t)(oavb * obva) * sizeof(double));
        if (!gm1) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    for (int64_t f = 0; f < va; f++) {
                        gm1[(m * vb + e) * obva + n0 * va + f] = c->g_oovv_ab[(m * ob + n0) * vab + f * vb + e];
                        tbuf[(n0 * va + f) * oavb + m * vb + e] =
                            0.5 * t2ab[(m * ob + n0) * vab + f * vb + e] + t1a[m * va + f] * t1b[n0 * vb + e];
                    }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, oavb, oavb, obva, 1.0, gm1, obva, tbuf, oavb, 1.0, w_blk, oavb);
        gdft_arena_free(fm);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t e = 0; e < vb; e++)
                for (int64_t n0 = 0; n0 < ob; n0++)
                    tbuf[((m * oa + j) * vb + e) * ob + n0] = c->g_ooov_ab[(m * ob + n0) * oavb + j * vb + e];
    uhf_w_add_ooov(bl, nth, oa, oa, vb, vb, ob, 1.0, tbuf, t1b, w_blk);

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t j = 0; j < ob; j++)
        for (int64_t a = 0; a < va; a++)
            for (int64_t m = 0; m < oa; m++)
                for (int64_t e = 0; e < vb; e++)
                    tbuf[(j * va + a) * oavb + m * vb + e] = -t2ab[(m * ob + j) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, obva, oavb, oavb, 1.0, tbuf, oavb, w_blk, oavb, 1.0, tw, oavb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] -= tw[(j * va + a) * oavb + i * vb + b];

    /* ---- W_baba -> r2ab ---- */
    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, va2, nf, -1.0, c->b_oo_b, ob2, c->b_vv_a, va2, 0.0, tbuf, va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * obva + j * va + b] = tbuf[(m * ob + j) * va2 + b * va + e];
    } else {
        memcpy(w_blk, c->g_ovov_ba, (size_t)(obva * obva) * sizeof(double));
    }
    memset(tw, 0, (size_t)(oavb * obva) * sizeof(double));
    for (int64_t e = 0; e < va; e++)
        for (int64_t m = 0; m < ob; m++)
            memcpy(tbuf + (e * ob + m) * obva, w_blk + (m * va + e) * obva, (size_t)obva * sizeof(double));
    uhf_ring_t1_fold(bl, nth, oa, va, vb, ob, obva, t1a, t1b, tbuf, tscr, tw);

    if (nf > 0) {
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, va2, nf, -1.0, aux->yb, ob2, c->b_vv_a, va2, 0.0, tbuf, va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * obva + j * va + b] += tbuf[(m * ob + j) * va2 + b * va + e];
    } else {
        const gdft_mark fm = gdft_arena_mark();
        double *g3 = gdft_take((size_t)(va2 * vb) * sizeof(double));
        double *ex = gdft_take((size_t)(va2 * ob) * sizeof(double));
        if (!g3 || !ex) { gdft_arena_free(fm); return -1; }
        for (int64_t m = 0; m < ob; m++) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
            for (int64_t b = 0; b < va; b++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < vb; f++)
                        g3[(b * va + e) * vb + f] = c->g_ovvv_ba[((m * vb + f) * va + b) * va + e];
            cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, va2, ob, vb, -1.0, g3, vb, t1b, vb, 0.0, ex, ob);
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t e = 0; e < va; e++)
                for (int64_t j = 0; j < ob; j++)
                    for (int64_t b = 0; b < va; b++)
                        w_blk[(m * va + e) * obva + j * va + b] += ex[(b * va + e) * ob + j];
        }
        gdft_arena_free(fm);
    }
    {
        const gdft_mark fm = gdft_arena_mark();
        double *gm2 = gdft_take((size_t)(obva * oavb) * sizeof(double));
        if (!gm2) { gdft_arena_free(fm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    for (int64_t f = 0; f < vb; f++) {
                        gm2[(m * va + e) * oavb + n0 * vb + f] = c->g_oovv_ab[(n0 * ob + m) * vab + e * vb + f];
                        tbuf[(n0 * vb + f) * obva + m * va + e] =
                            0.5 * t2ab[(n0 * ob + m) * vab + e * vb + f] + t1a[n0 * va + e] * t1b[m * vb + f];
                    }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, obva, obva, oavb, 1.0, gm2, oavb, tbuf, obva, 1.0, w_blk, obva);
        gdft_arena_free(fm);
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < ob; m++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t e = 0; e < va; e++)
                for (int64_t n0 = 0; n0 < oa; n0++)
                    tbuf[((m * ob + j) * va + e) * oa + n0] = c->g_ooov_ba[(m * oa + n0) * obva + j * va + e];
    uhf_w_add_ooov(bl, nth, ob, ob, va, va, oa, 1.0, tbuf, t1a, w_blk);

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t m = 0; m < oa; m++)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < va; a++)
                    tbuf[(m * vb + e) * obva + j * va + a] = -t2ab[(m * ob + j) * vab + a * vb + e];
    cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, oavb, obva, obva, 1.0, tbuf, obva, w_blk, obva, 1.0, tw, obva);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] -= tw[(i * vb + b) * obva + j * va + a];
    return 0;
}

static int uhf_w_mbej_ring(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    double *r2aa, double *r2bb, double *r2ab) {
    GDFT_SPAN_FN("cc");
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t nova = c->nova, novb = c->novb, oavb = oa * vb, obva = ob * va;
    int64_t bmax = nova * nova;
    if (novb * novb > bmax) bmax = novb * novb;
    if (nova * novb > bmax) bmax = nova * novb;
    if (oavb * obva > bmax) bmax = oavb * obva;
    if (oavb * oavb > bmax) bmax = oavb * oavb;
    if (obva * obva > bmax) bmax = obva * obva;
    const int64_t ts1 = oa * oa * (nova > novb ? nova : novb);
    const int64_t ts2 = ob * ob * (nova > novb ? nova : novb);
    const int64_t ts3 = oa * ob * (oavb > obva ? oavb : obva);
    int64_t ts = ts1 > ts2 ? ts1 : ts2;
    if (ts3 > ts) ts = ts3;
    const gdft_mark rm = gdft_arena_mark();
    double *w_blk = gdft_take((size_t)(bmax > 0 ? bmax : 1) * sizeof(double));
    double *tbuf = gdft_take((size_t)(bmax > 0 ? bmax : 1) * sizeof(double));
    double *tw = gdft_take((size_t)(bmax > 0 ? bmax : 1) * sizeof(double));
    double *tscr = gdft_take((size_t)(ts > 0 ? ts : 1) * sizeof(double));
    if (!w_blk || !tbuf || !tw || !tscr) { gdft_arena_free(rm); return -1; }
    uhf_w_df_aux aux = { 0 };
    if (nf > 0 && uhf_w_df_prep(c, t1a, t1b, t2aa, t2bb, t2ab, tbuf, &aux) != 0) {
        gdft_arena_free(rm); return -1;
    }
    int st = uhf_w_sector_aa(c, &aux, t1a, t2aa, t2ab, w_blk, tbuf, tw, tscr, r2aa, r2ab);
    if (st == 0) st = uhf_w_sector_bb(c, &aux, t1b, t2bb, t2ab, w_blk, tbuf, tw, tscr, r2bb, r2ab);
    if (st == 0) st = uhf_w_sector_aabb(c, &aux, t1a, t1b, t2aa, t2bb, t2ab, w_blk, tbuf, tw, tscr, r2bb, r2ab);
    if (st == 0) st = uhf_w_sector_bbaa(c, &aux, t1a, t1b, t2aa, t2bb, t2ab, w_blk, tbuf, tw, tscr, r2aa, r2ab);
    if (st == 0) st = uhf_w_sector_abab_baba(c, &aux, t1a, t1b, t2ab, w_blk, tbuf, tw, tscr, r2ab);
    gdft_arena_free(rm);
    return st;
}

static int uhf_r2_ovvv_t1_df(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2ab, double *r2aa, double *r2bb, double *r2ab) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, oab = oa * ob, vab = va * vb;
    const gdft_mark tm = gdft_arena_mark();

    double *za = gdft_take((size_t)(nf * nova) * sizeof(double));
    double *zb = gdft_take((size_t)(nf * novb) * sizeof(double));
    if (!za || !zb
        || uhf_df_bvv_t1(bl, nth, nf, oa, va, c->b_vv_a, t1a, za) != 0
        || uhf_df_bvv_t1(bl, nth, nf, ob, vb, c->b_vv_b, t1b, zb) != 0) {
        gdft_arena_free(tm); return -1;
    }
    int64_t pmax = nova * nova;
    if (novb * novb > pmax) pmax = novb * novb;
    if (nova * novb > pmax) pmax = nova * novb;
    double *pbuf = gdft_take((size_t)(pmax > 0 ? pmax : 1) * sizeof(double));
    if (!pbuf) { gdft_arena_free(tm); return -1; }
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, nova, nf, 1.0, za, nova, c->b_ov_a, nova, 0.0, pbuf, nova);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    r2aa[(i * oa + j) * va2 + a * va + b] +=
                        (pbuf[(i * va + a) * nova + j * va + b] - pbuf[(i * va + b) * nova + j * va + a])
                        - (pbuf[(j * va + a) * nova + i * va + b] - pbuf[(j * va + b) * nova + i * va + a]);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, novb, nf, 1.0, zb, novb, c->b_ov_b, novb, 0.0, pbuf, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2bb[(i * ob + j) * vb2 + a * vb + b] +=
                        (pbuf[(i * vb + a) * novb + j * vb + b] - pbuf[(i * vb + b) * novb + j * vb + a])
                        - (pbuf[(j * vb + a) * novb + i * vb + b] - pbuf[(j * vb + b) * novb + i * vb + a]);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, novb, nf, 1.0, za, nova, c->b_ov_b, novb, 0.0, pbuf, novb);
    cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, novb, nf, 1.0, c->b_ov_a, nova, zb, novb, 1.0, pbuf, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[(i * ob + j) * vab + a * vb + b] += pbuf[(i * va + a) * novb + j * vb + b];
    gdft_arena_free(tm);

    if (oab > 0 && va > 0 && vb > 0) {
        const gdft_mark bm_mk = gdft_arena_mark();
        double *tau_ab = gdft_take((size_t)(oab * vab) * sizeof(double));
        double *bm = gdft_take((size_t)(nf * _UHF_M_BLK * vb) * sizeof(double));
        double *vraw = gdft_take((size_t)(_UHF_M_BLK * vb * va2) * sizeof(double));
        double *vtr = gdft_take((size_t)(va * vab) * sizeof(double));
        double *tv = gdft_take((size_t)(oab * va) * sizeof(double));
        if (!tau_ab || !bm || !vraw || !vtr || !tv) { gdft_arena_free(bm_mk); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++) {
                const double *s = t2ab + (i * ob + j) * vab;
                double *d = tau_ab + (i * ob + j) * vab;
                const double *ta_i = t1a + i * va, *tb_j = t1b + j * vb;
                for (int64_t a = 0; a < va; a++) {
                    const double tia = ta_i[a];
                    for (int64_t b = 0; b < vb; b++) d[a * vb + b] = s[a * vb + b] + tia * tb_j[b];
                }
            }
        for (int64_t m0 = 0; m0 < ob; m0 += _UHF_M_BLK) {
            const int64_t tm = (m0 + _UHF_M_BLK <= ob) ? _UHF_M_BLK : (ob - m0);
            const int64_t tvb = tm * vb;
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t q = 0; q < nf; q++)
                memcpy(bm + q * tvb, c->b_ov_b + q * novb + m0 * vb, (size_t)tvb * sizeof(double));
            cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, tvb, va2, nf, 1.0, bm, tvb, c->b_vv_a, va2, 0.0, vraw, va2);
            for (int64_t dm = 0; dm < tm; dm++) {
                const double *vr = vraw + dm * vb * va2;
                const double *t1m = t1b + (m0 + dm) * vb;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t e = 0; e < va; e++)
                        for (int64_t f = 0; f < vb; f++)
                            vtr[(a * va + e) * vb + f] = vr[(f * va + a) * va + e];
                cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab, va, vab, 1.0, tau_ab, vab, vtr, vab, 0.0, tv, va);
#pragma omp parallel for num_threads(nth) schedule(static)
                for (int64_t ij = 0; ij < oab; ij++) {
                    const double *tvi = tv + ij * va;
                    double *dst = r2ab + ij * vab;
                    for (int64_t a = 0; a < va; a++) {
                        const double v0 = tvi[a];
                        double *row = dst + a * vb;
                        for (int64_t b = 0; b < vb; b++) row[b] -= v0 * t1m[b];
                    }
                }
            }
        }
        gdft_arena_free(bm_mk);
    }
    return 0;
}

static int uhf_r2_ovvv_t1_ex(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *tau_aa, const double *tau_bb, const double *tau_ab,
    double *r2aa, double *r2bb, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, oab = oa * ob, vab = va * vb;
    const gdft_mark tm = gdft_arena_mark();
        double *gea = gdft_take((size_t)(va * oa * va2) * sizeof(double));
        double *pa = gdft_take((size_t)(oa2 * va2) * sizeof(double));
        double *geb = gdft_take((size_t)(vb * ob * vb2) * sizeof(double));
        double *pb = gdft_take((size_t)(ob2 * vb2) * sizeof(double));
        double *ge_ab1 = gdft_take((size_t)(va * ob * vab) * sizeof(double));
        double *ge_ab2 = gdft_take((size_t)(vb * oa * vab) * sizeof(double));
        double *pab1 = gdft_take((size_t)(oab * vab) * sizeof(double));
        double *pab2 = gdft_take((size_t)(oab * vab) * sizeof(double));
        if (!gea || !pa || !geb || !pb || !ge_ab1 || !ge_ab2 || !pab1 || !pab2) { gdft_arena_free(tm); return -1; }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t e = 0; e < va; e++)
            for (int64_t j = 0; j < oa; j++) {
                const double *src = c->g_ovvv_aa + (j * va + e) * va2;
                double *dst = gea + (e * oa + j) * va2;
                for (int64_t ab = 0; ab < va2; ab++) dst[ab] = -src[ab];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, oa, oa * va2, va, 1.0, t1a, va, gea, oa * va2, 0.0, pa, oa * va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t ab = 0; ab < va2; ab++)
                    r2aa[(i * oa + j) * va2 + ab] += pa[(i * oa + j) * va2 + ab] - pa[(j * oa + i) * va2 + ab];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t j = 0; j < ob; j++) {
                const double *src = c->g_ovvv_bb + (j * vb + e) * vb2;
                double *dst = geb + (e * ob + j) * vb2;
                for (int64_t ab = 0; ab < vb2; ab++) dst[ab] = -src[ab];
            }
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ob, ob * vb2, vb, 1.0, t1b, vb, geb, ob * vb2, 0.0, pb, ob * vb2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t ab = 0; ab < vb2; ab++)
                    r2bb[(i * ob + j) * vb2 + ab] += pb[(i * ob + j) * vb2 + ab] - pb[(j * ob + i) * vb2 + ab];

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t e = 0; e < va; e++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++)
                        ge_ab1[((e * ob + j) * va + a) * vb + b] = c->g_ovvv_ba[(j * vb + b) * va2 + a * va + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, oa, ob * vab, va, 1.0, t1a, va, ge_ab1, ob * vab, 0.0, pab1, ob * vab);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t e = 0; e < vb; e++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++)
                        ge_ab2[((e * oa + i) * va + a) * vb + b] = c->g_ovvv_ab[(i * va + a) * vb2 + e * vb + b];
        cc_dgemm_mt(bl, nth, NO_TRANS, NO_TRANS, ob, oa * vab, vb, 1.0, t1b, vb, ge_ab2, oa * vab, 0.0, pab2, oa * vab);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t ab = 0; ab < vab; ab++)
                    r2ab[(i * ob + j) * vab + ab] += pab1[(i * ob + j) * vab + ab] + pab2[(j * oa + i) * vab + ab];

        /* -0.5 * P(ab) t1 * tau * ovvv */
        double *tva = gdft_take((size_t)(oa2 * nova) * sizeof(double));
        double *tta = gdft_take((size_t)(oa2 * va2) * sizeof(double));
        double *tvb = gdft_take((size_t)(ob2 * novb) * sizeof(double));
        double *ttb = gdft_take((size_t)(ob2 * vb2) * sizeof(double));
        double *g_ab_ef = gdft_take((size_t)(oa * vb * vab) * sizeof(double));
        double *g_ba_ef = gdft_take((size_t)(ob * va * vab) * sizeof(double));
        double *tv_ab1 = gdft_take((size_t)(oab * oa * vb) * sizeof(double));
        double *tv_ab2 = gdft_take((size_t)(oab * ob * va) * sizeof(double));
        double *tt_ab1 = gdft_take((size_t)(oab * vab) * sizeof(double));
        double *tt_ab2 = gdft_take((size_t)(oab * vab) * sizeof(double));
        if (!tva || !tta || !tvb || !ttb || !g_ab_ef || !g_ba_ef || !tv_ab1 || !tv_ab2 || !tt_ab1 || !tt_ab2) {
            gdft_arena_free(tm); return -1;
        }

        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa2, nova, va2, 1.0, tau_aa, va2, c->g_ovvv_aa, va2, 0.0, tva, nova);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob2, novb, vb2, 1.0, tau_bb, vb2, c->g_ovvv_bb, vb2, 0.0, tvb, novb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t b = 0; b < vb; b++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < vb; f++)
                        g_ab_ef[((m * vb + b) * va + e) * vb + f] = c->g_ovvv_ab[(m * va + e) * vb2 + b * vb + f];
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab, oa * vb, vab, 1.0, tau_ab, vab, g_ab_ef, vab, 0.0, tv_ab1, oa * vb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < vb; f++)
                        g_ba_ef[((m * va + a) * va + e) * vb + f] = c->g_ovvv_ba[(m * vb + f) * va2 + a * va + e];
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab, ob * va, vab, 1.0, tau_ab, vab, g_ba_ef, vab, 0.0, tv_ab2, ob * va);

        const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (nth > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oa2; ij++)
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, va, oa, 1.0, t1a, va, tva + ij * nova, va, 0.0, tta + ij * va2, va);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < ob2; ij++)
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, ob, 1.0, t1b, vb, tvb + ij * novb, vb, 0.0, ttb + ij * vb2, vb);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oab; ij++) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, oa, 1.0, t1a, va, tv_ab1 + ij * (oa * vb), vb, 0.0, tt_ab1 + ij * vab, vb);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, va, ob, 1.0, t1b, vb, tv_ab2 + ij * (ob * va), va, 0.0, tt_ab2 + ij * vab, va);
        }
        if (nth > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);

#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oa2; ij++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    r2aa[ij * va2 + a * va + b] -= 0.5 * (tta[ij * va2 + a * va + b] - tta[ij * va2 + b * va + a]);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < ob2; ij++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2bb[ij * vb2 + a * vb + b] -= 0.5 * (ttb[ij * vb2 + a * vb + b] - ttb[ij * vb2 + b * vb + a]);
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oab; ij++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[ij * vab + a * vb + b] -= tt_ab1[ij * vab + a * vb + b] + tt_ab2[ij * vab + b * va + a];
    gdft_arena_free(tm);
    return 0;
}

static int uhf_r2_t1_terms(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    double *r2aa, double *r2bb, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2;
    const int64_t nova = c->nova, novb = c->novb, oab = oa * ob, vab = va * vb;

    {
        const gdft_mark om = gdft_arena_mark();
        int64_t gmax = oa * oa2 * va;
        if (ob * ob2 * vb > gmax) gmax = ob * ob2 * vb;
        if (oa * oab * vb > gmax) gmax = oa * oab * vb;
        if (ob * oab * va > gmax) gmax = ob * oab * va;
        int64_t mmax = va * oa2 * va;
        if (vb * ob2 * vb > mmax) mmax = vb * ob2 * vb;
        if (va * oab * vb > mmax) mmax = va * oab * vb;
        if (vb * oab * va > mmax) mmax = vb * oab * va;
        double *gbuf = gdft_take((size_t)(gmax > 0 ? gmax : 1) * sizeof(double));
        double *mbuf = gdft_take((size_t)(mmax > 0 ? mmax : 1) * sizeof(double));
        if (!gbuf || !mbuf) { gdft_arena_free(om); return -1; }

        for (int64_t m = 0; m < oa; m++)
            for (int64_t ij = 0; ij < oa2; ij++)
                memcpy(gbuf + (m * oa2 + ij) * va, c->g_ooov_aa + ij * nova + m * va, (size_t)va * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va, oa2 * va, oa, 1.0, t1a, va, gbuf, oa2 * va, 0.0, mbuf, oa2 * va);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oa2; ij++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    r2aa[ij * va2 + a * va + b] -= mbuf[(a * oa2 + ij) * va + b] - mbuf[(b * oa2 + ij) * va + a];

        for (int64_t m = 0; m < ob; m++)
            for (int64_t ij = 0; ij < ob2; ij++)
                memcpy(gbuf + (m * ob2 + ij) * vb, c->g_ooov_bb + ij * novb + m * vb, (size_t)vb * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, ob2 * vb, ob, 1.0, t1b, vb, gbuf, ob2 * vb, 0.0, mbuf, ob2 * vb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < ob2; ij++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2bb[ij * vb2 + a * vb + b] -= mbuf[(a * ob2 + ij) * vb + b] - mbuf[(b * ob2 + ij) * vb + a];

        for (int64_t m = 0; m < oa; m++)
            for (int64_t ij = 0; ij < oab; ij++)
                memcpy(gbuf + (m * oab + ij) * vb, c->g_ooov_ab + ij * (oa * vb) + m * vb, (size_t)vb * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va, oab * vb, oa, 1.0, t1a, va, gbuf, oab * vb, 0.0, mbuf, oab * vb);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oab; ij++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[ij * vab + a * vb + b] -= mbuf[(a * oab + ij) * vb + b];

        for (int64_t m = 0; m < ob; m++)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < ob; j++)
                    memcpy(gbuf + (m * oab + i * ob + j) * va, c->g_ooov_ba + (j * oa + i) * (ob * va) + m * va, (size_t)va * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, oab * va, ob, 1.0, t1b, vb, gbuf, oab * va, 0.0, mbuf, oab * va);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t ij = 0; ij < oab; ij++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    r2ab[ij * vab + a * vb + b] -= mbuf[(b * oab + ij) * va + a];
        gdft_arena_free(om);
    }

    if (nf > 0)
        return uhf_r2_ovvv_t1_df(c, t1a, t1b, t2ab, r2aa, r2bb, r2ab);
    const gdft_mark tm = gdft_arena_mark();
    double *tau_aa = gdft_take((size_t)(oa2 * va2) * sizeof(double));
    double *tau_bb = gdft_take((size_t)(ob2 * vb2) * sizeof(double));
    double *tau_ab = gdft_take((size_t)(oab * vab) * sizeof(double));
    if (!tau_aa || !tau_bb || !tau_ab) { gdft_arena_free(tm); return -1; }
    uhf_build_tau(c, t1a, t1b, t2aa, t2bb, t2ab, tau_aa, tau_bb, tau_ab, NULL, NULL, NULL);
    const int st = uhf_r2_ovvv_t1_ex(c, t1a, t1b, tau_aa, tau_bb, tau_ab, r2aa, r2bb, r2ab);
    gdft_arena_free(tm);
    return st;
}

static int uhf_df_dress_bvv(const gdft_blas *bl, int nth, int64_t nf, int64_t o, int64_t v,
    const double *b_vv, const double *b_ov, const double *t1, double *b_eff) {
    const int64_t v2 = v * v, ov = o * v;
    memcpy(b_eff, b_vv, (size_t)(nf * v2) * sizeof(double));
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(pthr) schedule(static)
    for (int64_t q = 0; q < nf; q++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, -1.0, t1, v, b_ov + q * ov, v, 1.0, b_eff + q * v2, v);
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    return 0;
}

static int uhf_build_r2(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    const double *f_me_a, const double *f_me_b, const double *f_ae_a, const double *f_ae_b,
    const double *f_mi_a, const double *f_mi_b,
    const double *w_mnij_aa, const double *w_mnij_bb, const double *w_mnij_ab,
    const double *q_aa, const double *q_bb,
    double *r2aa, double *r2bb, double *r2ab) {
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t oa2 = c->oa2, ob2 = c->ob2, va2 = c->va2, vb2 = c->vb2, oab = oa * ob, vab = va * vb;

    memcpy(r2aa, c->g_oovv_aa, (size_t)(oa2 * va2) * sizeof(double));
    memcpy(r2bb, c->g_oovv_bb, (size_t)(ob2 * vb2) * sizeof(double));
    memcpy(r2ab, c->g_oovv_ab, (size_t)(oab * vab) * sizeof(double));

    /* w_mnij * tau (reusing one temporary tau buffer across sectors) */
    {
        const gdft_mark tm = gdft_arena_mark();
        int64_t tmax = oa2 * va2;
        if (ob2 * vb2 > tmax) tmax = ob2 * vb2;
        if (oab * vab > tmax) tmax = oab * vab;
        double *tau_tmp = gdft_take((size_t)(tmax > 0 ? tmax : 1) * sizeof(double));
        if (!tau_tmp) { gdft_arena_free(tm); return -1; }
        uhf_build_tau(c, t1a, t1b, t2aa, t2bb, t2ab, tau_tmp, NULL, NULL, NULL, NULL, NULL);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa2, va2, oa2, 0.5, w_mnij_aa, oa2, tau_tmp, va2, 1.0, r2aa, va2);
        uhf_build_tau(c, t1a, t1b, t2aa, t2bb, t2ab, NULL, tau_tmp, NULL, NULL, NULL, NULL);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob2, vb2, ob2, 0.5, w_mnij_bb, ob2, tau_tmp, vb2, 1.0, r2bb, vb2);
        uhf_build_tau(c, t1a, t1b, t2aa, t2bb, t2ab, NULL, NULL, tau_tmp, NULL, NULL, NULL);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oab, vab, oab, 1.0, w_mnij_ab, oab, tau_tmp, vab, 1.0, r2ab, vab);
        gdft_arena_free(tm);
    }

    /* vvvv ladders with T1-dressed B_vv in DF mode (folds tv_aa, tv_bb, tv_ab1 at 0 extra FLOPs!) */
    if (nf > 0) {
        const gdft_mark vm = gdft_arena_mark();
        double *b_eff_a = gdft_take((size_t)(nf * va2) * sizeof(double));
        if (!b_eff_a) { gdft_arena_free(vm); return -1; }
        uhf_df_dress_bvv(bl, nth, nf, oa, va, c->b_vv_a, c->b_ov_a, t1a, b_eff_a);
        if (uhf_vvvv_same(bl, nth, oa, va, nf, b_eff_a, NULL, 0, t1a, t2aa, q_aa, r2aa) != 0) {
            gdft_arena_free(vm); return -1;
        }
        if (uhf_vvvv_ab(c, b_eff_a, t1a, t1b, t2ab, r2ab) != 0) {
            gdft_arena_free(vm); return -1;
        }
        gdft_arena_free(vm);

        const gdft_mark vmb = gdft_arena_mark();
        double *b_eff_b = gdft_take((size_t)(nf * vb2) * sizeof(double));
        if (!b_eff_b) { gdft_arena_free(vmb); return -1; }
        uhf_df_dress_bvv(bl, nth, nf, ob, vb, c->b_vv_b, c->b_ov_b, t1b, b_eff_b);
        if (uhf_vvvv_same(bl, nth, ob, vb, nf, b_eff_b, NULL, 0, t1b, t2bb, q_bb, r2bb) != 0) {
            gdft_arena_free(vmb); return -1;
        }
        gdft_arena_free(vmb);
    } else {
        if (uhf_vvvv_same(bl, nth, oa, va, 0, NULL, c->mo_aa, c->mpa, t1a, t2aa, NULL, r2aa) != 0) return -1;
        if (uhf_vvvv_same(bl, nth, ob, vb, 0, NULL, c->mo_bb, c->mpb, t1b, t2bb, NULL, r2bb) != 0) return -1;
        if (uhf_vvvv_ab(c, NULL, t1a, t1b, t2ab, r2ab) != 0) return -1;
    }

    /* F_ae' and F_mi' (in-place / per-thread V^2 scratch, zero O^2V^2 temporaries) */
    {
        const gdft_mark fm = gdft_arena_mark();
        double *faep_a = gdft_take((size_t)va2 * sizeof(double));
        double *faep_b = gdft_take((size_t)vb2 * sizeof(double));
        double *fmip_a = gdft_take((size_t)oa2 * sizeof(double));
        double *fmip_b = gdft_take((size_t)ob2 * sizeof(double));
        const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
        const int64_t vmax2 = va2 > vb2 ? va2 : vb2;
        double *vtmp = gdft_take((size_t)pthr * (size_t)(vmax2 > 0 ? vmax2 : 1) * sizeof(double));
        if (!faep_a || !faep_b || !fmip_a || !fmip_b || !vtmp) { gdft_arena_free(fm); return -1; }
        memcpy(faep_a, f_ae_a, (size_t)va2 * sizeof(double));
        memcpy(faep_b, f_ae_b, (size_t)vb2 * sizeof(double));
        memcpy(fmip_a, f_mi_a, (size_t)oa2 * sizeof(double));
        memcpy(fmip_b, f_mi_b, (size_t)ob2 * sizeof(double));
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, va, va, oa, -0.5, t1a, va, f_me_a, va, 1.0, faep_a, va);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, vb, vb, ob, -0.5, t1b, vb, f_me_b, vb, 1.0, faep_b, vb);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oa, oa, va, 0.5, f_me_a, va, t1a, va, 1.0, fmip_a, oa);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, ob, ob, vb, 0.5, f_me_b, vb, t1b, vb, 1.0, fmip_b, ob);

        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            double *loc = vtmp + (size_t)gdft_tid() * (size_t)vmax2;
#pragma omp for schedule(static)
            for (int64_t ij = 0; ij < oa2; ij++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, va, 1.0, t2aa + ij * va2, va, faep_a, va, 0.0, loc, va);
                double *dst = r2aa + ij * va2;
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < va; b++) dst[a * va + b] += loc[a * va + b] - loc[b * va + a];
            }
#pragma omp for schedule(static)
            for (int64_t ij = 0; ij < ob2; ij++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vb, vb, vb, 1.0, t2bb + ij * vb2, vb, faep_b, vb, 0.0, loc, vb);
                double *dst = r2bb + ij * vb2;
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < vb; b++) dst[a * vb + b] += loc[a * vb + b] - loc[b * vb + a];
            }
#pragma omp for schedule(static)
            for (int64_t ij = 0; ij < oab; ij++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, va, vb, va, 1.0, faep_a, va, t2ab + ij * vab, vb, 1.0, r2ab + ij * vab, vb);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < oa; i++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, oa, va2, oa, -1.0, fmip_a, oa, t2aa + i * oa * va2, va2, 1.0, r2aa + i * oa * va2, va2);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < ob; i++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ob, vb2, ob, -1.0, fmip_b, ob, t2bb + i * ob * vb2, vb2, 1.0, r2bb + i * ob * vb2, vb2);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < oa; i++)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ob, vab, ob, -1.0, fmip_b, ob, t2ab + i * ob * vab, vab, 1.0, r2ab + i * ob * vab, vab);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        cc_dgemm_mt(bl, nth, NO_TRANS, TRANS, oab * va, vb, vb, 1.0, t2ab, vb, faep_b, vb, 1.0, r2ab, vb);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa, oa * va2, oa, -1.0, fmip_a, oa, t2aa, oa * va2, 1.0, r2aa, oa * va2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, ob, ob * vb2, ob, -1.0, fmip_b, ob, t2bb, ob * vb2, 1.0, r2bb, ob * vb2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, oa, ob * vab, oa, -1.0, fmip_a, oa, t2ab, ob * vab, 1.0, r2ab, ob * vab);
        gdft_arena_free(fm);
    }

    if (uhf_w_mbej_ring(c, t1a, t1b, t2aa, t2bb, t2ab, r2aa, r2bb, r2ab) != 0)
        return -1;
    if (uhf_r2_t1_terms(c, t1a, t1b, t2aa, t2bb, t2ab, r2aa, r2bb, r2ab) != 0)
        return -1;
    return 0;
}

static void uhf_pack_amp(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab, double *out) {
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t nova = c->nova, novb = c->novb, va2 = c->va2, vb2 = c->vb2;
    const int64_t oam = c->oam, vam = c->vam, obm = c->obm, vbm = c->vbm;
    double *p = out;
    memcpy(p, t1a, (size_t)nova * sizeof(double)); p += nova;
    memcpy(p, t1b, (size_t)novb * sizeof(double)); p += novb;
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = i + 1; j < oa; j++) {
            const double *s = t2aa + (i * oa + j) * va2;
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = a + 1; b < va; b++) *p++ = s[a * va + b];
        }
    (void)oam; (void)vam; (void)obm; (void)vbm;
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = i + 1; j < ob; j++) {
            const double *s = t2bb + (i * ob + j) * vb2;
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = a + 1; b < vb; b++) *p++ = s[a * vb + b];
        }
    memcpy(p, t2ab, (size_t)(oa * ob * va * vb) * sizeof(double));
}

static void uhf_unpack_amp(const uhf_ctx *c, const double *in,
    double *t1a, double *t1b, double *t2aa, double *t2bb, double *t2ab) {
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb;
    const int64_t nova = c->nova, novb = c->novb, va2 = c->va2, vb2 = c->vb2;
    const double *p = in;
    memcpy(t1a, p, (size_t)nova * sizeof(double)); p += nova;
    memcpy(t1b, p, (size_t)novb * sizeof(double)); p += novb;
    memset(t2aa, 0, (size_t)(oa * oa * va2) * sizeof(double));
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = i + 1; j < oa; j++) {
            double *dij = t2aa + (i * oa + j) * va2, *dji = t2aa + (j * oa + i) * va2;
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = a + 1; b < va; b++) {
                    const double v = *p++;
                    dij[a * va + b] = v; dij[b * va + a] = -v;
                    dji[a * va + b] = -v; dji[b * va + a] = v;
                }
        }
    memset(t2bb, 0, (size_t)(ob * ob * vb2) * sizeof(double));
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = i + 1; j < ob; j++) {
            double *dij = t2bb + (i * ob + j) * vb2, *dji = t2bb + (j * ob + i) * vb2;
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = a + 1; b < vb; b++) {
                    const double v = *p++;
                    dij[a * vb + b] = v; dij[b * vb + a] = -v;
                    dji[a * vb + b] = -v; dji[b * vb + a] = v;
                }
        }
    memcpy(t2ab, p, (size_t)(oa * ob * va * vb) * sizeof(double));
}

static double uhf_t_same_spin(const gdft_blas *bl, int nth, int64_t o, int64_t v,
    const double *t1, const double *t2, const double *g_oovv, const double *g_ooov,
    const double *g_ovvv, const double *eps_o, const double *eps_v) {
    if (o < 3 || v < 3) return 0.0;
    const int64_t v2 = v * v, v3 = v2 * v, ov = o * v, ntrip = o * (o - 1) * (o - 2) / 6;
    const gdft_mark tm = gdft_arena_mark();
    int64_t *ti = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tj = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tk = gdft_take((size_t)ntrip * sizeof(int64_t));
    double *t2_i = gdft_take((size_t)(o * v2 * o) * sizeof(double));
    double et = 0.0;
    if (ti && tj && tk && t2_i) {
        int64_t idx = 0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i + 1; j < o; j++)
                for (int64_t k = j + 1; k < o; k++) { ti[idx] = i; tj[idx] = j; tk[idx] = k; idx++; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o; i++) {
            double *dst = t2_i + i * v2 * o;
            for (int64_t m = 0; m < o; m++) {
                const double *src = t2 + (i * o + m) * v2;
                for (int64_t ab = 0; ab < v2; ab++) dst[ab * o + m] = src[ab];
            }
        }
        const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (nth > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(+ : et)
        {
            const gdft_mark lm = gdft_arena_mark();
            double *w3 = gdft_take((size_t)v3 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t t = 0; t < idx; t++) {
                if (!w3) continue;
                const int64_t i = ti[t], j = tj[t], k = tk[t];
                const double eijk = eps_o[i] + eps_o[j] + eps_o[k];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, -1.0, t2 + (i * o + j) * v2, v, g_ovvv + k * v3, v2, 0.0, w3, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, -1.0, t2 + (j * o + k) * v2, v, g_ovvv + i * v3, v2, 1.0, w3, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, -1.0, t2 + (k * o + i) * v2, v, g_ovvv + j * v3, v2, 1.0, w3, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_i + i * v2 * o, o, g_ooov + (j * o + k) * ov, v, 1.0, w3, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_i + j * v2 * o, o, g_ooov + (k * o + i) * ov, v, 1.0, w3, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_i + k * v2 * o, o, g_ooov + (i * o + j) * ov, v, 1.0, w3, v);
                const double *t1i = t1 + i * v, *t1j = t1 + j * v, *t1k = t1 + k * v;
                const double *gjk = g_oovv + (j * o + k) * v2, *gki = g_oovv + (k * o + i) * v2, *gij = g_oovv + (i * o + j) * v2;
                double loc = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double ea = eijk - eps_v[a];
                    for (int64_t b = a + 1; b < v; b++) {
                        const double eab = ea - eps_v[b];
                        const double *wab = w3 + (a * v + b) * v;
                        for (int64_t ci = b + 1; ci < v; ci++) {
                            const double tc = wab[ci] + w3[(b * v + ci) * v + a] + w3[(ci * v + a) * v + b];
                            const double td =
                                t1i[a] * gjk[b * v + ci] + t1i[b] * gjk[ci * v + a] + t1i[ci] * gjk[a * v + b]
                                + t1j[a] * gki[b * v + ci] + t1j[b] * gki[ci * v + a] + t1j[ci] * gki[a * v + b]
                                + t1k[a] * gij[b * v + ci] + t1k[b] * gij[ci * v + a] + t1k[ci] * gij[a * v + b];
                            loc += tc * (tc + td) / (eab - eps_v[ci]);
                        }
                    }
                }
                et += loc;
            }
            gdft_arena_free(lm);
        }
        if (nth > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    }
    gdft_arena_free(tm);
    return et;
}

/* Mixed-spin (T) for (i<j in s1, K in s2; a<b in s1, C in s2).
 * t2_12 has layout (o1, o2, v1, v2); g_oovv_12 (o1, o2, v1, v2);
 * g_ooov_12 (o1, o2, o1, v2); g_ooov_21 (o2, o1, o2, v1);
 * g_ovvv_11 (o1, v1, v1, v1); g_ovvv_12 (o1, v1, v2, v2); g_ovvv_21 (o2, v2, v1, v1). */
static double uhf_t_mixed_spin(const gdft_blas *bl, int nth, int64_t o1, int64_t o2, int64_t v1, int64_t v2,
    const double *t1_1, const double *t1_2, const double *t2_11, const double *t2_12,
    const double *g_oovv_11, const double *g_oovv_12,
    const double *g_ooov_11, const double *g_ooov_12, const double *g_ooov_21,
    const double *g_ovvv_11, const double *g_ovvv_12, const double *g_ovvv_21,
    const double *eps_o1, const double *eps_o2, const double *eps_v1, const double *eps_virt_b) {
    if (o1 < 2 || o2 < 1 || v1 < 2 || v2 < 1) return 0.0;
    const int64_t v1_2 = v1 * v1, v2_2 = v2 * v2, v12 = v1 * v2;
    const int64_t ntrip = (o1 * (o1 - 1) / 2) * o2;
    const gdft_mark tm = gdft_arena_mark();
    int64_t *ti = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tj = gdft_take((size_t)ntrip * sizeof(int64_t));
    int64_t *tk = gdft_take((size_t)ntrip * sizeof(int64_t));
    double *t2_11_i = gdft_take((size_t)(o1 * v1_2 * o1) * sizeof(double));
    double *t2_12_i = gdft_take((size_t)(o1 * v12 * o2) * sizeof(double));
    double *t2_12_k = gdft_take((size_t)(o2 * v12 * o1) * sizeof(double));
    double *v12_eb = gdft_take((size_t)(o1 * v2 * v12) * sizeof(double));
    double *v21_eb = gdft_take((size_t)(o2 * v1 * v12) * sizeof(double));
    double et = 0.0;
    if (ti && tj && tk && t2_11_i && t2_12_i && t2_12_k && v12_eb && v21_eb) {
        int64_t idx = 0;
        for (int64_t i = 0; i < o1; i++)
            for (int64_t j = i + 1; j < o1; j++)
                for (int64_t k = 0; k < o2; k++) { ti[idx] = i; tj[idx] = j; tk[idx] = k; idx++; }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t i = 0; i < o1; i++) {
            for (int64_t m = 0; m < o1; m++)
                for (int64_t ab = 0; ab < v1_2; ab++)
                    t2_11_i[(i * v1_2 + ab) * o1 + m] = t2_11[(i * o1 + m) * v1_2 + ab];
            for (int64_t m = 0; m < o2; m++)
                for (int64_t bc = 0; bc < v12; bc++)
                    t2_12_i[(i * v12 + bc) * o2 + m] = t2_12[(i * o2 + m) * v12 + bc];
            for (int64_t e = 0; e < v2; e++)
                for (int64_t b = 0; b < v1; b++)
                    for (int64_t ci = 0; ci < v2; ci++)
                        v12_eb[((i * v2 + e) * v1 + b) * v2 + ci] = g_ovvv_12[(i * v1 + b) * v2_2 + e * v2 + ci];
        }
#pragma omp parallel for num_threads(nth) schedule(static)
        for (int64_t k = 0; k < o2; k++) {
            for (int64_t m = 0; m < o1; m++)
                for (int64_t bc = 0; bc < v12; bc++)
                    t2_12_k[(k * v12 + bc) * o1 + m] = t2_12[(m * o2 + k) * v12 + bc];
            for (int64_t e = 0; e < v1; e++)
                for (int64_t b = 0; b < v1; b++)
                    for (int64_t ci = 0; ci < v2; ci++)
                        v21_eb[((k * v1 + e) * v1 + b) * v2 + ci] = g_ovvv_21[(k * v2 + ci) * v1_2 + e * v1 + b];
        }
        const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (nth > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth) reduction(+ : et)
        {
            const gdft_mark lm = gdft_arena_mark();
            double *w_ab = gdft_take((size_t)(v1 * v12) * sizeof(double));
            double *w_cab = gdft_take((size_t)(v2 * v1_2) * sizeof(double));
            double *w_bca = gdft_take((size_t)(v12 * v1) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
            for (int64_t t = 0; t < idx; t++) {
                if (!w_ab || !w_cab || !w_bca) continue;
                const int64_t i = ti[t], j = tj[t], k = tk[t];
                const double eijk = eps_o1[i] + eps_o1[j] + eps_o2[k];

                /* w_ab[a, b, C]: ovvv terms (antisymmetrized over a,b later) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1, v12, v1, 1.0, t2_11 + (i * o1 + j) * v1_2, v1, v21_eb + k * v1 * v12, v12, 0.0, w_ab, v12);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1, v12, v2, -1.0, t2_12 + (j * o2 + k) * v12, v2, v12_eb + i * v2 * v12, v12, 1.0, w_ab, v12);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1, v12, v2, 1.0, t2_12 + (i * o2 + k) * v12, v2, v12_eb + j * v2 * v12, v12, 1.0, w_ab, v12);

                /* w_ab[a, b, C] ooov terms (already antisymmetric in a,b, add 0.5* after or separate!) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1_2, v2, o1, -0.5, t2_11_i + i * v1_2 * o1, o1, g_ooov_12 + (j * o2 + k) * (o1 * v2), v2, 1.0, w_ab, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v1_2, v2, o1, 0.5, t2_11_i + j * v1_2 * o1, o1, g_ooov_12 + (i * o2 + k) * (o1 * v2), v2, 1.0, w_ab, v2);

                /* w_cab[C, a, b]: t2_12[j,K,e,C]^T * g_ovvv_11[i,e,a,b] - t2_12[i,K,e,C]^T * g_ovvv_11[j,e,a,b] */
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v1_2, v1, 1.0, t2_12 + (j * o2 + k) * v12, v2, g_ovvv_11 + i * v1 * v1_2, v1_2, 0.0, w_cab, v1_2);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v1_2, v1, -1.0, t2_12 + (i * o2 + k) * v12, v2, g_ovvv_11 + j * v1 * v1_2, v1_2, 1.0, w_cab, v1_2);

                /* w_bca[b, C, a]: ooov terms (antisymmetrized over a,b via w_bca[b,C,a] - w_bca[a,C,b]) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v12, v1, o2, 1.0, t2_12_i + i * v12 * o2, o2, g_ooov_21 + (k * o1 + j) * (o2 * v1), v1, 0.0, w_bca, v1);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v12, v1, o2, -1.0, t2_12_i + j * v12 * o2, o2, g_ooov_21 + (k * o1 + i) * (o2 * v1), v1, 1.0, w_bca, v1);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v12, v1, o1, 1.0, t2_12_k + k * v12 * o1, o1, g_ooov_11 + (i * o1 + j) * (o1 * v1), v1, 1.0, w_bca, v1);

                const double *t1i = t1_1 + i * v1, *t1j = t1_1 + j * v1, *t1k = t1_2 + k * v2;
                const double *gij = g_oovv_11 + (i * o1 + j) * v1_2;
                const double *gik = g_oovv_12 + (i * o2 + k) * v12, *gjk = g_oovv_12 + (j * o2 + k) * v12;
                double loc = 0.0;
                for (int64_t a = 0; a < v1; a++) {
                    const double ea = eijk - eps_v1[a];
                    for (int64_t b = a + 1; b < v1; b++) {
                        const double eab = ea - eps_v1[b];
                        const double gij_ab = gij[a * v1 + b];
                        const double *wab = w_ab + (a * v1 + b) * v2, *wba = w_ab + (b * v1 + a) * v2;
                        for (int64_t ci = 0; ci < v2; ci++) {
                            const double tc = (wab[ci] - wba[ci]) + w_cab[(ci * v1 + a) * v1 + b]
                                + (w_bca[(b * v2 + ci) * v1 + a] - w_bca[(a * v2 + ci) * v1 + b]);
                            const double td =
                                t1i[a] * gjk[b * v2 + ci] - t1i[b] * gjk[a * v2 + ci]
                                - t1j[a] * gik[b * v2 + ci] + t1j[b] * gik[a * v2 + ci]
                                + t1k[ci] * gij_ab;
                            loc += tc * (tc + td) / (eab - eps_virt_b[ci]);
                        }
                    }
                }
                et += loc;
            }
            gdft_arena_free(lm);
        }
        if (nth > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    }
    gdft_arena_free(tm);
    return et;
}

static double uhf_triples_t(const uhf_ctx *c, const double *t1a, const double *t1b,
    const double *t2aa, const double *t2bb, const double *t2ab,
    const double *eps_oa, const double *eps_ob, const double *eps_va, const double *eps_vb) {
    GDFT_SPAN_FN("cc");
    const gdft_blas *bl = c->bl;
    const int nth = c->nth;
    const int64_t oa = c->oa, ob = c->ob, va = c->va, vb = c->vb, nf = c->nfit;
    const int64_t va2 = c->va2, vb2 = c->vb2, nova = c->nova, novb = c->novb;
    const gdft_mark tm = gdft_arena_mark();
    const double *g_aa = c->g_ovvv_aa, *g_bb = c->g_ovvv_bb, *g_ab = c->g_ovvv_ab, *g_ba = c->g_ovvv_ba;
    if (nf > 0) {
        double *ov_aa = gdft_take((size_t)(nova * va2) * sizeof(double));
        double *ov_bb = gdft_take((size_t)(novb * vb2) * sizeof(double));
        double *ov_ab = gdft_take((size_t)(nova * vb2) * sizeof(double));
        double *ov_ba = gdft_take((size_t)(novb * va2) * sizeof(double));
        double *raw_a = gdft_take((size_t)(nova * va2) * sizeof(double));
        double *raw_b = gdft_take((size_t)(novb * vb2) * sizeof(double));
        if (!ov_aa || !ov_bb || !ov_ab || !ov_ba || !raw_a || !raw_b) { gdft_arena_free(tm); return 0.0; }
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, va2, nf, 1.0, c->b_ov_a, nova, c->b_vv_a, va2, 0.0, raw_a, va2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, vb2, nf, 1.0, c->b_ov_b, novb, c->b_vv_b, vb2, 0.0, raw_b, vb2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, nova, vb2, nf, 1.0, c->b_ov_a, nova, c->b_vv_b, vb2, 0.0, ov_ab, vb2);
        cc_dgemm_mt(bl, nth, TRANS, NO_TRANS, novb, va2, nf, 1.0, c->b_ov_b, novb, c->b_vv_a, va2, 0.0, ov_ba, va2);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < oa; m++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t e = 0; e < va; e++)
                    for (int64_t f = 0; f < va; f++)
                        ov_aa[(m * va + a) * va2 + e * va + f] =
                            raw_a[(m * va + e) * va2 + a * va + f] - raw_a[(m * va + f) * va2 + a * va + e];
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t m = 0; m < ob; m++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t e = 0; e < vb; e++)
                    for (int64_t f = 0; f < vb; f++)
                        ov_bb[(m * vb + a) * vb2 + e * vb + f] =
                            raw_b[(m * vb + e) * vb2 + a * vb + f] - raw_b[(m * vb + f) * vb2 + a * vb + e];
        g_aa = ov_aa; g_bb = ov_bb; g_ab = ov_ab; g_ba = ov_ba;
    }

    double et = 0.0;
    et += uhf_t_same_spin(bl, nth, oa, va, t1a, t2aa, c->g_oovv_aa, c->g_ooov_aa, g_aa, eps_oa, eps_va);
    et += uhf_t_same_spin(bl, nth, ob, vb, t1b, t2bb, c->g_oovv_bb, c->g_ooov_bb, g_bb, eps_ob, eps_vb);
    et += uhf_t_mixed_spin(bl, nth, oa, ob, va, vb, t1a, t1b, t2aa, t2ab,
        c->g_oovv_aa, c->g_oovv_ab, c->g_ooov_aa, c->g_ooov_ab, c->g_ooov_ba,
        g_aa, g_ab, g_ba, eps_oa, eps_ob, eps_va, eps_vb);

    /* abb via swapping spin 1 <-> spin 2 */
    double *t2_ba = gdft_take((size_t)(ob * oa * vb * va) * sizeof(double));
    double *g_oovv_ba = gdft_take((size_t)(ob * oa * vb * va) * sizeof(double));
    if (t2_ba && g_oovv_ba) {
        const int64_t vab = va * vb;
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < va; b++) {
                        t2_ba[(i * oa + j) * vab + a * va + b] = t2ab[(j * ob + i) * vab + b * vb + a];
                        g_oovv_ba[(i * oa + j) * vab + a * va + b] = c->g_oovv_ab[(j * ob + i) * vab + b * vb + a];
                    }
        et += uhf_t_mixed_spin(bl, nth, ob, oa, vb, va, t1b, t1a, t2bb, t2_ba,
            c->g_oovv_bb, g_oovv_ba, c->g_ooov_bb, c->g_ooov_ba, c->g_ooov_ab,
            g_bb, g_ba, g_ab, eps_ob, eps_oa, eps_vb, eps_va);
    }
    gdft_arena_free(tm);
    return et;
}

static int uhf_solve(const gdft_blas *bl, int nth, int64_t oa, int64_t ob, int64_t va, int64_t vb,
    int64_t nfit, const double *b_oo_a, const double *b_ov_a, const double *b_vv_a,
    const double *b_oo_b, const double *b_ov_b, const double *b_vv_b,
    const double *mo_aa, const double *mo_bb, const double *mo_ab, int64_t mpa, int64_t mpb,
    const double *eps_oa, const double *eps_ob, const double *eps_va, const double *eps_vb,
    int triples, int maxit, int diis_max, double tol, double *e_corr) {
    GDFT_SPAN_FN("cc");
    const int n_diis = (diis_max > 0 && diis_max <= CC_DIIS_CAP) ? diis_max : (diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : _CC_UHF_DIIS);
    const int64_t oa2 = oa * oa, ob2 = ob * ob, va2 = va * va, vb2 = vb * vb;
    const int64_t oam = oa * (oa - 1) / 2, obm = ob * (ob - 1) / 2;
    const int64_t vam = va * (va - 1) / 2, vbm = vb * (vb - 1) / 2;
    const int64_t nova = oa * va, novb = ob * vb, oab = oa * ob, vab = va * vb;
    const int64_t namp = nova + novb + oam * vam + obm * vbm + oab * vab;
    const gdft_mark am = gdft_arena_mark();

    const int64_t oavb = oa * vb, obva = ob * va;
    const int64_t n_ints = oa2 * oa2 + ob2 * ob2 + oab * oab + oa2 * nova + ob2 * novb + oab * oavb + oab * obva
        + oa2 * va2 + ob2 * vb2 + oab * vab
        + (nfit == 0 ? (nova * nova + novb * novb + oavb * oavb + obva * obva + nova * va2 + novb * vb2 + nova * vb2 + novb * va2) : 0);
    double *ibuf = gdft_take((size_t)n_ints * sizeof(double));
    if (!ibuf) { gdft_arena_free(am); return -1; }
    double *ip = ibuf;
    uhf_ctx c = {
        .bl = bl, .nth = nth, .oa = oa, .ob = ob, .va = va, .vb = vb,
        .oa2 = oa2, .ob2 = ob2, .va2 = va2, .vb2 = vb2,
        .oam = oam, .obm = obm, .vam = vam, .vbm = vbm, .nova = nova, .novb = novb, .nfit = nfit,
        .b_oo_a = b_oo_a, .b_ov_a = b_ov_a, .b_vv_a = b_vv_a,
        .b_oo_b = b_oo_b, .b_ov_b = b_ov_b, .b_vv_b = b_vv_b,
        .mo_aa = mo_aa, .mo_bb = mo_bb, .mo_ab = mo_ab, .mpa = mpa, .mpb = mpb,
    };
    c.g_oooo_aa = ip; ip += oa2 * oa2; c.g_oooo_bb = ip; ip += ob2 * ob2; c.g_oooo_ab = ip; ip += oab * oab;
    c.g_ooov_aa = ip; ip += oa2 * nova; c.g_ooov_bb = ip; ip += ob2 * novb;
    c.g_ooov_ab = ip; ip += oab * oavb; c.g_ooov_ba = ip; ip += oab * obva;
    c.g_oovv_aa = ip; ip += oa2 * va2; c.g_oovv_bb = ip; ip += ob2 * vb2; c.g_oovv_ab = ip; ip += oab * vab;
    if (nfit == 0) {
        c.g_ovov_aa = ip; ip += nova * nova; c.g_ovov_bb = ip; ip += novb * novb;
        c.g_ovov_ab = ip; ip += oavb * oavb; c.g_ovov_ba = ip; ip += obva * obva;
        c.g_ovvv_aa = ip; ip += nova * va2; c.g_ovvv_bb = ip; ip += novb * vb2;
        c.g_ovvv_ab = ip; ip += nova * vb2; c.g_ovvv_ba = ip; ip += novb * va2;
    }
    if (nfit > 0) {
        if (uhf_init_ints_df(&c) != 0) { gdft_arena_free(am); return -1; }
    } else {
        uhf_init_ints_exact(&c);
    }

    const int64_t n_amp_full = nova + novb + oa2 * va2 + ob2 * vb2 + oab * vab;
    double *abuf = gdft_take_zeros((size_t)n_amp_full * sizeof(double));
    const gdft_mark itm = gdft_arena_mark();
    const int64_t r2_tot = oa2 * va2 + ob2 * vb2 + oab * vab;
    const int64_t r2_slot = (r2_tot > namp) ? r2_tot : namp;
    const int64_t n_wrk = r2_slot + 2 * (nova + novb)
        + va2 + vb2 + oa2 + ob2 + 2 * (oa2 * oa2 + ob2 * ob2) + oab * oab
        + (2 * (int64_t)n_diis) * namp;
    double *wbuf = gdft_take((size_t)n_wrk * sizeof(double));
    if (!abuf || !wbuf) { gdft_arena_free(am); return -1; }
    double *ap = abuf, *wp = wbuf;
    double *t1a = ap; ap += nova; double *t1b = ap; ap += novb;
    double *t2aa = ap; ap += oa2 * va2; double *t2bb = ap; ap += ob2 * vb2; double *t2ab = ap;
    double *r1a = wp; wp += nova; double *r1b = wp; wp += novb;
    double *r2_base = wp; wp += r2_slot;
    double *r2aa = r2_base, *r2bb = r2aa + oa2 * va2, *r2ab = r2bb + ob2 * vb2;
    double *f_me_a = wp; wp += nova; double *f_me_b = wp; wp += novb;
    double *f_ae_a = wp; wp += va2; double *f_ae_b = wp; wp += vb2;
    double *f_mi_a = wp; wp += oa2; double *f_mi_b = wp; wp += ob2;
    double *w_mnij_aa = wp; wp += oa2 * oa2; double *w_mnij_bb = wp; wp += ob2 * ob2; double *w_mnij_ab = wp; wp += oab * oab;
    double *q_aa = wp; wp += oa2 * oa2; double *q_bb = wp; wp += ob2 * ob2;

    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
    for (int i = 0; i < n_diis; i++) { d_x[i] = wp; wp += namp; d_e[i] = wp; wp += namp; }

#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < oa; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < va; b++)
                    t2aa[(i * oa + j) * va2 + a * va + b] =
                        c.g_oovv_aa[(i * oa + j) * va2 + a * va + b] / (eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b]);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < ob; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < vb; a++)
                for (int64_t b = 0; b < vb; b++)
                    t2bb[(i * ob + j) * vb2 + a * vb + b] =
                        c.g_oovv_bb[(i * ob + j) * vb2 + a * vb + b] / (eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b]);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static)
    for (int64_t i = 0; i < oa; i++)
        for (int64_t j = 0; j < ob; j++)
            for (int64_t a = 0; a < va; a++)
                for (int64_t b = 0; b < vb; b++)
                    t2ab[(i * ob + j) * vab + a * vb + b] =
                        c.g_oovv_ab[(i * ob + j) * vab + a * vb + b] / (eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b]);

    int diis_cnt = 0;
    double prev_r = 1e9, e_cc = 0.0;
    for (int iter = 0; iter < maxit; iter++) {
        /* Reuse r2aa/r2bb/r2ab temporarily for taut (in f_inter) and tau (in w_mnij) */
        uhf_build_tau(&c, t1a, t1b, t2aa, t2bb, t2ab, NULL, NULL, NULL, r2aa, r2bb, r2ab);
        if (uhf_build_f_inter(&c, t1a, t1b, r2aa, r2bb, r2ab, f_me_a, f_me_b, f_ae_a, f_ae_b, f_mi_a, f_mi_b) != 0) {
            gdft_arena_free(am); return -1;
        }
        uhf_build_tau(&c, t1a, t1b, t2aa, t2bb, t2ab, r2aa, r2bb, r2ab, NULL, NULL, NULL);
        if (uhf_build_w_mnij(&c, t1a, t1b, r2aa, r2bb, r2ab, w_mnij_aa, w_mnij_bb, w_mnij_ab,
                nfit > 0 ? q_aa : NULL, nfit > 0 ? q_bb : NULL) != 0
            || uhf_build_r1(&c, t1a, t1b, t2aa, t2bb, t2ab, f_me_a, f_me_b, f_ae_a, f_ae_b, f_mi_a, f_mi_b, r1a, r1b) != 0
            || uhf_build_r2(&c, t1a, t1b, t2aa, t2bb, t2ab,
                f_me_a, f_me_b, f_ae_a, f_ae_b, f_mi_a, f_mi_b,
                w_mnij_aa, w_mnij_bb, w_mnij_ab, q_aa, q_bb, r2aa, r2bb, r2ab) != 0) {
            gdft_arena_free(am); return -1;
        }

        int slot;
        if (diis_cnt < n_diis) {
            slot = diis_cnt++;
        } else {
            double *tx = d_x[0], *te = d_e[0];
            for (int k = 0; k < n_diis - 1; k++) { d_x[k] = d_x[k + 1]; d_e[k] = d_e[k + 1]; }
            d_x[n_diis - 1] = tx; d_e[n_diis - 1] = te;
            slot = n_diis - 1;
        }
        uhf_pack_amp(&c, t1a, t1b, t2aa, t2bb, t2ab, d_e[slot]);
        double rmax = 0.0;
        for (int64_t i = 0; i < oa; i++)
            for (int64_t a = 0; a < va; a++) {
                const double v = r1a[i * va + a] / (eps_oa[i] - eps_va[a]);
                const double d = fabs(v - t1a[i * va + a]);
                if (d > rmax) rmax = d;
                t1a[i * va + a] = v;
            }
        for (int64_t i = 0; i < ob; i++)
            for (int64_t a = 0; a < vb; a++) {
                const double v = r1b[i * vb + a] / (eps_ob[i] - eps_vb[a]);
                const double d = fabs(v - t1b[i * vb + a]);
                if (d > rmax) rmax = d;
                t1b[i * vb + a] = v;
            }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < va; b++) {
                        const int64_t idx = (i * oa + j) * va2 + a * va + b;
                        const double v = r2aa[idx] / (eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b]);
                        const double d = fabs(v - t2aa[idx]);
                        if (d > rmax) rmax = d;
                        t2aa[idx] = v;
                    }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const int64_t idx = (i * ob + j) * vb2 + a * vb + b;
                        const double v = r2bb[idx] / (eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b]);
                        const double d = fabs(v - t2bb[idx]);
                        if (d > rmax) rmax = d;
                        t2bb[idx] = v;
                    }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const int64_t idx = (i * ob + j) * vab + a * vb + b;
                        const double v = r2ab[idx] / (eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b]);
                        const double d = fabs(v - t2ab[idx]);
                        if (d > rmax) rmax = d;
                        t2ab[idx] = v;
                    }

        uhf_pack_amp(&c, t1a, t1b, t2aa, t2bb, t2ab, d_x[slot]);
        for (int64_t k = 0; k < namp; k++) d_e[slot][k] = d_x[slot][k] - d_e[slot][k];
        if (rmax > 5.0 * prev_r && iter > 2) {
            double *tx = d_x[0], *te = d_e[0];
            d_x[0] = d_x[slot]; d_e[0] = d_e[slot];
            d_x[slot] = tx; d_e[slot] = te;
            diis_cnt = 1;
        }
        prev_r = rmax;
        if (diis_cnt >= 2) {
            cc_diis(diis_cnt, namp, d_x, d_e, r2_base);
            uhf_unpack_amp(&c, r2_base, t1a, t1b, t2aa, t2bb, t2ab);
        }

        double en = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : en) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < oa; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < va; b++) {
                        const int64_t idx = (i * oa + j) * va2 + a * va + b;
                        en += 0.25 * c.g_oovv_aa[idx] * (t2aa[idx] + 2.0 * t1a[i * va + a] * t1a[j * va + b]);
                    }
#pragma omp parallel for collapse(2) reduction(+ : en) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < ob; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < vb; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const int64_t idx = (i * ob + j) * vb2 + a * vb + b;
                        en += 0.25 * c.g_oovv_bb[idx] * (t2bb[idx] + 2.0 * t1b[i * vb + a] * t1b[j * vb + b]);
                    }
#pragma omp parallel for collapse(2) reduction(+ : en) num_threads(nth) schedule(static)
        for (int64_t i = 0; i < oa; i++)
            for (int64_t j = 0; j < ob; j++)
                for (int64_t a = 0; a < va; a++)
                    for (int64_t b = 0; b < vb; b++) {
                        const int64_t idx = (i * ob + j) * vab + a * vb + b;
                        en += c.g_oovv_ab[idx] * (t2ab[idx] + t1a[i * va + a] * t1b[j * vb + b]);
                    }
        e_cc = en;
        if (rmax < tol) break;
    }

    gdft_arena_free(itm);
    if (triples && (oa + ob) >= 3 && (va + vb) >= 3)
        e_cc += uhf_triples_t(&c, t1a, t1b, t2aa, t2bb, t2ab, eps_oa, eps_ob, eps_va, eps_vb);

    *e_corr = e_cc;
    gdft_arena_free(am);
    return 0;
}

static int uhf_df_build_blocks(const gdft_blas *bl, int nth, int64_t nfit, int64_t n, int64_t nmo,
    int64_t core, int64_t o, int64_t v, const gdft_df_store *dfb, const double *cmo,
    double *b_oo, double *b_ov, double *b_vv) {
    const int64_t m = o + v, o2 = o * o, ov = o * v, v2 = v * v;
    if (nfit <= 0 || m <= 0) return 0;
    const gdft_mark bm = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(n * m) * sizeof(double));
    if (!c_act) { gdft_arena_free(bm); return -1; }
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_act + mu * m, cmo + mu * nmo + core, (size_t)m * sizeof(double));
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const int is_pk = gdft_df_store_is_pk(dfb);
    _Atomic int fail = 0;
#pragma omp parallel num_threads(pthr)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *tmp = gdft_take((size_t)(m * n) * sizeof(double));
        double *bmm = gdft_take((size_t)(m * m) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        const int ok = (tmp != NULL && bmm != NULL && (!is_pk || bfull != NULL));
        if (!ok) atomic_store_explicit(&fail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            if (!ok) continue;
            const double *bp = gdft_df_slice_ptr(dfb, p, n, bfull);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, n, n, 1.0, c_act, m, bp, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, n, 1.0, tmp, n, c_act, m, 0.0, bmm, m);
            double *doo = b_oo + p * o2, *dov = b_ov + p * ov, *dvv = b_vv + p * v2;
            for (int64_t i = 0; i < o; i++) {
                memcpy(doo + i * o, bmm + i * m, (size_t)o * sizeof(double));
                memcpy(dov + i * v, bmm + i * m + o, (size_t)v * sizeof(double));
            }
            for (int64_t a = 0; a < v; a++)
                memcpy(dvv + a * v, bmm + (o + a) * m + o, (size_t)v * sizeof(double));
        }
        gdft_arena_free(tm);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    gdft_arena_free(bm);
    return fail ? -1 : 0;
}

int cc_uhf_df_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr) {
    GDFT_SPAN_FN("cc");
    const gdft_dfit *df_cc = (w->df_ri.store && !w->df_ri.pack && w->df_ri.nfit > 0) ? &w->df_ri : &w->df;
    const gdft_df_store *dfb_cc = df_cc->store ? df_cc->store : w->dfb;
    if (!dfb_cc || df_cc->pack || df_cc->nfit <= 0)
        return cc_uhf_exact_run(w, job, mol, triples, maxit, tol, e_corr);
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_cc->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t oa = mol->nel[0] - core, ob = mol->nel[1] - core;
    const int64_t va = nmo - mol->nel[0], vb = nmo - mol->nel[1];
    if (oa + ob <= 1 || va + vb <= 1) return *e_corr = 0.0, 0;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();

    double *b_oo_a = gdft_take((size_t)(nfit * oa * oa) * sizeof(double));
    double *b_ov_a = gdft_take((size_t)(nfit * oa * va) * sizeof(double));
    double *b_vv_a = gdft_take((size_t)(nfit * va * va) * sizeof(double));
    double *b_oo_b = gdft_take((size_t)(nfit * ob * ob) * sizeof(double));
    double *b_ov_b = gdft_take((size_t)(nfit * ob * vb) * sizeof(double));
    double *b_vv_b = gdft_take((size_t)(nfit * vb * vb) * sizeof(double));
    if (!b_oo_a || !b_ov_a || !b_vv_a || !b_oo_b || !b_ov_b || !b_vv_b) {
        gdft_arena_free(am);
        return -1;
    }
    if (uhf_df_build_blocks(bl, nth, nfit, n, nmo, core, oa, va, dfb_cc, w->C_f, b_oo_a, b_ov_a, b_vv_a) != 0
        || uhf_df_build_blocks(bl, nth, nfit, n, nmo, core, ob, vb, dfb_cc, w->C_f + n * nmo, b_oo_b, b_ov_b, b_vv_b) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    const double *ea = w->eps, *eb = w->eps + nmo;
    const int st = uhf_solve(bl, nth, oa, ob, va, vb, nfit,
        b_oo_a, b_ov_a, b_vv_a, b_oo_b, b_ov_b, b_vv_b, NULL, NULL, NULL, 0, 0,
        ea + core, eb + core, ea + core + oa, eb + core + ob,
        triples, maxit, job->cc_diis_max > 0 ? job->cc_diis_max : _CC_UHF_DIIS, tol, e_corr);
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
    if (!eri_pk || !ca || !cb || !mo_aa || !mo_bb || !mo_ab) {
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
    if (st == 0)
        st = uhf_solve(bl, nth, oa, ob, va, vb, 0,
            NULL, NULL, NULL, NULL, NULL, NULL, mo_aa, mo_bb, mo_ab, mpa, mpb,
            ea + core, eb + core, ea + core + oa, eb + core + ob,
            triples, maxit, job->cc_diis_max > 0 ? job->cc_diis_max : _CC_UHF_DIIS, tol, e_corr);
    gdft_big_free(mo_aa); gdft_big_free(mo_bb); gdft_big_free(mo_ab);
    gdft_arena_free(am);
    return st;
}
