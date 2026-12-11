/* Native C11 float64 density-fitted SAPT0, SAPT2+(3), and F-SAPT0 driver. */
#include "../../include/gdft/gdft_sapt.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_la.h"
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static int sapt_resolve_threads(int nthreads) {
    if (nthreads > 0)
        return nthreads;
#ifdef _OPENMP
    int nt = omp_get_max_threads();
    return nt > 0 ? nt : 1;
#else
    return 1;
#endif
}

static double sapt_dot(int64_t n, const double *a, const double *b) {
    double s = 0.0;
    for (int64_t i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static double sapt_trace_ab(int64_t n, const double *a, const double *b) {
    return sapt_dot(n * n, a, b);
}

static void sapt_gemm(const gdft_blas *bl, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb,
    double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0)
        return;
    if (k <= 0) {
        if (beta == 0.0) {
            for (int64_t i = 0; i < m; i++)
                memset(c + i * ldc, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t i = 0; i < m; i++)
                for (int64_t j = 0; j < n; j++)
                    c[i * ldc + j] *= beta;
        }
        return;
    }
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

static void sapt_sym_add_trans(int64_t n, double *m) {
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i; j < n; j++) {
            const double sym = m[i * n + j] + m[j * n + i];
            m[i * n + j] = sym;
            m[j * n + i] = sym;
        }
}

/* Compute Coulomb matrix J[P] = sum_Q B^Q * tr(B^Q P) in AO basis. */
static void sapt_df_j(const gdft_blas *bl, int64_t nfit, int64_t nao,
    const double *df_b, const double *p, double *j_out) {
    const int64_t nn = nao * nao;
    const gdft_mark mk = gdft_arena_mark();
    double *c = gdft_take((size_t)(nfit > 0 ? nfit : 1) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nfit, 1, nn, 1.0, df_b, nn, p, 1, 0.0, c, 1);
    sapt_gemm(bl, TRANS, NO_TRANS, nn, 1, nfit, 1.0, df_b, nn, c, 1, 0.0, j_out, 1);
    gdft_arena_free(mk);
}

/* Compute exchange matrix K[P]_{mu,nu} = sum_{Q,rho,sigma} B^Q_{mu,rho} P_{rho,sigma} B^Q_{nu,sigma}. */
static void sapt_df_k(const gdft_blas *bl, int64_t nfit, int64_t nao,
    const double *df_b, const double *p, double *k_out) {
    const int64_t nn = nao * nao;
    memset(k_out, 0, (size_t)nn * sizeof(double));
    if (nfit <= 0 || nao <= 0)
        return;
    const int nth = sapt_resolve_threads(0);
    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
    const gdft_mark mk = gdft_arena_mark();
    double *tl_k = gdft_take_zeros((size_t)((int64_t)nth * nn) * sizeof(double));
    double *tl_tmp = gdft_take((size_t)((int64_t)nth * nn) * sizeof(double));
    const int64_t q_per = (nfit + nth - 1) / nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int t = 0; t < nth; t++) {
        const int64_t q0 = (int64_t)t * q_per;
        const int64_t q1 = q0 + q_per < nfit ? q0 + q_per : nfit;
        double *kt = tl_k + (int64_t)t * nn;
        double *tmp = tl_tmp + (int64_t)t * nn;
        for (int64_t q = q0; q < q1; q++) {
            const double *bq = df_b + q * nn;
            sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, bq, nao, p, nao, 0.0, tmp, nao);
            sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, nao, 1.0, tmp, nao, bq, nao, 1.0, kt, nao);
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *kt = tl_k + (int64_t)t * nn;
        for (int64_t i = 0; i < nn; i++)
            k_out[i] += kt[i];
    }
    gdft_arena_free(mk);
    if (nth > 1 && bl->set_threads)
        bl->set_threads(prev_bt);
}

/* Compute exchange matrix K[C * C^T] exploiting rank-o factorization of symmetric density. */
static void sapt_df_k_occ(const gdft_blas *bl, int64_t nfit, int64_t nao, int64_t o,
    const double *df_b, const double *c_o, double *k_out) {
    const int64_t nn = nao * nao;
    memset(k_out, 0, (size_t)nn * sizeof(double));
    if (o <= 0 || nfit <= 0 || nao <= 0)
        return;
    const int nth = sapt_resolve_threads(0);
    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
    const gdft_mark mk = gdft_arena_mark();
    double *tl_k = gdft_take_zeros((size_t)((int64_t)nth * nn) * sizeof(double));
    double *tl_tmp = gdft_take((size_t)((int64_t)nth * nao * o) * sizeof(double));
    const int64_t q_per = (nfit + nth - 1) / nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int t = 0; t < nth; t++) {
        const int64_t q0 = (int64_t)t * q_per;
        const int64_t q1 = q0 + q_per < nfit ? q0 + q_per : nfit;
        double *kt = tl_k + (int64_t)t * nn;
        double *tmp = tl_tmp + (int64_t)t * nao * o;
        for (int64_t q = q0; q < q1; q++) {
            const double *bq = df_b + q * nn;
            sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, o, nao, 1.0, bq, nao, c_o, o, 0.0, tmp, o);
            sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, o, 1.0, tmp, o, tmp, o, 1.0, kt, nao);
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *kt = tl_k + (int64_t)t * nn;
        for (int64_t i = 0; i < nn; i++)
            k_out[i] += kt[i];
    }
    gdft_arena_free(mk);
    if (nth > 1 && bl->set_threads)
        bl->set_threads(prev_bt);
}

/* Transform 3-center DF factors B^Q_{mu,nu} to MO basis B^Q_{p,q} = C1^T B^Q C2 using smaller first-half dim. */
static void sapt_df_mo(const gdft_blas *bl, int64_t nfit, int64_t nao,
    int64_t m1, int64_t m2, const double *df_b, const double *c1, const double *c2,
    double *b_mo) {
    if (m1 <= 0 || m2 <= 0 || nfit <= 0)
        return;
    const int64_t nn = nao * nao, m12 = m1 * m2;
    const int left_first = (m1 <= m2);
    const int64_t ms = left_first ? m1 : m2;
    const int nth = sapt_resolve_threads(0);
    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
    const gdft_mark mk = gdft_arena_mark();
    double *tl_tmp = gdft_take((size_t)((int64_t)nth * nao * ms) * sizeof(double));
    const int64_t q_per = (nfit + nth - 1) / nth;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int t = 0; t < nth; t++) {
        const int64_t q0 = (int64_t)t * q_per;
        const int64_t q1 = q0 + q_per < nfit ? q0 + q_per : nfit;
        double *tmp = tl_tmp + (int64_t)t * nao * ms;
        for (int64_t q = q0; q < q1; q++) {
            const double *bq = df_b + q * nn;
            if (left_first) {
                sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, m1, nao, 1.0, bq, nao, c1, m1, 0.0, tmp, m1);
                sapt_gemm(bl, TRANS, NO_TRANS, m1, m2, nao, 1.0, tmp, m1, c2, m2, 0.0, b_mo + q * m12, m2);
            } else {
                sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, m2, nao, 1.0, bq, nao, c2, m2, 0.0, tmp, m2);
                sapt_gemm(bl, TRANS, NO_TRANS, m1, m2, nao, 1.0, c1, m1, tmp, m2, 0.0, b_mo + q * m12, m2);
            }
        }
    }
    gdft_arena_free(mk);
    if (nth > 1 && bl->set_threads)
        bl->set_threads(prev_bt);
}

/* Compute MO projection M_{p,q} = C1^T A C2 for AO matrix A (nao, nao). */
static void sapt_ao_mo(const gdft_blas *bl, int64_t nao, int64_t m1, int64_t m2,
    const double *a_ao, const double *c1, const double *c2, double *out) {
    if (m1 <= 0 || m2 <= 0)
        return;
    const gdft_mark mk = gdft_arena_mark();
    if (m1 <= m2) {
        double *tmp = gdft_take((size_t)(nao * m1) * sizeof(double));
        sapt_gemm(bl, TRANS, NO_TRANS, m1, nao, nao, 1.0, c1, m1, a_ao, nao, 0.0, tmp, nao);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, m1, m2, nao, 1.0, tmp, nao, c2, m2, 0.0, out, m2);
    } else {
        double *tmp = gdft_take((size_t)(nao * m2) * sizeof(double));
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, m2, nao, 1.0, a_ao, nao, c2, m2, 0.0, tmp, m2);
        sapt_gemm(bl, TRANS, NO_TRANS, m1, m2, nao, 1.0, c1, m1, tmp, m2, 0.0, out, m2);
    }
    gdft_arena_free(mk);
}

typedef struct {
    const gdft_blas *bl;
    int64_t nao, nfit, o, v;
    const double *c_o, *c_v, *e_o, *e_v, *df_b, *b_oo, *b_ov;
    int nthreads;
} sapt_cphf_ctx;

/* Matrix-free RHF CPHF operator with hoisted virtual projection and OpenMP Q-parallelism. */
static int sapt_cphf_matvec(void *ctx_ptr, int64_t nvec, const double *x, double *ax) {
    const sapt_cphf_ctx *c = (const sapt_cphf_ctx *)ctx_ptr;
    const int64_t o = c->o, v = c->v, ov = o * v, oo = o * o;
    const int64_t nao = c->nao, nfit = c->nfit, nn = nao * nao;
    const int nth = sapt_resolve_threads(c->nthreads);
    const gdft_mark mk = gdft_arena_mark();
    double *u_q = gdft_take((size_t)(nfit > 0 ? nfit : 1) * sizeof(double));
    double *t1 = gdft_take((size_t)(nao * o) * sizeof(double));
    double *acc_ao = gdft_take((size_t)(nao * o) * sizeof(double));
    double *tl_acc = gdft_take((size_t)((int64_t)nth * nao * o) * sizeof(double));
    double *tl_yk = gdft_take((size_t)((int64_t)nth * (ov > 0 ? ov : 1)) * sizeof(double));
    double *tl_bt1 = gdft_take((size_t)((int64_t)nth * nao * o) * sizeof(double));
    double *tl_moo = gdft_take((size_t)((int64_t)nth * (oo > 0 ? oo : 1)) * sizeof(double));
    const int64_t q_per = (nfit + nth - 1) / nth;

    for (int64_t k = 0; k < nvec; k++) {
        const double *xk = x + k * ov;
        double *yk = ax + k * ov;
        for (int64_t a = 0; a < o; a++)
            for (int64_t r = 0; r < v; r++)
                yk[a * v + r] = (c->e_v[r] - c->e_o[a]) * xk[a * v + r];
        sapt_gemm(c->bl, NO_TRANS, NO_TRANS, nfit, 1, ov, 1.0, c->b_ov, ov, xk, 1, 0.0, u_q, 1);
        sapt_gemm(c->bl, TRANS, NO_TRANS, ov, 1, nfit, 4.0, c->b_ov, ov, u_q, 1, 1.0, yk, 1);
        sapt_gemm(c->bl, NO_TRANS, TRANS, nao, o, v, 1.0, c->c_v, v, xk, v, 0.0, t1, o);

        const int prev_bt = c->bl->get_threads ? c->bl->get_threads() : 1;
        if (nth > 1 && c->bl->set_threads)
            c->bl->set_threads(1);
        memset(tl_acc, 0, (size_t)((int64_t)nth * nao * o) * sizeof(double));
        memset(tl_yk, 0, (size_t)((int64_t)nth * ov) * sizeof(double));
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int t = 0; t < nth; t++) {
            const int64_t q0 = (int64_t)t * q_per;
            const int64_t q1 = q0 + q_per < nfit ? q0 + q_per : nfit;
            double *acc_t = tl_acc + (int64_t)t * nao * o;
            double *yk_t = tl_yk + (int64_t)t * ov;
            double *bt1 = tl_bt1 + (int64_t)t * nao * o;
            double *m_oo = tl_moo + (int64_t)t * oo;
            for (int64_t q = q0; q < q1; q++) {
                const double *bq = c->df_b + q * nn;
                const double *bq_oo = c->b_oo + q * oo;
                const double *bq_ov = c->b_ov + q * ov;
                sapt_gemm(c->bl, NO_TRANS, NO_TRANS, nao, o, nao, 1.0, bq, nao, t1, o, 0.0, bt1, o);
                sapt_gemm(c->bl, NO_TRANS, TRANS, nao, o, o, 1.0, bt1, o, bq_oo, o, 1.0, acc_t, o);
                sapt_gemm(c->bl, NO_TRANS, TRANS, o, o, v, 1.0, bq_ov, v, xk, v, 0.0, m_oo, o);
                sapt_gemm(c->bl, NO_TRANS, NO_TRANS, o, v, o, -1.0, m_oo, o, bq_ov, v, 1.0, yk_t, v);
            }
        }
        if (nth > 1 && c->bl->set_threads)
            c->bl->set_threads(prev_bt);

        memset(acc_ao, 0, (size_t)(nao * o) * sizeof(double));
        for (int t = 0; t < nth; t++) {
            const double *acc_t = tl_acc + (int64_t)t * nao * o;
            const double *yk_t = tl_yk + (int64_t)t * ov;
            for (int64_t i = 0; i < nao * o; i++)
                acc_ao[i] += acc_t[i];
            for (int64_t i = 0; i < ov; i++)
                yk[i] += yk_t[i];
        }
        sapt_gemm(c->bl, TRANS, NO_TRANS, o, v, nao, -1.0, acc_ao, o, c->c_v, v, 1.0, yk, v);
    }
    gdft_arena_free(mk);
    return 0;
}

/* Solve monomer CPHF linear system A c = rhs via shared gdft_krylov_lin. */
static int sapt_solve_cphf(const sapt_cphf_ctx *ctx, const gdft_sapt_cfg *cfg,
    const double *rhs, double *sol, int *iters_out) {
    const int64_t o = ctx->o, v = ctx->v, ov = o * v;
    if (ov <= 0) {
        if (iters_out)
            *iters_out = 0;
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *diag = gdft_take((size_t)ov * sizeof(double));
    double *res = gdft_take((size_t)ov * sizeof(double));
    for (int64_t a = 0; a < o; a++)
        for (int64_t r = 0; r < v; r++) {
            double d = ctx->e_v[r] - ctx->e_o[a];
            if (fabs(d) < cfg->cphf_diag_flr)
                d = (d >= 0.0) ? cfg->cphf_diag_flr : -cfg->cphf_diag_flr;
            diag[a * v + r] = d;
        }
    gdft_krylov_lin_cfg lcfg;
    memset(&lcfg, 0, sizeof(lcfg));
    lcfg.maxit = cfg->cphf_max_iter;
    lcfg.maxsub = cfg->cphf_subspace;
    if (lcfg.maxsub > ov)
        lcfg.maxsub = ov;
    lcfg.tol = cfg->cphf_tol;
    lcfg.res_slop = cfg->cphf_res_slop;
    lcfg.diag_flr = cfg->cphf_diag_flr;
    lcfg.dir_flr = cfg->cphf_dir_flr;
    lcfg.rank_flr = cfg->cphf_rank_flr;
    lcfg.symmetric = 1;
    lcfg.nthreads = sapt_resolve_threads(cfg->nthreads);
    int rc = gdft_krylov_lin(ctx->bl, ov, 1, sapt_cphf_matvec, (void *)ctx,
        diag, rhs, &lcfg, NULL, sol, res, iters_out);
    gdft_arena_free(mk);
    return rc;
}

/* Invert square row-major matrix a (m, m) into inv (m, m) via gdft_solve. */
static int sapt_invert(const gdft_blas *bl, int64_t m, const double *a, double *inv) {
    const gdft_mark mk = gdft_arena_mark();
    double *ac = gdft_take((size_t)(m * m) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    memcpy(ac, a, (size_t)(m * m) * sizeof(double));
    for (int64_t i = 0; i < m; i++)
        rhs[i * m + i] = 1.0;
    int rc = gdft_solve(bl, m, m, ac, rhs);
    if (rc == 0)
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                inv[i * m + j] = rhs[j * m + i];
    gdft_arena_free(mk);
    return rc;
}

/* Compute exact (oa, ob) orbital-pair decomposition of non-S^2 E^(10)_exch for F-SAPT0. */
static void sapt_exch10_pairs(const gdft_blas *bl, const gdft_sapt_in *in,
    const double *sab, const double *dab, const double *dba,
    const double *wb_mk, const double *wa_mk, const double *gdp, double *exch_ab) {
    const int64_t nao = in->nao, nn = nao * nao, oa = in->oa, ob = in->ob;
    const gdft_mark mk = gdft_arena_mark();
    memset(exch_ab, 0, (size_t)(oa * ob) * sizeof(double));
    double *b_ab = gdft_take((size_t)(in->nfit * oa * ob) * sizeof(double));
    sapt_df_mo(bl, in->nfit, nao, oa, ob, in->df_b, in->ca_o, in->cb_o, b_ab);
    for (int64_t q = 0; q < in->nfit; q++) {
        const double *bq = b_ab + q * (oa * ob);
        for (int64_t i = 0; i < oa * ob; i++)
            exch_ab[i] -= 2.0 * bq[i] * bq[i];
    }
    double *ma = gdft_take((size_t)nn * sizeof(double));
    double *mb = gdft_take((size_t)nn * sizeof(double));
    for (int64_t i = 0; i < nn; i++) {
        ma[i] = 2.0 * wb_mk[i] + gdp[i];
        mb[i] = 2.0 * wa_mk[i] + gdp[i];
    }
    double *ca_sab = gdft_take((size_t)(nao * ob) * sizeof(double));
    double *cb_sba = gdft_take((size_t)(nao * oa) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, in->ca_o, oa, sab, ob, 0.0, ca_sab, ob);
    for (int64_t i = 0; i < nao * ob; i++)
        ca_sab[i] += in->cb_o[i];
    sapt_gemm(bl, NO_TRANS, TRANS, nao, oa, ob, -1.0, in->cb_o, ob, sab, ob, 0.0, cb_sba, oa);
    for (int64_t i = 0; i < nao * oa; i++)
        cb_sba[i] += in->ca_o[i];

    double *proj_a = gdft_take((size_t)(oa * ob) * sizeof(double));
    double *proj_b = gdft_take((size_t)(oa * ob) * sizeof(double));
    sapt_ao_mo(bl, nao, oa, ob, ma, in->ca_o, ca_sab, proj_a);
    sapt_ao_mo(bl, nao, oa, ob, mb, cb_sba, in->cb_o, proj_b);
    for (int64_t a = 0; a < oa; a++)
        for (int64_t b = 0; b < ob; b++)
            exch_ab[a * ob + b] += dba[b * oa + a] * proj_a[a * ob + b]
                + dab[a * ob + b] * proj_b[a * ob + b];
    gdft_arena_free(mk);
}

/* Compute S^2 approximation to first-order exchange E^(10)_exch(S^2). */
static double sapt_exch10_s2(const gdft_blas *bl, const gdft_sapt_in *in, double base_k,
    const double *wb_mk, const double *wa_mk, const double *sab) {
    const int64_t nao = in->nao, nn = nao * nao, oa = in->oa, ob = in->ob;
    const gdft_mark mk = gdft_arena_mark();
    double *sab2_a = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *sab2_b = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *tmp = gdft_take((size_t)(nao * (oa > ob ? oa : ob)) * sizeof(double));
    double *ta = gdft_take((size_t)nn * sizeof(double));
    double *tb = gdft_take((size_t)nn * sizeof(double));
    double *dp = gdft_take((size_t)nn * sizeof(double));
    double *jdp = gdft_take((size_t)nn * sizeof(double));
    double *kdp = gdft_take((size_t)nn * sizeof(double));

    sapt_gemm(bl, NO_TRANS, TRANS, oa, oa, ob, 1.0, sab, ob, sab, ob, 0.0, sab2_a, oa);
    sapt_gemm(bl, TRANS, NO_TRANS, ob, ob, oa, 1.0, sab, ob, sab, ob, 0.0, sab2_b, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, in->ca_o, oa, sab2_a, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, oa, ob, -1.0, in->cb_o, ob, sab, ob, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, in->ca_o, oa, 0.0, ta, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, in->cb_o, ob, sab2_b, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, in->ca_o, oa, sab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, in->cb_o, ob, 0.0, tb, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, in->ca_o, oa, sab, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, in->cb_o, ob, 0.0, dp, nao);
    sapt_sym_add_trans(nao, dp);
    sapt_df_j(bl, in->nfit, nao, in->df_b, dp, jdp);
    sapt_df_k(bl, in->nfit, nao, in->df_b, dp, kdp);
    for (int64_t i = 0; i < nn; i++)
        jdp[i] = 2.0 * jdp[i] - kdp[i];

    const double val = base_k
        + 2.0 * sapt_trace_ab(nao, ta, wb_mk)
        + 2.0 * sapt_trace_ab(nao, tb, wa_mk)
        + sapt_trace_ab(nao, dp, jdp);
    gdft_arena_free(mk);
    return val;
}

/* Compute exact non-S^2 and S^2 E^(10)_exch, plus optional (oa, ob) orbital-pair decomposition. */
static int sapt_exch10(const gdft_blas *bl, const gdft_sapt_in *in,
    const double *pa, const double *wa, const double *wb,
    const double *ka, const double *kb, const double *sab,
    double *e_exch_exact, double *e_exch_s2, double *exch_ab_out) {
    const int64_t nao = in->nao, nn = nao * nao, oa = in->oa, ob = in->ob, nocc = oa + ob;
    const gdft_mark mk = gdft_arena_mark();
    double *socc = gdft_take_zeros((size_t)(nocc * nocc) * sizeof(double));
    double *dmat = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    for (int64_t a = 0; a < oa; a++)
        socc[a * nocc + a] = 1.0;
    for (int64_t b = 0; b < ob; b++)
        socc[(oa + b) * nocc + (oa + b)] = 1.0;
    for (int64_t a = 0; a < oa; a++)
        for (int64_t b = 0; b < ob; b++) {
            socc[a * nocc + (oa + b)] = sab[a * ob + b];
            socc[(oa + b) * nocc + a] = sab[a * ob + b];
        }
    if (sapt_invert(bl, nocc, socc, dmat) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    double *daa_m = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *dab = gdft_take((size_t)(oa * ob) * sizeof(double));
    double *dba = gdft_take((size_t)(ob * oa) * sizeof(double));
    double *dbb_m = gdft_take((size_t)(ob * ob) * sizeof(double));
    for (int64_t a = 0; a < oa; a++)
        for (int64_t ap = 0; ap < oa; ap++)
            daa_m[a * oa + ap] = dmat[a * nocc + ap] - (a == ap ? 1.0 : 0.0);
    for (int64_t a = 0; a < oa; a++)
        for (int64_t b = 0; b < ob; b++) {
            dab[a * ob + b] = dmat[a * nocc + (oa + b)];
            dba[b * oa + a] = dmat[(oa + b) * nocc + a];
        }
    for (int64_t b = 0; b < ob; b++)
        for (int64_t bp = 0; bp < ob; bp++)
            dbb_m[b * ob + bp] = dmat[(oa + b) * nocc + (oa + bp)] - (b == bp ? 1.0 : 0.0);

    double *ta = gdft_take((size_t)nn * sizeof(double));
    double *tb = gdft_take((size_t)nn * sizeof(double));
    double *dp = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)(nao * (oa > ob ? oa : ob)) * sizeof(double));
    double *jdp = gdft_take((size_t)nn * sizeof(double));
    double *kdp = gdft_take((size_t)nn * sizeof(double));
    double *wb_mk = gdft_take((size_t)nn * sizeof(double));
    double *wa_mk = gdft_take((size_t)nn * sizeof(double));
    for (int64_t i = 0; i < nn; i++) {
        wb_mk[i] = wb[i] - kb[i];
        wa_mk[i] = wa[i] - ka[i];
    }

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, in->ca_o, oa, daa_m, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, ob, 1.0, in->cb_o, ob, dba, oa, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, in->ca_o, oa, 0.0, ta, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, in->cb_o, ob, dbb_m, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, 1.0, in->ca_o, oa, dab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, in->cb_o, ob, 0.0, tb, nao);

    for (int64_t i = 0; i < nn; i++)
        dp[i] = ta[i] + tb[i];
    sapt_df_j(bl, in->nfit, nao, in->df_b, dp, jdp);
    sapt_df_k(bl, in->nfit, nao, in->df_b, dp, kdp);
    for (int64_t i = 0; i < nn; i++)
        jdp[i] = 2.0 * jdp[i] - kdp[i];

    const double base_k = -2.0 * sapt_trace_ab(nao, pa, kb);
    *e_exch_exact = base_k
        + 2.0 * sapt_trace_ab(nao, ta, wb_mk)
        + 2.0 * sapt_trace_ab(nao, tb, wa_mk)
        + sapt_trace_ab(nao, dp, jdp);

    if (exch_ab_out)
        sapt_exch10_pairs(bl, in, sab, dab, dba, wb_mk, wa_mk, jdp, exch_ab_out);
    *e_exch_s2 = sapt_exch10_s2(bl, in, base_k, wb_mk, wa_mk, sab);

    gdft_arena_free(mk);
    return 0;
}

/* Build Ta, dTa, Tb, dTb, dP, ddP, and Fock derivative term for exact non-S^2 exchange-induction. */
static int sapt_exch_ind_exact_mats(const gdft_blas *bl, int64_t nao, int64_t oa, int64_t va, int64_t ob,
    const double *ca_o, const double *dca, const double *ea_o, const double *ea_v,
    const double *c_resp, const double *cb_o, const double *sab, const double *srb, const double *dsab,
    double *ta, double *dta, double *tb, double *dtb, double *dp, double *ddp, double *fock_out) {
    const int64_t nn = nao * nao, nocc = oa + ob;
    const gdft_mark mk = gdft_arena_mark();
    double *socc = gdft_take_zeros((size_t)(nocc * nocc) * sizeof(double));
    double *dsocc = gdft_take_zeros((size_t)(nocc * nocc) * sizeof(double));
    double *dmat = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *ddmat = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *dtmp = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    for (int64_t a = 0; a < oa; a++)
        socc[a * nocc + a] = 1.0;
    for (int64_t b = 0; b < ob; b++)
        socc[(oa + b) * nocc + (oa + b)] = 1.0;
    for (int64_t a = 0; a < oa; a++)
        for (int64_t b = 0; b < ob; b++) {
            socc[a * nocc + (oa + b)] = sab[a * ob + b];
            socc[(oa + b) * nocc + a] = sab[a * ob + b];
            dsocc[a * nocc + (oa + b)] = dsab[a * ob + b];
            dsocc[(oa + b) * nocc + a] = dsab[a * ob + b];
        }
    if (sapt_invert(bl, nocc, socc, dmat) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nocc, nocc, nocc, -1.0, dmat, nocc, dsocc, nocc, 0.0, dtmp, nocc);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nocc, nocc, nocc, 1.0, dtmp, nocc, dmat, nocc, 0.0, ddmat, nocc);

    double *daa_m = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *dab = gdft_take((size_t)(oa * ob) * sizeof(double));
    double *dba = gdft_take((size_t)(ob * oa) * sizeof(double));
    double *dbb_m = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *ddaa = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *ddab = gdft_take((size_t)(oa * ob) * sizeof(double));
    double *ddba = gdft_take((size_t)(ob * oa) * sizeof(double));
    double *ddbb = gdft_take((size_t)(ob * ob) * sizeof(double));
    for (int64_t a = 0; a < oa; a++)
        for (int64_t ap = 0; ap < oa; ap++) {
            daa_m[a * oa + ap] = dmat[a * nocc + ap] - (a == ap ? 1.0 : 0.0);
            ddaa[a * oa + ap] = ddmat[a * nocc + ap];
        }
    for (int64_t a = 0; a < oa; a++)
        for (int64_t b = 0; b < ob; b++) {
            dab[a * ob + b] = dmat[a * nocc + (oa + b)];
            dba[b * oa + a] = dmat[(oa + b) * nocc + a];
            ddab[a * ob + b] = ddmat[a * nocc + (oa + b)];
            ddba[b * oa + a] = ddmat[(oa + b) * nocc + a];
        }
    for (int64_t b = 0; b < ob; b++)
        for (int64_t bp = 0; bp < ob; bp++) {
            dbb_m[b * ob + bp] = dmat[(oa + b) * nocc + (oa + bp)] - (b == bp ? 1.0 : 0.0);
            ddbb[b * ob + bp] = ddmat[(oa + b) * nocc + (oa + bp)];
        }

    double *tmp = gdft_take((size_t)(nao * (oa > ob ? oa : ob)) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, ca_o, oa, daa_m, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, ob, 1.0, cb_o, ob, dba, oa, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, ca_o, oa, 0.0, ta, nao);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, dca, oa, 0.0, dta, nao);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, dca, oa, daa_m, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, ca_o, oa, ddaa, oa, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, ob, 1.0, cb_o, ob, ddba, oa, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, ca_o, oa, 1.0, dta, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, cb_o, ob, dbb_m, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, 1.0, ca_o, oa, dab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, tb, nao);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, cb_o, ob, ddbb, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, 1.0, dca, oa, dab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, 1.0, ca_o, oa, ddab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, dtb, nao);

    for (int64_t i = 0; i < nn; i++) {
        dp[i] = ta[i] + tb[i];
        ddp[i] = dta[i] + dtb[i];
    }

    double *dba_srb = gdft_take((size_t)(oa * va) * sizeof(double));
    sapt_gemm(bl, TRANS, TRANS, oa, va, ob, 1.0, dba, oa, srb, ob, 0.0, dba_srb, va);
    double fock_term = 0.0;
    for (int64_t a = 0; a < oa; a++) {
        double diag_aa = 0.0;
        for (int64_t b = 0; b < ob; b++)
            diag_aa -= dsab[a * ob + b] * dba[b * oa + a];
        fock_term += 2.0 * ea_o[a] * diag_aa;
        for (int64_t r = 0; r < va; r++)
            fock_term += 2.0 * c_resp[a * va + r] * ea_v[r] * dba_srb[a * va + r];
    }
    *fock_out = fock_term;
    gdft_arena_free(mk);
    return 0;
}

/* Build Ta, dTa, Tb, dTb, dP, ddP, and Fock derivative term for S^2 exchange-induction. */
static void sapt_exch_ind_s2_mats(const gdft_blas *bl, int64_t nao, int64_t oa, int64_t va, int64_t ob,
    const double *ca_o, const double *dca, const double *ea_o, const double *ea_v,
    const double *c_resp, const double *cb_o, const double *sab, const double *srb, const double *dsab,
    double *ta, double *dta, double *tb, double *dtb, double *dp, double *ddp, double *fock_out) {
    const gdft_mark mk = gdft_arena_mark();
    double *sab2_a = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *dsab2_a = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *sab2_b = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *dsab2_b = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *tmp = gdft_take((size_t)(nao * (oa > ob ? oa : ob)) * sizeof(double));

    sapt_gemm(bl, NO_TRANS, TRANS, oa, oa, ob, 1.0, sab, ob, sab, ob, 0.0, sab2_a, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, oa, oa, ob, 1.0, dsab, ob, sab, ob, 0.0, dsab2_a, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, oa, oa, ob, 1.0, sab, ob, dsab, ob, 1.0, dsab2_a, oa);
    sapt_gemm(bl, TRANS, NO_TRANS, ob, ob, oa, 1.0, sab, ob, sab, ob, 0.0, sab2_b, ob);
    sapt_gemm(bl, TRANS, NO_TRANS, ob, ob, oa, 1.0, dsab, ob, sab, ob, 0.0, dsab2_b, ob);
    sapt_gemm(bl, TRANS, NO_TRANS, ob, ob, oa, 1.0, sab, ob, dsab, ob, 1.0, dsab2_b, ob);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, ca_o, oa, sab2_a, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, oa, ob, -1.0, cb_o, ob, sab, ob, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, ca_o, oa, 0.0, ta, nao);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, dca, oa, 0.0, dta, nao);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, dca, oa, sab2_a, oa, 0.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, oa, 1.0, ca_o, oa, dsab2_a, oa, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, oa, ob, -1.0, cb_o, ob, dsab, ob, 1.0, tmp, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, tmp, oa, ca_o, oa, 1.0, dta, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, cb_o, ob, sab2_b, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, ca_o, oa, sab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, tb, nao);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, ob, 1.0, cb_o, ob, dsab2_b, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, dca, oa, sab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, ca_o, oa, dsab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, dtb, nao);

    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, ca_o, oa, sab, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, dp, nao);
    sapt_sym_add_trans(nao, dp);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, dca, oa, sab, ob, 0.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, oa, -1.0, ca_o, oa, dsab, ob, 1.0, tmp, ob);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, tmp, ob, cb_o, ob, 0.0, ddp, nao);
    sapt_sym_add_trans(nao, ddp);

    double *sab_srb = gdft_take((size_t)(oa * va) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, oa, va, ob, 1.0, sab, ob, srb, ob, 0.0, sab_srb, va);
    double fock_term = 0.0;
    for (int64_t a = 0; a < oa; a++)
        for (int64_t r = 0; r < va; r++)
            fock_term += 2.0 * c_resp[a * va + r] * (ea_o[a] - ea_v[r]) * sab_srb[a * va + r];
    *fock_out = fock_term;
    gdft_arena_free(mk);
}

/* Analytic coupled exchange-induction E^(20)_exch-ind,r(A <- B). */
static double sapt_exch_ind_one(const gdft_blas *bl, int64_t nao, int64_t nfit,
    int64_t oa, int64_t va, int64_t ob,
    const double *ca_o, const double *ca_v, const double *ea_o, const double *ea_v,
    const double *c_resp, const double *cb_o, const double *ovlp, const double *df_b,
    const double *wa, const double *wb, const double *ka, const double *kb, int exch_s2) {
    if (oa <= 0 || va <= 0 || ob <= 0)
        return 0.0;
    const int64_t nn = nao * nao;
    const gdft_mark mk = gdft_arena_mark();
    double *dca = gdft_take((size_t)(nao * oa) * sizeof(double));
    double *dpa = gdft_take((size_t)nn * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, nao, oa, va, 1.0, ca_v, va, c_resp, va, 0.0, dca, oa);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, dca, oa, ca_o, oa, 0.0, dpa, nao);
    sapt_sym_add_trans(nao, dpa);

    double *dja = gdft_take((size_t)nn * sizeof(double));
    double *dka = gdft_take((size_t)nn * sizeof(double));
    sapt_df_j(bl, nfit, nao, df_b, dpa, dja);
    sapt_df_k(bl, nfit, nao, df_b, dpa, dka);

    double *sab = gdft_take((size_t)(oa * ob) * sizeof(double));
    double *srb = gdft_take((size_t)(va * ob) * sizeof(double));
    double *dsab = gdft_take((size_t)(oa * ob) * sizeof(double));
    sapt_ao_mo(bl, nao, oa, ob, ovlp, ca_o, cb_o, sab);
    sapt_ao_mo(bl, nao, va, ob, ovlp, ca_v, cb_o, srb);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, ob, va, 1.0, c_resp, va, srb, ob, 0.0, dsab, ob);

    double *wb_mk = gdft_take((size_t)nn * sizeof(double));
    double *wa_mk = gdft_take((size_t)nn * sizeof(double));
    double *dwa_mk = gdft_take((size_t)nn * sizeof(double));
    for (int64_t i = 0; i < nn; i++) {
        wb_mk[i] = wb[i] - kb[i];
        wa_mk[i] = wa[i] - ka[i];
        dwa_mk[i] = 2.0 * dja[i] - dka[i];
    }

    double *ta = gdft_take((size_t)nn * sizeof(double));
    double *dta = gdft_take((size_t)nn * sizeof(double));
    double *tb = gdft_take((size_t)nn * sizeof(double));
    double *dtb = gdft_take((size_t)nn * sizeof(double));
    double *dp = gdft_take((size_t)nn * sizeof(double));
    double *ddp = gdft_take((size_t)nn * sizeof(double));
    double fock_term = 0.0;

    if (!exch_s2) {
        if (sapt_exch_ind_exact_mats(bl, nao, oa, va, ob, ca_o, dca, ea_o, ea_v, c_resp, cb_o,
                sab, srb, dsab, ta, dta, tb, dtb, dp, ddp, &fock_term) != 0) {
            gdft_arena_free(mk);
            return 0.0;
        }
    } else {
        sapt_exch_ind_s2_mats(bl, nao, oa, va, ob, ca_o, dca, ea_o, ea_v, c_resp, cb_o,
            sab, srb, dsab, ta, dta, tb, dtb, dp, ddp, &fock_term);
    }

    double *jdp = gdft_take((size_t)nn * sizeof(double));
    double *kdp = gdft_take((size_t)nn * sizeof(double));
    sapt_df_j(bl, nfit, nao, df_b, dp, jdp);
    sapt_df_k(bl, nfit, nao, df_b, dp, kdp);
    for (int64_t i = 0; i < nn; i++)
        jdp[i] = 2.0 * jdp[i] - kdp[i];

    const double val = -2.0 * sapt_trace_ab(nao, dpa, kb)
        + 2.0 * sapt_trace_ab(nao, dta, wb_mk)
        + 2.0 * sapt_trace_ab(nao, dtb, wa_mk)
        + 2.0 * sapt_trace_ab(nao, tb, dwa_mk)
        + 2.0 * sapt_trace_ab(nao, ddp, jdp)
        + fock_term
        + 2.0 * sapt_trace_ab(nao, ta, dwa_mk);
    gdft_arena_free(mk);
    return 0.5 * val;
}

/* Build factorized 3-index exchange-dispersion intermediates Btilde and Bhat. */
static void sapt_disp_exch_facs(const gdft_blas *bl, const gdft_sapt_in *in, int64_t oa, int64_t ob,
    const double *ca_act, const double *cb_act,
    const double *sab_all, const double *srb_all, const double *sas_all,
    double *bt_as, double *bt_br, double *bh_ar, double *bh_bs) {
    const int64_t nao = in->nao, nfit = in->nfit, nn = nao * nao;
    const int64_t oa_all = in->oa, ob_all = in->ob, va = in->va, vb = in->vb;
    const int64_t oav = oa * va, obv = ob * vb;
    if (nfit <= 0)
        return;
    const int nth = sapt_resolve_threads(0);
    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
    const int64_t q_per = (nfit + nth - 1) / nth;

#pragma omp parallel for schedule(static) num_threads(nth)
    for (int t = 0; t < nth; t++) {
        const int64_t q0 = (int64_t)t * q_per;
        const int64_t q1 = q0 + q_per < nfit ? q0 + q_per : nfit;
        if (q0 >= q1)
            continue;
        const gdft_mark tmk = gdft_arena_mark();
        double *tmp_a = gdft_take((size_t)(nao * oa) * sizeof(double));
        double *tmp_b = gdft_take((size_t)(nao * ob) * sizeof(double));
        double *b_aa = gdft_take((size_t)(oa * oa_all) * sizeof(double));
        double *b_bb = gdft_take((size_t)(ob * ob_all) * sizeof(double));
        double *tmp_aob = gdft_take((size_t)(oa * ob_all) * sizeof(double));
        double *tmp_boa = gdft_take((size_t)(ob * oa_all) * sizeof(double));
        for (int64_t q = q0; q < q1; q++) {
            const double *bq = in->df_b + q * nn;
            sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, oa, nao, 1.0, bq, nao, ca_act, oa, 0.0, tmp_a, oa);
            sapt_gemm(bl, TRANS, NO_TRANS, oa, oa_all, nao, 1.0, tmp_a, oa, in->ca_o, oa_all, 0.0, b_aa, oa_all);
            if (bt_as) {
                double *dst = bt_as + q * oa * vb;
                sapt_gemm(bl, TRANS, NO_TRANS, oa, vb, nao, 1.0, tmp_a, oa, in->cb_v, vb, 0.0, dst, vb);
                sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, vb, oa_all, -1.0, b_aa, oa_all, sas_all, vb, 1.0, dst, vb);
            }
            sapt_gemm(bl, TRANS, NO_TRANS, oa, ob_all, nao, 1.0, tmp_a, oa, in->cb_o, ob_all, 0.0, tmp_aob, ob_all);
            sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, ob_all, oa_all, -1.0, b_aa, oa_all, sab_all, ob_all, 1.0, tmp_aob,
                ob_all);
            sapt_gemm(bl, NO_TRANS, TRANS, oa, va, ob_all, 1.0, tmp_aob, ob_all, srb_all, ob_all, 0.0,
                bh_ar + q * oav, va);

            sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, ob, nao, 1.0, bq, nao, cb_act, ob, 0.0, tmp_b, ob);
            sapt_gemm(bl, TRANS, NO_TRANS, ob, ob_all, nao, 1.0, tmp_b, ob, in->cb_o, ob_all, 0.0, b_bb, ob_all);
            if (bt_br) {
                double *dst = bt_br + q * ob * va;
                sapt_gemm(bl, TRANS, NO_TRANS, ob, va, nao, 1.0, tmp_b, ob, in->ca_v, va, 0.0, dst, va);
                sapt_gemm(bl, NO_TRANS, TRANS, ob, va, ob_all, -1.0, b_bb, ob_all, srb_all, ob_all, 1.0, dst, va);
            }
            sapt_gemm(bl, TRANS, NO_TRANS, ob, oa_all, nao, 1.0, tmp_b, ob, in->ca_o, oa_all, 0.0, tmp_boa, oa_all);
            sapt_gemm(bl, NO_TRANS, TRANS, ob, oa_all, ob_all, -1.0, b_bb, ob_all, sab_all, ob_all, 1.0, tmp_boa,
                oa_all);
            sapt_gemm(bl, NO_TRANS, NO_TRANS, ob, vb, oa_all, 1.0, tmp_boa, oa_all, sas_all, vb, 0.0,
                bh_bs + q * obv, vb);
        }
        gdft_arena_free(tmk);
    }
    if (nth > 1 && bl->set_threads)
        bl->set_threads(prev_bt);
}

/* Reorder 3-index tensor (nfit, o, v) to (o, nfit, v) for contiguous per-orbital GEMM access. */
static void sapt_pack_oqv(int64_t nfit, int64_t o, int64_t v, const double *src, double *dst) {
    const int64_t ov = o * v, qv = nfit * v;
    for (int64_t a = 0; a < o; a++)
        for (int64_t q = 0; q < nfit; q++)
            memcpy(dst + a * qv + q * v, src + q * ov + a * v, (size_t)v * sizeof(double));
}

/* Compute fused E^(20)_disp and E^(20)_exch-disp pair-by-pair over active occupied pairs (a, b). */
static void sapt_disp20(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg,
    int64_t fa, int64_t fb, const double *wa, const double *wb,
    const double *b_ar, const double *b_bs,
    double *e_disp_out, double *e_exch_disp_out,
    double *disp_ab_out, double *exch_disp_ab_out, double *t_disp_out) {
    const int64_t nao = in->nao, nfit = in->nfit;
    const int64_t oa_all = in->oa, ob_all = in->ob, oa = oa_all - fa, ob = ob_all - fb;
    const int64_t va = in->va, vb = in->vb;
    *e_disp_out = 0.0;
    *e_exch_disp_out = 0.0;
    if (oa <= 0 || ob <= 0 || va <= 0 || vb <= 0)
        return;

    const int64_t oav = oa * va, obv = ob * vb;
    const double flr = cfg->denom_flr;
    const int nth = sapt_resolve_threads(cfg->nthreads);
    const gdft_mark mk = gdft_arena_mark();

    double *ca_act = gdft_take((size_t)(nao * oa) * sizeof(double));
    double *cb_act = gdft_take((size_t)(nao * ob) * sizeof(double));
    for (int64_t mu = 0; mu < nao; mu++) {
        memcpy(ca_act + mu * oa, in->ca_o + mu * oa_all + fa, (size_t)oa * sizeof(double));
        memcpy(cb_act + mu * ob, in->cb_o + mu * ob_all + fb, (size_t)ob * sizeof(double));
    }

    double *sab_all = gdft_take((size_t)(oa_all * ob_all) * sizeof(double));
    double *srb_all = gdft_take((size_t)(va * ob_all) * sizeof(double));
    double *sas_all = gdft_take((size_t)(oa_all * vb) * sizeof(double));
    sapt_ao_mo(bl, nao, oa_all, ob_all, in->ovlp, in->ca_o, in->cb_o, sab_all);
    sapt_ao_mo(bl, nao, va, ob_all, in->ovlp, in->ca_v, in->cb_o, srb_all);
    sapt_ao_mo(bl, nao, oa_all, vb, in->ovlp, in->ca_o, in->cb_v, sas_all);

    double *wb_as = gdft_take((size_t)(oa * vb) * sizeof(double));
    double *wb_aa = gdft_take((size_t)(oa * oa_all) * sizeof(double));
    double *wb_ar = gdft_take((size_t)(oa * va) * sizeof(double));
    double *wa_br = gdft_take((size_t)(ob * va) * sizeof(double));
    double *wa_bb = gdft_take((size_t)(ob * ob_all) * sizeof(double));
    double *wa_bs = gdft_take((size_t)(ob * vb) * sizeof(double));
    sapt_ao_mo(bl, nao, oa, vb, wb, ca_act, in->cb_v, wb_as);
    sapt_ao_mo(bl, nao, oa, oa_all, wb, ca_act, in->ca_o, wb_aa);
    sapt_ao_mo(bl, nao, oa, va, wb, ca_act, in->ca_v, wb_ar);
    sapt_ao_mo(bl, nao, ob, va, wa, cb_act, in->ca_v, wa_br);
    sapt_ao_mo(bl, nao, ob, ob_all, wa, cb_act, in->cb_o, wa_bb);
    sapt_ao_mo(bl, nao, ob, vb, wa, cb_act, in->cb_v, wa_bs);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, vb, oa_all, -1.0, wb_aa, oa_all, sas_all, vb, 1.0, wb_as, vb);
    sapt_gemm(bl, NO_TRANS, TRANS, ob, va, ob_all, -1.0, wa_bb, ob_all, srb_all, ob_all, 1.0, wa_br, va);

    double *ss_ar = gdft_take((size_t)(oa * va) * sizeof(double));
    double *ss_bs = gdft_take((size_t)(ob * vb) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, oa, va, ob_all, 1.0, sab_all + fa * ob_all, ob_all, srb_all, ob_all, 0.0, ss_ar, va);
    for (int64_t b = 0; b < ob; b++)
        for (int64_t s = 0; s < vb; s++) {
            double acc = 0.0;
            for (int64_t ap = 0; ap < oa_all; ap++)
                acc += sab_all[ap * ob_all + (fb + b)] * sas_all[ap * vb + s];
            ss_bs[b * vb + s] = acc;
        }

    double *sa_sq = gdft_take_zeros((size_t)oa * sizeof(double));
    double *sb_sq = gdft_take_zeros((size_t)ob * sizeof(double));
    for (int64_t a = 0; a < oa; a++)
        for (int64_t bp = 0; bp < ob_all; bp++)
            sa_sq[a] += sab_all[(fa + a) * ob_all + bp] * sab_all[(fa + a) * ob_all + bp];
    for (int64_t b = 0; b < ob; b++)
        for (int64_t ap = 0; ap < oa_all; ap++)
            sb_sq[b] += sab_all[ap * ob_all + (fb + b)] * sab_all[ap * ob_all + (fb + b)];

    double *p_ar = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *p_bs = gdft_take((size_t)(nfit * obv) * sizeof(double));
    double *p_tas = gdft_take((size_t)(nfit * oa * vb) * sizeof(double));
    double *p_tbr = gdft_take((size_t)(nfit * ob * va) * sizeof(double));
    double *p_har = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *p_hbs = gdft_take((size_t)(nfit * obv) * sizeof(double));
    {
        const gdft_mark fmk = gdft_arena_mark();
        double *bt_as = gdft_take((size_t)(nfit * oa * vb) * sizeof(double));
        double *bt_br = gdft_take((size_t)(nfit * ob * va) * sizeof(double));
        double *bh_ar = gdft_take((size_t)(nfit * oav) * sizeof(double));
        double *bh_bs = gdft_take((size_t)(nfit * obv) * sizeof(double));
        sapt_disp_exch_facs(bl, in, oa, ob, ca_act, cb_act, sab_all, srb_all, sas_all, bt_as, bt_br, bh_ar, bh_bs);
        sapt_pack_oqv(nfit, oa, va, b_ar, p_ar);
        sapt_pack_oqv(nfit, ob, vb, b_bs, p_bs);
        sapt_pack_oqv(nfit, oa, vb, bt_as, p_tas);
        sapt_pack_oqv(nfit, ob, va, bt_br, p_tbr);
        sapt_pack_oqv(nfit, oa, va, bh_ar, p_har);
        sapt_pack_oqv(nfit, ob, vb, bh_bs, p_hbs);
        gdft_arena_free(fmk);
    }

    const int64_t npair = oa * ob;
    double *pair_disp = gdft_take_zeros((size_t)npair * sizeof(double));
    double *pair_exd = gdft_take_zeros((size_t)npair * sizeof(double));
    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);

    const int64_t qva = nfit * va, qvb = nfit * vb;
#pragma omp parallel for schedule(static) num_threads(nth)
    for (int t = 0; t < nth; t++) {
        const int64_t p_per = (npair + nth - 1) / nth;
        const int64_t p0 = (int64_t)t * p_per;
        const int64_t p1 = p0 + p_per < npair ? p0 + p_per : npair;
        if (p0 >= p1)
            continue;
        const gdft_mark tmk = gdft_arena_mark();
        double *v_ab_p = gdft_take((size_t)(va * vb) * sizeof(double));
        double *v_rs = gdft_take((size_t)(va * vb) * sizeof(double));
        for (int64_t ab = p0; ab < p1; ab++) {
            const int64_t a = ab / ob;
            const int64_t b = ab % ob;
            const double *q_ar = p_ar + a * qva;
            const double *q_bs = p_bs + b * qvb;
            const double *q_as = p_tas + a * qvb;
            const double *q_br = p_tbr + b * qva;
            const double *qh_ar = p_har + a * qva;
            const double *qh_bs = p_hbs + b * qvb;

            sapt_gemm(bl, TRANS, NO_TRANS, va, vb, nfit, 1.0, q_ar, va, q_bs, vb, 0.0, v_ab_p, vb);
            sapt_gemm(bl, TRANS, NO_TRANS, va, vb, nfit, 1.0, q_br, va, q_as, vb, 0.0, v_rs, vb);
            sapt_gemm(bl, TRANS, NO_TRANS, va, vb, nfit, 1.0, qh_ar, va, q_bs, vb, 1.0, v_rs, vb);
            sapt_gemm(bl, TRANS, NO_TRANS, va, vb, nfit, 1.0, q_ar, va, qh_bs, vb, 1.0, v_rs, vb);

            const double sab_cur = sab_all[(fa + a) * ob_all + (fb + b)];
            const double spec = 2.0 * sa_sq[a] + 2.0 * sb_sq[b] - sab_cur * sab_cur;
            const double e_ab = in->ea_o[fa + a] + in->eb_o[fb + b];
            double pdisp = 0.0, pexd = 0.0;
            for (int64_t r = 0; r < va; r++) {
                const double e_abr = e_ab - in->ea_v[r];
                const double srb_v = srb_all[r * ob_all + (fb + b)];
                const double wa_br_v = wa_br[b * va + r];
                const double ss_ar_v = ss_ar[a * va + r];
                const double wb_ar_v = wb_ar[a * va + r];
                const double *vab_row = v_ab_p + r * vb;
                const double *vrs_row = v_rs + r * vb;
                double *t_row = t_disp_out ? (t_disp_out + (a * va + r) * obv + b * vb) : NULL;
                for (int64_t s = 0; s < vb; s++) {
                    double d = e_abr - in->eb_v[s];
                    if (fabs(d) < flr)
                        d = (d >= 0.0) ? flr : -flr;
                    const double vab_v = vab_row[s];
                    const double tab_v = vab_v / d;
                    if (t_row)
                        t_row[s] = tab_v;
                    pdisp += 4.0 * vab_v * tab_v;
                    const double sas_v = sas_all[(fa + a) * vb + s];
                    const double v1e = wb_as[a * vb + s] * srb_v + wa_br_v * sas_v
                        + wa_bs[b * vb + s] * ss_ar_v + wb_ar_v * ss_bs[b * vb + s];
                    pexd += -2.0 * tab_v * (vrs_row[s] + v1e - spec * vab_v);
                }
            }
            pair_disp[ab] = pdisp;
            pair_exd[ab] = pexd;
        }
        gdft_arena_free(tmk);
    }
    if (nth > 1 && bl->set_threads)
        bl->set_threads(prev_bt);

    double e_disp = 0.0, e_exd = 0.0;
    for (int64_t ab = 0; ab < npair; ab++) {
        e_disp += pair_disp[ab];
        e_exd += pair_exd[ab];
        if (disp_ab_out)
            disp_ab_out[ab] += pair_disp[ab];
        if (exch_disp_ab_out)
            exch_disp_ab_out[ab] += pair_exd[ab];
    }
    *e_disp_out = e_disp;
    *e_exch_disp_out = e_exd;
    gdft_arena_free(mk);
}

/* Stream intramonomer MP2 unrelaxed P_oo/P_vv, Y_Q = B_ov_act * theta^T, and tw = theta * w_ov. */
static int sapt_mp2_rdm(const gdft_blas *bl, const gdft_sapt_cfg *cfg,
    int64_t nfit, int64_t o, int64_t f_core, int64_t v,
    const double *e_o, const double *e_v, const double *b_ov_act,
    const double *w_ov, double *p_oo, double *p_vv, double *yq, double *tw_out) {
    const int64_t ov = o * v, vv = v * v;
    const double flr = cfg->denom_flr;
    const gdft_mark mk = gdft_arena_mark();
    double *b_ovq = gdft_take((size_t)(ov * nfit) * sizeof(double));
    double *y_ovq = gdft_take_zeros((size_t)(ov * nfit) * sizeof(double));
    double *t_sl = gdft_take((size_t)(o * vv) * sizeof(double));
    double *th_sl = gdft_take((size_t)(o * vv) * sizeof(double));
    if (!b_ovq || !y_ovq || !t_sl || !th_sl) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t q = 0; q < nfit; q++) {
        const double *bq = b_ov_act + q * ov;
        for (int64_t ar = 0; ar < ov; ar++)
            b_ovq[ar * nfit + q] = bq[ar];
    }
    memset(p_oo, 0, (size_t)(o * o) * sizeof(double));
    memset(p_vv, 0, (size_t)vv * sizeof(double));
    if (tw_out)
        memset(tw_out, 0, (size_t)ov * sizeof(double));
    for (int64_t ap = 0; ap < o; ap++) {
        const double *b_ap = b_ovq + (ap * v) * nfit;
        sapt_gemm(bl, NO_TRANS, TRANS, ov, v, nfit, 1.0, b_ovq, nfit, b_ap, nfit, 0.0, t_sl, v);
        const double e_ap = e_o[f_core + ap];
        for (int64_t a1 = 0; a1 < o; a1++) {
            const double ea = e_o[f_core + a1] + e_ap;
            double *ta = t_sl + a1 * vv;
            for (int64_t r1 = 0; r1 < v; r1++) {
                const double e1 = ea - e_v[r1];
                double *tr = ta + r1 * v;
                for (int64_t r2 = 0; r2 < v; r2++) {
                    double d = e1 - e_v[r2];
                    if (fabs(d) < flr)
                        d = (d >= 0.0) ? flr : -flr;
                    tr[r2] /= d;
                }
            }
        }
        for (int64_t a1 = 0; a1 < o; a1++) {
            const double *ta = t_sl + a1 * vv;
            double *tha = th_sl + a1 * vv;
            for (int64_t r1 = 0; r1 < v; r1++) {
                const double *tr = ta + r1 * v;
                double *thr = tha + r1 * v;
                for (int64_t r2 = 0; r2 < v; r2++)
                    thr[r2] = 2.0 * tr[r2] - ta[r2 * v + r1];
            }
        }
        sapt_gemm(bl, NO_TRANS, TRANS, o, o, vv, -2.0, th_sl, vv, t_sl, vv, 1.0, p_oo, o);
        for (int64_t a1 = 0; a1 < o; a1++)
            sapt_gemm(bl, NO_TRANS, TRANS, v, v, v, 2.0, th_sl + a1 * vv, v, t_sl + a1 * vv, v, 1.0, p_vv, v);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, ov, nfit, v, 1.0, th_sl, v, b_ap, nfit, 1.0, y_ovq, nfit);
        if (w_ov && tw_out)
            sapt_gemm(bl, NO_TRANS, NO_TRANS, ov, 1, v, 1.0, th_sl, v, w_ov + ap * v, 1, 1.0, tw_out, 1);
    }
    for (int64_t q = 0; q < nfit; q++) {
        double *yq_q = yq + q * ov;
        for (int64_t ar = 0; ar < ov; ar++)
            yq_q[ar] = y_ovq[ar * nfit + q];
    }
    gdft_arena_free(mk);
    return 0;
}

/* Compute relaxed intramonomer MP2 AO 1-RDM correction via shared CPHF Krylov solver. */
static int sapt_monomer_mp2(const gdft_blas *bl, const gdft_sapt_cfg *cfg,
    int64_t nao, int64_t nfit, int64_t o_all, int64_t f_core, int64_t v,
    const double *c_o, const double *c_v, const double *e_o, const double *e_v,
    const double *df_b, const double *b_oo_all, const double *b_ov_all, const double *b_ov_act,
    const double *w_ov, double *p_oo_out, double *p_vv_out, double *yq_out, double *d2_ao_out, double *tw_out) {
    const int64_t o = o_all - f_core, ov = o * v, nn = nao * nao;
    memset(d2_ao_out, 0, (size_t)nn * sizeof(double));
    if (o <= 0 || v <= 0)
        return 0;
    if (sapt_mp2_rdm(bl, cfg, nfit, o, f_core, v, e_o, e_v, b_ov_act, w_ov, p_oo_out, p_vv_out, yq_out, tw_out) != 0)
        return -1;

    const gdft_mark mk = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(nao * o) * sizeof(double));
    double *tmp = gdft_take((size_t)(nao * (v > o ? v : o)) * sizeof(double));
    double *jd2 = gdft_take((size_t)nn * sizeof(double));
    double *kd2 = gdft_take((size_t)nn * sizeof(double));
    double *lag = gdft_take_zeros((size_t)(o_all * v) * sizeof(double));
    double *b_vv_q = gdft_take((size_t)(v * v) * sizeof(double));
    double *tmp_vv = gdft_take((size_t)(nao * v) * sizeof(double));
    double *zvec = gdft_take_zeros((size_t)(o_all * v) * sizeof(double));
    double *dz = gdft_take((size_t)nn * sizeof(double));
    if (!c_act || !tmp || !jd2 || !kd2 || !lag || !b_vv_q || !tmp_vv || !zvec || !dz) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t mu = 0; mu < nao; mu++)
        memcpy(c_act + mu * o, c_o + mu * o_all + f_core, (size_t)o * sizeof(double));
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, o, o, 1.0, c_act, o, p_oo_out, o, 0.0, tmp, o);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, o, 1.0, tmp, o, c_act, o, 0.0, d2_ao_out, nao);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, v, v, 1.0, c_v, v, p_vv_out, v, 0.0, tmp, v);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, v, 1.0, tmp, v, c_v, v, 1.0, d2_ao_out, nao);

    sapt_df_j(bl, nfit, nao, df_b, d2_ao_out, jd2);
    sapt_df_k(bl, nfit, nao, df_b, d2_ao_out, kd2);
    for (int64_t i = 0; i < nn; i++)
        jd2[i] = 2.0 * jd2[i] - kd2[i];
    sapt_ao_mo(bl, nao, o_all, v, jd2, c_o, c_v, lag);

    for (int64_t q = 0; q < nfit; q++) {
        const double *yq = yq_out + q * ov;
        const double *bq = df_b + q * nn;
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, v, nao, 1.0, bq, nao, c_v, v, 0.0, tmp_vv, v);
        sapt_gemm(bl, TRANS, NO_TRANS, v, v, nao, 1.0, c_v, v, tmp_vv, v, 0.0, b_vv_q, v);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, o, v, v, 2.0, yq, v, b_vv_q, v, 1.0, lag + f_core * v, v);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, o_all, v, o, -2.0,
            b_oo_all + q * (o_all * o_all) + f_core, o_all, yq, v, 1.0, lag, v);
    }
    for (int64_t i = 0; i < o_all * v; i++)
        lag[i] = -lag[i];

    sapt_cphf_ctx cctx = { bl, nao, nfit, o_all, v, c_o, c_v, e_o, e_v, df_b, b_oo_all, b_ov_all, cfg->nthreads };
    int z_iters = 0;
    int rc = sapt_solve_cphf(&cctx, cfg, lag, zvec, &z_iters);
    if (rc == 0) {
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, v, o_all, 1.0, c_o, o_all, zvec, v, 0.0, tmp_vv, v);
        sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, v, 1.0, tmp_vv, v, c_v, v, 0.0, dz, nao);
        for (int64_t i = 0; i < nao; i++)
            for (int64_t j = 0; j < nao; j++)
                d2_ao_out[i * nao + j] += dz[i * nao + j] + dz[j * nao + i];
    }
    gdft_arena_free(mk);
    return rc;
}

/* Compute third-order intermolecular dispersion E^(30)_disp via DF BLAS-3 contractions. */
static double sapt_e30_disp(const gdft_blas *bl, const gdft_sapt_in *in, int64_t fa, int64_t fb,
    const double *ca_act, const double *cb_act, const double *wa, const double *wb,
    const double *b_oo_a, const double *b_oo_b, const double *t_disp) {
    const int64_t nao = in->nao, nn = nao * nao, nfit = in->nfit;
    const int64_t oa_all = in->oa, ob_all = in->ob, oa = oa_all - fa, ob = ob_all - fb;
    const int64_t va = in->va, vb = in->vb, obv = ob * vb;
    const gdft_mark mk = gdft_arena_mark();

    double *wb_oo = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *wb_vv = gdft_take((size_t)(va * va) * sizeof(double));
    double *wa_oo = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *wa_vv = gdft_take((size_t)(vb * vb) * sizeof(double));
    sapt_ao_mo(bl, nao, oa, oa, wb, ca_act, ca_act, wb_oo);
    sapt_ao_mo(bl, nao, va, va, wb, in->ca_v, in->ca_v, wb_vv);
    sapt_ao_mo(bl, nao, ob, ob, wa, cb_act, cb_act, wa_oo);
    sapt_ao_mo(bl, nao, vb, vb, wa, in->cb_v, in->cb_v, wa_vv);

    double e30 = 0.0;
    for (int64_t a = 0; a < oa; a++)
        for (int64_t r = 0; r < va; r++)
            for (int64_t b = 0; b < ob; b++)
                for (int64_t s = 0; s < vb; s++) {
                    const double tv = t_disp[(a * va + r) * obv + b * vb + s];
                    double acc = 0.0;
                    for (int64_t rp = 0; rp < va; rp++)
                        acc += wb_vv[r * va + rp] * t_disp[(a * va + rp) * obv + b * vb + s];
                    for (int64_t ap = 0; ap < oa; ap++)
                        acc -= wb_oo[a * oa + ap] * t_disp[(ap * va + r) * obv + b * vb + s];
                    for (int64_t sp = 0; sp < vb; sp++)
                        acc += wa_vv[s * vb + sp] * t_disp[(a * va + r) * obv + b * vb + sp];
                    for (int64_t bp = 0; bp < ob; bp++)
                        acc -= wa_oo[b * ob + bp] * t_disp[(a * va + r) * obv + bp * vb + s];
                    e30 += 4.0 * tv * acc;
                }

    const int64_t max_ab = (va > oa ? va : oa) * (vb > ob ? vb : ob);
    double *bq_oo_a = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *bq_vv_a = gdft_take((size_t)(va * va) * sizeof(double));
    double *bq_oo_b = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *bq_vv_b = gdft_take((size_t)(vb * vb) * sizeof(double));
    double *t_mat = gdft_take((size_t)max_ab * sizeof(double));
    double *m1 = gdft_take((size_t)max_ab * sizeof(double));
    double *m2 = gdft_take((size_t)max_ab * sizeof(double));
    double *tmp_ao = gdft_take((size_t)(nao * (va > vb ? va : vb)) * sizeof(double));

    for (int64_t q = 0; q < nfit; q++) {
        const double *bq = in->df_b + q * nn;
        for (int64_t a1 = 0; a1 < oa; a1++)
            for (int64_t a2 = 0; a2 < oa; a2++)
                bq_oo_a[a1 * oa + a2] = b_oo_a[q * oa_all * oa_all + (fa + a1) * oa_all + (fa + a2)];
        for (int64_t b1 = 0; b1 < ob; b1++)
            for (int64_t b2 = 0; b2 < ob; b2++)
                bq_oo_b[b1 * ob + b2] = b_oo_b[q * ob_all * ob_all + (fb + b1) * ob_all + (fb + b2)];
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, va, nao, 1.0, bq, nao, in->ca_v, va, 0.0, tmp_ao, va);
        sapt_gemm(bl, TRANS, NO_TRANS, va, va, nao, 1.0, in->ca_v, va, tmp_ao, va, 0.0, bq_vv_a, va);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nao, vb, nao, 1.0, bq, nao, in->cb_v, vb, 0.0, tmp_ao, vb);
        sapt_gemm(bl, TRANS, NO_TRANS, vb, vb, nao, 1.0, in->cb_v, vb, tmp_ao, vb, 0.0, bq_vv_b, vb);

        for (int64_t a = 0; a < oa; a++)
            for (int64_t b = 0; b < ob; b++) {
                for (int64_t r = 0; r < va; r++)
                    memcpy(t_mat + r * vb, t_disp + (a * va + r) * obv + b * vb, (size_t)vb * sizeof(double));
                sapt_gemm(bl, NO_TRANS, NO_TRANS, va, vb, va, 1.0, bq_vv_a, va, t_mat, vb, 0.0, m1, vb);
                sapt_gemm(bl, NO_TRANS, NO_TRANS, va, vb, vb, 1.0, t_mat, vb, bq_vv_b, vb, 0.0, m2, vb);
                e30 += 4.0 * sapt_dot(va * vb, m1, m2);
            }
        for (int64_t r = 0; r < va; r++)
            for (int64_t s = 0; s < vb; s++) {
                for (int64_t a = 0; a < oa; a++)
                    for (int64_t b = 0; b < ob; b++)
                        t_mat[a * ob + b] = t_disp[(a * va + r) * obv + b * vb + s];
                sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, ob, oa, 1.0, bq_oo_a, oa, t_mat, ob, 0.0, m1, ob);
                sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, ob, ob, 1.0, t_mat, ob, bq_oo_b, ob, 0.0, m2, ob);
                e30 += 4.0 * sapt_dot(oa * ob, m1, m2);
            }
        for (int64_t r = 0; r < va; r++)
            for (int64_t b = 0; b < ob; b++) {
                for (int64_t a = 0; a < oa; a++)
                    memcpy(t_mat + a * vb, t_disp + (a * va + r) * obv + b * vb, (size_t)vb * sizeof(double));
                sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, vb, oa, 1.0, bq_oo_a, oa, t_mat, vb, 0.0, m1, vb);
                sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, vb, vb, 1.0, t_mat, vb, bq_vv_b, vb, 0.0, m2, vb);
                e30 -= 4.0 * sapt_dot(oa * vb, m1, m2);
            }
        for (int64_t a = 0; a < oa; a++)
            for (int64_t s = 0; s < vb; s++) {
                for (int64_t r = 0; r < va; r++)
                    for (int64_t b = 0; b < ob; b++)
                        t_mat[r * ob + b] = t_disp[(a * va + r) * obv + b * vb + s];
                sapt_gemm(bl, NO_TRANS, NO_TRANS, va, ob, va, 1.0, bq_vv_a, va, t_mat, ob, 0.0, m1, ob);
                sapt_gemm(bl, NO_TRANS, NO_TRANS, va, ob, ob, 1.0, t_mat, ob, bq_oo_b, ob, 0.0, m2, ob);
                e30 -= 4.0 * sapt_dot(va * ob, m1, m2);
            }
    }
    gdft_arena_free(mk);
    return e30;
}

/* Compute E^(22)_ind, E^(22)_exch-ind, E^(21)_disp, and E^(22)_disp from MP2 intermediates. */
static void sapt_e22_ind_disp(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg,
    int64_t fa, int64_t fb, const double *wb_ar, const double *wa_bs,
    const double *b_ar_act, const double *b_bs_act,
    const double *c_ind_a, const double *c_ind_b, const double *t_disp,
    const double *p_oo_a, const double *p_vv_a, const double *yq_a, const double *tw_a,
    const double *p_oo_b, const double *p_vv_b, const double *yq_b, const double *tw_b,
    gdft_sapt_res *out) {
    const int64_t nfit = in->nfit;
    const int64_t oa = in->oa - fa, ob = in->ob - fb, va = in->va, vb = in->vb;
    const int64_t oav = oa * va, obv = ob * vb;
    const double flr = cfg->denom_flr;
    const gdft_mark mk = gdft_arena_mark();

    double *c_act_a = gdft_take((size_t)oav * sizeof(double));
    double *c_act_b = gdft_take((size_t)obv * sizeof(double));
    double *pw_a = gdft_take((size_t)oav * sizeof(double));
    double *pw_b = gdft_take((size_t)obv * sizeof(double));
    if (!c_act_a || !c_act_b || !pw_a || !pw_b) {
        gdft_arena_free(mk);
        return;
    }
    for (int64_t a = 0; a < oa; a++)
        memcpy(c_act_a + a * va, c_ind_a + (fa + a) * va, (size_t)va * sizeof(double));
    for (int64_t b = 0; b < ob; b++)
        memcpy(c_act_b + b * vb, c_ind_b + (fb + b) * vb, (size_t)vb * sizeof(double));
    sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, va, va, 1.0, wb_ar, va, p_vv_a, va, 0.0, pw_a, va);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, va, oa, -1.0, p_oo_a, oa, wb_ar, va, 1.0, pw_a, va);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, ob, vb, vb, 1.0, wa_bs, vb, p_vv_b, vb, 0.0, pw_b, vb);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, ob, vb, ob, -1.0, p_oo_b, ob, wa_bs, vb, 1.0, pw_b, vb);

    out->e22_ind = 2.0 * (sapt_dot(oav, c_act_a, pw_a) + sapt_dot(oav, c_act_a, tw_a)
        + sapt_dot(obv, c_act_b, pw_b) + sapt_dot(obv, c_act_b, tw_b));
    out->e22_exch_ind = (fabs(out->e20_ind_r) > flr)
        ? out->e22_ind * (out->e20_exch_ind_r / out->e20_ind_r)
        : 0.0;

    double *uq_a = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *uq_b = gdft_take((size_t)(nfit * obv) * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, nfit, oav, obv, 1.0, b_bs_act, obv, t_disp, obv, 0.0, uq_a, oav);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nfit, obv, oav, 1.0, b_ar_act, oav, t_disp, obv, 0.0, uq_b, obv);
    out->e21_disp = 4.0 * (sapt_dot(nfit * oav, uq_a, yq_a) + sapt_dot(nfit * obv, uq_b, yq_b));

    double *pb_ar = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *pb_bs = gdft_take((size_t)(nfit * obv) * sizeof(double));
    for (int64_t q = 0; q < nfit; q++) {
        sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, va, va, 1.0, b_ar_act + q * oav, va, p_vv_a, va, 0.0, pb_ar + q * oav, va);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, oa, va, oa, -1.0, p_oo_a, oa, b_ar_act + q * oav, va, 1.0, pb_ar + q * oav, va);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, ob, vb, vb, 1.0, b_bs_act + q * obv, vb, p_vv_b, vb, 0.0, pb_bs + q * obv, vb);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, ob, vb, ob, -1.0, p_oo_b, ob, b_bs_act + q * obv, vb, 1.0, pb_bs + q * obv, vb);
    }
    double e22_q = 4.0 * (sapt_dot(nfit * oav, uq_a, pb_ar) + sapt_dot(nfit * obv, uq_b, pb_bs));

    double *m_ab = gdft_take((size_t)(oav * obv) * sizeof(double));
    sapt_gemm(bl, TRANS, NO_TRANS, oav, obv, nfit, 1.0, yq_a, oav, b_bs_act, obv, 0.0, m_ab, obv);
    sapt_gemm(bl, TRANS, NO_TRANS, oav, obv, nfit, 1.0, b_ar_act, oav, yq_b, obv, 1.0, m_ab, obv);
    double e22_d = 0.0;
    for (int64_t a = 0; a < oa; a++)
        for (int64_t r = 0; r < va; r++) {
            const double ear = in->ea_o[fa + a] - in->ea_v[r];
            const int64_t ar = a * va + r;
            for (int64_t b = 0; b < ob; b++)
                for (int64_t s = 0; s < vb; s++) {
                    double d = ear + in->eb_o[fb + b] - in->eb_v[s];
                    if (fabs(d) < flr)
                        d = (d >= 0.0) ? flr : -flr;
                    const double mv = m_ab[ar * obv + b * vb + s];
                    e22_d += 4.0 * (mv * mv) / d;
                }
        }
    out->e22_disp = e22_q + e22_d;
    gdft_arena_free(mk);
}

/* Compute SAPT2+(3) intramolecular correlation and third-order dispersion terms. */
static int sapt_corr_2p3(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg,
    int64_t fa, int64_t fb,
    const double *wa, const double *wb, const double *ka, const double *kb,
    const double *b_oo_a, const double *b_ov_a, const double *b_oo_b, const double *b_ov_b,
    const double *b_ar_act, const double *b_bs_act,
    const double *c_ind_a, const double *c_ind_b, const double *t_disp, gdft_sapt_res *out) {
    const int64_t nao = in->nao, nn = nao * nao, nfit = in->nfit;
    const int64_t oa_all = in->oa, ob_all = in->ob, oa = oa_all - fa, ob = ob_all - fb;
    const int64_t va = in->va, vb = in->vb, oav = oa * va, obv = ob * vb;
    if (oa <= 0 || ob <= 0 || va <= 0 || vb <= 0)
        return 0;

    const gdft_mark mk = gdft_arena_mark();
    double *ca_act = gdft_take((size_t)(nao * oa) * sizeof(double));
    double *cb_act = gdft_take((size_t)(nao * ob) * sizeof(double));
    double *wb_ar = gdft_take((size_t)oav * sizeof(double));
    double *wa_bs = gdft_take((size_t)obv * sizeof(double));
    double *p_oo_a = gdft_take((size_t)(oa * oa) * sizeof(double));
    double *p_vv_a = gdft_take((size_t)(va * va) * sizeof(double));
    double *yq_a = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *d2_a = gdft_take((size_t)nn * sizeof(double));
    double *tw_a = gdft_take((size_t)oav * sizeof(double));
    double *p_oo_b = gdft_take((size_t)(ob * ob) * sizeof(double));
    double *p_vv_b = gdft_take((size_t)(vb * vb) * sizeof(double));
    double *yq_b = gdft_take((size_t)(nfit * obv) * sizeof(double));
    double *d2_b = gdft_take((size_t)nn * sizeof(double));
    double *tw_b = gdft_take((size_t)obv * sizeof(double));
    if (!ca_act || !cb_act || !wb_ar || !wa_bs || !p_oo_a || !p_vv_a || !yq_a || !d2_a || !tw_a
        || !p_oo_b || !p_vv_b || !yq_b || !d2_b || !tw_b) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t mu = 0; mu < nao; mu++) {
        memcpy(ca_act + mu * oa, in->ca_o + mu * oa_all + fa, (size_t)oa * sizeof(double));
        memcpy(cb_act + mu * ob, in->cb_o + mu * ob_all + fb, (size_t)ob * sizeof(double));
    }
    sapt_ao_mo(bl, nao, oa, va, wb, ca_act, in->ca_v, wb_ar);
    sapt_ao_mo(bl, nao, ob, vb, wa, cb_act, in->cb_v, wa_bs);

    int rc = sapt_monomer_mp2(bl, cfg, nao, nfit, oa_all, fa, va,
        in->ca_o, in->ca_v, in->ea_o, in->ea_v, in->df_b, b_oo_a, b_ov_a, b_ar_act,
        wb_ar, p_oo_a, p_vv_a, yq_a, d2_a, tw_a);
    if (rc == 0)
        rc = sapt_monomer_mp2(bl, cfg, nao, nfit, ob_all, fb, vb,
            in->cb_o, in->cb_v, in->eb_o, in->eb_v, in->df_b, b_oo_b, b_ov_b, b_bs_act,
            wa_bs, p_oo_b, p_vv_b, yq_b, d2_b, tw_b);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }

    out->e12_elst_r = sapt_trace_ab(nao, d2_a, wb) + sapt_trace_ab(nao, d2_b, wa);
    out->e12_exch = -sapt_trace_ab(nao, d2_a, kb) - sapt_trace_ab(nao, d2_b, ka);

    double *sab_all = gdft_take((size_t)(oa_all * ob_all) * sizeof(double));
    double *srb_all = gdft_take((size_t)(va * ob_all) * sizeof(double));
    double *sas_all = gdft_take((size_t)(oa_all * vb) * sizeof(double));
    double *bh_ar = gdft_take((size_t)(nfit * oav) * sizeof(double));
    double *bh_bs = gdft_take((size_t)(nfit * obv) * sizeof(double));
    if (!sab_all || !srb_all || !sas_all || !bh_ar || !bh_bs) {
        gdft_arena_free(mk);
        return -1;
    }
    sapt_ao_mo(bl, nao, oa_all, ob_all, in->ovlp, in->ca_o, in->cb_o, sab_all);
    sapt_ao_mo(bl, nao, va, ob_all, in->ovlp, in->ca_v, in->cb_o, srb_all);
    sapt_ao_mo(bl, nao, oa_all, vb, in->ovlp, in->ca_o, in->cb_v, sas_all);

    sapt_disp_exch_facs(bl, in, oa, ob, ca_act, cb_act, sab_all, srb_all, sas_all, NULL, NULL, bh_ar, bh_bs);
    out->e11_exch = -2.0 * (sapt_dot(nfit * oav, yq_a, bh_ar) + sapt_dot(nfit * obv, yq_b, bh_bs));

    sapt_e22_ind_disp(bl, in, cfg, fa, fb, wb_ar, wa_bs, b_ar_act, b_bs_act,
        c_ind_a, c_ind_b, t_disp, p_oo_a, p_vv_a, yq_a, tw_a, p_oo_b, p_vv_b, yq_b, tw_b, out);
    out->e30_disp = sapt_e30_disp(bl, in, fa, fb, ca_act, cb_act, wa, wb, b_oo_a, b_oo_b, t_disp);

    gdft_arena_free(mk);
    return 0;
}

/* Solve CPHF induction on A and B and evaluate E^(20)_ind, E^(20)_ind,r, and E^(20)_exch-ind,r. */
static int sapt_ind20(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg,
    const double *wa, const double *wb, const double *ka, const double *kb,
    const double *b_oo_a, const double *b_ov_a, const double *b_oo_b, const double *b_ov_b,
    double *c_a, double *c_b, gdft_sapt_res *out) {
    const int64_t nao = in->nao, nfit = in->nfit;
    const int64_t oa = in->oa, va = in->va, ob = in->ob, vb = in->vb;
    const double flr = cfg->denom_flr;
    const gdft_mark mk = gdft_arena_mark();

    double e20_ind_u = 0.0, e20_ind_r = 0.0;
    if (va > 0) {
        double *w_ov = gdft_take((size_t)(oa * va) * sizeof(double));
        double *rhs = gdft_take((size_t)(oa * va) * sizeof(double));
        sapt_ao_mo(bl, nao, oa, va, wb, in->ca_o, in->ca_v, w_ov);
        for (int64_t a = 0; a < oa; a++)
            for (int64_t r = 0; r < va; r++) {
                const double wv = w_ov[a * va + r];
                rhs[a * va + r] = -wv;
                double d = in->ea_o[a] - in->ea_v[r];
                if (fabs(d) < flr)
                    d = (d >= 0.0) ? flr : -flr;
                e20_ind_u += 2.0 * wv * wv / d;
            }
        sapt_cphf_ctx ctx = { bl, nao, nfit, oa, va, in->ca_o, in->ca_v, in->ea_o, in->ea_v, in->df_b, b_oo_a, b_ov_a, cfg->nthreads };
        int rc = sapt_solve_cphf(&ctx, cfg, rhs, c_a, &out->cphf_iters_a);
        if (rc != 0) {
            gdft_arena_free(mk);
            return rc;
        }
        e20_ind_r += 2.0 * sapt_dot(oa * va, w_ov, c_a);
    }
    if (vb > 0) {
        double *w_ov = gdft_take((size_t)(ob * vb) * sizeof(double));
        double *rhs = gdft_take((size_t)(ob * vb) * sizeof(double));
        sapt_ao_mo(bl, nao, ob, vb, wa, in->cb_o, in->cb_v, w_ov);
        for (int64_t b = 0; b < ob; b++)
            for (int64_t s = 0; s < vb; s++) {
                const double wv = w_ov[b * vb + s];
                rhs[b * vb + s] = -wv;
                double d = in->eb_o[b] - in->eb_v[s];
                if (fabs(d) < flr)
                    d = (d >= 0.0) ? flr : -flr;
                e20_ind_u += 2.0 * wv * wv / d;
            }
        sapt_cphf_ctx ctx = { bl, nao, nfit, ob, vb, in->cb_o, in->cb_v, in->eb_o, in->eb_v, in->df_b, b_oo_b, b_ov_b, cfg->nthreads };
        int rc = sapt_solve_cphf(&ctx, cfg, rhs, c_b, &out->cphf_iters_b);
        if (rc != 0) {
            gdft_arena_free(mk);
            return rc;
        }
        e20_ind_r += 2.0 * sapt_dot(ob * vb, w_ov, c_b);
    }
    out->e20_ind = e20_ind_u;
    out->e20_ind_r = e20_ind_r;
    out->e20_exch_ind_r =
        sapt_exch_ind_one(bl, nao, nfit, oa, va, ob, in->ca_o, in->ca_v, in->ea_o, in->ea_v,
            c_a, in->cb_o, in->ovlp, in->df_b, wa, wb, ka, kb, cfg->exch_s2)
        + sapt_exch_ind_one(bl, nao, nfit, ob, vb, oa, in->cb_o, in->cb_v, in->eb_o, in->eb_v,
            c_b, in->ca_o, in->ovlp, in->df_b, wb, wa, kb, ka, cfg->exch_s2);
    gdft_arena_free(mk);
    return 0;
}

static int sapt_validate(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_res *out) {
    if (!bl || !bl->dgemm || !bl->dgesv || !bl->dsyevd || !in || !out)
        return -1;
    if (in->nao <= 0 || in->nfit <= 0 || in->oa <= 0 || in->ob <= 0 || in->va < 0 || in->vb < 0)
        return -1;
    if (in->ncore_a < 0 || in->ncore_a >= in->oa || in->ncore_b < 0 || in->ncore_b >= in->ob)
        return -1;
    if (!in->ca_o || !in->ea_o || !in->cb_o || !in->eb_o || !in->ovlp
        || !in->va_nuc || !in->vb_nuc || !in->df_b)
        return -1;
    if ((in->va > 0 && (!in->ca_v || !in->ea_v)) || (in->vb > 0 && (!in->cb_v || !in->eb_v)))
        return -1;
    return 0;
}

void gdft_sapt_cfg_init(gdft_sapt_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->cphf_tol = 1e-10;
    cfg->cphf_res_slop = 10.0;
    cfg->cphf_diag_flr = 1e-12;
    cfg->cphf_dir_flr = 1e-14;
    cfg->cphf_rank_flr = 1e-12;
    cfg->denom_flr = 1e-12;
    cfg->cphf_max_iter = 64;
    cfg->cphf_subspace = 32;
    cfg->freeze_core = 1;
    cfg->level = GDFT_SAPT0;
    cfg->use_delta_hf = 1;
    cfg->exch_s2 = 0;
    cfg->nthreads = 0;
}

static gdft_sapt_cfg sapt_resolve_cfg(const gdft_sapt_cfg *cfg) {
    gdft_sapt_cfg def;
    gdft_sapt_cfg_init(&def);
    if (!cfg)
        return def;
    gdft_sapt_cfg out = *cfg;
    if (out.cphf_tol <= 0.0) out.cphf_tol = def.cphf_tol;
    if (out.cphf_res_slop < 1.0) out.cphf_res_slop = def.cphf_res_slop;
    if (out.cphf_diag_flr <= 0.0) out.cphf_diag_flr = def.cphf_diag_flr;
    if (out.cphf_dir_flr <= 0.0) out.cphf_dir_flr = def.cphf_dir_flr;
    if (out.cphf_rank_flr <= 0.0) out.cphf_rank_flr = def.cphf_rank_flr;
    if (out.denom_flr <= 0.0) out.denom_flr = def.denom_flr;
    if (out.cphf_max_iter <= 0) out.cphf_max_iter = def.cphf_max_iter;
    if (out.cphf_subspace <= 0) out.cphf_subspace = def.cphf_subspace;
    return out;
}

/* Core SAPT driver with optional orbital-pair and CPHF amplitude exports for F-SAPT0. */
static int sapt_core(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg_in,
    gdft_sapt_res *out, double *exch_ab_out, double *disp_ab_out, double *exch_disp_ab_out,
    double *c_ind_a_out, double *c_ind_b_out) {
    if (sapt_validate(bl, in, out) != 0)
        return -1;
    const gdft_sapt_cfg rcfg = sapt_resolve_cfg(cfg_in);
    const gdft_sapt_cfg *cfg = &rcfg;
    memset(out, 0, sizeof(*out));
    out->e_hf_int = in->e_hf_int;

    const int64_t nao = in->nao, nn = nao * nao, nfit = in->nfit;
    const int64_t oa = in->oa, va = in->va, ob = in->ob, vb = in->vb;
    const int64_t fa = cfg->freeze_core ? in->ncore_a : 0;
    const int64_t fb = cfg->freeze_core ? in->ncore_b : 0;
    const int64_t oa_act = oa - fa, ob_act = ob - fb;
    const gdft_mark mk = gdft_arena_mark();

    double *pa = gdft_take((size_t)nn * sizeof(double));
    double *pb = gdft_take((size_t)nn * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, oa, 1.0, in->ca_o, oa, in->ca_o, oa, 0.0, pa, nao);
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, ob, 1.0, in->cb_o, ob, in->cb_o, ob, 0.0, pb, nao);

    double *wa = gdft_take((size_t)nn * sizeof(double));
    double *wb = gdft_take((size_t)nn * sizeof(double));
    double *ka = gdft_take((size_t)nn * sizeof(double));
    double *kb = gdft_take((size_t)nn * sizeof(double));
    int rc = 0;
    {
        const gdft_mark mk_e1 = gdft_arena_mark();
        double *ja = gdft_take((size_t)nn * sizeof(double));
        double *jb = gdft_take((size_t)nn * sizeof(double));
        sapt_df_j(bl, nfit, nao, in->df_b, pa, ja);
        sapt_df_k_occ(bl, nfit, nao, oa, in->df_b, in->ca_o, ka);
        sapt_df_j(bl, nfit, nao, in->df_b, pb, jb);
        sapt_df_k_occ(bl, nfit, nao, ob, in->df_b, in->cb_o, kb);
        for (int64_t i = 0; i < nn; i++) {
            wa[i] = in->va_nuc[i] + 2.0 * ja[i];
            wb[i] = in->vb_nuc[i] + 2.0 * jb[i];
        }
        out->e10_elst = in->enuc_ab + 2.0 * sapt_trace_ab(nao, pa, in->vb_nuc)
            + 2.0 * sapt_trace_ab(nao, pb, in->va_nuc) + 4.0 * sapt_trace_ab(nao, pa, jb);
        double *sab = gdft_take((size_t)(oa * ob) * sizeof(double));
        sapt_ao_mo(bl, nao, oa, ob, in->ovlp, in->ca_o, in->cb_o, sab);
        rc = sapt_exch10(bl, in, pa, wa, wb, ka, kb, sab, &out->e10_exch, &out->e10_exch_s2, exch_ab_out);
        gdft_arena_free(mk_e1);
    }
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }

    double *b_ov_a = gdft_take((size_t)(nfit * oa * (va > 0 ? va : 1)) * sizeof(double));
    double *b_ov_b = gdft_take((size_t)(nfit * ob * (vb > 0 ? vb : 1)) * sizeof(double));
    if (va > 0)
        sapt_df_mo(bl, nfit, nao, oa, va, in->df_b, in->ca_o, in->ca_v, b_ov_a);
    if (vb > 0)
        sapt_df_mo(bl, nfit, nao, ob, vb, in->df_b, in->cb_o, in->cb_v, b_ov_b);

    const int need_2p3 = (cfg->level == GDFT_SAPT2P3);
    const gdft_mark mk_ind = gdft_arena_mark();
    double *b_oo_a = gdft_take((size_t)(nfit * oa * oa) * sizeof(double));
    double *b_oo_b = gdft_take((size_t)(nfit * ob * ob) * sizeof(double));
    sapt_df_mo(bl, nfit, nao, oa, oa, in->df_b, in->ca_o, in->ca_o, b_oo_a);
    sapt_df_mo(bl, nfit, nao, ob, ob, in->df_b, in->cb_o, in->cb_o, b_oo_b);

    double *c_a = c_ind_a_out ? c_ind_a_out : gdft_take_zeros((size_t)(oa * (va > 0 ? va : 1)) * sizeof(double));
    double *c_b = c_ind_b_out ? c_ind_b_out : gdft_take_zeros((size_t)(ob * (vb > 0 ? vb : 1)) * sizeof(double));
    rc = sapt_ind20(bl, in, cfg, wa, wb, ka, kb, b_oo_a, b_ov_a, b_oo_b, b_ov_b, c_a, c_b, out);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }

    const double e10_exch_use = cfg->exch_s2 ? out->e10_exch_s2 : out->e10_exch;
    out->delta_hf = in->e_hf_int - (out->e10_elst + e10_exch_use + out->e20_ind_r + out->e20_exch_ind_r);
    if (!need_2p3)
        gdft_arena_free(mk_ind);

    const double *b_ar_act = b_ov_a;
    const double *b_bs_act = b_ov_b;
    if (fa > 0 && oa_act > 0 && va > 0) {
        double *tmp_a = gdft_take((size_t)(nfit * oa_act * va) * sizeof(double));
        for (int64_t q = 0; q < nfit; q++)
            memcpy(tmp_a + q * oa_act * va, b_ov_a + (q * oa + fa) * va, (size_t)(oa_act * va) * sizeof(double));
        b_ar_act = tmp_a;
    }
    if (fb > 0 && ob_act > 0 && vb > 0) {
        double *tmp_b = gdft_take((size_t)(nfit * ob_act * vb) * sizeof(double));
        for (int64_t q = 0; q < nfit; q++)
            memcpy(tmp_b + q * ob_act * vb, b_ov_b + (q * ob + fb) * vb, (size_t)(ob_act * vb) * sizeof(double));
        b_bs_act = tmp_b;
    }

    double *t_disp = (need_2p3 && oa_act > 0 && ob_act > 0 && va > 0 && vb > 0)
        ? gdft_take((size_t)(oa_act * va * ob_act * vb) * sizeof(double))
        : NULL;
    sapt_disp20(bl, in, cfg, fa, fb, wa, wb, b_ar_act, b_bs_act,
        &out->e20_disp, &out->e20_exch_disp, disp_ab_out, exch_disp_ab_out, t_disp);

    if (need_2p3 && t_disp) {
        rc = sapt_corr_2p3(bl, in, cfg, fa, fb, wa, wb, ka, kb,
            b_oo_a, b_ov_a, b_oo_b, b_ov_b, b_ar_act, b_bs_act, c_a, c_b, t_disp, out);
        if (rc != 0) {
            gdft_arena_free(mk);
            return rc;
        }
    }

    out->e_elst = out->e10_elst + out->e12_elst_r;
    out->e_exch = e10_exch_use + out->e11_exch + out->e12_exch;
    out->e_ind = out->e20_ind_r + out->e20_exch_ind_r
        + (cfg->use_delta_hf ? out->delta_hf : 0.0) + out->e22_ind + out->e22_exch_ind;
    out->e_disp = out->e20_disp + out->e20_exch_disp + out->e21_disp + out->e22_disp + out->e30_disp;
    out->e_tot = out->e_elst + out->e_exch + out->e_ind + out->e_disp;
    gdft_arena_free(mk);
    return 0;
}

int gdft_sapt_run(const gdft_blas *bl, const gdft_sapt_in *in, const gdft_sapt_cfg *cfg, gdft_sapt_res *out) {
    GDFT_SPAN_FN("eda");
    return sapt_core(bl, in, cfg, out, NULL, NULL, NULL, NULL, NULL);
}

/* Build per-fragment densities and electrostatic potentials, and compute pairwise F-SAPT0 electrostatics. */
static void sapt_fsapt_elst(const gdft_blas *bl, const gdft_fsapt_in *in,
    double *w_fa, double *w_fb, double *elst_out) {
    const gdft_sapt_in *b = in->base;
    const int64_t nao = b->nao, nn = nao * nao, nfit = b->nfit;
    const int64_t oa = b->oa, ob = b->ob, nfa = in->nfrag_a, nfb = in->nfrag_b;
    const gdft_mark mk = gdft_arena_mark();
    double *p_fa = gdft_take_zeros((size_t)(nfa * nn) * sizeof(double));
    double *p_fb = gdft_take_zeros((size_t)(nfb * nn) * sizeof(double));
    double *j_fa = gdft_take((size_t)(nfa * nn) * sizeof(double));
    double *j_fb = gdft_take((size_t)(nfb * nn) * sizeof(double));

    for (int64_t fi = 0; fi < nfa; fi++) {
        double *pi = p_fa + fi * nn;
        for (int64_t a = 0; a < oa; a++) {
            const double w = in->wa[a * nfa + fi];
            if (w == 0.0)
                continue;
            for (int64_t mu = 0; mu < nao; mu++)
                for (int64_t nu = 0; nu < nao; nu++)
                    pi[mu * nao + nu] += w * b->ca_o[mu * oa + a] * b->ca_o[nu * oa + a];
        }
        sapt_df_j(bl, nfit, nao, b->df_b, pi, j_fa + fi * nn);
        for (int64_t k = 0; k < nn; k++)
            w_fa[fi * nn + k] = in->va_frag[fi * nn + k] + 2.0 * j_fa[fi * nn + k];
    }
    for (int64_t fj = 0; fj < nfb; fj++) {
        double *pj = p_fb + fj * nn;
        for (int64_t bi = 0; bi < ob; bi++) {
            const double w = in->wb[bi * nfb + fj];
            if (w == 0.0)
                continue;
            for (int64_t mu = 0; mu < nao; mu++)
                for (int64_t nu = 0; nu < nao; nu++)
                    pj[mu * nao + nu] += w * b->cb_o[mu * ob + bi] * b->cb_o[nu * ob + bi];
        }
        sapt_df_j(bl, nfit, nao, b->df_b, pj, j_fb + fj * nn);
        for (int64_t k = 0; k < nn; k++)
            w_fb[fj * nn + k] = in->vb_frag[fj * nn + k] + 2.0 * j_fb[fj * nn + k];
    }
    for (int64_t fi = 0; fi < nfa; fi++)
        for (int64_t fj = 0; fj < nfb; fj++)
            elst_out[fi * nfb + fj] = in->enuc_frag[fi * nfb + fj]
                + 2.0 * sapt_trace_ab(nao, p_fa + fi * nn, in->vb_frag + fj * nn)
                + 2.0 * sapt_trace_ab(nao, p_fb + fj * nn, in->va_frag + fi * nn)
                + 4.0 * sapt_trace_ab(nao, p_fa + fi * nn, j_fb + fj * nn);
    gdft_arena_free(mk);
}

/* Compute pairwise F-SAPT0 induction partition with exact sum rule. */
static void sapt_fsapt_ind(const gdft_blas *bl, const gdft_fsapt_in *in, const gdft_sapt_cfg *cfg,
    const double *w_fa, const double *w_fb, const double *c_a, const double *c_b,
    const gdft_sapt_res *tot, double *ind_out) {
    const gdft_sapt_in *b = in->base;
    const int64_t nao = b->nao, nn = nao * nao, oa = b->oa, va = b->va, ob = b->ob, vb = b->vb;
    const int64_t nfa = in->nfrag_a, nfb = in->nfrag_b;
    const gdft_mark mk = gdft_arena_mark();
    memset(ind_out, 0, (size_t)(nfa * nfb) * sizeof(double));
    if (va > 0) {
        double *w_ov = gdft_take((size_t)(oa * va) * sizeof(double));
        for (int64_t fj = 0; fj < nfb; fj++) {
            sapt_ao_mo(bl, nao, oa, va, w_fb + fj * nn, b->ca_o, b->ca_v, w_ov);
            for (int64_t a = 0; a < oa; a++) {
                const double e_af = 2.0 * sapt_dot(va, c_a + a * va, w_ov + a * va);
                for (int64_t fi = 0; fi < nfa; fi++)
                    ind_out[fi * nfb + fj] += in->wa[a * nfa + fi] * e_af;
            }
        }
    }
    if (vb > 0) {
        double *w_ov = gdft_take((size_t)(ob * vb) * sizeof(double));
        for (int64_t fi = 0; fi < nfa; fi++) {
            sapt_ao_mo(bl, nao, ob, vb, w_fa + fi * nn, b->cb_o, b->cb_v, w_ov);
            for (int64_t bi = 0; bi < ob; bi++) {
                const double e_bf = 2.0 * sapt_dot(vb, c_b + bi * vb, w_ov + bi * vb);
                for (int64_t fj = 0; fj < nfb; fj++)
                    ind_out[fi * nfb + fj] += in->wb[bi * nfb + fj] * e_bf;
            }
        }
    }
    const double ind_rem = tot->e_ind - tot->e20_ind_r;
    double abs_sum = 0.0;
    for (int64_t k = 0; k < nfa * nfb; k++)
        abs_sum += fabs(ind_out[k]);
    const double flr = cfg->denom_flr;
    if (abs_sum > flr) {
        for (int64_t k = 0; k < nfa * nfb; k++)
            ind_out[k] += ind_rem * (fabs(ind_out[k]) / abs_sum);
    } else {
        const double share = ind_rem / (double)(nfa * nfb);
        for (int64_t k = 0; k < nfa * nfb; k++)
            ind_out[k] += share;
    }
    gdft_arena_free(mk);
}

int gdft_fsapt_run(const gdft_blas *bl, const gdft_fsapt_in *in, const gdft_sapt_cfg *cfg, gdft_fsapt_res *out) {
    GDFT_SPAN_FN("eda");
    if (!bl || !in || !in->base || !out || in->nfrag_a <= 0 || in->nfrag_b <= 0
        || !in->wa || !in->wb || !in->va_frag || !in->vb_frag || !in->enuc_frag
        || !out->elst || !out->exch || !out->ind || !out->disp || !out->total)
        return -1;

    gdft_sapt_cfg lcfg = sapt_resolve_cfg(cfg);
    lcfg.level = GDFT_SAPT0;
    lcfg.exch_s2 = 0;

    const gdft_sapt_in *b = in->base;
    if (sapt_validate(bl, b, &out->tot) != 0)
        return -1;
    const int64_t nao = b->nao, nn = nao * nao, oa = b->oa, va = b->va, ob = b->ob, vb = b->vb;
    const int64_t fa = lcfg.freeze_core ? b->ncore_a : 0;
    const int64_t fb = lcfg.freeze_core ? b->ncore_b : 0;
    const int64_t oa_act = oa - fa, ob_act = ob - fb, nfa = in->nfrag_a, nfb = in->nfrag_b;
    const gdft_mark mk = gdft_arena_mark();

    double *exch_ab = gdft_take_zeros((size_t)(oa * ob) * sizeof(double));
    double *disp_ab = gdft_take_zeros((size_t)((oa_act * ob_act > 0 ? oa_act * ob_act : 1)) * sizeof(double));
    double *exd_ab = gdft_take_zeros((size_t)((oa_act * ob_act > 0 ? oa_act * ob_act : 1)) * sizeof(double));
    double *c_a = gdft_take_zeros((size_t)(oa * (va > 0 ? va : 1)) * sizeof(double));
    double *c_b = gdft_take_zeros((size_t)(ob * (vb > 0 ? vb : 1)) * sizeof(double));

    int rc = sapt_core(bl, b, &lcfg, &out->tot, exch_ab, disp_ab, exd_ab, c_a, c_b);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }

    double *w_fa = gdft_take((size_t)(nfa * nn) * sizeof(double));
    double *w_fb = gdft_take((size_t)(nfb * nn) * sizeof(double));
    sapt_fsapt_elst(bl, in, w_fa, w_fb, out->elst);

    double *tmp_eb = gdft_take((size_t)(nfa * ob) * sizeof(double));
    sapt_gemm(bl, TRANS, NO_TRANS, nfa, ob, oa, 1.0, in->wa, nfa, exch_ab, ob, 0.0, tmp_eb, ob);
    sapt_gemm(bl, NO_TRANS, NO_TRANS, nfa, nfb, ob, 1.0, tmp_eb, ob, in->wb, nfb, 0.0, out->exch, nfb);

    memset(out->disp, 0, (size_t)(nfa * nfb) * sizeof(double));
    if (oa_act > 0 && ob_act > 0) {
        double *dtot = gdft_take((size_t)(oa_act * ob_act) * sizeof(double));
        for (int64_t k = 0; k < oa_act * ob_act; k++)
            dtot[k] = disp_ab[k] + exd_ab[k];
        double *tmp_db = gdft_take((size_t)(nfa * ob_act) * sizeof(double));
        sapt_gemm(bl, TRANS, NO_TRANS, nfa, ob_act, oa_act, 1.0, in->wa + fa * nfa, nfa, dtot, ob_act, 0.0, tmp_db, ob_act);
        sapt_gemm(bl, NO_TRANS, NO_TRANS, nfa, nfb, ob_act, 1.0, tmp_db, ob_act, in->wb + fb * nfb, nfb, 0.0, out->disp, nfb);
    }

    sapt_fsapt_ind(bl, in, &lcfg, w_fa, w_fb, c_a, c_b, &out->tot, out->ind);
    for (int64_t k = 0; k < nfa * nfb; k++)
        out->total[k] = out->elst[k] + out->exch[k] + out->ind[k] + out->disp[k];

    gdft_arena_free(mk);
    return 0;
}

double gdft_sapt_rhf_energy(const gdft_blas *bl, int64_t nao, int64_t nfit, int64_t nocc,
    const double *c_o, const double *hcore, const double *df_b, double enuc) {
    GDFT_SPAN_FN("eda");
    if (!bl || !bl->dgemm || nao <= 0 || nfit <= 0 || nocc <= 0 || !c_o || !hcore || !df_b)
        return enuc;
    const int64_t nn = nao * nao;
    const gdft_mark mk = gdft_arena_mark();
    double *p = gdft_take((size_t)nn * sizeof(double));
    double *j = gdft_take((size_t)nn * sizeof(double));
    double *k = gdft_take((size_t)nn * sizeof(double));
    sapt_gemm(bl, NO_TRANS, TRANS, nao, nao, nocc, 1.0, c_o, nocc, c_o, nocc, 0.0, p, nao);
    sapt_df_j(bl, nfit, nao, df_b, p, j);
    sapt_df_k_occ(bl, nfit, nao, nocc, df_b, c_o, k);
    double e2 = 0.0;
    for (int64_t i = 0; i < nn; i++)
        e2 += p[i] * (2.0 * j[i] - k[i]);
    const double e_tot = enuc + 2.0 * sapt_trace_ab(nao, p, hcore) + e2;
    gdft_arena_free(mk);
    return e_tot;
}
