#pragma once
/* Density-fitted MP2 (RMP2 and UMP2) correlation energy and analytic nuclear gradient in float32. */
#include "../../../include/gdft/gdft_fit.h"
#include "../../../include/gdft/gdft_pg.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../hess/hess.h"
#include "../priv.h"
#include "../../../include/gdft/gdft_arena.h"
#include <stdio.h>
#include <stdlib.h>

static inline int mp2_blas_single(const gdft_blas *bl, int active) {
    const int saved = (active && bl->get_threads) ? bl->get_threads() : 0;
    if (active && bl->set_threads)
        bl->set_threads(1);
    return saved;
}

static inline void mp2_blas_restore(const gdft_blas *bl, int saved) {
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
}

/* Materialize V^(coord) (naux, naux) from compact 2c derivative table v2_raw (3, naux, naux). */
static inline void mp2_v2d_fill(const double *restrict v2_raw, const int64_t *restrict aux_atm, int64_t naux,
    int64_t coord, double *restrict vx) {
    const int64_t A = coord / 3, k = coord % 3;
    memset(vx, 0, (size_t)(naux * naux) * sizeof(double));
    const double *restrict dk = v2_raw + k * naux * naux;
    for (int64_t p = 0; p < naux; p++) {
        if (aux_atm[p] != A)
            continue;
        const double *restrict dp = dk + p * naux;
        double *restrict vxp = vx + p * naux;
        for (int64_t q = 0; q < naux; q++) {
            const double v = -dp[q];
            vxp[q] += v;
            vx[q * naux + p] += v;
        }
    }
}

/* Compute out += alpha * V^(coord) * vec in O(naux_A * naux) directly from v2_raw (3, naux, naux). */
static inline void mp2_v2d_axpy_mv(const double *restrict v2_raw, const int64_t *restrict aux_atm, int64_t naux,
    int64_t coord, double alpha, const double *restrict vec, double *restrict out) {
    const int64_t A = coord / 3, k = coord % 3;
    const double *restrict dk = v2_raw + k * naux * naux;
    for (int64_t p = 0; p < naux; p++) {
        if (aux_atm[p] != A)
            continue;
        const double *restrict dp = dk + p * naux;
        const double vp = vec[p];
        double acc = 0.0;
        for (int64_t q = 0; q < naux; q++) {
            const double v = -dp[q];
            acc += v * vec[q];
            out[q] += alpha * v * vp;
        }
        out[p] += alpha * acc;
    }
}

/* Contract sum_{p,q} mx[p,q] * V^(coord)[p,q] in O(naux_A * naux) directly from v2_raw (3, naux, naux). */
static inline double mp2_v2d_dot(const double *restrict v2_raw, const int64_t *restrict aux_atm, int64_t naux,
    int64_t coord, const double *restrict mx) {
    const int64_t A = coord / 3, k = coord % 3;
    const double *restrict dk = v2_raw + k * naux * naux;
    double acc = 0.0;
    for (int64_t p = 0; p < naux; p++) {
        if (aux_atm[p] != A)
            continue;
        const double *restrict dp = dk + p * naux;
        const double *restrict mp = mx + p * naux;
        double s = 0.0;
        for (int64_t q = 0; q < naux; q++)
            s += (mp[q] + mx[q * naux + p]) * dp[q];
        acc -= s;
    }
    return acc;
}
#ifdef _OPENMP
#include <omp.h>

#endif

#define _MP2_GRAD_TOL 1e-11
/* Symmetric-packed gdft_metfac_rx for symmetric (naux, n, n) AO weight tensors (2x fewer columns). */
static inline void mp2_metfac_rx_sym(const gdft_blas *bl, const gdft_metfac *mf, int64_t n, double *wts, int nthreads) {
    const int64_t naux = mf->naux, nn = n * n, npair = n * (n + 1) / 2;
    if (!mf->low || n < 32) {
        gdft_metfac_rx(bl, mf, nn, wts, nthreads);
        return;
    }
    double *tri = gdft_big_alloc((size_t)(naux * npair) * sizeof(double));
    if (!tri) {
        gdft_metfac_rx(bl, mf, nn, wts, nthreads);
        return;
    }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
    for (int64_t q = 0; q < naux; q++) {
        const double *restrict src = wts + q * nn;
        double *restrict dst = tri + q * npair;
        int64_t idx = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(dst + idx, src + mu * n + mu, (size_t)(n - mu) * sizeof(double));
            idx += n - mu;
        }
    }
    gdft_metfac_rx(bl, mf, npair, tri, nthreads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
    for (int64_t q = 0; q < naux; q++) {
        const double *restrict src = tri + q * npair;
        double *restrict dst = wts + q * nn;
        int64_t idx = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            dst[mu * n + mu] = src[idx++];
            for (int64_t nu = mu + 1; nu < n; nu++) {
                const double v = src[idx++];
                dst[mu * n + nu] = v;
                dst[nu * n + mu] = v;
            }
        }
    }
    gdft_big_free(tri);
}


/* stage hook of the Hessian for tests/test_mp2_parts.c, which includes this file; the library defines none */
#ifndef GDFT_MP2_PROBE
#define GDFT_MP2_PROBE(tag, ctx)
#define GDFT_MP2_PROBE_AT(name, at, type, data, cnt)
#endif

/* Transform DF store (nfit, n, n) into B_ia (o, nfit, v) for one spin channel, transforming by C_occ first. */

enum { _MP2_PTR_RINV = 4 };

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    const gdft_cphf_nuc *nuc;
    const gdft_blas *bl;
    const gdft_cint *ci;
    const gdft_dfit *d;
    const gdft_dfit *df_jk;
    const gdft_dfit *df_ri;
    int nthreads, ns, natm;
    int64_t n, nmo, nn, nfit, naux, nfit_jk, naux_jk, nx, core, dim;
    int64_t O[2], o[2], v[2], off[3];
    int64_t o_max, v_max, oa_max;
    int64_t nu, nx_u;
    int nabel;
    int *u_map, *rep_atm, *atm_orbit, *atm_g, *perm;
    double *r_mat;
    double *h_u;
    double c_os, c_ss;
    int64_t ov_blk;
    int stream_ov;

    double *b_ov[2], *gamma[2], *p_oo[2], *p_vv[2], *y_pi[2], *y_pa[2];
    double *p_oo_full[2], *p_unrel[2], *v_unrel[2], *p_tot[2], *v_tot[2];
    double *m_fit, *l_ov, *rhs, *z_sol, *p_tot_sum, *w_mp2, *xc_map, *xc_ground;
    double *wts_fit, *wts, *metric_f, *g_aux[2];
    double *wts_fit_jk, *wts_jk, *metric_f_jk, *metric_d_jk;
    double *metric_d, *c_mp2, *c_scf;

    double *h_mp2;
    double *h_d, *v2_d, *v2_d_jk, *b_ov_exp[2], *x_occ_exp[2], *x_vrt_exp[2];
    int64_t *aux_atm, *aux_atm_jk;

    double *rhs_z, *z_d, *p_tot_x_sum, *p_tot_x_s, *w_mp2_x, *gamma_x_all[2];
    double *m_fit_x_all, *c_mp2_x_all, *c_scf_x_all, *d_scf_x_all;
    double *p_unrel_x_all, *cx_all, *p_oo_full_x_all, *p_vv_x_all, *y_pi_x_all, *y_pa_x_all;
    double *vtot_exp_all, *vxc_exp_d, *fxc_ptot_exp, *a_oo[2], *a_vv[2];
    double *first_t_ri, *first_t_jk;
} mp2_hess_ctx;

int build_bov_slice(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o_tot,
    int64_t i0, int64_t ni, int64_t v, const double *store, const double *C, double *b_ov, int nthreads);
int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const double *store, const double *C, double *b_ov, int nthreads);
int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *p_ao, const double *xc_map, double *const *v_out);
int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nx, const double *p_all_xs, const double *xc_map, double *v_out_xs);
int mp2_metric_to_aux(const gdft_blas *bl, const gdft_metfac *mf, const double *m_fit, double scale,
    double *metric, int nthreads);
int mp2_pdm_rmp2_scs(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double c_os, double c_ss, double *p_oo, double *p_vv, double *gamma, int nthreads);
int mp2_pdm_rmp2(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double *p_oo, double *p_vv, double *gamma, int nthreads);
int mp2_pdm_ump2(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o, const int64_t *v,
    const double *eps, const double *const *b_ov, double *const *p_oo, double *const *p_vv, double *const *gamma,
    int nthreads);
int mp2_xc_setup(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    double **xc_map_out, double **xc_ground_out);
int mp2_lagrangian(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, double *const *p_oo, double *const *p_vv,
    double *const *gamma, double **y_pi, double **y_pa, double *l_ov, double *const *p_oo_full,
    double *const *p_unrel);
int mp2_weighted_dens(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, double *const *p_oo_full, double *const *p_vv,
    double *const *y_pi, double *const *y_pa, const double *z_sol, double *const *v_tot, double *w_mp2);
void mp2_chol_gauge(const gdft_blas *bl, const gdft_metfac *mf, const double *vx, double *work, double *out);
void mp2_chol_gauge_atm(const gdft_blas *bl, const gdft_metfac *mf, const double *vx, int64_t p0, int64_t p1, double *work, double *out);
void mp2_hess_finalize(int natm, int64_t nx, double wt, double *h_mp2, double *hess);
int mp2_select_aux_roles(const gdft_wfn *w, const gdft_dfit **df_jk, const gdft_dfit **df_ri);
int mp2_hess_contract(mp2_hess_ctx *ctx, double wt, double *hess, double *dipd);
int mp2_hess_contract_gammax_batch(mp2_hess_ctx *restrict ctx, int64_t x0, int64_t xw, double *const *restrict gx_b);
int gdft_mp2_hess_ext(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, double wt, double c_os, double c_ss, double *hess, double *dipd);
int mp2_hess_ptotx_wmp2x(mp2_hess_ctx *ctx);

/* Minimax Laplace-Transformed DF-MP2 (O(N^4) opposite-spin and SOS-MP2) */
int gdft_mp2_laplace_quad(double r_ratio, int ntau, double *t_out, double *w_out);
int gdft_mp2_os_ss_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_os, double *e_ss);
int gdft_lt_dfmp2_energy(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ntau, double *e_os);
int gdft_sos_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double c_os, int ntau, double *e_sos);

/* Local Pair Natural Orbital MP2 (DLPNO-MP2) options, diagnostics, and driver */
typedef struct {
    double t_cut_pairs; /* pair prescreening threshold (Normal 1e-4, Tight 1e-5) */
    double t_cut_pno;   /* PNO occupation threshold (Normal 3.33e-7, Tight 1e-7) */
    double t_cut_do;    /* differential-overlap domain threshold (Normal 1e-2, Tight 3e-3) */
    double t_cut_mkn;   /* Mulliken atomic population threshold (Normal 1e-3, Tight 1e-4) */
    int max_iter;       /* max PNO-LMP2 iterations (<= 0 uses 40) */
    double conv;        /* LMP2 energy convergence tolerance (<= 0 uses 1e-8) */
} gdft_dlpno_mp2_opts;

typedef struct {
    double e_corr;      /* total DLPNO-MP2 correlation energy */
    double e_strong;    /* converged iterative PNO-LMP2 strong-pair energy */
    double e_pno_corr;  /* semicanonical PNO truncation correction */
    double e_weak;      /* weak-pair energy */
    int n_pairs_tot;    /* total unique occupied pairs */
    int n_pairs_strong; /* surviving strong pairs */
    int n_pairs_weak;   /* weak pairs */
    double avg_pao;     /* average PAO domain size per strong pair */
    double avg_pno;     /* average PNO count per strong pair */
    int lmp2_iters;     /* PNO-LMP2 iterations performed */
    int boys_iters;     /* Foster-Boys localization sweeps */
} gdft_dlpno_mp2_stats;

int gdft_dlpno_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dlpno_mp2_opts *opts, double *e_corr, gdft_dlpno_mp2_stats *stats);
