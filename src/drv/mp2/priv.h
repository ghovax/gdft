#pragma once
/* Density-fitted MP2 (RMP2 and UMP2) correlation energy and analytic nuclear gradient in float32. */
#include "../../../include/gdft/gdft_fit.h"
#include "../../../include/gdft/gdft_pg.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../hess/hess.h"
#include "../priv.h"
#include "gdft_arena.h"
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
#ifdef _OPENMP
#include <omp.h>

#endif

#define _MP2_GRAD_TOL 1e-13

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
    int nthreads, ns, natm;
    int64_t n, nmo, nn, nfit, naux, nx, core, dim;
    int64_t O[2], o[2], v[2], off[3];
    int64_t o_max, v_max, oa_max;
    int64_t nu, nx_u;
    int nabel;
    int *u_map, *rep_atm, *atm_orbit, *atm_g, *perm;
    double *r_mat;
    double *h_u;

    double *b_ov[2], *gamma[2], *p_oo[2], *p_vv[2], *y_pi[2], *y_pa[2];
    double *p_oo_full[2], *p_unrel[2], *v_unrel[2], *p_tot[2], *v_tot[2];
    double *m_fit, *l_ov, *rhs, *z_sol, *p_tot_sum, *w_mp2, *xc_map, *xc_ground;
    double *wts_fit, *wts, *metric_f, *g_aux[2];
    double *metric_d, *c_mp2, *c_scf;

    double *h_mp2;
    double *h_d, *v2_d, *b_ov_exp[2], *x_occ_exp[2], *x_vrt_exp[2];
    int64_t *aux_atm;

    double *rhs_z, *z_d, *p_tot_x_sum, *p_tot_x_s, *w_mp2_x, *gamma_x_all[2];
    double *m_fit_x_all, *c_mp2_x_all, *c_scf_x_all, *d_scf_x_all;
    double *p_unrel_x_all, *cx_all, *p_oo_full_x_all, *p_vv_x_all, *y_pi_x_all, *y_pa_x_all;
    double *vtot_exp_all, *vxc_exp_d, *fxc_ptot_exp, *a_oo[2], *a_vv[2];
} mp2_hess_ctx;

int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const double *store, const double *C, double *b_ov, int nthreads);
int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *p_ao, const double *xc_map, double *const *v_out);
int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nx, const double *p_all_xs, const double *xc_map, double *v_out_xs);
int mp2_metric_to_aux(const gdft_blas *bl, const gdft_metfac *mf, const double *m_fit, double scale,
    double *metric, int nthreads);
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
int mp2_hess_contract(mp2_hess_ctx *ctx, double wt, double *hess, double *dipd);
int mp2_hess_ptotx_wmp2x(mp2_hess_ctx *ctx);
