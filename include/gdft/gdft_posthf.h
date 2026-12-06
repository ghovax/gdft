#pragma once
/* Next-generation post-HF, local correlation, F12, ISDF/THC, multireference, and embedding APIs. */
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double tcut_do;
    double tcut_mkn;
    double tcut_pairs;
    double tcut_pno;
    double tcut_cabs;
} gdft_smap_opts;

typedef struct {
    int64_t n_ip;
    int max_iter;
    double tol;
    double cut_blk;
} gdft_isdf_opts;

typedef struct {
    double gamma; /* Slater geminal exponent in bohr^-1 (default 1.0) */
    int ansatz;   /* 0: F12a, 1: F12b */
    int use_cabs_singles;
    int use_dlpno;
    double tcut_pno;
    double tcut_pairs;
} gdft_f12_opts;

typedef struct {
    double e_mp2;
    double e_f12;
    double e_cabs;
    double e_cc_f12;
    double e_tot_corr;
} gdft_f12_res;

typedef struct {
    int n_act_e;
    int n_act_o;
    double eps1;     /* variational heat-bath threshold (default 1e-4) */
    double eps2;     /* perturbative PT2 threshold (default 1e-7) */
    int max_dets;    /* maximum variational determinants (default 65536) */
    int max_iter;    /* macro iterations (default 12) */
    int n_roots;     /* number of states (default 1) */
} gdft_shci_opts;

typedef struct {
    double e_var;
    double e_pt2;
    double e_tot;
    int64_t n_dets;
    int64_t n_pt2_dets;
} gdft_shci_res;

typedef struct {
    int n_act_e;
    int n_act_o;
    int max_bond;    /* MPS bond dimension M (default 64) */
    int max_sweeps;  /* two-site DMRG sweeps (default 12) */
    double tol;      /* sweep energy convergence (default 1e-8) */
    double svd_cut;  /* singular value cutoff (default 1e-10) */
} gdft_dmrg_opts;

typedef struct {
    double e_dmrg;
    double e_tot;
    double max_trunc_err;
    int sweeps_done;
} gdft_dmrg_res;

typedef struct {
    int n_act_e;
    int n_act_o;
    int root;
} gdft_nevpt2_opts;

typedef struct {
    double e_cas;
    double e_sr_m2; /* S_r^(-2) */
    double e_si_p2; /* S_i^(+2) */
    double e_srs_m1;/* S_rs^(-1) */
    double e_sij_p1;/* S_ij^(+1) */
    double e_sir_0; /* S_ir^(0) */
    double e_s_p1p; /* S_i^(+1)' */
    double e_s_m1p; /* S_r^(-1)' */
    double e_s_0p;  /* S_ir^(0)' */
    double e_pt2;
    double e_tot;
} gdft_nevpt2_res;

typedef struct {
    int n_frag_atoms;
    const int *frag_atoms;
    double level_shift; /* Huzinaga / Manby-Miller projection shift (default 1e6 Ha) */
    int wft_method;     /* 0: MP2, 1: CCSD, 2: CCSD(T) */
} gdft_embed_opts;

typedef struct {
    int n_frag;
    const int *atom_frag; /* length natm: fragment index [0..n_frag-1] */
    int max_iter;
    double tol;
    int solver;           /* 0: FCI, 1: MP2 */
} gdft_dmet_opts;

typedef struct {
    double xyz[3];
    double charge;
    double alpha; /* isotropic atomic dipole polarizability in bohr^3 */
} gdft_qmmm_site;

typedef struct {
    int n_frag;
    const int *atom_frag; /* length natm: fragment index [0..n_frag-1] */
    int order;            /* 2: FMO2/EE-MBE(2), 3: EE-MBE(3) */
    int corr_method;      /* 0: SCF only, 1: MP2 */
    double r_cut_dimer;   /* bohr; <= 0 means all pairs */
    double r_cut_trimer;  /* bohr; <= 0 means all triples */
} gdft_fmo_opts;

#ifdef BOHR_ANG
/* Internal driver-level interfaces (available whenever src/drv/priv.h is included). */
static inline int gdft_1e_mat(const gdft_job *job, const gdft_mol *m, int64_t fn, double *out) {
    if (!job || !m || !fn || !out)
        return -1;
    const int64_t n = m->nao;
    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    const int64_t sh[2] = { 0, m->nbas };
    const int64_t w = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(fn, 0, w, out, m->ao_offs, sh, sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    return 0;
}

static inline int gdft_df_3idx(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *c1, int64_t m1, const double *c2, int64_t m2, double *out) {
    if (!w || !job || !m || !w->dfb || !c1 || !c2 || !out)
        return -1;
    const int64_t n = m->nao, nfit = w->df.nfit, nn = n * n;
    const gdft_blas *bl = job->bl;
    double *tmp = (double *)malloc((size_t)(n * m2) * sizeof(double));
    if (!tmp)
        return -1;
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m2, n, 1.0, w->dfb + P * nn, n, c2, m2, 0.0, tmp, m2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m1, m2, n, 1.0, c1, m1, tmp, m2, 0.0, out + P * m1 * m2, m2);
    }
    free(tmp);
    return 0;
}

typedef struct {
    int64_t n, o, npao, nbas, naux_sh, naux;
    int natm;
    int64_t *atm_off, *atm_idx;
    int64_t *ao_sh_off, *ao_sh_idx;
    int64_t *pao_off, *pao_idx;
    int64_t *aux_sh_off, *aux_sh_idx;
    double *doi_sh;
    int *aux_sh_atm;
    double *v2c;
    int64_t *ext_fn_cnt;
    int64_t *ext_sh_pos;
    double **g_lmo;
    void *opt_3c;
    int64_t w2, w3;
} gdft_smap;

int gdft_smap_init(gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *lmo_ao, const double *pao_ao, const int *pao_atm, const double *ovlp,
    int64_t o, int64_t npao, double t_cut_do, double t_cut_mkn);
void gdft_smap_free(gdft_smap *sm, const gdft_job *job);

/* Build local 3-center integrals B^P_{i, a_loc} and B^P_{j, a_loc} strictly on pair domain (i, j).
 * Caller supplies pre-allocated buffers or NULL to query required sizes via *nfit_ij_out. */
int gdft_smap_pair_b_ov(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_i, const double *lmo_j,
    const double *c_vir_ao, int64_t n_vloc,
    int64_t *nfit_ij_out, double *b_i_out, double *b_j_out,
    int64_t *aux_sh_buf, int64_t *n_aux_sh_out, double *rm12_out, int64_t *n_aux_fn_out);

/* Build local 3-center integrals B^P_{a_loc, b_loc} strictly on pair domain aux shells with precomputed rm12. */
int gdft_smap_pair_b_vv(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *c_vir_ao, int64_t n_vloc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_vv_out);

/* Build local 3-center integrals B^P_{k, l} for occupied orbitals k, l using pair domain aux shells. */
int gdft_smap_pair_b_oo(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_ao, const int64_t *occ_list, int64_t n_occ_loc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_oo_out);

/* Build local 3-center integrals B^P_{k, a_loc} for a list of occupied LMOs k on pair domain aux shells. */
int gdft_smap_pair_b_ov_multi(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_ao, const int64_t *occ_list, int64_t n_occ_loc,
    const double *c_vir_ao, int64_t n_vloc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_ov_out);

/* CVT-ISDF / THC context and builder (src/drv/local/isdf.c). */
typedef struct {
    int64_t n_ip;
    int64_t n_ao;
    int64_t n_mo;
    double *pts;    /* (n_ip, 3) interpolation points */
    double *x_ao;   /* (n_ao, n_ip) AO collocation values */
    double *x_mo;   /* (n_mo, n_ip) MO collocation values */
    double *z_mat;  /* (n_ip, n_ip) THC Coulomb core tensor */
} gdft_isdf_ctx;

int gdft_isdf_build(gdft_isdf_ctx *ctx, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, int64_t n_act_mo, const gdft_isdf_opts *opts);
void gdft_isdf_free(gdft_isdf_ctx *ctx);

/* Analytic DLPNO-MP2 gradient (src/drv/mp2/grad.c). */
int gdft_dlpno_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double tcut_pno, double tcut_pairs, double *e_corr_out, double *grad);

/* AO-Laplace-MP2 energy and analytic LT-MP2 gradient (src/drv/mp2/). */
int gdft_ao_lt_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ntau,
    double *e_os_out, double *e_ss_out, double *e_tot_out);
int gdft_lt_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int ntau, double c_os, double c_ss, double *e_corr_out, double *grad);
int gdft_lt_mp2_hess(const gdft_wfn *restrict w, const gdft_job *restrict job, const gdft_mol *restrict m,
    const gdft_grid *restrict grid, int ntau, double c_os, double c_ss, double *restrict hess);

/* Helper to convert CPU float64 <-> GPU Metal/MPS FP32 staging buffers (hardware FP32 boundary). */
static inline void gdft_posthf_d2f(const double *src, void *dst, size_t n) {
    float *out = (float *)dst;
    for (size_t i = 0; i < n; i++) out[i] = (float)src[i];
}
static inline void gdft_posthf_f2d(const void *src, double *dst, size_t n) {
    const float *in = (const float *)src;
    for (size_t i = 0; i < n; i++) dst[i] = (double)in[i];
}

/* 3-index DF-EOM-CCSD & DLPNO-STEOM-CCSD (src/drv/cc/eom.c). */
int gdft_eomcc_df_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res);
int gdft_dlpno_steom_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol,
    double tcut_pno, int nroots, double *exc_out);

/* F12 explicit correlation (src/drv/corr/f12.c). */
int gdft_mp2_f12_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_f12_opts *opts, gdft_f12_res *res);
int gdft_mp2_f12_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_f12_opts *opts, gdft_f12_res *res, double *grad);
int gdft_cc_f12_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int triples,
    const gdft_f12_opts *opts, gdft_f12_res *res);

/* Multireference solvers: SHCI, SC-NEVPT2, SA-CASSCF grad/NAC, QC-DMRG + analytic grads. */
int gdft_shci_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_shci_opts *opts, gdft_shci_res *res, double *rdm1_out, double *rdm2_out);
int gdft_nevpt2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_nevpt2_opts *opts, gdft_nevpt2_res *res);
int gdft_nevpt2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_nevpt2_opts *opts, gdft_nevpt2_res *res, double *grad);
int gdft_cas_sa_grad_nac(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int n_states, int state_i, int state_j, double *e_states_out,
    double *grad_i_out, double *grad_j_out, double *nac_ij_out);
int gdft_dmrg_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *rdm1_out, double *rdm2_out);
int gdft_dmrg_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *grad);

/* Embedding & Fragmentation: WFT-in-DFT, DMET, Polarizable QM/MM, FMO/EE-MBE. */
int gdft_embed_wft_dft(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_embed_opts *opts, double *e_tot_out, double *e_corr_out);
int gdft_dmet_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmet_opts *opts, double *e_tot_out, double *nelec_out);
int gdft_qmmm_pol_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_qmmm_site *sites, int n_sites, double *e_pol_out, double *dipoles_out, double *grad_qm_out);
int gdft_fmo_run(const gdft_job *job, const gdft_mol *m, const gdft_fmo_opts *opts,
    double *e_tot_out, double *e_corr_out);
#endif

/* V4 Periodic k-Point DF-MP2, k-dRPA, and k-G0W0/BSE with Analytic G=0 Head/Wing (F28). */
typedef struct {
    int nk[3];    /* Monkhorst-Pack k-mesh dimensions (default {1,1,1}) */
    int n_omega;  /* imaginary frequency quadrature points (default 16) */
    int do_mp2;   /* 1 = compute k-DF-MP2 correlation energy */
    int do_rpa;   /* 1 = compute k-dRPA correlation energy */
    int do_gw;    /* 1 = compute k-G0W0 band gap & k-BSE lowest exciton */
} gdft_pbc_posthf_cfg;

typedef struct {
    int nk;
    double e_hf;
    double e_kmp2;
    double e_krpa;
    double qp_homo;
    double qp_lumo;
    double gw_gap;
    double bse_e1;
    double eps_head;
} gdft_pbc_posthf_res;

int gdft_pbc_posthf_run(const gdft_job *job, const gdft_pbc_posthf_cfg *cfg, gdft_pbc_posthf_res *out);

#ifdef __cplusplus
}


#endif
