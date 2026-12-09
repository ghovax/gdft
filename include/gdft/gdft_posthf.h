#pragma once
/* Next-generation post-HF, local correlation, F12, ISDF/THC, multireference, and embedding APIs. */
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Screening and domain-construction options for local sparse maps. */
typedef struct {
    double tcut_do;
    double tcut_mkn;
    double tcut_pairs;
    double tcut_pno;
    double tcut_cabs;
} gdft_smap_opts;




/** @brief Configuration for semistochastic heat-bath configuration interaction (SHCI). */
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

/** @brief Configuration for density-matrix renormalization group (DMRG) active-space sweeps. */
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






/** @brief Configuration for fragment molecular orbital (FMO) and many-body expansion runs. */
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

/* Transform 3-center DF integrals into MO subspaces `c1` (m1 columns) and `c2` (m2 columns), writing `out`; returns 0 on success. */
static inline int gdft_df_3idx(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *c1, int64_t m1, const double *c2, int64_t m2, double *out) {
    if (!w || !job || !m || !w->dfb || !c1 || !c2 || !out)
        return -1;
    const int64_t n = m->nao, nfit = w->df.nfit, nn = n * n;
    const gdft_blas *bl = job->bl;
    const int is_pk = gdft_df_is_pk(w->dfb);
    double *tmp = (double *)malloc((size_t)(n * m2) * sizeof(double));
    double *bfull = is_pk ? (double *)malloc((size_t)nn * sizeof(double)) : NULL;
    if (!tmp || (is_pk && !bfull)) {
        free(tmp);
        free(bfull);
        return -1;
    }
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = gdft_df_slice_ptr(w->dfb, P, n, bfull);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m2, n, 1.0, bp, n, c2, m2, 0.0, tmp, m2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m1, m2, n, 1.0, c1, m1, tmp, m2, 0.0, out + P * m1 * m2, m2);
    }
    free(bfull);
    free(tmp);
    return 0;
}

/** @brief Compressed sparse-map index for local correlation orbital and pair domains. */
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

/* Initialize sparse domain-based local correlation maps `sm` from LMOs and PAOs with cutoffs `t_cut_do` and `t_cut_mkn`; returns 0 on success. */
int gdft_smap_init(gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *lmo_ao, const double *pao_ao, const int *pao_atm, const double *ovlp,
    int64_t o, int64_t npao, double t_cut_do, double t_cut_mkn);
/* Release all domain index maps and pair buffers owned by `sm`. */
void gdft_smap_free(gdft_smap *sm, const gdft_job *job);

/* Build local 3-center integrals B^P_{i, a_loc} and B^P_{j, a_loc} strictly on pair domain (i, j).
 * Caller supplies pre-allocated buffers or NULL to query required sizes via *nfit_ij_out. */
int gdft_smap_pair_b_ov(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_i, const double *lmo_j,
    const double *c_vir_ao, int64_t n_vloc,
    int64_t *nfit_ij_out, double *b_i_out, double *b_j_out,
    int64_t *aux_sh_buf, int64_t *n_aux_sh_out, double *rm12_out, int64_t *n_aux_fn_out);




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


/* Analytic DLPNO-MP2 gradient (src/drv/mp2/grad.c). */
int gdft_dlpno_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double tcut_pno, double tcut_pairs, double *e_corr_out, double *grad);

/**
 * @brief Options controlling local pair-natural-orbital truncation in DLPNO-CCSD and DLPNO-CCSD(T).
 */
typedef struct {
    double t_cut_pno;   /**< PNO occupation threshold (default 3.33e-7; TightPNO 1.0e-7). */
    double t_cut_pairs; /**< Strong-pair MP2 energy threshold in Hartree (default 1.0e-4). */
    int max_iter;       /**< Maximum CCSD amplitude iterations (default 100). */
    double conv;        /**< Amplitude residual convergence tolerance in Hartree (default 1.0e-7). */
} gdft_dlpno_cc_opts;

/**
 * @brief Diagnostics returned by `gdft_dlpno_cc_run`.
 */
typedef struct {
    double e_ccsd;        /**< DLPNO-CCSD correlation energy in Hartree (including weak-pair and PNO corrections). */
    double e_triples;     /**< Perturbative (T) correlation energy in Hartree (0 when triples == 0). */
    double e_corr;        /**< Total correlation energy (`e_ccsd + e_triples`) in Hartree. */
    double e_weak;        /**< Weak-pair semi-canonical MP2 correlation energy in Hartree. */
    double e_pno_corr;    /**< Semi-canonical MP2 PNO truncation correction in Hartree. */
    double avg_pno;       /**< Mean number of retained PNOs per strong pair. */
    int64_t n_pairs_tot;  /**< Total unique occupied pairs `o * (o + 1) / 2`. */
    int64_t n_pairs_str;  /**< Number of strong pairs treated at CCSD level. */
    int64_t n_pairs_weak; /**< Number of weak pairs treated at MP2 level. */
    int iters;            /**< Number of CCSD iterations performed. */
} gdft_dlpno_cc_stats;

/**
 * @brief Run closed-shell DLPNO-CCSD or DLPNO-CCSD(T) in pure C11 float64.
 *
 * Localizes active occupied orbitals via Foster-Boys, screens weak pairs via semi-canonical MP2,
 * constructs pair natural orbitals (PNOs) for strong pairs, solves PNO-projected CCSD equations
 * with DIIS, and optionally evaluates perturbative `(T)` triples.
 *
 * @param[in] w Converged closed-shell SCF wavefunction with density-fitting integrals.
 * @param[in] job Job configuration providing BLAS/libcint tables, thread count, and frozen core.
 * @param[in] m Molecular geometry and basis definition.
 * @param[in] triples Non-zero to evaluate perturbative `(T)` triples in addition to DLPNO-CCSD.
 * @param[in] opts Optional PNO truncation and convergence options (NULL selects defaults).
 * @param[out] e_corr Output total correlation energy in Hartree.
 * @param[out] stats Optional diagnostics struct (may be NULL).
 * @return 0 on success, or non-zero on invalid arguments or solver failure.
 */
int gdft_dlpno_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int triples,
    const gdft_dlpno_cc_opts *opts, double *e_corr, gdft_dlpno_cc_stats *stats);

/**
 * @brief Run closed-shell SCF followed by DLPNO-CCSD or DLPNO-CCSD(T) from a configured `gdft_job`.
 *
 * @param[in] job Configured closed-shell job (atoms, basis, auxiliary basis, BLAS/libcint tables).
 * @param[in] triples Non-zero to evaluate perturbative `(T)` triples in addition to DLPNO-CCSD.
 * @param[in] opts Optional PNO truncation and convergence options (NULL selects defaults).
 * @param[out] e_hf Output Hartree-Fock total energy in Hartree (may be NULL).
 * @param[out] e_corr Output DLPNO-CCSD or DLPNO-CCSD(T) correlation energy in Hartree.
 * @param[out] stats Optional diagnostics struct (may be NULL).
 * @return 0 on success, or non-zero on SCF or coupled-cluster failure.
 */
int gdft_dlpno_cc_sp(const gdft_job *job, int triples, const gdft_dlpno_cc_opts *opts,
    double *e_hf, double *e_corr, gdft_dlpno_cc_stats *stats);

/**
 * @brief Run closed-shell DLPNO-CCSD or DLPNO-CCSD(T) directly from canonical MO density-fitting tensors and an occupied localization matrix.
 *
 * @param[in] bl Pointer to `gdft_blas` dispatch table (`dgemm`, `dsyrk`, `dsyevd`).
 * @param[in] nth Number of OpenMP threads.
 * @param[in] o Number of active occupied orbitals.
 * @param[in] v Number of active virtual orbitals.
 * @param[in] nfit Number of density-fitting auxiliary functions.
 * @param[in] b_oo_can Canonical occupied-occupied DF tensor, shape `(nfit, o, o)` row-major.
 * @param[in] b_ov_can Canonical occupied-virtual DF tensor, shape `(nfit, o, v)` row-major.
 * @param[in] b_vv Canonical virtual-virtual DF tensor, shape `(nfit, v, v)` row-major.
 * @param[in] u_occ Unitary localization matrix `L = C_occ * U`, shape `(o, o)` row-major (NULL uses identity).
 * @param[in] eps_o Canonical occupied orbital energies in Hartree, length `o`.
 * @param[in] eps_v Canonical virtual orbital energies in Hartree, length `v`.
 * @param[in] triples Non-zero to evaluate perturbative `(T)` triples.
 * @param[in] opts Optional PNO truncation and convergence options (NULL selects defaults).
 * @param[out] e_corr Output total correlation energy in Hartree.
 * @param[out] stats Optional diagnostics struct (may be NULL).
 * @return 0 on success, or non-zero on invalid arguments or solver failure.
 */
int gdft_dlpno_cc_mo(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo_can, const double *b_ov_can, const double *b_vv,
    const double *u_occ, const double *eps_o, const double *eps_v,
    int triples, const gdft_dlpno_cc_opts *opts, double *e_corr, gdft_dlpno_cc_stats *stats);


/* Helper to convert CPU float64 <-> GPU Metal/MPS FP32 staging buffers (hardware FP32 boundary). */
static inline void gdft_posthf_d2f(const double *src, void *dst, size_t n) {
    float *out = (float *)dst;
    for (size_t i = 0; i < n; i++) out[i] = (float)src[i];
}
/* Widen `n` single-precision (`float`) elements from untyped pointer `src` into double-precision `dst`. */
static inline void gdft_posthf_f2d(const void *src, double *dst, size_t n) {
    const float *in = (const float *)src;
    for (size_t i = 0; i < n; i++) dst[i] = (double)in[i];
}



/* Multireference solvers: SHCI, SC-NEVPT2, SA-CASSCF grad/NAC, QC-DMRG + analytic grads. */
int gdft_shci_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_shci_opts *opts, gdft_shci_res *res, double *rdm1_out, double *rdm2_out);
/* Run a DMRG active-space calculation on wavefunction `w` with `opts`, writing `res` and optional 1-RDM/2-RDM; returns 0 on success. */
int gdft_dmrg_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *rdm1_out, double *rdm2_out);
/* Compute the analytical nuclear gradient `grad` (Ha/bohr) for a DMRG active-space state; returns 0 on success. */
int gdft_dmrg_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *grad);

/* Run a Fragment Molecular Orbital (FMO) calculation with `opts`, writing total and correlation energies (Ha); returns 0 on success. */
int gdft_fmo_run(const gdft_job *job, const gdft_mol *m, const gdft_fmo_opts *opts,
    double *e_tot_out, double *e_corr_out);
#endif

/* Periodic k-Point DF-MP2, k-dRPA, and k-G0W0/BSE with Analytic G=0 Head/Wing. */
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

/* Run a periodic post-Hartree-Fock correlation calculation (MP2/CC) configured by `cfg`, writing `out`; returns 0 on success. */
int gdft_pbc_posthf_run(const gdft_job *job, const gdft_pbc_posthf_cfg *cfg, gdft_pbc_posthf_res *out);

#ifdef __cplusplus
}


#endif
