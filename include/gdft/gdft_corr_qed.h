/* V4 Track 1 Frontier Correlation, Multireference, Local Hybrid, Relativistic, and QED APIs (F01-F08). */
#pragma once
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* F01: Phaseless Auxiliary-Field Quantum Monte Carlo (ph-AFQMC) */
typedef struct {
    int nwalkers;       /* Number of walkers (default 256) */
    int nsteps_eq;      /* Equilibration steps (default 80) */
    int nsteps_meas;    /* Measurement steps (default 200) */
    int nblk;           /* Blocking count for error bar (default 10) */
    int pop_ctrl_freq;  /* Comb reconfiguration period (default 10) */
    double dt;          /* Imaginary time step in Ha^-1 (default 0.01) */
    uint64_t seed;      /* Deterministic PRNG seed (default 0x517cc1b727220a95ULL) */
    int multi_slater;   /* Enable CISD/SHCI multi-Slater trial wavefunction (0=HF, 1=multi-Slater) */
    double ms_thresh;   /* Determinant weight threshold for multi-Slater trial (default 0.05) */
} gdft_afqmc_opts;

typedef struct {
    double e_hf;
    double e_corr;
    double e_tot;
    double err_bar;
    int nwalkers_used;
    int nsamples;
    int n_trial_dets;
} gdft_afqmc_res;

int gdft_afqmc_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_afqmc_opts *opts, gdft_afqmc_res *res);

/* F02: CC(P;Q), IP/EA/SF-EOM-CCSD, and GFCCSD */
enum {
    GDFT_EOM_IP = 1,
    GDFT_EOM_EA = 2,
    GDFT_EOM_SF = 3
};

typedef struct {
    double e_ccsd;
    double e_ccp;
    double delta_pq;
    double e_ccpq;
    int64_t n_p_triples;
    int64_t n_q_triples;
} gdft_ccpq_res;

int gdft_ccpq_run(const void *wfn, const gdft_job *job, const void *mol,
    double p_thresh, gdft_ccpq_res *res);

int gdft_eom_ipeasf_run(const void *wfn, const gdft_job *job, const void *mol,
    int mode, int nroots, double *evals_ha, double *r1_out);

int gdft_gfccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    int nomega, const double *omega_ha, double eta_ha,
    double *spec_func, double *gf_diag_re, double *gf_diag_im);

/* F03: Space-Time O(N^3) dRPA, SOSEX, and Goerling sigma-Functional + Analytic Gradients */
enum {
    GDFT_RPA_DRPA = 0,
    GDFT_RPA_SOSEX = 1,
    GDFT_RPA_SIGMA = 2
};

typedef struct {
    double e_exx;
    double e_c_drpa;
    double e_c_sosex;
    double e_c_sigma;
    double e_tot;
} gdft_rpa_res;

int gdft_rpa_run(const void *wfn, const gdft_job *job, const void *mol,
    int kind, int nomega, gdft_rpa_res *res);

int gdft_rpa_grad(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    int kind, int nomega, gdft_rpa_res *res, double *grad_out);

/* F04: MC-PDFT (tPBE / ftPBE) and XMS-CASPT2 + Analytic Gradients */
enum {
    GDFT_PDFT_TPBE = 0,
    GDFT_PDFT_FTPBE = 1
};

typedef struct {
    double e_casscf;
    double e_ot;
    double e_mcpdft;
} gdft_mcpdft_res;

typedef struct {
    int nstates;
    double e_casscf[8];
    double e_xms[8];
} gdft_xmscaspt2_res;

int gdft_mcpdft_run(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    int func_kind, int nact_orb, int nact_el, gdft_mcpdft_res *res);

int gdft_mcpdft_grad(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    int func_kind, int nact_orb, int nact_el, gdft_mcpdft_res *res, double *grad_out);

int gdft_xmscaspt2_run(const void *wfn, const gdft_job *job, const void *mol,
    int nstates, int nact_orb, int nact_el, double imag_shift, gdft_xmscaspt2_res *res);

int gdft_xmscaspt2_grad(const void *wfn, const gdft_job *job, const void *mol,
    int nstates, int target_state, int nact_orb, int nact_el, double imag_shift,
    gdft_xmscaspt2_res *res, double *grad_out);

/* F05: Local Hybrid Functionals (LH20t / wLH22t) in Seminumerical COSX */
enum {
    GDFT_LH_LH20T = 1,
    GDFT_LH_WLH22T = 2
};

int gdft_cosx_lh_k(const void *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *atm, int natm, const int *bas, int nbas, const double *env,
    int env_len, const double *D_f, int lh_kind, int nthreads,
    double *K_lh, double *e_x_lh, double *e_cal_out);

int gdft_cosx_lh_grad(const void *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *atm, int natm, const int *bas, int nbas, const double *env,
    int env_len, const int64_t *ao_atm, const int64_t *grid_own, const double *rad_wts,
    const double *inv_dist, const double *adj, const double *S_d, const double *D_f,
    int lh_kind, int nthreads, double *grad_out);

/* F06: Constrained DFT (CDFT) and Non-Orthogonal CI (NOCI) */
typedef struct {
    int natm_frag;
    const int *frag_atoms;
    int is_spin;    /* 0 = charge constraint, 1 = spin constraint */
    double target;  /* Target electron count or spin polarization */
} gdft_cdft_constraint;

typedef struct {
    double e_cdft;
    double w_func;
    double lambda_opt;
    double actual_val;
    int niter;
} gdft_cdft_res;

typedef struct {
    double s_ab;
    double h_aa;
    double h_bb;
    double h_ab;
    double v_coupling;
    double e_adiab[2];
} gdft_noci_res;

int gdft_cdft_run(const gdft_job *job, const gdft_cdft_constraint *con,
    gdft_cdft_res *res, double *C_out, double *D_out, double *grad_out);

int gdft_noci_coupling(const gdft_job *job, const double *C_a, const double *C_b,
    gdft_noci_res *res);

/* F07: Molecular Mean-Field mmf-X2C + Gaunt/Breit 2e Spin-Other-Orbit */
typedef struct {
    double e_4c_dhf;
    double e_mmf_2c;
    double e_gaunt;
    double e_breit;
    double so_split_cm;
} gdft_mmf_x2c_res;

int gdft_mmf_x2c_run(const gdft_job *job, int include_gaunt, int include_breit,
    gdft_mmf_x2c_res *res, double *h2c_re_out, double *h2c_im_out);

/* F08: Polaritonic QED-HF / QED-DFT (+ Analytic Gradient) and QED-CCSD-1 */
typedef struct {
    double omega;      /* Cavity photon frequency in Ha */
    double lambda[3];  /* Cavity coupling vector in a.u. */
} gdft_qed_mode;

typedef struct {
    double e_elec;
    double e_dse;
    double e_qed_hf;
    double e_qed_corr;
    double e_qed_tot;
    double rabi_split_ev;
} gdft_qed_res;

int gdft_qed_scf_run(const gdft_job *job, int nmodes, const gdft_qed_mode *modes,
    gdft_qed_res *res, double *grad_out);

int gdft_qed_ccsd_run(const gdft_job *job, int nmodes, const gdft_qed_mode *modes,
    gdft_qed_res *res);

#ifdef __cplusplus
}
#endif
