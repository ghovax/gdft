/* Linear- and sub-linear-scaling correlated, multireference, relativistic, and excited-state APIs. */
#pragma once
#include "../gdft_drv.h"
#include "gdft_bcsr.h"
#include "gdft_corr_qed.h"
#include "gdft_excited.h"
#include "gdft_posthf.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Pillar I: MP2, MP2-F12, LS-THC-MP2 & Sub-Linear ef-sMP2
 * ============================================================================ */

/* Strict O(N) AO-LT-MP2 Energy, Analytic Gradient & Analytic Hessian (QQR + BCSR) */
typedef struct {
    int ntau;             /* Adaptive Braess-Hackbusch minimax order [6..16] (0=auto) */
    double omega_att;     /* Attenuated Coulomb metric erfc(omega*r)/r (default 0.1 bohr^-1) */
    double tau_qqr;       /* QQR distance-dependent screening threshold (default 1e-10) */
    double tau_bcsr;      /* BCSR block drop tolerance (default 1e-8) */
    int64_t blk_sz;       /* BCSR block size (default 8) */
} gdft_ao_lt_mp2_sparse_opts;

typedef struct {
    double e_os;
    double e_ss;
    double e_corr;
    int ntau_used;
    int64_t n_qqr_pairs;
    int64_t nnz_bcsr_blk;
    size_t peak_bytes;
} gdft_ao_lt_mp2_sparse_res;

int gdft_ao_lt_mp2_sparse_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_ao_lt_mp2_sparse_opts *opts, gdft_ao_lt_mp2_sparse_res *res);
int gdft_ao_lt_mp2_sparse_grad(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_ao_lt_mp2_sparse_opts *opts, gdft_ao_lt_mp2_sparse_res *res, double *grad);
int gdft_ao_lt_mp2_sparse_hess(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_ao_lt_mp2_sparse_opts *opts, gdft_ao_lt_mp2_sparse_res *res, double *hess);

/* Strict O(N) PNO-LMP2-F12 & DLPNO-MP2 Analytic Hessian (SparseMap + Local CABS) */
typedef struct {
    double gamma_f12;     /* Slater geminal exponent (default 1.0 bohr^-1) */
    double tcut_pno;      /* TightPNO threshold (default 1e-7) */
    double tcut_pairs;    /* Strong pair threshold (default 1e-5) */
    double tcut_cabs;     /* Local CABS domain threshold (default 1e-5) */
    double r_cabs_bohr;   /* Spatial CABS cutoff radius (default 8.0 bohr) */
    int ansatz;           /* 0: 3C(FIX)/F12a, 1: F12b */
    int use_cabs_singles; /* Include local CABS singles correction */
} gdft_pno_f12_opts;

typedef struct {
    double e_mp2;
    double e_f12;
    double e_cabs;
    double e_tot_corr;
    int64_t n_strong_pairs;
    int64_t avg_cabs_dim;
    size_t peak_bytes;
} gdft_pno_f12_res;

int gdft_pno_lmp2_f12_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_pno_f12_opts *opts, gdft_pno_f12_res *res);
int gdft_pno_lmp2_f12_grad(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_pno_f12_opts *opts, gdft_pno_f12_res *res, double *grad);
int gdft_dlpno_mp2_hess(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    double tcut_pno, double tcut_pairs, double *e_corr, double *hess);

/* LS-THC-MP2 / ISDF-MP2 Analytic Gradients & Hessians with Diagrammatic Adjoints */
typedef struct {
    int64_t n_ip;         /* Interpolating points (0 => auto 10*N_ao) */
    int ntau;             /* Laplace quadrature order (default 8) */
    double r_cut_bohr;    /* Sparse localized grid cutoff for O(N) mode (default 12.0 bohr) */
    double tau_bcsr;      /* BCSR drop threshold for Z_PQ (default 1e-9) */
    int use_residual_corr;/* Add 2nd-order strong-pair ISDF residual correction (default 1) */
} gdft_ls_thc_opts;

typedef struct {
    double e_mp2;
    double e_res_corr;
    int64_t n_ip_used;
    int64_t nnz_z_blk;
    size_t peak_bytes;
} gdft_ls_thc_res;

int gdft_ls_thc_mp2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_ls_thc_opts *opts, gdft_ls_thc_res *res);
int gdft_ls_thc_mp2_grad(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_ls_thc_opts *opts, gdft_ls_thc_res *res, double *grad);
int gdft_ls_thc_mp2_hess(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_ls_thc_opts *opts, gdft_ls_thc_res *res, double *hess);

/* Sub-Linear Control-Variate Stochastic sMP2 (ef-Fragment + sRI + XTrace) */
typedef struct {
    int n_samples;        /* Stochastic orbital count N_zeta (default 64; auto-scaled for intensive) */
    int n_deflate;        /* XTrace leave-one-out deflation rank (default 16) */
    int ntau;             /* Laplace quadrature points (default 8) */
    int intensive_mode;   /* 1: sub-linear O(1)/O(log N) intensive correlation per atom */
    int frag_size_atoms;  /* Atoms per embedded fragment control variate (default 4) */
    uint64_t seed;        /* Deterministic SplitMix64 seed */
} gdft_ef_smp2_opts;

typedef struct {
    double e_det_frag;    /* Deterministic embedded-fragment control variate energy */
    double e_stoch_res;   /* XTrace-deflated inter-fragment stochastic residual */
    double e_tot_corr;    /* Total correlation energy (e_det_frag + e_stoch_res) */
    double e_per_atom;    /* Intensive correlation energy per atom */
    double stderr_est;    /* Blocking standard error estimate */
    int n_samples_used;
    int n_frags;
} gdft_ef_smp2_res;

int gdft_ef_smp2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_ef_smp2_opts *opts, gdft_ef_smp2_res *res);

/* ============================================================================
 * Pillar II: Coupled Cluster, TCI/QTCI & Quantum Monte Carlo
 * ============================================================================ */

/* Rank-Reduced RR-CCSD, RR-CCSD(T), RR-EOM-CCSD & RR-QED-CCSD-1 */
typedef struct {
    int64_t n_svd;        /* Rank-reduced projector dimension (0 => auto 5*N_ao) */
    double svd_tol;       /* Singular value truncation threshold (default 1e-6) */
    int triples;          /* 1: compute RR-CCSD(T) Tucker-3 triples */
    int n_roots;          /* For RR-EOM-CCSD (default 3) */
    double cavity_omega;  /* For RR-QED-CCSD-1 photon mode frequency (Ha) */
    double cavity_lambda[3]; /* For RR-QED-CCSD-1 coupling vector (a.u.) */
    int use_mp2_corr;     /* Add exact MP2 - RR-MP2 truncation correction (default 1) */
} gdft_rr_cc_opts;

typedef struct {
    double e_ccsd;
    double e_triples;
    double e_mp2_delta;
    double e_tot_corr;
    double e_qed_shift;
    int64_t n_svd_used;
    int n_roots;
    double exc_e[16];     /* Excitation energies in Ha for RR-EOM-CCSD */
    size_t peak_bytes;
} gdft_rr_cc_res;

int gdft_rr_ccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res);
int gdft_rr_ccsd_t_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res);
int gdft_rr_eom_ccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res);
int gdft_rr_qed_ccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_rr_cc_opts *opts, gdft_rr_cc_res *res);

/* LS-THC-CCSD(T) & THC-EOM-CCSD / THC-GFCCSD with Sparse Grid Localization */
typedef struct {
    int64_t n_ip;         /* LS-THC grid size (0 => auto 10*N_ao) */
    int triples;          /* Include LS-THC (T) triples */
    int n_roots;          /* EOM-CCSD roots */
    double r_cut_bohr;    /* Sparse grid localization cutoff (default 12.0 bohr) */
    double omega_min;     /* GFCCSD frequency window min (Ha) */
    double omega_max;     /* GFCCSD frequency window max (Ha) */
    double eta;           /* GFCCSD Lorentzian broadening (Ha) */
    int n_omega;          /* Number of frequency points */
} gdft_thc_cc_opts;

typedef struct {
    double e_ccsd;
    double e_triples;
    double e_tot_corr;
    int64_t n_ip_used;
    int n_roots;
    double exc_e[16];
    double gf_trace_im;   /* Spectral trace at midpoint */
    size_t peak_bytes;
} gdft_thc_cc_res;

int gdft_ls_thc_ccsd_t_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_thc_cc_opts *opts, gdft_thc_cc_res *res);
int gdft_thc_eom_ccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_thc_cc_opts *opts, gdft_thc_cc_res *res);
int gdft_thc_gfccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_thc_cc_opts *opts, double *omega_grid, double *dos_out, gdft_thc_cc_res *res);

/* Strict O(N) DLPNO-CCSD(T1)-F12, Local CC(P;Q), DLPNO-STEOM-CCSD & Analytic Gradients */
typedef struct {
    double tcut_pno;      /* TightPNO threshold (default 1e-7) */
    double tcut_tno;      /* TightPNO TNO threshold (default 1e-9) */
    double tcut_pairs;    /* Strong pair cutoff (default 1e-5) */
    int iterative_t1;     /* 1: iterative (T1) triples (default 1), 0: semi-canonical (T0) */
    int max_t1_iter;      /* Max (T1) DIIS iterations (default 12) */
    int include_f12;      /* Include local F12a/b geminal correction */
    double gamma_f12;     /* Slater geminal exponent (default 1.0) */
    int n_roots;          /* For DLPNO-STEOM-CCSD */
} gdft_dlpno_t1_opts;

typedef struct {
    double e_ccsd;
    double e_t0;
    double e_t1;
    double e_f12;
    double e_tot_corr;
    int t1_iters;
    int64_t n_triples;
    int n_roots;
    double exc_e[16];
    size_t peak_bytes;
} gdft_dlpno_t1_res;

int gdft_dlpno_ccsd_t1_f12_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res);
int gdft_local_ccpq_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_t1_opts *opts, gdft_ccpq_res *res);
int gdft_dlpno_steom_smap_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res);
int gdft_dlpno_cc_grad(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res, double *grad);

/* Tensor Cross Interpolation (TCI / QTCI via prrLU) for CCSD & GFCCSD */
typedef struct {
    int max_bond_chi;     /* Max TT/MPS bond dimension chi (default 32) */
    double tol_prrlu;     /* prrLU pivot truncation tolerance (default 1e-7) */
    int max_sweeps;       /* Max 2-site prrLU sweeps (default 10) */
    int qtci_bits;        /* Binary quantics resolution R => 2^R grid points (default 16) */
    double omega_min;     /* Frequency window min (Ha) */
    double omega_max;     /* Frequency window max (Ha) */
    double eta;           /* Broadening (Ha) */
    uint64_t seed;        /* Random pivot restart seed */
} gdft_tci_opts;

typedef struct {
    double e_ccsd_tci;
    double compression_ratio;
    double max_pivot_err;
    int max_rank_used;
    int64_t n_evals;      /* Exact black-box function evaluations (O(chi^2 * R)) */
    int64_t n_grid_pts;   /* Effective grid size 2^R */
    double l_inf_err;
} gdft_tci_res;

int gdft_tci_ccsd_compress(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_tci_opts *opts, gdft_tci_res *res);
int gdft_qtci_gfccsd_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_tci_opts *opts, gdft_tci_res *res, double *sample_dos, int n_sample_out);

/* THC/Localized-Cholesky ph-AFQMC with SHCI Multi-Slater Control Variates & Sub-Linear sCC */
typedef struct {
    int n_walkers;        /* Number of walkers (default 512) */
    int n_steps_eq;       /* Equilibration steps (default 80) */
    int n_steps_meas;     /* Measurement steps (default 200) */
    int n_blk;            /* Error-bar blocking count (default 10) */
    double dt;            /* Imaginary time step (default 0.005 Ha^-1) */
    int n_det_trial;      /* Max SHCI multi-Slater trial determinants (default 128) */
    double shci_eps;      /* SHCI selection threshold (default 1e-3) */
    double r_cut_bohr;    /* Localized THC spatial cutoff (default 12.0 bohr) */
    uint64_t seed;
} gdft_thc_afqmc_opts;

typedef struct {
    double e_hf;
    double e_corr;
    double e_tot;
    double err_bar;
    int n_trial_dets;
    int64_t n_ip_used;
    size_t peak_bytes;
} gdft_thc_afqmc_res;

typedef struct {
    int n_samples;        /* Stochastic samples for inter-fragment cluster residual */
    int frag_size_atoms;  /* Atoms per deterministic DLPNO-CCSD control variate fragment */
    int intensive_mode;   /* 1: sub-linear O(1)/O(log N) intensive correlation */
    uint64_t seed;
} gdft_scc_opts;

typedef struct {
    double e_det_frag;
    double e_stoch_res;
    double e_tot_corr;
    double e_per_atom;
    double stderr_est;
    int n_samples_used;
} gdft_scc_res;

int gdft_thc_afqmc_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_thc_afqmc_opts *opts, gdft_thc_afqmc_res *res);
int gdft_scc_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_scc_opts *opts, gdft_scc_res *res);

/* ============================================================================
 * Pillar III: Space-Time LT-RPA/GW/BSE, PNO-ADC(2) & Local TDDFT
 * ============================================================================ */

/* Space-Time O(N) LT-RPA, sigma-Functionals, LT-GW/LT-BSE in Sparse AO/PARI + O(N) RPA Grad */
typedef struct {
    int ntau;             /* Kaltak minimax imaginary-time/frequency points [12..24] */
    int variant;          /* 0: dRPA, 1: SOSEX, 2: sigma-functional */
    double tau_bcsr;      /* BCSR block drop tolerance (default 1e-8) */
    double r_pari_bohr;   /* PARI/PADF atom-pair radius (default 10.0 bohr) */
    int do_bse;           /* Also solve LT-BSE excitons */
    int n_bse_roots;      /* Number of BSE roots */
    int n_qp_states;      /* Number of frontier QP states around HOMO/LUMO */
} gdft_lt_rpa_gw_opts;

typedef struct {
    double e_rpa;
    double e_sigma;
    double e_tot;
    int ntau_used;
    int64_t nnz_pari_pairs;
    size_t peak_bytes;
} gdft_lt_rpa_res;

typedef struct {
    double qp_homo_ev;
    double qp_lumo_ev;
    double qp_gap_ev;
    int n_bse_roots;
    double bse_exc_ev[16];
    int ntau_used;
    size_t peak_bytes;
} gdft_lt_gw_bse_res;

int gdft_lt_rpa_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_rpa_res *res);
int gdft_lt_rpa_grad(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_rpa_res *res, double *grad);
int gdft_lt_gw_bse_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_gw_bse_res *res);

/* Strict O(N) PNO-ADC(2) / LPNO-CC2 & Integral-Direct THC-SOS-ADC(2) + Analytic Gradients */
typedef struct {
    int method;           /* 0: PNO-ADC(2), 1: LPNO-CC2, 2: THC-SOS-ADC(2) */
    int n_roots;          /* Number of excited states */
    int triplet;          /* 0: singlet, 1: triplet */
    double tcut_pno_exc;  /* State-specific CIS(D) PNO threshold (default 1e-7) */
    double tcut_pairs;    /* Pair cutoff (default 1e-5) */
    double c_os;          /* SOS scaling factor (default 1.3) */
    int ntau;             /* Laplace quadrature order for THC-SOS-ADC(2) */
} gdft_pno_adc_opts;

typedef struct {
    double e_mp2;
    int n_roots;
    double exc_ha[16];
    double osc[16];
    int64_t avg_exc_pno;
    size_t peak_bytes;
} gdft_pno_adc_res;

int gdft_pno_adc2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_pno_adc_opts *opts, gdft_pno_adc_res *res);
int gdft_thc_sos_adc2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_pno_adc_opts *opts, gdft_pno_adc_res *res);
int gdft_pno_adc2_grad(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_pno_adc_opts *opts, int state, gdft_pno_adc_res *res, double *grad);

/* Localized LMO-TDDFT & O(1) Active-Chromophore CVS/TDDFT/RT-TDDFT & Analytic TD-Hessian */
typedef struct {
    int n_roots;          /* Number of excited states */
    int tda;              /* 1: TDA, 0: full RPA */
    int n_act_atoms;      /* 0: full O(N) LMO-TDDFT; >0: O(1) active-chromophore mode */
    const int *act_atoms; /* Active chromophore atom indices [n_act_atoms] */
    double r_buf_bohr;    /* Buffer shell radius around chromophore (default 6.0 bohr) */
    double tau_bcsr;      /* BCSR drop tolerance (default 1e-8) */
    double env_leak_tol;  /* Adaptive NTO domain expansion threshold (default 1e-5) */
    int cvs_core_atom;    /* Target atom for O(1) CVS core-valence separation (-1=valence) */
    double rttd_dt;       /* Time step in a.u. for O(1) active RT-TDDFT (default 0.05) */
    int rttd_nsteps;      /* Number of steps for active RT-TDDFT (default 100) */
    double rttd_field[3]; /* Delta-kick electric field amplitude (a.u.) */
} gdft_local_td_opts;

typedef struct {
    int n_roots;
    double exc_ha[16];
    double osc[16];
    int n_lmo_act;
    int n_pao_act;
    double rttd_dip_norm; /* Final dipole response norm for active RT-TDDFT */
    size_t peak_bytes;
} gdft_local_td_res;

int gdft_lmo_tddft_run(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_local_td_opts *opts, gdft_local_td_res *res);
int gdft_active_cvs_tddft_run(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_local_td_opts *opts, gdft_local_td_res *res);
int gdft_active_rttd_run(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_local_td_opts *opts, gdft_local_td_res *res, double *dip_xyz_t);
int gdft_active_td_hess(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_local_td_opts *opts, int state, gdft_local_td_res *res, double *hess_act);

/* ============================================================================
 * Pillar IV: Multireference (LAS / DLPNO-MRPT2 / SVD-MPO DMRG) & DLU-X2C
 * ============================================================================ */

/* Localized Active Space vLASSCF, LAS-PDFT & LASSI[r,q]/LASSIS (O(N) Multireference) */
typedef struct {
    int n_frag;           /* Number of localized active fragments K */
    const int *n_act_e;   /* Active electrons per fragment [n_frag] */
    const int *n_act_o;   /* Active orbitals per fragment [n_frag] */
    int max_orb_iter;     /* Max variational vLASSCF orbital optimization sweeps */
    int lassi_max_hops;   /* LASSI[r, q] max inter-fragment electron hops r (default 1) */
    int lassi_n_q;        /* LASSI[r, q] local fragment eigenstates q (default 2) */
    int pdft_func;        /* Translated on-top PDFT functional (0: tPBE, 1: ftPBE) */
} gdft_las_opts;

typedef struct {
    double e_lasscf;
    double e_las_pdft;
    double e_lassi[8];    /* Lowest LASSI state energies (Ha) */
    double j_coupling_cm; /* Extracted Heisenberg exchange coupling J (cm^-1) */
    int n_model_states;
    int orb_iters;
    size_t peak_bytes;
} gdft_las_res;

int gdft_vlasscf_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_las_opts *opts, gdft_las_res *res);
int gdft_las_pdft_run(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    const gdft_las_opts *opts, gdft_las_res *res);
int gdft_lassi_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_las_opts *opts, gdft_las_res *res);

/* Strict O(N) DLPNO-SC-NEVPT2 & PNO-XMS-CASPT2 with Analytic Gradients */
typedef struct {
    int n_act_e;          /* Active electrons */
    int n_act_o;          /* Active orbitals */
    int n_states;         /* State-averaged roots (1 for SS, >=2 for XMS) */
    double tcut_pno_mr;   /* TightPNO MR threshold (default 1e-7) */
    double tcut_pairs;    /* Internal pair threshold (default 1e-5) */
    double imag_shift;    /* Imaginary shift for PNO-XMS-CASPT2 (default 0.2 Ha) */
} gdft_dlpno_mrpt2_opts;

typedef struct {
    double e_cas;
    double e_pt2;
    double e_tot;
    double e_classes[8];  /* 8 SC-NEVPT2 excitation-class energies */
    double e_states[8];   /* XMS-CASPT2 state energies */
    int64_t n_act_pao;
    size_t peak_bytes;
} gdft_dlpno_mrpt2_res;

int gdft_dlpno_nevpt2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res);
int gdft_dlpno_nevpt2_grad(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res, double *grad);
int gdft_pno_xmscaspt2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res);
int gdft_pno_xmscaspt2_grad(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res, double *grad);

/* SVD-MPO Compressed QC-DMRG & Linear-Scaling DLPNO-DMRG-NEVPT2 */
typedef struct {
    int n_act_e;          /* Active electrons */
    int n_act_o;          /* Active orbitals k */
    int max_bond_mps;     /* MPS bond dimension M (default 256) */
    int n_sweeps;         /* DMRG sweeps (default 12) */
    double tol_mpo_svd;   /* SVD-MPO compression tolerance (default 1e-10) */
    double tol_cd;        /* 2-Step Cholesky integral threshold (default 1e-7) */
    int use_fiedler;      /* Fiedler-vector spectral orbital ordering (default 1) */
    double tcut_pno_mr;   /* External DLPNO-NEVPT2 cutoff (default 1e-7) */
} gdft_dmrg_mpo_opts;

typedef struct {
    double e_dmrg;
    double e_nevpt2;
    double e_tot;
    int max_mpo_bond;     /* Compressed SVD-MPO bond dimension O(k) */
    int64_t n_cd_vecs;    /* Number of 2-Step CD vectors */
    double max_trunc_err;
    size_t peak_bytes;
} gdft_dmrg_mpo_res;

int gdft_dmrg_svd_mpo_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dmrg_mpo_opts *opts, gdft_dmrg_mpo_res *res);
int gdft_dlpno_dmrg_nevpt2_run(const void *wfn, const gdft_job *job, const void *mol,
    const gdft_dmrg_mpo_opts *opts, gdft_dmrg_mpo_res *res);

/* Exact O(N) DLU-X2C & DLU-mmf-X2C (Gaunt/Breit) + Zero-Sylvester O(N) Gradients & Hessians */
typedef struct {
    int include_gaunt;    /* Include 2e atomic Dirac-Fock Gaunt operator */
    int include_breit;    /* Include 2e atomic Dirac-Fock Breit gauge term */
    double light_speed;   /* Speed of light c (0 => CODATA 137.035999084 a.u.) */
    double tau_bcsr;      /* BCSR drop tolerance for off-diagonal DLU blocks (default 1e-10) */
    double r_cut_bohr;    /* Atomic-pair cutoff for sparse DLU transform (0 => full overlap) */
} gdft_dlu_x2c_opts;

typedef struct {
    double e_1e_x2c;
    double e_gaunt_shift;
    double e_breit_shift;
    double soc_splitting_cm;
    int64_t nnz_atom_pairs;
    size_t peak_bytes;
} gdft_dlu_x2c_res;

int gdft_dlu_x2c_ham(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    double *h_sf, double *h_so_xyz, gdft_dlu_x2c_res *res);
int gdft_dlu_mmf_x2c_run(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    double *h_sf, double *h_so_xyz, gdft_dlu_x2c_res *res);
int gdft_dlu_x2c_grad_1e(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    const double *dens, double *grad);
int gdft_dlu_x2c_hess_1e(const gdft_job *job, const gdft_dlu_x2c_opts *opts,
    const double *dens, double *hess);

#ifdef __cplusplus
}
#endif
