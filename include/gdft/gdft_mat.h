#pragma once
/* Linear and Sub-Linear Materials, Optimization, Vibrational, Quantum Dynamics, Embedding, and AD-DFT C11 APIs:
 * Pillar 1 (PBC/Materials):   * Pillar 2 (Opt/TS/Pathways): M07 Geodesic Sella/GSM
 * Pillar 3 (Vib/Vibronic):    M08 TT-VCI/vDMRG & MCTDH, M09 Sparse-Mode-Coupling nMR, M10 Local-Chromophore FFT TD-FC/HT
 * Pillar 4 (Quantum Dynamics):M11 RPC RPMD & Banded O(P) RP-Instanton, M12 RESPA+XL-BOMD+Delta-ML MASH/AIMS, M13 Local-Proton O(1) NEO
 * Pillar 5 (Embedding/AD):    M14 Bootstrap Embedding (BE) & O(N) L-DMET, M15 Cell-List FMM-FMO/EE-MBE + Grad, M16 Implicit AD-DFT & Revolve */
#include "../gdft_drv.h"
#include "gdft_bcsr.h"
#include "gdft_blas.h"
#include "gdft_spec_nqd.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Periodic ISDF/THC: Periodic Symmetry-Adapted ISDF / THC for k-EXX, k-MP2, k-RPA, k-GW ---- */
typedef struct {
    int64_t n_ip;        /* N_mu = c_ip * n_ao */
    int64_t n_ao;        /* primitive cell AO/band count */
    int64_t n_grid;      /* primitive real-space grid points */
    int64_t n_k_ibz;     /* irreducible BZ k-points */
    int64_t n_k_full;    /* full Monkhorst-Pack mesh */
    int nk1, nk2, nk3;   /* k-mesh dimensions */
    double tv[9];        /* lattice vectors (rows, bohr) */
    double bvec[9];      /* reciprocal lattice vectors (rows, bohr^-1) */
    double cell_vol;     /* primitive cell volume (bohr^3) */
    double *r_ip;        /* [n_ip * 3] CVT interpolation points */
    double *u_ip_re;     /* [n_k_full * n_ao * n_ip] Re(u_{p,k}(r_mu)) */
    double *u_ip_im;     /* [n_k_full * n_ao * n_ip] Im(u_{p,k}(r_mu)) */
    double *m_q_re;      /* [n_k_ibz * n_ip * n_ip] Re(M_{mu,nu}(q)) */
    double *m_q_im;      /* [n_k_ibz * n_ip * n_ip] Im(M_{mu,nu}(q)) */
    int *k_to_ibz;       /* [n_k_full] IBZ map */
    double *ibz_wgt;     /* [n_k_ibz] IBZ symmetry weights */
    double madelung_xi;  /* analytic G=0 Madelung constant */
    double eps_inf[9];   /* head/wing dielectric tensor for q->0 */
} gdft_pbc_isdf;

/* Build periodic interpolative separable density fitting (ISDF) factors `out` on an `nk1 x nk2 x nk3` k-mesh with `n_ip` interpolation points; returns 0 on success. */
int gdft_pbc_isdf_build(const gdft_blas *bl, int natm, int64_t nao, const double *xyz_uc, const double tv[9],
    int nk1, int nk2, int nk3, int64_t n_ip, double tau_qr, int nthreads, gdft_pbc_isdf *out);
/* Release interpolation points and auxiliary tensors owned by periodic ISDF plan `isdf`. */
void gdft_pbc_isdf_free(gdft_pbc_isdf *isdf);
/* Evaluate periodic exact-exchange energy `e_kexx_out` (Ha) and exchange matrix (`vk_re_out`, `vk_im_out`) from `isdf`; returns 0 on success. */
int gdft_pbc_isdf_kexx(const gdft_blas *bl, const gdft_pbc_isdf *isdf, int64_t nocc,
    int nthreads, double *e_kexx_out, double *vk_re_out, double *vk_im_out);
/* Evaluate periodic Laplace-transformed k-point MP2 correlation energy `e_kmp2_out` (Ha) from `isdf`; returns 0 on success. */
int gdft_pbc_isdf_kmp2(const gdft_blas *bl, const gdft_pbc_isdf *isdf, const double *eps_k,
    int64_t nocc, int n_laplace, int nthreads, double *e_kmp2_out);
/* Evaluate periodic imaginary-time G0W0 quasiparticle energies `qp_eps_out` (Ha) from `isdf`; returns 0 on success. */
int gdft_pbc_isdf_kgw(const gdft_blas *bl, const gdft_pbc_isdf *isdf, const double *eps_k,
    int64_t nocc, int n_tau, int nthreads, double *qp_eps_out);

/* ---- Wannier DFPT/IFC: Wannier-Interpolated DFPT (EPW-Style MLWF) & Sparse Real-Space IFC ---- */
typedef struct {
    int natm_uc;
    int nq1, nq2, nq3;        /* coarse q-mesh dimensions */
    int n_q_coarse;           /* nq1 * nq2 * nq3 */
    double tv[9];             /* lattice vectors (rows, bohr) */
    const double *mass_amu;   /* [natm_uc] atomic masses in amu */
    const double *xyz_uc;     /* [natm_uc * 3] unit cell coordinates in bohr */
    const double *q_coarse;   /* [n_q_coarse * 3] fractional coarse q-points */
    const double *dyn_re;     /* [n_q_coarse * (3*natm_uc)^2] coarse dynamical matrices (Re) */
    const double *dyn_im;     /* [n_q_coarse * (3*natm_uc)^2] coarse dynamical matrices (Im) */
    const double *z_born;     /* [natm_uc * 9] Born effective charges (nullable) */
    double eps_inf[9];        /* high-frequency dielectric tensor */
} gdft_pbc_dfpt_coarse;

typedef struct {
    int natm_uc;
    int n_ws_r;               /* sparse Wigner-Seitz lattice vectors */
    int *ws_r;                /* [n_ws_r * 3] integer lattice triples */
    double *ws_wgt;           /* [n_ws_r] Wigner-Seitz degeneracy weights */
    double *ifc_sr;           /* [n_ws_r * (3*natm_uc)^2] sparse short-range IFC */
    double *mass_amu;         /* [natm_uc] atomic masses */
    double *xyz_uc;           /* [natm_uc * 3] unit cell atom coords */
    double *z_born;           /* [natm_uc * 9] Born effective charges */
    double eps_inf[9];        /* high-frequency dielectric tensor */
    double tv[9], bvec[9];
    double cell_vol;
    int has_polar;
} gdft_pbc_ifc;

/* Build real-space interatomic force constants `ifc_out` from coarse-mesh DFPT dynamical matrices with optional acoustic sum rule; returns 0 on success. */
int gdft_pbc_ifc_build(const gdft_pbc_dfpt_coarse *coarse, double tau_ifc,
    int enforce_asr, gdft_pbc_ifc *ifc_out);
/* Release force-constant arrays owned by periodic IFC structure `ifc`. */
void gdft_pbc_ifc_free(gdft_pbc_ifc *ifc);
/* Interpolate phonon frequencies `omega_cm_out` (cm^-1) and eigenvectors at fractional wavevector `q_frac` from `ifc`; returns 0 on success. */
int gdft_pbc_ifc_eval_q(const gdft_blas *bl, const gdft_pbc_ifc *ifc,
    const double q_frac[3], double *omega_cm_out, double *evec_re_out, double *evec_im_out);
/* Interpolate phonon frequencies `omega_cm_out` (cm^-1) across `nq` fractional wavevectors in parallel from `ifc`; returns 0 on success. */
int gdft_pbc_ifc_eval_batch(const gdft_blas *bl, const gdft_pbc_ifc *ifc,
    const double *q_frac_list, int nq, int nthreads, double *omega_cm_out);





/* ---- SKI/FITC RFO-GPR: SKI / KISS-GP & FITC Inducing-Point Linear-Scaling RFO-GPR ---- */
typedef struct {
    int dim;                  /* coordinate dimension N_dim */
    int n_obs;                /* number of observed steps N_steps */
    int cap_obs;              /* allocated observation capacity */
    int n_ind;                /* active inducing points m <= max_ind (default 24) */
    int max_ind;              /* inducing-point budget (default 24) */
    int win_exact;            /* recent exact window size (default 8) */
    double ell, sf2, sn2;     /* Matern-5/2 length scale, signal & noise var */
    double *q_obs;            /* [cap_obs * dim] observed geometries */
    double *e_obs;            /* [cap_obs] observed energies */
    double *g_obs;            /* [cap_obs * dim] observed gradients */
    double *z_ind;            /* [max_ind * dim] inducing geometries */
    double *k_uu_chol;        /* [m_eff * m_eff] Cholesky of K_UU */
    double *k_xu;             /* [cap_obs * (1 + dim) * max_ind] cross-covariance */
    double *diag_fitc;        /* [cap_obs * (1 + dim)] exact FITC diagonal */
    double *alpha;            /* [cap_obs * (1 + dim)] dual weights */
    double *w_ind;            /* [max_ind] compressed inducing weights */
    double e_mean;
    int fitted;
} gdft_gpr_sparse;

/* Initialize a sparse inducing-point GPR surrogate `gp` with dimension `dim`, observation capacity `cap_obs`, and `max_ind` inducing points; returns 0 on success. */
int gdft_gpr_sparse_init(gdft_gpr_sparse *gp, int dim, int cap_obs, int max_ind,
    double ell, double sigma_f);
/* Release observation and inducing-point arrays owned by sparse GPR surrogate `gp`. */
void gdft_gpr_sparse_free(gdft_gpr_sparse *gp);
/* Append an energy `e` (Ha) and gradient `g` observation at coordinates `q` to sparse GPR surrogate `gp`; returns 0 on success. */
int gdft_gpr_sparse_add(gdft_gpr_sparse *gp, const double *q, double e, const double *g);
/* Fit the sparse GPR inducing-point kernel weights on `gp` using `blas` across `nthreads` threads; returns 0 on success. */
int gdft_gpr_sparse_fit(const gdft_blas *bl, gdft_gpr_sparse *gp, int nthreads);
/* Predict energy `e_out`, gradient `g_out`, and optional Hessian `h_out` at `q` from fitted sparse GPR `gp`; returns 0 on success. */
int gdft_gpr_sparse_predict(const gdft_blas *bl, const gdft_gpr_sparse *gp,
    const double *q, double *e_out, double *g_out, double *h_out);

/* ---- Active-Region TRIC: O(1) Active-Region / Frozen-Environment TRIC + delta_geom Opt ---- */
typedef struct {
    int natm_tot;
    int n_act, n_buf;         /* active and buffer atom counts = O(1) */
    int nbas_tot, n_gblk_tot;
    int *act_idx;             /* [n_act] active atom indices */
    int *buf_idx;             /* [n_buf] buffer atom indices */
    double *ref_xyz;          /* [natm_tot * 3] reference coordinates */
    uint8_t *dirty_shell;     /* [nbas_tot] bitmask of dirty shells */
    uint8_t *dirty_gblk;      /* [n_gblk_tot] bitmask of dirty SSF grid blocks */
    int step_since_refresh;   /* resets to 0 every k_refresh steps */
    int k_refresh;            /* default 10 */
    double r_buf_bohr;        /* default 8.0 bohr */
    double tau_geom;          /* default 1e-5 bohr */
} gdft_active_opt_ctx;

/* Initialize an active-region geometry optimization context `ctx` for `n_act` active atoms with buffer radius `r_buf_bohr` (bohr); returns 0 on success. */
int gdft_active_opt_init(gdft_active_opt_ctx *ctx, int natm_tot, const double *xyz_init,
    const int *act_idx, int n_act, int nbas_tot, int n_gblk_tot, double r_buf_bohr);
/* Release dirty-mask and geometry buffers owned by active-region context `ctx`. */
void gdft_active_opt_free(gdft_active_opt_ctx *ctx);
/* Update dirty shell and grid-block masks in `ctx` for updated coordinates `xyz_new` (bohr), setting `*need_full_refresh`; returns 0 on success. */
int gdft_active_opt_update_dirty(gdft_active_opt_ctx *ctx, const double *xyz_new,
    const int *shell_atom, const double *gblk_center, int *need_full_refresh);
/* Compute a trust-region TRIC optimization step `dxyz_act` (bohr) for active atoms from `grad_act` and `h_act`; returns 0 on success. */
int gdft_tric_active_step(const gdft_active_opt_ctx *ctx, const double *xyz,
    const double *grad_act, const double *h_act, double trust_r, double *dxyz_act);

/* ---- Geodesic Sella: Hierarchical Multi-Level Preconditioned Sella & Geodesic GSM/CI-NEB ---- */
typedef struct {
    int dim_ic;               /* redundant internal / active coordinate dimension */
    int max_ritz;             /* Davidson subspace cap (default 8) */
    int n_ritz;               /* current Krylov subspace vectors */
    double trust_r;           /* adaptive geodesic trust radius */
    int use_nddo_precond;     /* 1: seed H0 from C11 NDDO curvature */
    double *h_approx;         /* [dim_ic * dim_ic] Bofill/TS-BFGS Hessian */
    double *ritz_v;           /* [max_ritz * dim_ic] partial-Hessian Krylov basis */
    double *q_prev;           /* [dim_ic] previous coordinate vector */
    double *g_prev;           /* [dim_ic] previous gradient vector */
    double *ts_mode;          /* [dim_ic] tracked lowest curvature eigenvector */
    double eig_min;           /* tracked lowest eigenvalue */
    int has_prev;
} gdft_sella_ctx;

/* Initialize a Sella saddle-point trust-region solver context `ctx` of dimension `dim_ic` with radius `trust_r`; returns 0 on success. */
int gdft_sella_init(gdft_sella_ctx *ctx, int dim_ic, int max_ritz, double trust_r,
    int use_nddo_precond, const double *h0_opt);
/* Release Ritz subspace and Hessian buffers owned by Sella context `ctx`. */
void gdft_sella_free(gdft_sella_ctx *ctx);
/* Interpolate an `n_img`-image geodesic reaction path `xyz_path_out` (bohr) between reactant `xyz_r` and product `xyz_p`; returns 0 on success. */
int gdft_path_geodesic_init(int natm, int n_img, const double *xyz_r,
    const double *xyz_p, double *xyz_path_out);
/* Compute the next Sella saddle-point step `dq_out` from internal coordinates `q` and gradient `g_q`, flagging `*need_hv_probe`; returns 0 on success. */
int gdft_sella_step(const gdft_blas *bl, gdft_sella_ctx *ctx, const double *q,
    const double *g_q, double *dq_out, int *need_hv_probe);

/* ---- M08 & Sparse nMR: Sparse nMR Screening + TT-VCI / vDMRG & MCTDH ---- */
typedef struct {
    int n_modes;
    int n_gh;                 /* Gauss-Hermite grid points per mode (default 9) */
    int n_pairs, n_triples;   /* O(n_modes) screened counts */
    int *pair_ij;             /* [n_pairs * 2] */
    int *triple_ijk;          /* [n_triples * 3] */
    double *wnum_cm;          /* [n_modes] harmonic frequencies in cm^-1 */
    double *gh_x;             /* [n_gh] Gauss-Hermite nodes */
    double *gh_w;             /* [n_gh] Gauss-Hermite weights */
    double *v1_grid;          /* [n_modes * n_gh] 1-mode anharmonic values (Ha) */
    double *v2_grid;          /* [n_pairs * n_gh * n_gh] 2-mode couplings (Ha) */
    double *v3_grid;          /* [n_triples * n_gh * n_gh * n_gh] 3-mode couplings (Ha) */
    double *dip_coupling;     /* [n_pairs] long-range dipole-dipole coupling (Ha) */
} gdft_nmr_pes;

typedef struct {
    int d_modal;              /* modals per mode (default 8) */
    int max_rank;             /* TT bond dimension cap r_max (default 32) */
    int n_sweeps;             /* vDMRG/AMEn sweeps (default 6) */
    int n_states;             /* number of lowest/target states to solve */
    double svd_tol;           /* adaptive SVD truncation (default 1e-8) */
    double target_cm;         /* folded-spectrum target frequency (0 = ground+lowest) */
} gdft_tt_vib_cfg;

typedef struct {
    int n_modes;              /* N_m */
    int d_modal;              /* modals per mode */
    int max_rank;             /* TT bond dimension cap */
    int *ranks;               /* [n_modes + 1], ranks[0] = ranks[n_modes] = 1 */
    int *mode_order;          /* [n_modes] Fiedler permutation */
    double **cores;           /* [n_modes] each [ranks[k] * d_modal * ranks[k+1]] */
} gdft_tt_vib;

/* Release tensor-train cores owned by vibrational state `st`. */
void gdft_tt_vib_free(gdft_tt_vib *st);
/* Solve vibrational CI eigenstates in tensor-train format on PES `pes`, writing eigenvalues `evals_cm_out` (cm^-1) and `states_out`; returns 0 on success. */
int gdft_tt_vci_solve(const gdft_blas *bl, const gdft_nmr_pes *pes,
    const gdft_tt_vib_cfg *cfg, int nthreads, double *evals_cm_out, gdft_tt_vib *states_out);
/* Advance tensor-train vibrational wavefunction `state` by one TDVP time step `dt_au` (a.u.), writing energy and norm; returns 0 on success. */
int gdft_mctdh_tdvp_step(const gdft_blas *bl, const gdft_nmr_pes *pes, gdft_tt_vib *state,
    double dt_au, int nthreads, double *e_exp_out, double *norm_out);

/* ---- FFT Vibronic: Fast Toeplitz/FFT Vibronic (TD-FC/HT) & Local-Mode Chromophore Projection ---- */
typedef struct {
    int n_modes_tot;
    int n_loc;                /* compressed chromophore modes O(1) */
    int n_fft;                /* power-of-2 time grid (default 4096) */
    double temp_k;            /* temperature in Kelvin */
    double dt_au;             /* time step in a.u. */
    double e_ad_au;           /* adiabatic 0-0 excitation energy in Ha */
    double gamma_l, sigma_g;  /* Lorentzian & Gaussian broadening (a.u.) */
    double *w_gs_loc;         /* [n_loc] active GS frequencies (a.u.) */
    double *w_es_loc;         /* [n_loc] active ES frequencies (a.u.) */
    double *j_loc;            /* [n_loc * n_loc] active Duschinsky block */
    double *k_loc;            /* [n_loc] active displacement vector */
    double *w_gs_spec;        /* [n_modes_tot - n_loc] spectator frequencies (a.u.) */
    double *w_es_spec;        /* [n_modes_tot - n_loc] spectator ES frequencies */
    double *k_spec;           /* [n_modes_tot - n_loc] spectator displacements */
    double mu0[3];            /* FC transition dipole */
    double *dmu_dq;           /* [n_loc * 3] HT dipole derivatives (nullable) */
} gdft_vibronic_ctx;

/* Build a rank-compressed vibronic correlation-function context `ctx_out` from harmonic frequencies, Duschinsky `J_full`, and shift `K_full`; returns 0 on success. */
int gdft_vibronic_compress(int n_modes_tot, const double *w_gs_au, const double *w_es_au,
    const double *J_full, const double *K_full, const double mu0[3], const double *dmu_dq_full,
    double tol_svd, int n_fft, double temp_k, double dt_au, double e_ad_au,
    double gamma_l, double sigma_g, gdft_vibronic_ctx *ctx_out);
/* Release compressed mode matrices and FFT buffers owned by vibronic context `ctx`. */
void gdft_vibronic_free(gdft_vibronic_ctx *ctx);
/* Evaluate the time-dependent Franck-Condon/Herzberg-Teller spectrum (`omega_cm_out`, `spec_out`) from `ctx`; returns 0 on success. */
int gdft_vibronic_td_fcht(const gdft_blas *bl, const gdft_vibronic_ctx *ctx,
    int nthreads, double *omega_cm_out, double *spec_out);

/* ---- RPC & Banded Instanton: Ab Initio Ring-Polymer Contraction (RPC) & Banded O(P) RP-Instanton ---- */
typedef struct {
    int natm;
    int n_beads;              /* full ring-polymer beads P (32-128) */
    int n_contract;           /* contracted DFT beads P' (1-8) */
    double beta_au;           /* 1 / (k_B T) in Ha^-1 */
    double *t_mat;            /* [n_contract * n_beads] normal-mode contraction */
    double *q_beads;          /* [n_beads * 3 * natm] */
    double *p_beads;          /* [n_beads * 3 * natm] */
} gdft_rpc_ctx;

typedef int (*gdft_rpc_pes_fn)(int natm, const double *xyz, double *e_out, double *grad_out, void *ctx);

/* Initialize a ring-polymer contraction context `rpc` contracting `n_beads` beads onto `n_contract` centroids at inverse temperature `beta_au`; returns 0 on success. */
int gdft_rpc_init(gdft_rpc_ctx *rpc, int natm, int n_beads, int n_contract, double beta_au,
    const double *q_init);
/* Release bead coordinates and transformation matrices owned by `rpc`. */
void gdft_rpc_free(gdft_rpc_ctx *rpc);
/* Evaluate ring-polymer contracted bead forces `f_beads_out` (Ha/bohr) and total energy `e_tot_out` (Ha) from `dft_fn` and `ref_fn`; returns 0 on success. */
int gdft_rpc_force_eval(gdft_rpc_pes_fn dft_fn, void *dft_ctx, gdft_rpc_pes_fn ref_fn, void *ref_ctx,
    const gdft_rpc_ctx *rpc, int nthreads, double *f_beads_out, double *e_tot_out);
/* Compute the log-determinant `logdet_out` and negative-eigenvalue count `n_neg_out` of the block-tridiagonal instanton Hessian; returns 0 on success. */
int gdft_instanton_logdet_banded(const gdft_blas *bl, int n_beads, int dim_bead,
    const double *hess_beads, double spring_k, double *logdet_out, int *n_neg_out);

/* ---- Gap-Gated RESPA-MASH: RESPA + XL-BOMD + Delta-ML for MASH / AIMS / WT-MetaD ---- */
typedef struct {
    int dof;
    int n_states;             /* electronic states for multi-state MASH */
    int active_state;         /* deterministic state with max |c_k|^2 */
    int n_respa;              /* inner steps per outer QM step (default 8) */
    double dt_inner_au;       /* 0.25 fs in a.u. (~10.335 a.u.) */
    double gap_qm_thresh;     /* 0.15 eV in Ha (~0.005512 Ha) gap gate for exact NACV */
    double sigma_ml_thresh;   /* uncertainty gate in Ha/bohr */
    const double *mass_au;    /* [dof] masses in a.u. */
    double *c_re, *c_im;      /* [n_states] MASH mapping amplitudes */
    double *p_aux_xl;         /* [xl_dim] XL-BOMD auxiliary density/state vector */
    int xl_dim;
    int qm_eval_count;        /* diagnostic: exact QM calls triggered */
    int surr_eval_count;      /* diagnostic: fast surrogate calls */
    int n_hops;
} gdft_mash_respa_ctx;

/* Initialize a multiple-time-step RESPA MASH dynamics context `ctx` for `dof` coordinates and `n_states` electronic states; returns 0 on success. */
int gdft_mash_respa_init(gdft_mash_respa_ctx *ctx, int dof, int n_states, int init_state,
    int n_respa, double dt_inner_au, const double *mass_au, int xl_dim);
/* Release state and propagator buffers owned by RESPA MASH context `ctx`. */
void gdft_mash_respa_free(gdft_mash_respa_ctx *ctx);
/* Advance RESPA MASH coordinates `xyz` and velocities `vel` (a.u.) by one outer step using `qm_fn` and `ref_fn`; returns 0 on success. */
int gdft_mash_respa_step(gdft_na_pes_fn qm_fn, void *qm_ctx, gdft_na_pes_fn ref_fn, void *ref_ctx,
    gdft_mash_respa_ctx *ctx, double *xyz, double *vel, double *e_tot_out);

/* ---- Local-Proton NEO: Local-Proton O(1) Multicomponent NEO-DFT / NEO-MP2 ---- */
typedef struct {
    int n_qprot;              /* number of quantum protons */
    int n_grid_tot;           /* total molecular SSF grid points */
    int *prot_atom_idx;       /* [n_qprot] indices in classical molecule */
    int *e_shell_list;        /* CSR list of O(1) electronic shells per proton */
    int *e_shell_ptr;         /* [n_qprot + 1] */
    int *gpts_list;           /* CSR list of O(1) local SSF grid points per proton */
    int *gpts_ptr;            /* [n_qprot + 1] */
    double r_cut_prot;        /* default 2.5 bohr */
} gdft_neo_local_ctx;

/* Initialize a spatially localized NEO quantum-proton context `ctx` with cutoff radius `r_cut_prot` (bohr); returns 0 on success. */
int gdft_neo_local_init(gdft_neo_local_ctx *ctx, int natm, const double *xyz,
    const int *prot_idx, int n_qprot, int nbas, const int *shell_atom,
    int n_grid, const double *grid_xyz, double r_cut_prot);
/* Release local grid and shell masks owned by NEO context `ctx`. */
void gdft_neo_local_free(gdft_neo_local_ctx *ctx);
/* Evaluate localized EPC17-2 electron-proton correlation energy `e_epc_out` (Ha) and potentials `v_e_out`, `v_p_out`; returns 0 on success. */
int gdft_neo_epc17_2_local(const gdft_neo_local_ctx *ctx, const double *rho_e,
    const double *rho_p, const double *w_grid, int nthreads,
    double *e_epc_out, double *v_e_out, double *v_p_out);
/* Evaluate localized NEO electron-proton MP2 correlation energy `e_neo_mp2_out` (Ha) from local integrals `eri_ep_loc`; returns 0 on success. */
int gdft_neo_mp2_local(const gdft_neo_local_ctx *ctx, int n_occ_loc, int n_vir_loc,
    int n_p_vir, const double *eps_e_occ, const double *eps_e_vir, double eps_p_occ,
    const double *eps_p_vir, const double *eri_ep_loc, int nthreads, double *e_neo_mp2_out);

/* ---- Bootstrap Embedding: Bootstrap Embedding (BE) & Overlap-Matched Linear-Scaling L-DMET ---- */
typedef struct {
    int n_frag;
    int n_ao;
    int be_order;             /* 1: BE1, 2: BE2 (1st-shell overlap), 3: BE3 */
    int *center_ptr, *center_lo; /* CSR center LOs per fragment */
    int *edge_ptr, *edge_lo;     /* CSR edge LOs per fragment */
    int *env_ptr, *env_lo;       /* O(1) BCSR-screened env LOs for bath SVD */
    double *lambda_pot;          /* flattened edge-matching Lagrange potentials */
    int n_lambda;
    double tau_bath;             /* 1e-8 BCSR bath screening threshold */
    int max_be_iter;             /* default 12 */
} gdft_be_ctx;

/* Initialize a bootstrap embedding (BE) fragment-bath context `be` of order `be_order` from sparse OAO density `D_oao`; returns 0 on success. */
int gdft_be_ctx_init(gdft_be_ctx *be, int n_ao, int n_frag, const int *ao_frag,
    const gdft_bcsr *D_oao, int be_order, double tau_bath);
/* Release fragment and bath projector buffers owned by BE context `be`. */
void gdft_be_ctx_free(gdft_be_ctx *be);
/* Run localized bootstrap embedding / L-DMET using `H_oao`, `D_oao`, and `solver_kind`, writing `e_be_out` (Ha) and `be_mismatch_out`; returns 0 on success. */
int gdft_be_l_dmet_run(const gdft_blas *bl, const gdft_bcsr *H_oao, const gdft_bcsr *D_oao,
    const double *eri_diag, gdft_be_ctx *be, int solver_kind, int nthreads,
    double *e_be_out, double *be_mismatch_out);

/* ---- Cell-List FMM-FMO: Multilevel FMM-FMO & Screened Linear-Scaling EE-MBE(2/3) + Analytic Grad ---- */
typedef struct {
    int n_frag;
    int n_dimers, n_trimers;  /* strictly O(n_frag) via 3D cell list */
    int *dimer_ij;            /* [n_dimers * 2] */
    int *trimer_ijk;          /* [n_trimers * 3] */
    int fmm_lmax;             /* default 10 */
    double r_cut_dimer, r_cut_trimer;
} gdft_fmo_graph;

/* Build the FMO dimer/trimer interaction graph `g_out` from fragment centroids and distance cutoffs (bohr); returns 0 on success. */
int gdft_fmo_graph_build(int n_frag, const double *frag_centroids, double r_cut_dimer,
    double r_cut_trimer, int fmm_lmax, gdft_fmo_graph *g_out);
/* Release neighbor lists owned by FMO interaction graph `g`. */
void gdft_fmo_graph_free(gdft_fmo_graph *g);
/* Run FMM-accelerated FMO energy and optional gradient (`grad_out`, Ha/bohr) calculation up to many-body `order`; returns 0 on success. */
int gdft_fmo_fmm_run(const gdft_job *job, int n_frag, const int *atom_frag, int order,
    double r_cut_dimer, double r_cut_trimer, int corr_method, int want_grad,
    double *e_tot_out, double *e_corr_out, double *grad_out);

/* ---- Implicit AD-DFT & Revolve: Checkpoint-Free Implicit-Differentiation AD-DFT & Revolve Checkpointing ---- */
typedef enum {
    GDFT_REV_ADVANCE = 0,
    GDFT_REV_TAKE_CKPT = 1,
    GDFT_REV_RESTORE_CKPT = 2,
    GDFT_REV_FIRST_TURN = 3,
    GDFT_REV_YOU_TURN = 4,
    GDFT_REV_TERMINATE = 5
} gdft_revolve_action;

typedef struct {
    int n_steps;              /* total trajectory steps N_t */
    int n_ckpts;              /* O(log N_t) Revolve checkpoint slots */
    int64_t state_doubles;    /* size of one state snapshot */
    double *ckpt_buf;         /* [n_ckpts * state_doubles] checkpoint storage */
    int *ckpt_step;           /* [n_ckpts] step index stored in each slot */
    int cur_step;             /* current forward step */
    int target_rev;           /* next reverse step to differentiate */
    int phase;                /* 0: forward, 1: reverse */
    int n_fwd_evals;          /* diagnostic count of forward steps */
} gdft_revolve_ctx;

/* Initialize an optimal binomial checkpointing (Revolve) schedule `rev` for `n_steps` trajectory steps and `n_ckpts` slots; returns 0 on success. */
int gdft_revolve_init(gdft_revolve_ctx *rev, int n_steps, int n_ckpts, int64_t state_doubles);
/* Release checkpoint storage owned by Revolve scheduler `rev`. */
void gdft_revolve_free(gdft_revolve_ctx *rev);
/* Advance Revolve scheduler `rev`, writing the next step index `step_out` and checkpoint `slot_out` and returning the action enum. */
int gdft_revolve_next_action(gdft_revolve_ctx *rev, int *step_out, int *slot_out);
/* Compute implicit-differentiation adjoint sensitivities `dL_dxyz_out` (Ha/bohr) and `dL_dxc_out` from density adjoint `dL_dD`; returns 0 on success. */
int gdft_ad_implicit_vjp(const gdft_job *job, const double *dL_dD, int nthreads,
    double *dL_dxyz_out, double *dL_dxc_out);

#ifdef __cplusplus
}
#endif
