/* Spectroscopy and Nonadiabatic Quantum Dynamics public C11 APIs:
 * Core-Valence Separation (CVS-TDDFT, XAS, XPS, RIXS)
 * Variational Anharmonic VSCF / VMP2 / VCI (nMR Gauss-Hermite DVR)
 * Exact O(N^3) Time-Dependent Vibronic Spectra (TD-FC / TD-HT, Abs/Emi/ECD/CPL)
 * Relativistic Magnetic Properties (EPR g-Tensor, D-Tensor ZFS, Faraday MCD)
 * Non-Adiabatic Dynamics: MASH (Mannouch & Richardson 2023) & AIMS
 * Nuclear-Electronic Orbital (NEO-DFT / NEO-TDDFT / NEO-MP2 + Analytic Gradient)
 * Ring-Polymer Instanton (RP-Instanton) Quantum Tunneling Rates & Splittings
 * Geodesic Path Interpolation, Sella TS Optimizer, & Well-Tempered Metadynamics */
#pragma once
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Core-Valence Separation (CVS-TDDFT, XAS, XPS, RIXS). */
typedef struct {
    int core_lo; /* first core occupied MO index (inclusive, 0-based) */
    int core_hi; /* last core occupied MO index (exclusive; 0 = auto from atom_idx/shell_l) */
    int atom_idx; /* target atom index for auto core selection (-1 = use core_lo..core_hi) */
    int shell_l; /* 0 for K-edge (1s), 1 for L2,3-edge (2p) */
    int nstates; /* number of core-excited states to compute */
    int paired; /* 0 = CVS-TDA, 1 = full CVS-TDDFT (RPA) */
    int triplet; /* 0 = singlet, 1 = triplet */
    int use_rel_shift; /* 1 = add 1e scalar relativistic MV+Darwin core shift */
    int n_rixs_out; /* number of RIXS emission energy grid points (0 = skip RIXS) */
    double rixs_w_in; /* incident X-ray photon energy in Ha (0 = first bright XAS peak) */
    double rixs_w_min; /* min emission energy loss in Ha */
    double rixs_w_max; /* max emission energy loss in Ha */
    double rixs_gamma; /* core-hole HWHM lifetime broadening in Ha (default 0.005) */
} gdft_cvs_cfg;

typedef struct {
    int nstates;
    int n_core;
    double rel_shift; /* scalar relativistic core shift applied in Ha */
    double *exc_e; /* (nstates) XAS excitation energies in Ha */
    double *osc; /* (nstates) XAS oscillator strengths */
    double *dip; /* (nstates, 3) XAS transition dipole vectors in a.u. */
    double *xps_ip; /* (n_core) core-level XPS ionization potentials in Ha */
    int n_rixs_out;
    double *rixs_w_out; /* (n_rixs_out) emitted photon energy grid in Ha */
    double *rixs_sigma; /* (n_rixs_out) isotropic Kramers-Heisenberg RIXS cross-section */
    double rixs_tensor[9]; /* 3x3 elastic/resonant Kramers-Heisenberg scattering tensor at w_in */
} gdft_cvs_res;

/* Run core-valence-separated (CVS) TD-DFT for X-ray absorption spectra configured by `cfg`, writing `out`; returns 0 on success. */
int gdft_cvs_tddft_run(const gdft_job *job, const gdft_cvs_cfg *cfg, gdft_cvs_res *out);
/* Release all result arrays owned by CVS-TD-DFT result `res`. */
void gdft_cvs_res_free(gdft_cvs_res *res);

/* Variational Anharmonic VSCF / VMP2 / VCI (nMR Gauss-Hermite DVR). */
typedef double (*gdft_vscf_pes_fn)(int nmodes, const double *q_mw, void *ctx);

typedef struct {
    int nmodes; /* number of vibrational modes */
    int n_grid; /* Gauss-Hermite DVR quadrature points per mode (default 11) */
    int n_modals; /* number of VSCF modals retained per mode for VMP2/VCI (default 6) */
    int max_exc; /* VCI max simultaneous mode excitations (1..3, default 2) */
    int max_sum; /* VCI max total vibrational quanta sum (default 4) */
    int n_states; /* number of lowest VCI eigenstates to extract */
    int mr_order; /* n-mode representation order: 1, 2, or 3 (default 2) */
    int max_iter; /* max VSCF self-consistent iterations (default 60) */
    int nthreads; /* OpenMP thread count (0 = default) */
    double tol; /* VSCF energy convergence tolerance in Ha (default 1e-10) */
    const double *omega; /* (nmodes) harmonic frequencies in Ha (defines DVR length scale) */
} gdft_vscf_cfg;

typedef struct {
    int nmodes;
    int n_states;
    int vci_dim;
    int vscf_iters;
    double zpe_harm; /* harmonic ZPE in Ha */
    double zpe_vscf; /* VSCF ground-state energy in Ha */
    double zpe_vmp2; /* VMP2 ground-state energy in Ha */
    double zpe_vci; /* VCI ground-state energy in Ha */
    double *fund_vscf; /* (nmodes) VSCF fundamental transitions in cm^-1 */
    double *fund_vmp2; /* (nmodes) VMP2 fundamental transitions in cm^-1 */
    double *fund_vci; /* (nmodes) VCI fundamental transitions in cm^-1 */
    double *vci_e; /* (n_states) VCI total state energies in Ha */
    double *vci_cm; /* (n_states) VCI transitions relative to ground state in cm^-1 */
} gdft_vscf_res;

/* Run vibrational SCF and VCI anharmonic spectroscopy using PES callback `pes_fn`, writing `out`; returns 0 on success. */
int gdft_vscf_vci_run(const gdft_vscf_cfg *cfg, gdft_vscf_pes_fn pes_fn, void *pes_ctx, gdft_vscf_res *out);
/* Run VSCF/VCI anharmonic spectroscopy from precomputed cubic (`phi3`) and quartic (`phi4`) force fields into `out`; returns 0 on success. */
int gdft_vscf_vci_qff(const gdft_vscf_cfg *cfg, const double *phi3, const double *phi4, gdft_vscf_res *out);
/* Release all result arrays owned by VSCF/VCI result `res`. */
void gdft_vscf_res_free(gdft_vscf_res *res);

/* Exact O(N^3) Time-Dependent Vibronic Spectra (TD-FC / TD-HT). */
enum {
    GDFT_VIB_ABS = 0, /* one-photon absorption */
    GDFT_VIB_EMI = 1, /* fluorescence emission */
    GDFT_VIB_ECD = 2, /* electronic circular dichroism */
    GDFT_VIB_CPL = 3  /* circularly polarized luminescence */
};

typedef struct {
    int nmodes; /* number of normal modes */
    int spec_type; /* GDFT_VIB_ABS .. GDFT_VIB_CPL */
    int n_fft; /* power-of-2 FFT grid size (default 4096) */
    int nthreads; /* OpenMP thread count */
    int use_ht; /* 1 = include Herzberg-Teller linear dipole derivatives */
    double temp_k; /* temperature in Kelvin (0 = zero-T limit) */
    double e_00; /* adiabatic 0-0 transition energy in Ha */
    double gamma_hwhm; /* Lorentzian HWHM broadening in Ha (default 2e-4) */
    double sigma_gauss; /* Gaussian broadening in Ha (default 0) */
    double dt; /* correlation function time step in a.u. (0 = auto from w_max) */
    const double *w_init; /* (nmodes) initial-state harmonic frequencies in Ha */
    const double *w_final; /* (nmodes) final-state harmonic frequencies in Ha */
    const double *J_dusch; /* (nmodes, nmodes) Duschinsky rotation Q_i = J Q_f + K (NULL = I) */
    const double *K_shift; /* (nmodes) mass-weighted shift vector in a.u. (NULL = 0) */
    double mu_0[3]; /* equilibrium electric transition dipole in a.u. */
    double m_0[3]; /* equilibrium magnetic transition dipole in a.u. (ECD/CPL) */
    const double *dmu_dq; /* (nmodes, 3) Herzberg-Teller d(mu)/dQ_f in a.u. (NULL if FC only) */
} gdft_vibronic_cfg;

typedef struct {
    int n_pts;
    double fc_00; /* exact 0-0 Franck-Condon factor |<0_i|0_f>|^2 */
    double moment_0; /* integrated spectral zeroth moment (sum rule) */
    double moment_1; /* first spectral moment (mean transition energy in Ha) */
    double *omega; /* (n_pts) photon energy grid in Ha */
    double *intensity; /* (n_pts) vibronic lineshape intensity */
} gdft_vibronic_res;

/* Compute time-dependent Franck-Condon/Herzberg-Teller vibronic spectra configured by `cfg`, writing `out`; returns 0 on success. */
int gdft_vibronic_td_run(const gdft_vibronic_cfg *cfg, gdft_vibronic_res *out);
/* Release spectrum arrays owned by vibronic result `res`. */
void gdft_vibronic_res_free(gdft_vibronic_res *res);

/* Relativistic EPR g-Tensor, D-Tensor ZFS, & Faraday MCD. */
typedef struct {
    double g_tot[9]; /* 3x3 total g-tensor */
    double g_rmc[9]; /* 3x3 relativistic mass correction */
    double g_gc[9]; /* 3x3 diamagnetic gauge correction */
    double g_ozsoc[9]; /* 3x3 paramagnetic OZ/SOC cross-term */
    double g_princ[3]; /* principal g-values (sorted) */
    double dg_ppm[3]; /* principal g-shifts (g - g_e) in ppm */
    double dg_iso_ppm; /* isotropic g-shift in ppm */
} gdft_epr_gtensor_res;

typedef struct {
    double d_tot[9]; /* 3x3 traceless ZFS D-tensor in cm^-1 */
    double d_soc[9]; /* 3x3 2nd-order SOC contribution in cm^-1 */
    double d_ss[9]; /* 3x3 spin-spin dipolar contribution in cm^-1 */
    double d_princ[3]; /* principal eigenvalues in cm^-1 */
    double D_cm; /* axial ZFS parameter D in cm^-1 */
    double E_cm; /* rhombic ZFS parameter E in cm^-1 */
    double e_over_d; /* rhombicity |E/D| in [0, 1/3] */
} gdft_epr_zfs_res;

typedef struct {
    int nstates;
    double *exc_e; /* (nstates) excitation energies in Ha */
    double *osc; /* (nstates) oscillator strengths */
    double *A_term; /* (nstates) Faraday A-terms in a.u. */
    double *B_term; /* (nstates) Faraday B-terms in a.u. */
    double *C_term; /* (nstates) Faraday C-terms in a.u. */
} gdft_mcd_res;

/* Compute the relativistic EPR electronic g-tensor for `job`, writing `out`; returns 0 on success. */
int gdft_epr_gtensor_run(const gdft_job *job, gdft_epr_gtensor_res *out);
/* Compute the EPR zero-field splitting D-tensor (Pederson-Khanna or coupled-perturbed Neese) into `out`; returns 0 on success. */
int gdft_epr_zfs_run(const gdft_job *job, int use_cp_neese, gdft_epr_zfs_res *out);
/* Compute magnetic circular dichroism (MCD) Faraday A/B/C terms for `nstates` excited states into `out`; returns 0 on success. */
int gdft_mcd_run(const gdft_job *job, int nstates, int paired, gdft_mcd_res *out);
/* Release state arrays owned by MCD result `res`. */
void gdft_mcd_res_free(gdft_mcd_res *res);

/* MASH (Mapping Approach to Surface Hopping) & AIMS. */
/* Generic multi-state PES callback: fills e[nstates], grad[nstates*dof], nacv[nstates*nstates*dof] */
typedef int (*gdft_na_pes_fn)(int dof, int nstates, const double *x, double *e, double *grad, double *nacv, void *ctx);

typedef struct {
    int dof; /* nuclear degrees of freedom */
    int nstates; /* number of adiabatic states (>= 2) */
    int init_state; /* initial adiabatic state index */
    int nsteps; /* nuclear time steps */
    int elec_substeps; /* electronic propagation substeps per nuclear step (default 20) */
    int n_traj; /* number of ensemble trajectories (1 for single trajectory) */
    int nthreads; /* OpenMP thread count */
    uint64_t seed; /* PRNG seed for initial Bloch-sphere sampling */
    double dt; /* nuclear time step in a.u. */
    const double *mass; /* (dof) nuclear masses in a.u. (m_e) */
    const double *x0; /* (dof) initial nuclear coordinates in bohr */
    const double *v0; /* (dof) initial nuclear velocities in a.u. */
} gdft_mash_cfg;

typedef struct {
    int nstates;
    int n_traj;
    int total_hops;
    int total_frust;
    double max_edrift; /* max total energy drift across ensemble in Ha */
    double *pop_final; /* (nstates) MASH-weighted final adiabatic populations */
    double *trans_prob; /* (nstates) transmission probability (x_final > 0) per state */
    double *refl_prob; /* (nstates) reflection probability (x_final <= 0) per state */
} gdft_mash_res;

/* Run mapping approach to surface hopping (MASH) nonadiabatic dynamics using callback `pes_fn`, writing `out`; returns 0 on success. */
int gdft_mash_run(const gdft_mash_cfg *cfg, gdft_na_pes_fn pes_fn, void *pes_ctx, gdft_mash_res *out);
/* Run on-the-fly MASH nonadiabatic dynamics on `job` for `nsteps` steps of size `dt` (a.u.) from velocity `v0`, writing `out`; returns 0 on success. */
int gdft_mash_job_run(const gdft_job *job, int nstates, int init_state, int nsteps, double dt,
    const double *v0, gdft_mash_res *out);
/* Release trajectory arrays owned by MASH result `res`. */
void gdft_mash_res_free(gdft_mash_res *res);

typedef struct {
    int dof;
    int nstates;
    int init_state;
    int nsteps;
    int max_tbf; /* max Trajectory Basis Functions (default 32) */
    int nthreads;
    double dt;
    double spawn_thresh; /* |v . d_IJ| spawning threshold in a.u. (default 0.02) */
    double min_overlap; /* min overlap to prevent redundant spawns (default 0.6) */
    const double *mass; /* (dof) nuclear masses in a.u. */
    const double *alpha; /* (dof) frozen-Gaussian widths in bohr^-2 */
    const double *x0; /* (dof) initial wavepacket center */
    const double *p0; /* (dof) initial wavepacket momentum */
} gdft_aims_cfg;

typedef struct {
    int nstates;
    int n_tbf_final; /* total TBFs at end of simulation */
    int n_spawns; /* total spawning events */
    double norm_final; /* final total wavefunction norm <Psi|Psi> */
    double e_init; /* initial quantum expectation energy in Ha */
    double e_final; /* final quantum expectation energy in Ha */
    double *pop_final; /* (nstates) exact AIMS state populations */
} gdft_aims_res;

/* Run ab initio multiple spawning (AIMS) wavepacket dynamics using callback `pes_fn`, writing `out`; returns 0 on success. */
int gdft_aims_run(const gdft_aims_cfg *cfg, gdft_na_pes_fn pes_fn, void *pes_ctx, gdft_aims_res *out);
/* Release trajectory and amplitude arrays owned by AIMS result `res`. */
void gdft_aims_res_free(gdft_aims_res *res);

/* Nuclear-Electronic Orbital (NEO-DFT / NEO-TDDFT / NEO-MP2 + Grad). */
enum {
    GDFT_NEO_BAS_PB4D = 0, /* PB4-D proton basis (4s3p2d) */
    GDFT_NEO_BAS_PB4S = 1  /* compact 4s proton basis for fast tests */
};

typedef struct {
    int n_qprot; /* number of quantum protons */
    const int *qprot_idx; /* (n_qprot) atom indices of quantum protons in job */
    int p_basis; /* GDFT_NEO_BAS_PB4D or GDFT_NEO_BAS_PB4S */
    int use_epc17_2; /* 1 = include epc17-2 electron-proton correlation functional */
    int do_mp2; /* 1 = compute NEO-MP2 correlation energy */
    int do_tddft; /* 1 = compute coupled NEO-TDDFT excitations */
    int tddft_nstates; /* number of NEO-TDDFT roots */
    int do_grad; /* 1 = compute analytic nuclear gradient */
    int max_iter; /* max coupled NEO-SCF iterations (default 80) */
    int nthreads; /* OpenMP thread count */
    double tol; /* NEO-SCF energy convergence in Ha (default 1e-10) */
    double p_mass; /* quantum nuclear mass in a.u. (0 = proton 1836.15267343; deuteron 3670.483) */
} gdft_neo_cfg;

typedef struct {
    int converged;
    int iters;
    int n_pbas; /* total protonic basis functions */
    double e_neo; /* total NEO-HF / NEO-DFT energy in Ha */
    double e_epc; /* epc17-2 electron-proton correlation energy in Ha */
    double e_mp2_ee; /* electron-electron MP2 correlation energy in Ha */
    double e_mp2_ep; /* electron-proton MP2 correlation energy in Ha */
    double e_mp2_pp; /* proton-proton MP2 correlation energy in Ha */
    double e_mp2_tot; /* total NEO-MP2 energy in Ha */
    double p_kin; /* quantum proton kinetic energy (ZPE contribution) in Ha */
    double *p_eps; /* (n_pbas) protonic MO eigenvalues in Ha */
    double *grad; /* (3 * natm) analytic nuclear gradient in Ha/bohr (if do_grad) */
    int tddft_n;
    double *tddft_e; /* (tddft_n) coupled NEO-TDDFT excitation energies in Ha */
} gdft_neo_res;

/* Run nuclear-electronic orbital (NEO-DFT/NEO-HF) calculation configured by `cfg`, writing `out`; returns 0 on success. */
int gdft_neo_run(const gdft_job *job, const gdft_neo_cfg *cfg, gdft_neo_res *out);
/* Release nuclear orbital and energy arrays owned by NEO result `res`. */
void gdft_neo_res_free(gdft_neo_res *res);

/* Ring-Polymer Instanton (RP-Instanton) Tunneling Rates & Splittings. */
typedef int (*gdft_inst_pes_fn)(int dof, const double *x, double *e, double *grad, double *hess, void *ctx);

typedef struct {
    int dof; /* nuclear degrees of freedom */
    int n_beads; /* number of ring-polymer beads P (even, e.g. 32..128) */
    int max_iter; /* max saddle optimization iterations (default 120) */
    int nthreads; /* OpenMP thread count */
    double temp_k; /* temperature in Kelvin (must be below crossover T_c) */
    double tol; /* max ring-polymer gradient norm in Ha/bohr (default 1e-8) */
    double v_react; /* reactant minimum energy in Ha */
    double w_react_prod; /* product of reactant vibrational frequencies in a.u. (0 = 1D free/unit) */
    const double *mass; /* (dof) nuclear masses in a.u. */
    const double *x_ts; /* (dof) barrier / TS geometry for initial spread */
    const double *ts_mode; /* (dof) unstable mode unit vector (NULL = x-axis) */
    double init_spread; /* initial bead spread amplitude in bohr (default 0.5) */
} gdft_inst_cfg;

typedef struct {
    int converged;
    int iters;
    int n_beads;
    double t_cross_k; /* crossover temperature T_c = hbar * w_ts / (2*pi*kB) in K */
    double action_s; /* Euclidean instanton action S_E / hbar (dimensionless) */
    double b_norm; /* cyclic permutation mode normalization B_P */
    double k_inst_au; /* instanton tunneling rate k_inst(T) in a.u. (time^-1) */
    double k_inst_s; /* instanton tunneling rate in s^-1 */
    double k_cl_s; /* classical harmonic TST rate in s^-1 */
    double kappa_tun; /* tunneling enhancement factor k_inst / k_cl */
    double split_cm; /* tunneling splitting Delta_0 in cm^-1 (for double wells) */
    double *beads; /* (n_beads * dof) converged instanton bead geometries */
} gdft_inst_res;

/* Optimize a ring-polymer instanton tunneling pathway and rate using callback `pes_fn`, writing `out`; returns 0 on success. */
int gdft_instanton_run(const gdft_inst_cfg *cfg, gdft_inst_pes_fn pes_fn, void *pes_ctx, gdft_inst_res *out);
/* Release instanton bead and rate arrays owned by `res`. */
void gdft_inst_res_free(gdft_inst_res *res);

/* Geodesic Path Interpolation, Sella TS Optimizer, & WT-MetaD. */
int gdft_path_geodesic(int natm, const int *zval, const double *xyz_a, const double *xyz_b,
    int n_img, int max_iter, int nthreads, double *path_out);

typedef int (*gdft_opt_pes_fn)(int dof, const double *x, double *e, double *grad, void *ctx);

/** @brief Configuration for Sella geodesic saddle-point optimization. */
typedef struct {
    int dof;
    int max_iter; /* max Sella optimization steps (default 100) */
    int diag_iter; /* max iterative Davidson/Rayleigh-Ritz steps per geometry (default 12) */
    int nthreads;
    double tol_gmax; /* max gradient component convergence in Ha/bohr (default 1e-6) */
    double tol_grms; /* RMS gradient convergence in Ha/bohr (default 3e-7) */
    double trust_r; /* initial geodesic trust radius in bohr (default 0.15) */
    double fd_step; /* finite-difference step for directional H*v in bohr (default 1e-4) */
} gdft_sella_cfg;

typedef struct {
    int converged;
    int iters;
    int n_evals;
    double e_final;
    double gmax_final;
    double grms_final;
    double min_eig; /* lowest Hessian eigenvalue at converged TS (negative) */
    double sec_eig; /* second-lowest Hessian eigenvalue (positive) */
} gdft_sella_res;

/* Locate a first-order saddle point on analytical callback `pes_fn` via Sella trust-region optimization, updating `x_inout`; returns 0 on success. */
int gdft_opt_sella_pes(const gdft_sella_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    double *x_inout, gdft_sella_res *out);
/* Locate a transition state for `job` via Sella optimization, updating Cartesian geometry `xyz_inout` (bohr); returns 0 on success. */
int gdft_opt_sella_run(const gdft_job *job, const gdft_sella_cfg *cfg_opt, double *xyz_inout, gdft_sella_res *out);

typedef void (*gdft_cv_fn)(int dof, int n_cv, const double *x, double *s_out, double *ds_dx_out, void *ctx);

/** @brief Configuration for well-tempered metadynamics bias accumulation. */
typedef struct {
    int dof;
    int n_cv; /* number of collective variables (1..4) */
    int nsteps; /* MD steps */
    int deposit_stride; /* hill deposition stride in MD steps (default 20) */
    int nthreads;
    double dt; /* MD time step in a.u. */
    double temp_k; /* simulation temperature T in K */
    double delta_t_k; /* well-tempered bias temperature Delta_T in K (gamma = (T+dT)/T) */
    double hill_h0; /* initial Gaussian hill height w_0 in Ha */
    const double *hill_sigma; /* (n_cv) Gaussian widths sigma_d */
    double gamma_langevin; /* Langevin friction coefficient in a.u. (default 0.01) */
    uint64_t seed;
    const double *mass; /* (dof) masses in a.u. */
    const double *x0; /* (dof) initial coordinates */
    const double *v0; /* (dof) initial velocities (NULL = Maxwell-Boltzmann) */
} gdft_wtmetad_cfg;

typedef struct {
    int n_hills;
    int n_cv;
    double *hill_centers; /* (n_hills, n_cv) */
    double *hill_heights; /* (n_hills) well-tempered decayed heights w_k in Ha */
    double *x_final; /* (dof) */
    double *v_final; /* (dof) */
    double e_bias_final; /* final bias potential at final CV */
} gdft_wtmetad_res;

/* Run well-tempered metadynamics with PES callback `pes_fn` and collective variable `cv_fn`, writing `out`; returns 0 on success. */
int gdft_wtmetad_run(const gdft_wtmetad_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    gdft_cv_fn cv_fn, void *cv_ctx, gdft_wtmetad_res *out);
/* Evaluate the reconstructed well-tempered metadynamics free-energy surface (Ha) at collective variable `s`. */
double gdft_wtmetad_eval_fes(const gdft_wtmetad_cfg *cfg, const gdft_wtmetad_res *res, const double *s);
/* Release Gaussian hill and trajectory arrays owned by metadynamics result `res`. */
void gdft_wtmetad_res_free(gdft_wtmetad_res *res);

#ifdef __cplusplus
}
#endif
