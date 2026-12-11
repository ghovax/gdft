/* Orthogonal, composable C API and strict validation layer for libgdft. */
#pragma once
#include "../gdft_drv.h"
#include "gdft_ckpt.h"
#include "gdft_mat.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Named validation thresholds and workflow limits. */
#define GDFT_ATOM_MIN_DIST_BOHR 0.2
#define GDFT_MAX_Z 118
#define GDFT_WF_MAX_STEPS 64
#define GDFT_DEP_NONE (-1)
#define GDFT_DEP_PREV (-2)

/* Structured error codes returned by validators and API entry points. */
typedef enum {
    GDFT_OK = 0,
    GDFT_ERR_NULL = 1,
    GDFT_ERR_GEOM_EMPTY = 2,
    GDFT_ERR_GEOM_NONFINITE = 3,
    GDFT_ERR_GEOM_OVERLAP = 4,
    GDFT_ERR_ATOM_Z = 5,
    GDFT_ERR_CHARGE_SPIN = 6,
    GDFT_ERR_BASIS = 7,
    GDFT_ERR_FUNC = 8,
    GDFT_ERR_METHOD_COMPAT = 9,
    GDFT_ERR_SOLVENT = 10,
    GDFT_ERR_GRID = 11,
    GDFT_ERR_PARAM = 12,
    GDFT_ERR_STATE = 13,
    GDFT_ERR_POSTHF_BOUNDS = 14,
    GDFT_ERR_WORKFLOW = 15,
    GDFT_ERR_RUNTIME = 16,
    GDFT_ERR_NOT_CONVERGED = 17,
    GDFT_ERR_ALLOC = 18
} gdft_err_code;

/* Structured diagnostic populated by every validator and executor. */
typedef struct {
    int code;
    char field[64];
    char msg[256];
} gdft_diag;

/* Return a human-readable error description string for status code `code`. */
const char *gdft_err_str(int code);

/* Molecular specification mirroring pyscf.gto.Mole (coordinates in bohr, spin = 2S = nalpha - nbeta). */
typedef struct {
    int natm;
    const int *z;
    const double *xyz; /* (natm, 3) in bohr */
    int charge;
    int spin; /* 2S = n_alpha - n_beta (0 = singlet, 1 = doublet, 2 = triplet) */
    int cart; /* 0 = spherical harmonics, 1 = Cartesian d/f shells */
    const char *basis;
    const char *ecp; /* optional ECP name or NULL */
    const int *ghost; /* optional (natm,) 0/1 ghost flags */
    int nchg;
    const double *chg_xyz; /* optional (nchg, 3) bohr */
    const double *chg_q; /* optional (nchg,) */
    int n_tv; /* 0..3 periodic lattice vectors */
    double tv[9]; /* bohr */
    int pbc_nk; /* k-point mesh density when n_tv > 0 */
} gdft_mol_spec;

typedef enum {
    GDFT_METHOD_RHF = 0,
    GDFT_METHOD_UHF = 1,
    GDFT_METHOD_ROHF = 2,
    GDFT_METHOD_RKS = 3,
    GDFT_METHOD_UKS = 4,
    GDFT_METHOD_ROKS = 5
} gdft_method_kind;

typedef enum {
    GDFT_SOLV_NONE = 0,
    GDFT_SOLV_IEFPCM = 1,
    GDFT_SOLV_CPCM = 2,
    GDFT_SOLV_DDCOSMO = 3,
    GDFT_SOLV_SMD = 4
} gdft_solv_model;

typedef enum {
    GDFT_DISP_NONE = 0,
    GDFT_DISP_D3 = 1,
    GDFT_DISP_D3BJ = 2
} gdft_disp_model;

typedef enum {
    GDFT_REL_NONE = 0,
    GDFT_REL_X2C = 1,
    GDFT_REL_DKH2 = 2
} gdft_rel_model;

/* Orthogonal SCF / DFT configuration mirroring pyscf.scf / pyscf.dft. */
typedef struct {
    int method; /* gdft_method_kind */
    const char *xc; /* XC functional name for RKS/UKS/ROKS; NULL or "hf" for RHF/UHF/ROHF */
    double conv_tol; /* SCF convergence tolerance; 0 uses engine default */
    int max_cycle; /* SCF max iterations; 0 uses GDFT_SCF_MAXIT */
    int qc; /* 0 = DIIS, 1 = Newton/QC */
    double fermi; /* Fermi smearing temperature in Kelvin; 0 = off */
    double level_shift; /* virtual orbital level shift in Hartree */
    int grid_level; /* DFT grid level (0 = default, 1..9) */
    int density_fit; /* 1 = density fitting (default), 0 = exact 4-center ERI */
    const char *aux_basis; /* optional auxiliary fitting basis */
    int cosx; /* 1 = COSX exchange, 0 = default */
    int rel; /* gdft_rel_model */
    int disp; /* gdft_disp_model */
    double disp_s6, disp_s8, disp_a1, disp_a2;
    int solv_model; /* gdft_solv_model */
    const char *solvent; /* solvent name when solv_model != NONE */
    double solv_eps; /* optional static dielectric override (> 1.0) */
    double solv_eps_inf; /* optional optical dielectric override (> 1.0) */
    int smd_aq; /* 1 for aqueous SMD parameters */
    double smd_a, smd_b, smd_g, smd_phi, smd_psi; /* SMD solvent descriptors */
    double efield[3]; /* external electric field in atomic units */
    int guess_mix; /* mix HOMO/LUMO for UHF symmetry breaking */
    int nosymm; /* disable point-group symmetry */
    int nthreads; /* 0 = auto, >0 = explicit thread count */
    int device; /* 0 = CPU, 1 = GPU/auto */
    /* Tunable solver & screening parameters (0 uses centralized gdft_job_init defaults) */
    double grid_prune_tol;
    double xc_ao_cut;
    double xc_dens_cut;
    double xc_fxc_cut;
    double scf_e_tol;
    int diis_space;
    double diis_cmax;
    int scf_inc_max;
    double dfit_tol;
    double dfit_metric_tol;
    double dfit_grad_tol;
    double cosx_screen_tol;
    double becke_cut;
} gdft_scf_cfg;

/* Composable mean-field result & in-memory wavefunction handle. */
typedef struct {
    int converged;
    int iters;
    int nao;
    int nmo;
    int nalpha;
    int nbeta;
    int unres;
    double e_tot;
    double e_nuc;
    double e_elec;
    double e_disp;
    double e_solv;
    double s2;
    double s2a;
    double dip[3]; /* atomic units */
    double *mo_energy; /* (nmo) */
    double *mo_energy_b; /* (nmo) when unres, else NULL */
    double *mo_coeff; /* (nao, nmo) row-major: ao * nmo + mo */
    double *mo_coeff_b; /* (nao, nmo) when unres, else NULL */
    double *mo_occ; /* (nmo) */
    double *mo_occ_b; /* (nmo) when unres, else NULL */
    double *dm; /* (nao, nao) total density (or alpha when unres) */
    double *dm_b; /* (nao, nao) beta density when unres, else NULL */
    double *mulliken; /* (natm) Mulliken atomic charges */
    int natm;
    gdft_ckpt ckpt; /* in-memory checkpoint for zero-IO handoff to downstream steps */
} gdft_mf_res;

typedef struct {
    int root; /* 0 = ground state, >=1 = excited state root */
    int root_tda; /* 1 = TDA excited gradient, 0 = RPA/TDDFT */
    int td_noneq; /* 1 = non-equilibrium solvation for excited gradient */
} gdft_grad_cfg;

typedef struct {
    int natm;
    int converged;
    double e_tot;
    double grad_max;
    double *grad; /* (natm, 3) Hartree / bohr */
} gdft_grad_res;

typedef struct {
    double temp_k; /* temperature in K; 0 uses 298.15 */
    double press_atm; /* pressure in atm; 0 uses 1.0 */
    int cphf_maxit; /* 0 uses gdft_job_init default (64) */
    double cphf_tol; /* 0 uses gdft_job_init default (1e-9) */
} gdft_hess_cfg;

typedef struct {
    int natm;
    int nmode;
    int nimag;
    int converged;
    double e_tot;
    double zpe;
    double e_thermal;
    double h_thermal;
    double g_thermal;
    double s_tot; /* Hartree / K */
    double polar[9];
    double *grad; /* (natm, 3) */
    double *hess; /* (3*natm, 3*natm) Hartree / bohr^2 */
    double *dipd; /* (3*natm, 3) */
    double *freq_cm; /* (nmode) cm^-1, negative for imaginary */
    double *ir_int; /* (nmode) km / mol */
    double *modes; /* (nmode, 3*natm) */
} gdft_hess_res;

typedef struct {
    int frozen; /* number of frozen core spatial orbitals; -1 = auto, 0 = none */
    int density_fit; /* 1 = DF-MP2, 0 = exact/default */
    const char *aux_basis;
} gdft_mp2_cfg;

/** @brief Results of an MP2 or spin-component-scaled MP2 calculation. */
typedef struct {
    int converged;
    double e_hf;
    double e_corr;
    double e_tot;
} gdft_mp2_res;

typedef enum {
    GDFT_CC_CCSD = 0,
    GDFT_CC_CCSDT = 1,
    GDFT_CC_EOM_CCSD = 2,
    GDFT_CC_CISD = 3,
    GDFT_CC_QCISD = 4,
    GDFT_CC_QCISDT = 5,
    GDFT_CC_MP3 = 6,
    GDFT_CC_MP4 = 7,
    GDFT_CC_MP4SDQ = 8,
    GDFT_CC_EOM_IP = 9,
    GDFT_CC_EOM_EA = 10
} gdft_cc_kind;

/** @brief Configuration for coupled-cluster (CCSD, CCSD(T), EOM-CCSD) calculations. */
typedef struct {
    int kind; /* gdft_cc_kind */
    int frozen; /* frozen core spatial orbitals; >= 0 */
    double conv_tol; /* 0 = engine default */
    int max_cycle; /* 0 = engine default */
    int nstates; /* EOM-CCSD excited states when kind == GDFT_CC_EOM_CCSD */
    int diis_space; /* 0 uses gdft_job_init default (8) */
    double schwarz_tol; /* 0 uses gdft_job_init default (1e-12) */
} gdft_cc_cfg;

typedef struct {
    int converged;
    int nstates;
    double e_hf;
    double e_corr;
    double e_tot;
    double *exc_ha; /* (nstates) for EOM-CCSD, else NULL */
} gdft_cc_res;

typedef struct {
    int tda; /* 1 = TDA/CIS, 0 = RPA/TDDFT */
    int nstates; /* > 0 */
    int mult; /* gdft_mult: GDFT_SINGLET / GDFT_TRIPLET / GDFT_BOTH */
    int frozen; /* frozen occupied orbitals */
    double conv_tol; /* 0 = engine default */
    int max_cycle; /* 0 = engine default */
    int noneq_solv; /* 1 = non-equilibrium PCM */
} gdft_td_cfg;

typedef struct {
    int converged;
    int nstates;
    int has_osc;
    double e_gs;
    double *exc_ha; /* (nstates) excitation energies in Hartree */
    double *osc; /* (nstates) oscillator strengths */
    double *trans_dip; /* (nstates, 3) transition dipoles in a.u. */
    int *mult; /* (nstates) 1 or 3 */
} gdft_td_res;

/** @brief Excited-state result including PySCF-normalized (X, Y) transition amplitudes. */
typedef struct {
    int converged;     /**< 1 if SCF and TD both converged, 0 otherwise. */
    int nstates;       /**< Number of solved excited states. */
    int has_osc;       /**< 1 if transition dipoles and oscillator strengths were computed. */
    int unres;         /**< 0 for restricted (RHF/RKS), 1 for unrestricted (UHF/UKS). */
    int nocc_a;        /**< Active (non-frozen) occupied alpha orbitals. */
    int nvir_a;        /**< Virtual alpha orbitals. */
    int nocc_b;        /**< Active occupied beta orbitals (0 when restricted). */
    int nvir_b;        /**< Virtual beta orbitals (0 when restricted). */
    double e_gs;       /**< Ground-state energy in Hartree. */
    double *exc_ha;    /**< Excitation energies in Hartree, shape (nstates). */
    double *osc;       /**< Dimensionless oscillator strengths, shape (nstates). */
    double *trans_dip; /**< Transition dipoles in atomic units, shape (nstates, 3). */
    int *mult;         /**< Spin multiplicity (1 or 3; 2S+1 for UKS/UHF), shape (nstates). */
    double *x;         /**< Excitation amplitudes X, shape (nstates, dim), PySCF-normalized. */
    double *y;         /**< De-excitation amplitudes Y, shape (nstates, dim), zeros for TDA. */
} gdft_td_xy_res;

typedef struct {
    int nelecas; /* active electrons */
    int ncas; /* active spatial orbitals */
    int mrci; /* 0 = CASSCF, 1 = MRCI */
    int max_cycle; /* 0 = default */
    double conv_tol; /* 0 = default */
} gdft_cas_cfg;

typedef struct {
    int converged;
    double e_hf;
    double e_cas;
    double e_tot;
} gdft_cas_res;

/** @brief Configuration for geometry optimization, TS search, and IRC drivers. */
typedef struct {
    int ts; /* 0 = minimum, 1 = transition state saddle point */
    int conical; /* 1 = conical intersection seam */
    int max_steps; /* 0 = GDFT_OPT_MAXIT */
    double max_step; /* trust radius cap in bohr; 0 = default */
    double fmax; /* 0 = GDFT_OPT_FMAX */
    double frms; /* 0 = GDFT_OPT_FRMS */
    double dmax; /* 0 = GDFT_OPT_DMAX */
    double drms; /* 0 = GDFT_OPT_DRMS */
    int calcfc; /* 0 = model Hessian, 1 = analytic Hessian at step 1, 2 = every step */
    int root; /* 0 = ground state, >=1 = excited state optimization */
    int root_tda;
    const gdft_mod *mods;
    int nmods;
} gdft_opt_cfg;

/** @brief Output trajectory summary and final geometry of an optimization run. */
typedef struct {
    int natm;
    int converged;
    int nsteps;
    double e_tot;
    double grad_max;
    double *xyz_out; /* (natm, 3) bohr */
    double *grad_out; /* (natm, 3) Hartree / bohr */
    gdft_ckpt ckpt; /* final wavefunction checkpoint */
} gdft_opt_res;

typedef struct {
    int dir; /* 0 = both, 1 = forward, -1 = reverse */
    int max_points; /* > 0; 0 uses 10 */
    double step_size; /* bohr * amu^(1/2); 0 uses 0.1 */
} gdft_irc_cfg;

typedef struct {
    int natm;
    int npts;
    int converged;
    double *s_pts; /* (npts) reaction coordinate */
    double *e_pts; /* (npts) total energy */
    double *xyz_pts; /* (npts, natm, 3) bohr */
} gdft_irc_res;

typedef struct {
    int relaxed; /* 0 = rigid scan, 1 = relaxed scan */
    const gdft_mod *mods;
    int nmods;
    int max_cycle; /* 0 uses gdft_job_init default (32) */
    double gtol; /* 0 uses gdft_job_init default (5e-4) */
} gdft_scan_cfg;

typedef struct {
    int natm;
    int npts;
    double *coords; /* (npts) scanned coordinate values */
    double *energies; /* (npts) */
    double *xyz_pts; /* (npts, natm, 3) bohr */
} gdft_scan_res;

typedef struct {
    int opt_wfn; /* 0 = check stability only, 1 = re-optimize unstable wavefunction (Stable=Opt) */
} gdft_stab_cfg;

typedef struct {
    int unstable; /* 0 = stable, 1 = internal instability, 2 = RHF->UHF instability */
    double lowest_eig;
    gdft_mf_res mf;
} gdft_stab_res;

/** @brief Configuration for molecular response and spectroscopic property calculations. */
typedef struct {
    int flags; /* bitmask of GDFT_PROP_* */
    double nmr_tol; /* 0 uses gdft_job_init default (1e-9) */
} gdft_prop_cfg;

typedef struct {
    int natm;
    int flags;
    double dip[3];
    double *mulliken; /* (natm) */
    double *nmr_iso; /* (natm) isotropic shielding in ppm when GDFT_PROP_NMR */
    double *nmr_aniso; /* (natm) anisotropy in ppm when GDFT_PROP_NMR */
    double *esp_q; /* (natm) CHELPG/MK/Hirshfeld/CM5 charges when requested */
} gdft_prop_res;

/* Composable multi-step workflow plan (Gaussian Link1 / Opt Freq / TS -> IRC / Opt -> MP2/CCSD/TD). */
typedef enum {
    GDFT_STEP_SCF = 0,
    GDFT_STEP_GRAD = 1,
    GDFT_STEP_HESS = 2,
    GDFT_STEP_MP2 = 3,
    GDFT_STEP_CC = 4,
    GDFT_STEP_TD = 5,
    GDFT_STEP_CAS = 6,
    GDFT_STEP_OPT = 7,
    GDFT_STEP_TS = 8,
    GDFT_STEP_IRC = 9,
    GDFT_STEP_SCAN = 10,
    GDFT_STEP_STAB = 11,
    GDFT_STEP_PROP = 12
} gdft_wf_step_kind;

/** @brief Single stage descriptor inside a composable multi-step workflow plan. */
typedef struct {
    const char *id; /* unique non-empty step identifier */
    int kind; /* gdft_wf_step_kind */
    int depends_on; /* GDFT_DEP_NONE (-1), GDFT_DEP_PREV (-2), or explicit 0-based step index */
    int pass_geom; /* 1 = take optimized geometry from upstream step */
    int pass_wfn; /* 1 = take in-memory wavefunction checkpoint from upstream step */
    const gdft_scf_cfg *scf; /* optional override; NULL inherits workflow default or upstream SCF */
    const gdft_grad_cfg *grad;
    const gdft_hess_cfg *hess;
    const gdft_mp2_cfg *mp2;
    const gdft_cc_cfg *cc;
    const gdft_td_cfg *td;
    const gdft_cas_cfg *cas;
    const gdft_opt_cfg *opt;
    const gdft_irc_cfg *irc;
    const gdft_scan_cfg *scan;
    const gdft_stab_cfg *stab;
    const gdft_prop_cfg *prop;
} gdft_wf_step;

/** @brief Ordered multi-step workflow plan executed by the C11 workflow runner. */
typedef struct {
    const gdft_mol_spec *mol;
    const gdft_scf_cfg *default_scf;
    const gdft_wf_step *steps;
    int nsteps;
    int has_init_hess; /* 1 if caller starts from a pre-validated transition-state geometry/Hessian */
} gdft_wf_plan;

typedef struct {
    int kind;
    int status;
    int converged;
    double e_tot;
    double e_corr;
    gdft_mf_res mf;
    gdft_grad_res grad;
    gdft_hess_res hess;
    gdft_mp2_res mp2;
    gdft_cc_res cc;
    gdft_td_res td;
    gdft_cas_res cas;
    gdft_opt_res opt;
    gdft_irc_res irc;
    gdft_scan_res scan;
    gdft_stab_res stab;
    gdft_prop_res prop;
} gdft_wf_step_out;

/** @brief Aggregated results returned by a multi-step workflow execution. */
typedef struct {
    int nsteps;
    int completed;
    int natm;
    double *final_xyz; /* (natm, 3) bohr */
    gdft_wf_step_out *steps; /* (nsteps) */
} gdft_wf_res;

/* Default config initializers. */
void gdft_scf_cfg_default(gdft_scf_cfg *cfg);
/* Populate geometry optimization configuration `cfg` with standard default tolerances and step limits. */
void gdft_opt_cfg_default(gdft_opt_cfg *cfg);
/* Populate intrinsic reaction coordinate configuration `cfg` with standard default step parameters. */
void gdft_irc_cfg_default(gdft_irc_cfg *cfg);
/* Populate TD-DFT excited-state configuration `cfg` with standard default root and solver settings. */
void gdft_td_cfg_default(gdft_td_cfg *cfg);
/* Populate Hessian and thermochemistry configuration `cfg` with standard defaults. */
void gdft_hess_cfg_default(gdft_hess_cfg *cfg);

/* Strict upfront validators (return GDFT_OK == 0 or a non-zero gdft_err_code and populate diag). */
int gdft_validate_mol(const gdft_mol_spec *mol, gdft_diag *diag);
/* Validate molecular specification `mol` and SCF configuration `cfg`, writing any diagnostic to `diag`; returns 0 if valid. */
int gdft_validate_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and gradient configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_grad_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and Hessian configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_hess_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and MP2 configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mp2_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and coupled-cluster configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cc_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and TD-DFT configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_td_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and CASSCF configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cas_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and geometry optimization configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_opt_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and IRC configuration `cfg` given `has_ts_or_hess`; returns 0 if valid. */
int gdft_validate_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_or_hess,
    gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and potential-energy scan configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_diag *diag);
/* Validate `mol`, SCF configuration `scf`, and property configuration `cfg`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_prop_cfg *cfg, gdft_diag *diag);
/* Validate a low-level `gdft_job` for calculation kind `work`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_job(const gdft_job *job, gdft_work work, gdft_diag *diag);
/* Validate a multi-step workflow plan `plan`, writing diagnostics to `diag`; returns 0 if valid. */
int gdft_validate_workflow(const gdft_wf_plan *plan, gdft_diag *diag);

/* Resource cleanup helpers for orthogonal result structs. */
void gdft_mf_res_free(gdft_mf_res *res);
/* Release heap buffers owned by nuclear gradient result `res`. */
void gdft_grad_res_free(gdft_grad_res *res);
/* Release heap buffers owned by Hessian and vibrational frequency result `res`. */
void gdft_hess_res_free(gdft_hess_res *res);
/* Release heap buffers owned by MP2 result `res`. */
void gdft_mp2_res_free(gdft_mp2_res *res);
/* Release heap buffers owned by coupled-cluster result `res`. */
void gdft_cc_res_free(gdft_cc_res *res);
/* Release heap buffers owned by TD-DFT excited-state result `res`. */
void gdft_td_res_free(gdft_td_res *res);

/** @brief Free all heap buffers owned by a gdft_td_xy_res result. */
void gdft_td_xy_res_free(gdft_td_xy_res *res);
/* Release heap buffers owned by CASSCF result `res`. */
void gdft_cas_res_free(gdft_cas_res *res);
/* Release heap buffers owned by geometry optimization result `res`. */
void gdft_opt_res_free(gdft_opt_res *res);
/* Release heap buffers owned by IRC trajectory result `res`. */
void gdft_irc_res_free(gdft_irc_res *res);
/* Release heap buffers owned by potential-energy scan result `res`. */
void gdft_scan_res_free(gdft_scan_res *res);
/* Release heap buffers owned by wavefunction stability result `res`. */
void gdft_stab_res_free(gdft_stab_res *res);
/* Release heap buffers owned by molecular property result `res`. */
void gdft_prop_res_free(gdft_prop_res *res);
/* Release heap buffers owned by multi-step workflow result `res`. */
void gdft_wf_res_free(gdft_wf_res *res);


/* * Reaction Paths (CI-NEB / GSM), Non-Adiabatic (FSSH) & Quantum MD (RPMD)
 * */

typedef int (*gdft_pes_cb)(int natm, const int *z, const double *xyz, double *e_out, double *grad_out, void *ctx);

/** @brief Configuration for reaction-path methods (CI-NEB, GSM, geodesic interpolation). */
typedef struct {
    int n_images;      /* total images including reactant and product (>= 3) */
    int max_iter;      /* maximum L-BFGS / GSM optimization steps (default 60) */
    int ci_start;      /* iteration to enable climbing image (default 5, <0 disables) */
    int use_tric;      /* 1 = project tangents/steps using TRIC/internal coordinates */
    double k_spring;   /* NEB spring constant in Ha/bohr^2 (default 0.05) */
    double fmax_tol;   /* max force convergence tolerance in Ha/bohr (default 1e-3) */
    double max_step;   /* max per-image Cartesian step norm in bohr (default 0.2) */
    int nthreads;      /* total OpenMP threads for concurrent image evaluation */
    gdft_pes_cb pes;   /* optional custom energy+gradient callback; NULL uses gdft_job_run */
    void *pes_ctx;
} gdft_path_cfg;

/** @brief Converged path energies, coordinates, and saddle-point summary. */
typedef struct {
    int converged;
    int iters;
    int ts_idx;
    double e_ts;
    double max_force;
} gdft_path_res;

/* Run a climbing-image nudged elastic band (NEB) minimum-energy path search between `xyz_react` and `xyz_prod` (bohr); returns 0 on success. */
int gdft_neb_run(const gdft_job *job, const double *xyz_react, const double *xyz_prod,
    const gdft_path_cfg *cfg, double *path_xyz, double *path_e, gdft_path_res *out);
/* Run a growing string method (GSM) reaction-path search between `xyz_react` and `xyz_prod` (bohr); returns 0 on success. */
int gdft_gsm_run(const gdft_job *job, const double *xyz_react, const double *xyz_prod,
    const gdft_path_cfg *cfg, double *path_xyz, double *path_e, gdft_path_res *out);

/* FSSH electronic state + NACV provider callback:
 * fills energies[nstates], grads[nstates * 3 * natm], and nacv[nstates * nstates * 3 * natm]
 * where nacv[(I * nstates + J) * dof + k] = d_{IJ, k} = <Phi_I | d/dR_k | Phi_J>. */
typedef int (*gdft_fssh_cb)(int natm, const double *xyz, int nstates, double *energies, double *grads,
    double *nacv, void *ctx);

/** @brief Configuration for fewest-switches surface hopping (FSSH) nonadiabatic dynamics. */
typedef struct {
    int nstates;       /* number of electronic states (>= 2) */
    int init_state;    /* initial active state 0..nstates-1 */
    int nsteps;        /* number of nuclear Verlet steps */
    int elec_substeps; /* RK4 electronic substeps per nuclear step (default 20) */
    double dt_fs;      /* nuclear time step in femtoseconds (default 0.25) */
    double edc_c;      /* Granucci-Persico EDC constant in Ha (default 0.1) */
    uint64_t rng_seed; /* PRNG seed for fewest-switches hopping */
    gdft_fssh_cb eval; /* electronic structure + NACV callback */
    void *eval_ctx;
} gdft_fssh_cfg;

/** @brief Trajectory energies, active states, and population summary from FSSH dynamics. */
typedef struct {
    int final_state;
    int n_hops;
    int n_frustrated;
    double e_init;
    double e_final;
    double max_edrift;
    double *pops; /* optional caller buffer (nstates,) final electronic populations |c_I|^2 */
} gdft_fssh_res;

/* Run fewest-switches surface hopping (FSSH) nonadiabatic molecular dynamics from `xyz_init` and `vel_init` (a.u.); returns 0 on success. */
int gdft_fssh_run(int natm, const double *mass_amu, const double *xyz_init, const double *vel_init,
    const gdft_fssh_cfg *cfg, double *xyz_out, double *vel_out, gdft_fssh_res *out);

/** @brief Configuration for ring-polymer molecular dynamics (RPMD) and path-integral runs. */
typedef struct {
    int nbeads;        /* number of Trotter ring-polymer beads P (>= 1, default 8) */
    int nsteps;        /* number of MD steps */
    double dt_fs;      /* time step in femtoseconds (default 0.25) */
    double temp_k;     /* temperature in Kelvin (default 300.0) */
    double tau_cent;   /* centroid PILE thermostat time constant in fs (0 = NVE centroid, >0 = PILE-G) */
    uint64_t rng_seed; /* PRNG seed for PILE Langevin thermostat */
    int nthreads;      /* total threads for concurrent bead force evaluation */
    gdft_pes_cb pes;   /* optional custom PES callback; NULL uses gdft_job_run */
    void *pes_ctx;
} gdft_rpmd_cfg;

/** @brief Bead energies, estimators, and trajectory summary from an RPMD run. */
typedef struct {
    int steps;
    double avg_ekin_vir;  /* centroid virial quantum kinetic energy estimator (Ha) */
    double avg_ekin_prim; /* primitive ring-polymer kinetic energy estimator (Ha) */
    double avg_epot;      /* bead-averaged potential energy (Ha) */
    double avg_temp_k;    /* bead kinetic temperature (K) */
} gdft_rpmd_res;

/* Run ring-polymer molecular dynamics (RPMD) for `job`, writing final centroid geometry `cent_xyz_out` (bohr) and `out`; returns 0 on success. */
int gdft_rpmd_run(const gdft_job *job, const gdft_rpmd_cfg *cfg, double *cent_xyz_out, gdft_rpmd_res *out);


/* Mode-Tracking Davidson, Hutch++ Lanczos ZPE, Cholesky RFO-GPR Kriging, MECI, and MLIP-Opt */

/* Matrix-free directional Hessian-vector product callback: computes hv = H * v in Cartesian a.u. (Ha/bohr^2). */
typedef int (*gdft_hv_cb)(int dof, const double *v, double *hv, void *ctx);

typedef struct {
    int max_iter;      /* max Davidson iterations (default 20) */
    int track_lowest;  /* 1 = track lowest eigenvalue (TS mode), 0 = maximize overlap with guess */
    double res_tol;    /* residual norm tolerance in mass-weighted a.u. (default 1e-6) */
    double fd_step;    /* central-difference step in bohr when hv_cb is NULL (default 1e-4) */
    int use_analytic_hv; /* 1 = analytic CPHF/D-CPSCF directional H*v, 0 = central-diff fallback */
    gdft_hv_cb hv_cb;  /* optional matrix-free H*v callback; NULL uses central-diff analytic gradients */
    void *hv_ctx;
} gdft_mode_track_cfg;

/** @brief Output frequencies and displacement vectors from mode-tracking refinement. */
typedef struct {
    int converged;
    int iters;
    int n_hv;          /* number of directional H*v evaluations performed */
    double eval_au;    /* mass-weighted eigenvalue in Ha / (m_e * bohr^2) */
    double freq_cm;    /* harmonic frequency in cm^-1 (negative for imaginary) */
    double res_norm;
} gdft_mode_track_res;

/* Track target vibrational normal mode(s) from Cartesian guess `guess_cart` via iterative Davidson mode tracking; returns 0 on success. */
int gdft_mode_track_run(const gdft_job *job, const double *mass_amu, const double *guess_cart,
    const gdft_mode_track_cfg *cfg, double *mode_out, gdft_mode_track_res *out);

/** @brief Configuration for Hutch++ stochastic trace estimation. */
typedef struct {
    int n_sketch;      /* top subspace sketch vectors s (default 12) */
    int n_probes;      /* deflated Hutchinson probe vectors g (default 12) */
    int lanczos_steps; /* Lanczos quadrature steps per probe K (default 14) */
    uint64_t rng_seed; /* PRNG seed */
    double fd_step;    /* central-difference step in bohr when hv_cb is NULL (default 1e-4) */
    gdft_hv_cb hv_cb;  /* optional matrix-free H*v callback; NULL uses central-diff analytic gradients */
    void *hv_ctx;
} gdft_hutchpp_cfg;

/** @brief Trace estimate and variance returned by Hutch++. */
typedef struct {
    int n_hv;          /* total directional H*v evaluations */
    int rank_q;        /* orthonormal sketch subspace rank */
    double zpe_ha;     /* estimated zero-point vibrational energy 0.5 * Tr(H_m^{1/2}) in Hartree */
    double zpe_sub_ha; /* deflated exact top-subspace contribution in Hartree */
    double zpe_rem_ha; /* deflated stochastic Lanczos quadrature remainder in Hartree */
} gdft_hutchpp_res;

/* Estimate harmonic zero-point vibrational energy (Ha) via stochastic Hutch++ Hessian trace estimation; returns 0 on success. */
int gdft_hutchpp_zpe(const gdft_job *job, const double *mass_amu, const gdft_hutchpp_cfg *cfg,
    gdft_hutchpp_res *out);

/* Matérn-5/2 Gradient-Enhanced Gaussian Process Regression (Cholesky Kriging) */
typedef struct {
    int dim;
    int n_obs;
    int max_obs;
    double length_scale;
    double sigma_f;
    double noise_e;
    double noise_g;
    double e_mean;
    double *q_obs;  /* (max_obs, dim) */
    double *e_obs;  /* (max_obs,) */
    double *g_obs;  /* (max_obs, dim) */
    int m_tot;      /* n_obs * (1 + dim) */
    double *chol_L; /* (m_tot, m_tot) lower Cholesky factor of K + noise */
    double *alpha;  /* (m_tot,) K^{-1} y */
} gdft_gpr;

/* Initialize a Gaussian process regression surrogate `gp` of dimension `dim` with capacity `max_obs` and kernel hyperparameters; returns 0 on success. */
int gdft_gpr_init(gdft_gpr *gp, int dim, int max_obs, double length_scale, double sigma_f);
/* Release observation buffers and Cholesky factors owned by GPR surrogate `gp`. */
void gdft_gpr_free(gdft_gpr *gp);
/* Append an energy `e` (Ha) and gradient `g` observation at coordinate vector `q` to GPR surrogate `gp`; returns 0 on success. */
int gdft_gpr_add(gdft_gpr *gp, const double *q, double e, const double *g);
/* Factorize the GPR covariance matrix for all accumulated observations in `gp`; returns 0 on success. */
int gdft_gpr_fit(gdft_gpr *gp);
/* Predict energy `e_pred`, gradient `g_pred`, Hessian `h_pred`, and variance `var_pred` at `q` from fitted GPR `gp`; returns 0 on success. */
int gdft_gpr_predict(const gdft_gpr *gp, const double *q, double *e_pred, double *g_pred,
    double *h_pred, double *var_pred);

/** @brief Configuration for Gaussian-process-accelerated RFO geometry optimization. */
typedef struct {
    int max_steps;     /* max ab initio / PES evaluations (default 50) */
    int ts;            /* 1 = P-RFO transition-state search on Kriging surface, 0 = minimum */
    double fmax_tol;   /* max gradient component tolerance in Ha/bohr (default 4.5e-4) */
    double trust_rad;  /* initial trust radius in bohr (default 0.3) */
    double max_std;    /* GP predictive std threshold for trust-radius control (default 0.05 Ha) */
    double length_scale; /* Matérn-5/2 length scale (default 1.5 bohr) */
    gdft_pes_cb pes;   /* optional PES callback; NULL uses gdft_job_run */
    void *pes_ctx;
} gdft_opt_gpr_cfg;

/* Run GPR-accelerated geometry optimization for `job`, writing optimized coordinates `xyz_out` (bohr) and `res`; returns 0 on success. */
int gdft_opt_gpr_run(const gdft_job *job, const gdft_opt_gpr_cfg *cfg, double *xyz_out, gdft_res *res);

/* Bearpark-Robb-Schlegel (1994) Minimum Energy Conical Intersection (MECI) Optimizer */
typedef struct {
    int state_i;       /* lower electronic state index (default 0) */
    int state_j;       /* upper electronic state index (default 1) */
    int nstates;       /* total states returned by eval (>= 2) */
    int max_steps;     /* max optimization steps (default 80) */
    double gap_tol;    /* |E_j - E_i| convergence tolerance in Ha (default 1e-4) */
    double gmax_tol;   /* max projected gradient tolerance in Ha/bohr (default 1e-3) */
    double max_step;   /* max Cartesian step norm in bohr (default 0.15) */
    gdft_fssh_cb eval; /* energies, gradients, and NACV provider */
    void *eval_ctx;
} gdft_meci_cfg;

/** @brief Converged geometry, energies, and branching-space data for an MECI search. */
typedef struct {
    int converged;
    int steps;
    double e_i;
    double e_j;
    double gap;
    double gmax;
} gdft_meci_res;

/* Optimize a minimum-energy conical intersection (MECI) starting from `xyz_init` (bohr), writing `xyz_out` and `out`; returns 0 on success. */
int gdft_opt_meci_run(int natm, const double *xyz_init, const gdft_meci_cfg *cfg, double *xyz_out,
    gdft_meci_res *out);

/* MLIP-preconditioned geometry optimization */
typedef struct {
    int max_steps;
    double fmax_tol;
    gdft_pes_cb mlip;     /* fast MLIP surrogate for initial Hessian & pre-relaxation */
    void *mlip_ctx;
    int mlip_prerelax;    /* max MLIP pre-relaxation steps before ab initio opt (default 0) */
    int use_gpr;          /* 1 = use RFO-GPR Kriging for ab initio steps, 0 = standard opt */
    gdft_pes_cb abinitio; /* optional ab initio PES callback; NULL uses gdft_job_run */
    void *abinitio_ctx;
} gdft_mlip_opt_cfg;

/* Run MLIP-preconditioned delta-learning geometry optimization for `job`, writing `xyz_out` (bohr) and `res`; returns 0 on success. */
int gdft_opt_mlip_run(const gdft_job *job, const gdft_mlip_opt_cfg *cfg, double *xyz_out, gdft_res *res);


/* Differentiable Quantum Chemistry (CPHF-Adjoint VJP), Zero-Copy DLPack, and Multi-Geometry Batch Scheduler */

/* DLPack device type codes (matching DLPack 0.8/1.0 ABI) */
enum {
    GDFT_DL_CPU = 1,
    GDFT_DL_CUDA = 2,
    GDFT_DL_METAL = 8,
    GDFT_DL_ROCM = 10
};

/** @brief Zero-copy DLPack tensor descriptor bridging C11 buffers and Python arrays. */
typedef struct {
    void *data;
    int device_type;
    int device_id;
    int ndim;
    int64_t shape[4];
    int64_t strides[4];
    int dtype_code; /* 2 = kDLFloat */
    int dtype_bits; /* 64 = float64 */
    int dtype_lanes;
} gdft_dlpack_view;

/* Populate a zero-copy DLPack buffer descriptor for a contiguous float64 CPU or GPU tensor. */
int gdft_api_dlpack_view(void *data, int device_type, int device_id, int ndim, const int64_t *shape,
    gdft_dlpack_view *out);

/* Exact CPHF-adjoint vector-Jacobian product (VJP) for differentiable SCF/DFT:
 * Computes total nuclear gradient dL/dR (natm, 3) = dL_dE * (dE/dR) + Tr(dL_dD * dD/dR)
 * via exact analytical nuclear CPHF response. */
int gdft_api_scf_vjp(const gdft_job *job, double dL_dE, const double *dL_dD, double *dL_dR);

/* Multi-geometry OpenMP team batch scheduler:
 * Partitions total_threads into W disjoint worker teams and runs jobs[0..n_jobs-1] concurrently. */
int gdft_api_batch_run(const gdft_job *jobs, int n_jobs, int task, int total_threads, gdft_res *results);


/* Electrochemistry (GC-DFT + O(N) ddLPB), 3D-RISM-KH, and COSMO-RS. */
typedef struct {
    double mu_e_ha;    /* fixed electron chemical potential in Ha (used when use_u_she == 0) */
    double u_she_v;    /* electrode potential vs SHE in Volts (used when use_u_she != 0) */
    int use_u_she;     /* 1 = convert u_she_v to mu_e_ha via U_SHE_abs = 4.44 V */
    double temp_k;     /* electronic temperature in K (default 300.0) */
    double smear_ha;   /* optional explicit Fermi-Dirac smearing sigma in Ha */
    double eps_solv;   /* bulk dielectric constant (default 78.3553) */
    double kappa_bohr; /* inverse Debye screening length in bohr^-1 (default 0.055) */
    int max_iter;      /* max grand-canonical SCF iterations (default 120) */
    double tol;        /* density & grand-potential convergence tol (default 1e-10) */
} gdft_gcdft_cfg;

typedef struct {
    int converged;
    int iters;
    double mu_e_ha;
    double nelec;
    double e_tot;       /* total internal energy E[D] + E_nuc + E_lpb in Ha */
    double e_lpb;       /* linearized Poisson-Boltzmann electrolyte screening energy in Ha */
    double ts_el;       /* electronic entropy contribution -T*S_el in Ha */
    double omega;       /* grand potential Omega = E - T*S_el - mu_e * N_e in Ha */
    double capacitance; /* differential susceptibility dN_e / dmu_e in a.u. */
} gdft_gcdft_res;

/* Run grand-canonical DFT at constant electrode potential configured by `cfg`, writing `out` and optional `grad_out`; returns 0 on success. */
int gdft_gcdft_run(const gdft_job *job, const gdft_gcdft_cfg *cfg, gdft_gcdft_res *out, double *grad_out);
/* Evaluate the screened Debye-Huckel electrostatic potential `out` (Ha/e) with screening parameter `kappa` (1/bohr) at `npt` points; returns 0 on success. */
int gdft_ddlpb_pot(const double *ctrs, const double *chgs, int64_t natm,
    const double *pts, int64_t npt, double kappa, int nthreads, double *out);

/** @brief Configuration for 3D-RISM integral-equation solvation calculations. */
typedef struct {
    int ngrid;          /* 3D-FFT cubic grid dimension (power of 2, default 32) */
    double box_bohr;    /* cubic box length in bohr (default 24.0) */
    double temp_k;      /* temperature in K (default 298.15) */
    double tol;         /* MDIIS residual tolerance (default 1e-9) */
    int max_iter;       /* max MDIIS iterations (default 250) */
    int nthreads;       /* OpenMP threads */
    int fixed_origin;   /* 1 = fix 3D-FFT box center at origin[3] */
    double origin[3];
} gdft_rism3d_cfg;

/** @brief Solvation free energy and converged grid distributions from 3D-RISM. */
typedef struct {
    int converged;
    int iters;
    double residual;
    double dg_solv_ha;
    double dg_solv_kcal;
} gdft_rism3d_res;

/* Solve 3D-RISM integral-equation solvation for `natm` solute sites, writing `out` and optional `grad_out` (Ha/bohr); returns 0 on success. */
int gdft_rism3d_run(int natm, const int *z, const double *xyz, const double *charges,
    const gdft_rism3d_cfg *cfg, gdft_rism3d_res *out, double *grad_out);

/** @brief Configuration for COSMO-RS sigma-profile and chemical-potential evaluation. */
typedef struct {
    double temp_k;      /* temperature in K (default 298.15) */
    int solvent_id;     /* 0 = water, 1 = 1-octanol, 2 = hexane */
    int nthreads;       /* OpenMP threads */
} gdft_cosmo_rs_cfg;

typedef struct {
    double area_ang2;
    double dg_solv_ha;
    double dg_solv_kcal;
    double log_p;
    double pka_shift;
    int sigma_profile_n;
    double *sigma_profile; /* optional caller buffer */
} gdft_cosmo_rs_res;

/* Compute COSMO-RS sigma-profile and solvation chemical potential for `natm` solute sites into `out`; returns 0 on success. */
int gdft_cosmo_rs_run(int natm, const int *z, const double *xyz, const double *charges,
    const gdft_cosmo_rs_cfg *cfg, gdft_cosmo_rs_res *out);


/* Periodic DFPT Phonon Band Structures, Born Effective Charges, eps_inf, & LO-TO. */
typedef struct {
    double disp_bohr;  /* finite displacement step for force-constant tensor (default 5e-4) */
    double loto_dir[3]; /* unit direction q_hat for non-analytic LO-TO splitting at Gamma */
} gdft_pbc_dfpt_cfg;

typedef struct {
    int natm;
    int nq;
    double *freqs_cm;      /* (nq, 3*natm) phonon frequencies in cm^-1 */
    double *dyn_re;        /* (nq, 3*natm, 3*natm) real part of Hermitian dynamical matrix */
    double *dyn_im;        /* (nq, 3*natm, 3*natm) imag part of Hermitian dynamical matrix */
    double *z_born;        /* (natm, 9) Born effective charge tensors */
    double eps_inf[9];     /* (3, 3) high-frequency dielectric tensor */
    double *loto_freqs_cm; /* (3*natm) Gamma-point frequencies with LO-TO splitting */
} gdft_pbc_dfpt_res;

/* Compute periodic density-functional perturbation theory (DFPT) dynamical matrices and phonons at `nq` fractional q-points into `out`; returns 0 on success. */
int gdft_pbc_dfpt_run(const gdft_job *job, const double *mass_amu, const double *qpts_frac, int nq,
    const gdft_pbc_dfpt_cfg *cfg, gdft_pbc_dfpt_res *out);
/* Release phonon frequency and dynamical matrix buffers owned by periodic DFPT result `res`. */
void gdft_pbc_dfpt_res_free(gdft_pbc_dfpt_res *res);


/* Full Implicit-Differentiation AD-DFT through SCF, ddCOSMO, DF-MP2, TDDFT, and Relaxed Opt. */
int gdft_api_mp2_vjp(const gdft_job *job, double dL_dE, double *dL_dR);
/* Compute reverse-mode vector-Jacobian product `dL_dR` (Ha/bohr) of ground and excited TD-DFT energies with respect to nuclear coordinates; returns 0 on success. */
int gdft_api_tddft_vjp(const gdft_job *job, int root, int triplet, double dL_dE_gs, double dL_dE_ex, double *dL_dR);
/* Compute implicit-differentiation vector-Jacobian product `v_out` through a converged geometry optimum from `dL_dR_star`; returns 0 on success. */
int gdft_api_opt_vjp(const gdft_job *job, const double *dL_dR_star, double *v_out);
/* Compute reverse-mode vector-Jacobian product `dL_dR` (Ha/bohr) of ddCOSMO solvation energy with respect to nuclear coordinates; returns 0 on success. */
int gdft_api_ddcosmo_vjp(const gdft_job *job, double dL_dE, const double *dL_dD, double *dL_dR);
/* Evaluate full 4-center ERI tensor `eri` (nao^4, row-major) via 8-fold symmetry using libcint `cint2e_fn`; returns 0 on success. */
int gdft_ad_eri_full(int64_t cint2e_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, const int64_t *ao_offs, int64_t nao, int nthreads, double *eri);
/* Contract central finite-difference 2-electron ERI derivatives with symmetric 2-RDM factors `q_sym` and `dm_sym` for `n_idx` basis `env_indices` into `out_2e`; returns 0 on success. */
int gdft_ad_basis_eri_fd(int64_t cint2e_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int env_len, const int64_t *ao_offs, int64_t nao, const double *q_sym,
    const double *dm_sym, const int64_t *env_indices, int n_idx, double fd_eps, int nthreads,
    double *out_2e);


/** @brief Populate a `gdft_job` from molecular spec `mol`, optional SCF config `scf`, and functional handle `f`; returns 0 on success. */
int gdft_job_setup(gdft_job *job, const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_func_handle *f,
    int nthreads, int *ncore_out, char *err, size_t cap);

/** @brief Execute an SCF/DFT single-point energy calculation into `out`, writing diagnostics to `diag`; returns 0 on success. */
int gdft_exec_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess, gdft_mf_res *out,
    gdft_diag *diag);

/** @brief Execute an analytical nuclear gradient calculation into `out`, writing diagnostics to `diag`; returns 0 on success. */
int gdft_exec_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_grad_cfg *cfg, gdft_grad_res *out, gdft_diag *diag);

/** @brief Execute an analytical nuclear Hessian and harmonic frequency calculation into `out`; returns 0 on success. */
int gdft_exec_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag);

/** @brief Execute an analytical DF-MP2 nuclear Hessian and harmonic frequency calculation into `out`; returns 0 on success. */
int gdft_exec_mp2_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *mcfg, const gdft_hess_cfg *hcfg, gdft_hess_res *out, gdft_diag *diag);

/** @brief Execute an MP2 correlation energy calculation into `out`, writing diagnostics to `diag`; returns 0 on success. */
int gdft_exec_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_mp2_cfg *cfg,
    gdft_mp2_res *out, gdft_diag *diag);

/** @brief Execute a DLPNO-MP2 local correlation energy calculation into `out`; returns 0 on success. */
int gdft_exec_dlpno_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_mp2_res *out, gdft_diag *diag);

/** @brief Execute an analytical DLPNO-MP2 nuclear gradient calculation into `out`; returns 0 on success. */
int gdft_exec_dlpno_mp2_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_grad_res *out, gdft_diag *diag);

/** @brief Execute a coupled-cluster (CCSD / CCSD(T) / EOM-CCSD) calculation into `out`; returns 0 on success. */
int gdft_exec_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cc_cfg *cfg,
    gdft_cc_res *out, gdft_diag *diag);

/** @brief Execute a TD-DFT / TDA / CIS excited-state calculation into `out`; returns 0 on success. */
int gdft_exec_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    gdft_td_res *out, gdft_diag *diag);

/** @brief Execute TDA/TDDFT (standard or minimal-aux TDDFT-ris) returning (X, Y) transition amplitudes.
 *
 * When @p ris is non-zero and @p mf is already converged (restricted), runs the minimal s-only auxiliary-basis
 * TDDFT-ris solver directly on the converged reference orbitals without re-running SCF, full-aux DF, or grid XC.
 * Amplitudes follow PySCF normalization: sum(X^2 - Y^2) = 0.5 (restricted) or 1.0 (unrestricted), with Y = 0 for TDA.
 */
int gdft_exec_td_xy(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    int ris, gdft_td_xy_res *out, gdft_diag *diag);

/** @brief Compute AO-basis Coulomb (J) and/or Hartree-Fock exchange (K) matrices for one or more density matrices.
 *
 * Uses exact Schwarz-screened 4-center direct ERIs when @c scf->density_fit is 0 and density fitting when non-zero.
 * Supports both symmetric (@p hermi != 0) and general non-symmetric (@p hermi == 0) density matrices of shape
 * (ndm, nao, nao) in atomic units (Hartree).
 */
int gdft_exec_jk(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, int ndm, const double *dm, int hermi, int with_j,
    int with_k, double *vj_out, double *vk_out, gdft_diag *diag);

/** @brief Bitmask selecting Coulomb (J) and/or Hartree-Fock exchange (K) components in `gdft_fock_op_jk`. */
typedef enum {
    GDFT_JK_J = 1,
    GDFT_JK_K = 2,
    GDFT_JK_JK = 3
} gdft_jk_flags;

/** @brief Opaque compiled Fock and effective-potential operator holding molecular basis, DF/COSX, and XC grid state. */
typedef struct gdft_fock_op gdft_fock_op;

/** @brief Construct an opaque Fock/Veff operator for `mol` and `cfg`, initializing basis, Schwarz bounds, DF/COSX, and XC grid once.
 *
 * @param mol Molecular specification (coordinates in bohr).
 * @param cfg SCF/DFT configuration (method, XC functional, grid level, density fitting, COSX, thread count).
 * @param out Output pointer receiving the newly allocated operator handle.
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on validation or runtime failure.
 */
int gdft_fock_op_new(const gdft_mol_spec *mol, const gdft_scf_cfg *cfg, gdft_fock_op **out);

/** @brief Release all memory and C11 engine resources owned by Fock operator `op`. */
void gdft_fock_op_free(gdft_fock_op *op);

/** @brief Evaluate AO-basis Coulomb (J) and/or Hartree-Fock exchange (K) matrices for `ndm` density matrices.
 *
 * Supports symmetric and non-symmetric density matrices of shape `(ndm, nao, nao)` in atomic units (Hartree).
 *
 * @param op     Fock operator created by `gdft_fock_op_new`.
 * @param dm     Input AO density matrices, shape `(ndm, nao, nao)`.
 * @param ndm    Number of density matrices (>= 1).
 * @param flags  Bitmask (`GDFT_JK_J`, `GDFT_JK_K`, or `GDFT_JK_JK`).
 * @param vj_out Output buffer `(ndm, nao, nao)` in Hartree when `GDFT_JK_J` is set, else may be NULL.
 * @param vk_out Output buffer `(ndm, nao, nao)` in Hartree when `GDFT_JK_K` is set, else may be NULL.
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on failure.
 */
int gdft_fock_op_jk(gdft_fock_op *op, const double *dm, int ndm, gdft_jk_flags flags, double *vj_out, double *vk_out);

/** @brief Evaluate AO-basis Coulomb (J) and/or range-separated exchange (K) matrices with attenuation parameter `omega` (1/bohr).
 *
 * When `omega == 0.0`, evaluates standard unattenuated 1/r12 Coulomb and exchange matrices.
 * When `omega > 0.0`, evaluates long-range erf(omega * r12) / r12 integrals.
 *
 * @param op     Fock operator created by `gdft_fock_op_new`.
 * @param dm     Input AO density matrices, shape `(ndm, nao, nao)`.
 * @param ndm    Number of density matrices (>= 1).
 * @param flags  Bitmask (`GDFT_JK_J`, `GDFT_JK_K`, or `GDFT_JK_JK`).
 * @param omega  Range-separation attenuation parameter in inverse bohr (>= 0.0).
 * @param vj_out Output buffer `(ndm, nao, nao)` in Hartree when `GDFT_JK_J` is set, else may be NULL.
 * @param vk_out Output buffer `(ndm, nao, nao)` in Hartree when `GDFT_JK_K` is set, else may be NULL.
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on failure.
 */
int gdft_fock_op_jk_omega(gdft_fock_op *op, const double *dm, int ndm, gdft_jk_flags flags, double omega,
    double *vj_out, double *vk_out);

/** @brief Evaluate AO-basis effective potential `veff`, component matrices, and two-electron/XC energies.
 *
 * For restricted (`ndm == 1`): `veff = J - 0.5 * hyb_x * K - 0.5 * hyb_lr * K_lr + V_xc`.
 * For unrestricted (`ndm == 2`): `veff[s] = J_tot - hyb_x * K[s] - hyb_lr * K_lr[s] + V_xc[s]`.
 * Matches PySCF energy partitioning: for DFT, `ecoul = 0.5 * Tr(D_tot * J)` and `exc = E_xc - E_x_exact`;
 * for Hartree-Fock, `ecoul = 0.5 * Tr(D_tot * J) - E_x_exact` and `exc = 0.0`.
 *
 * @param op        Fock operator created by `gdft_fock_op_new`.
 * @param dm        Input AO density matrix `(nao, nao)` for `ndm == 1` or `(2, nao, nao)` for `ndm == 2`.
 * @param ndm       Number of spin density matrices (1 for restricted, 2 for unrestricted).
 * @param veff_out  Output effective potential `(ndm, nao, nao)` in Hartree.
 * @param vj_out    Optional output Coulomb matrix `(ndm, nao, nao)` in Hartree (may be NULL).
 * @param vk_out    Optional output exchange matrix `(ndm, nao, nao)` in Hartree (may be NULL).
 * @param vxc_out   Optional output XC potential `(ndm, nao, nao)` in Hartree (may be NULL).
 * @param ecoul_out Optional output Coulomb + exact-exchange energy in Hartree (may be NULL).
 * @param exc_out   Optional output DFT exchange-correlation energy in Hartree (may be NULL).
 * @param nelec_out Optional output integrated electron count from DFT quadrature (may be NULL).
 * @return GDFT_OK (0) on success, or a non-zero gdft_err_code on failure.
 */
int gdft_fock_op_veff(gdft_fock_op *op, const double *dm, int ndm, double *veff_out, double *vj_out, double *vk_out,
    double *vxc_out, double *ecoul_out, double *exc_out, double *nelec_out);

/** @brief Execute a multireference CASSCF / MRCI calculation into `out`; returns 0 on success. */
int gdft_exec_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cas_cfg *cfg,
    gdft_cas_res *out, gdft_diag *diag);

/** @brief Execute a geometry optimization or transition-state search into `out`; returns 0 on success. */
int gdft_exec_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess,
    const gdft_opt_cfg *cfg, gdft_opt_res *out, gdft_diag *diag);

/** @brief Execute an intrinsic reaction coordinate (IRC) path calculation into `out`; returns 0 on success. */
int gdft_exec_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_or_hess,
    gdft_irc_res *out, gdft_diag *diag);

/** @brief Execute a relaxed potential energy surface scan into `out`; returns 0 on success. */
int gdft_exec_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_scan_res *out,
    gdft_diag *diag);

/** @brief Execute a wavefunction stability analysis into `out`; returns 0 on success. */
int gdft_exec_stab(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_stab_cfg *cfg,
    gdft_stab_res *out, gdft_diag *diag);

/** @brief Execute molecular properties (NMR, EPR, polarizability, NBO, population) into `out`; returns 0 on success. */
int gdft_exec_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_prop_cfg *cfg,
    gdft_prop_res *out, gdft_diag *diag);

/** @brief Execute a multi-step composable workflow DAG `plan` into `out`; returns 0 on success. */
int gdft_exec_workflow(const gdft_wf_plan *plan, gdft_wf_res *out, gdft_diag *diag);

#ifdef __cplusplus
}
#endif
