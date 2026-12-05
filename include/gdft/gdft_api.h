/* Orthogonal, composable C API and strict validation layer for libgdft. */
#pragma once
#include "../gdft_drv.h"
#include "gdft_ckpt.h"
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
    double efield[3]; /* external electric field in atomic units */
    int guess_mix; /* mix HOMO/LUMO for UHF symmetry breaking */
    int nosymm; /* disable point-group symmetry */
    int nthreads; /* 0 = auto, >0 = explicit thread count */
    int device; /* 0 = CPU, 1 = GPU/auto */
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
    GDFT_CC_MP4SDQ = 8
} gdft_cc_kind;

typedef struct {
    int kind; /* gdft_cc_kind */
    int frozen; /* frozen core spatial orbitals; >= 0 */
    double conv_tol; /* 0 = engine default */
    int max_cycle; /* 0 = engine default */
    int nstates; /* EOM-CCSD excited states when kind == GDFT_CC_EOM_CCSD */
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

typedef struct {
    int flags; /* bitmask of GDFT_PROP_* */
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

typedef struct {
    int nsteps;
    int completed;
    int natm;
    double *final_xyz; /* (natm, 3) bohr */
    gdft_wf_step_out *steps; /* (nsteps) */
} gdft_wf_res;

/* Default config initializers. */
void gdft_scf_cfg_default(gdft_scf_cfg *cfg);
void gdft_opt_cfg_default(gdft_opt_cfg *cfg);
void gdft_irc_cfg_default(gdft_irc_cfg *cfg);
void gdft_td_cfg_default(gdft_td_cfg *cfg);
void gdft_hess_cfg_default(gdft_hess_cfg *cfg);

/* Strict upfront validators (return GDFT_OK == 0 or a non-zero gdft_err_code and populate diag). */
int gdft_validate_mol(const gdft_mol_spec *mol, gdft_diag *diag);
int gdft_validate_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *cfg, gdft_diag *diag);
int gdft_validate_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_grad_cfg *cfg, gdft_diag *diag);
int gdft_validate_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_hess_cfg *cfg, gdft_diag *diag);
int gdft_validate_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mp2_cfg *cfg, gdft_diag *diag);
int gdft_validate_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cc_cfg *cfg, gdft_diag *diag);
int gdft_validate_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_td_cfg *cfg, gdft_diag *diag);
int gdft_validate_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_cas_cfg *cfg, gdft_diag *diag);
int gdft_validate_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_opt_cfg *cfg, gdft_diag *diag);
int gdft_validate_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_or_hess,
    gdft_diag *diag);
int gdft_validate_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_diag *diag);
int gdft_validate_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_prop_cfg *cfg, gdft_diag *diag);
int gdft_validate_job(const gdft_job *job, gdft_work work, gdft_diag *diag);
int gdft_validate_workflow(const gdft_wf_plan *plan, gdft_diag *diag);

/* Resource cleanup helpers for orthogonal result structs. */
void gdft_mf_res_free(gdft_mf_res *res);
void gdft_grad_res_free(gdft_grad_res *res);
void gdft_hess_res_free(gdft_hess_res *res);
void gdft_mp2_res_free(gdft_mp2_res *res);
void gdft_cc_res_free(gdft_cc_res *res);
void gdft_td_res_free(gdft_td_res *res);
void gdft_cas_res_free(gdft_cas_res *res);
void gdft_opt_res_free(gdft_opt_res *res);
void gdft_irc_res_free(gdft_irc_res *res);
void gdft_scan_res_free(gdft_scan_res *res);
void gdft_stab_res_free(gdft_stab_res *res);
void gdft_prop_res_free(gdft_prop_res *res);
void gdft_wf_res_free(gdft_wf_res *res);

#ifdef __cplusplus
}
#endif
