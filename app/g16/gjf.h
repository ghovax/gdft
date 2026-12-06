/* Reader of the Gaussian input format (.gjf, .com), restricted to what the molecular drivers can run. */
#pragma once
#include "gdft/gdft_gic.h"
#include <stddef.h>

enum { GJF_MAXATM = 512,
    GJF_TEXT = 1024,
    GJF_MAXMOD = 16,
    GJF_MAXCHG = 256,
    GJF_MAXIOP = 64 };
typedef struct {
    int ov, op, val;
} gjf_iop;
typedef struct {
    int kind;
    int atm[4];
    int nsteps;
    double step;
    gdft_mexop x[GDFT_MEXPR_OPS]; /* RPN program when kind is X */
    int nx; /* operations used */
} gjf_mod;

typedef enum {
    GJF_HF = 0,
    GJF_SVWN5,
    GJF_PBE,
    GJF_BLYP,
    GJF_BP86,
    GJF_OLYP,
    GJF_PW91,
    GJF_B3LYP,
    GJF_PBE0,
    GJF_B3PW91,
    GJF_B3P86,
    GJF_O3LYP,
    GJF_BHANDHLYP,
    GJF_CAM_B3LYP,
    GJF_WB97XD,
    GJF_B2PLYP,
    GJF_B2PLYPD3,
    GJF_MP2,
    GJF_CCSD,
    GJF_CCSDT,
    GJF_CASSCF,
    GJF_MRCI,
    GJF_MP3,
    GJF_MP4,
    GJF_MP4SDQ,
    GJF_CISD,
    GJF_QCISD,
    GJF_QCISDT,
    GJF_EOMCCSD,
    GJF_SACCI,
    GJF_G3,
    GJF_G4,
    GJF_CBSQB3,
    GJF_W1U,
    GJF_TPSS,
    GJF_SCAN,
    GJF_M06L,
    GJF_TPSSH,
    GJF_M06,
    GJF_M062X,
    GJF_LC_WPBE,
    GJF_LC_WHPBE,
    GJF_LC_BLYP,
    GJF_HSE06,
    GJF_B97D,
    GJF_B97D3,
    GJF_MPW1PW91,
    GJF_MPW1PBE,
    GJF_MPW1LYP,
    GJF_MPW1K,
    GJF_R2SCAN,
    GJF_BMK,
    GJF_MN15,
    GJF_MN15L,
    GJF_M11,
    GJF_M11L,
    GJF_M06HF,
    GJF_M05,
    GJF_M052X,
    GJF_WB97X,
    GJF_WB97,
    GJF_X3LYP,
    GJF_SOGGA11,
    GJF_SOGGA11X,
    GJF_PBE0DH,
    GJF_MPW2PLYP,
    GJF_PM7,
    GJF_PM6,
    GJF_AM1,
    GJF_MNDO,
    GJF_PM3,
    GJF_ZINDO,
    GJF_INDO,
    GJF_CNDO,
    GJF_DFTB,
    GJF_DD_SVWN,
    GJF_DD_BLYP,
    GJF_DS_SVWN,
    GJF_DS_EX_VWN,
    GJF_DS_EX_LYP,
    GJF_DDFT_VWN,
    GJF_FUNC_COUNT
} gjf_func;
typedef enum { GJF_SP = 0,
    GJF_FORCE,
    GJF_OPT,
    GJF_TD,
    GJF_TDA,
    GJF_STAB,
    GJF_IRC,
    GJF_SCAN_JOB,
    GJF_BOMD,
    GJF_ADMP,
    GJF_POLAR } gjf_work;
typedef enum { GJF_TERSE = 0,
    GJF_NORMAL,
    GJF_VERBOSE } gjf_level; /* #T, # or #N, #P */
/* where the molecule comes from: the input, the checkpoint (Geom=Check), or the checkpoint together with title,
 * charge and multiplicity (Geom=AllCheck, Opt=Restart) */
typedef enum { GJF_GEOM_INPUT = 0,
    GJF_GEOM_CHECK,
    GJF_GEOM_ALL } gjf_geom;

typedef struct {
    const char *name;
    double eps, index; /* static permittivity and refractive index */
    double alpha, beta, gamma, phi, psi;
} gjf_solvent;

/* the solvent of a name such as CycloHexane or n,n-DimethylFormamide, or null */
const gjf_solvent *gjf_solvent_find(const char *name);

typedef struct {
    int nproc; /* 0 when the input sets none */
    char route[GJF_TEXT], title[GJF_TEXT];
    char chk[GJF_TEXT], oldchk[GJF_TEXT]; /* empty when not named */
    char link0[GJF_TEXT]; /* Link 0 lines as written, one per line */
    gjf_func func;
    int spin_flag; /* method prefix: 1 U, -1 R, -2 RO, 0 none */
    int unres; /* separate alpha and beta orbitals: U, or an open shell without a prefix */
    int rohf; /* restricted open-shell: RO prefix */
    const char *basis; /* library name: "sto3g", "def2svp" or "631gss" */
    const char *label; /* Gaussian name of the basis */
    gjf_work work;
    gjf_level level;
    gjf_geom geom;
    int nstates, tight, guess_read, guess_mix, guess_alter, n_alter, opt_restart, opt_ts, opt_calcfc, stab_opt;
    int irc_dir, irc_maxpoints;
    double irc_stepsize;
    int alter[64][3];
    int spin; /* excited states: 0 singlets, 1 triplets, 2 both */
    int exc; /* excited-state method: 0 none, 1 TD, 2 TDA or CIS */
    int root; /* excited state of interest, from 1 */
    int full; /* excited states correlate every electron: the Full option */
    int td_eq; /* equilibrium PCM response: TD(EqSolv); unset is NonEqSolv */
    int nfrozen; /* core orbitals left out of the excited states, set by the job setup */
    int nosymm, rel, disp, cas_elec, cas_orb;
    int cc_maxcyc, eom_maxcyc, cas_maxcyc; /* CC/QCI/CI, EOM, CAS MaxCyc caps; 0 keeps the engine defaults */
    double cas_conv; /* CASSCF Convergence residual (raw orbital-gradient threshold); 0 keeps default */
    int cas_nroot; /* CASSCF NRoot state count; 0/1 keeps the lowest-root legacy path, staged to cas.c */
    double cc_tol, eom_conv; /* CC/QCI/CI and EOM Convergence residuals (raw thresholds); 0 keeps defaults */
    int cphf_maxit; /* CPHF MaxCyc/MaxInv cap; 0 keeps the engine default */
    double cphf_conv; /* CPHF Convergence residual (raw); 0 keeps the engine default */
    double dfit_tol, dfit_metric_tol; /* DensityFit Convergence/InvToler screenings; 0 keeps defaults */
    int nzcore; /* Gen NZCore frozen-core orbital count; 0 keeps the engine default */
    int freq; /* harmonic analysis, after the optimization when the work is one */
    int raman; /* 1 Raman, -1 NoRaman, 0 default (on for HF) */
    double temp, press; /* of the thermochemistry, kelvin and atmospheres */
    double freq_scale; /* Scale=X harmonic frequency scale factor; 0 keeps 1.0 */
    const gjf_solvent *solvent; /* SCRF; null in the gas phase */
    int cpcm, smd; /* conductor-like response, or SMD model */
    int cartd; /* Cartesian d functions: 6D, the default of 6-31G(d,p) */
    int gfinput, gfprint; /* print the basis as general basis input, and shell by shell */
    int scf_maxit, opt_maxit, scf_qc, grid_lvl;
    double scf_conv; /* SCF=Conver=N density threshold; 0 is the default */
    int opt_maxtot; /* reported step total of a chunked optimization; 0 keeps done+maxit */
    double opt_maxstep; /* Opt=MaxStep=N step cap in bohr; 0 is the default */
    double scf_fermi, efield[3]; /* 0 when the route sets none */
    int charge, mult, natm;
    int zmatrix; /* the molecule is a Z-matrix */
    const char *mol; /* its lines in the input text, which outlives the job; null when read from a checkpoint */
    size_t mol_len;
    int connectivity; /* Geom=Connectivity: a table follows the molecule */
    const char *gen; /* the general basis input of Gen, closed by a blank line; null otherwise */
    int pseudo; /* potentials follow Gen: GenECP or Pseudo=Read */
    const char *ecp; /* that input, closed by a blank line; null otherwise */
    int z[GJF_MAXATM];
    int ghost[GJF_MAXATM];
    int ncore[GJF_MAXATM]; /* core electrons the potentials replace, set by the job setup */
    double xyz[3 * GJF_MAXATM], xyz2[3 * GJF_MAXATM], xyz3[3 * GJF_MAXATM]; /* bohr */
    gjf_mod mods[GJF_MAXMOD];
    int nmods, scan_mode, gic, prop_flags, charge_flag, nchg; /* gic: 1 bare path, 2 section follows */
    double chg_xyz[3 * GJF_MAXCHG], chg_q[GJF_MAXCHG];
    int oniom_layers, oniom_embed, oniom_func[3];
    double oniom_scale; /* ONIOM(ScaleCharge=X) embedding-charge factor; 0 keeps neutral 1.0 */
    const char *oniom_basis[3];
    int oniom_layer[GJF_MAXATM], oniom_link_host[GJF_MAXATM], oniom_link_z[GJF_MAXATM];
    double oniom_link_scale[GJF_MAXATM];
    int md_maxpt, md_nvt, md_readv;
    double admp_mass; /* ADMP ElectronMass in amu; 0 keeps the engine default */
    double md_dke, md_rtemp; /* BOMD/ADMP initial nuclear KE (Ha) and NVT reservoir temp (K) */
    int md_ntraj; /* BOMD/ADMP sampling trajectory count; 0/1 keeps single trajectory */
    double int_acc2e, int_ecpacc, int_basistransform; /* Integral Acc2E, ECPAcc, BasisTransform cutoffs */
    double vpt2_k11min, vpt2_k11mini, vpt2_k12min, vpt2_k13min, vpt2_k13mini, vpt2_k22min;
    int vpt2_reddim_n, vpt2_reddim_idx[3 * GJF_MAXATM];
    double polar_step, pop_thresh;
    int pop_mo, solv_surface;
    double md_step, md_temp, md_vel[3 * GJF_MAXATM];
    int n_tv, pbc_nk;
    int pbc_ncell_dft, pbc_ncell_max, pbc_ncell_min; /* PBC NCell extents; 0 keeps the lattice-sum defaults */
    double pbc_cell_range; /* PBC CellRange; 0 keeps the default */
    double tv[9];
    int freq_isotopes, freq_anharm, freq_fc, nac, opt_conical, counterpoise, frag_count;
    double iso_mass[GJF_MAXATM];
    int frag_idx[GJF_MAXATM], frag_chg[16], frag_mult[16];
    char external_cmd[GJF_TEXT];
    int scrf_mode, out_wfn, cube_kind;
    double eps_ovr, eps_inf_ovr; /* SCRF Eps=/Dielectric=/EpsInf= overrides; 0 keeps the solvent table */
    int scrf_read; /* SCRF=Read post-geometry custom solvent descriptor section */
    int smd_ovr_mask; /* bitmask: 1=alpha, 2=beta, 4=gamma, 8=phi, 16=psi */
    double smd_a_ovr, smd_b_ovr, smd_g_ovr, smd_phi_ovr, smd_psi_ovr;
    double solv_a0; /* SCRF A0 radii offset in angstrom; 0 keeps the current surface */
    double solv_rsolv; /* SCRF RSolv probe radius in angstrom; 0 keeps the 0.40 SMD default */
    double solv_rmin; /* SCRF RMin cavity floor in angstrom; 0 keeps no floor */
    int solv_nsph, solv_sphere_on_h; /* SCRF NSph cap / SphereOnH flag; 0 keeps all spheres */
    int scrf_extra; /* SCRF ExtraSph section follows the molecule; 0 none */
    int solv_nextra; /* staged ExtraSph count read from the section */
    double solv_extra_xyz[3 * GJF_MAXCHG], solv_extra_rad[GJF_MAXCHG]; /* ExtraSph centers/radii, angstrom */
    int solv_radii_model; /* SCRF Radii model (0 UFF default, 1 Bondi, 2 SMD) */
    double solv_radii_scale; /* SCRF Alpha/OFac scale; 0 keeps the built-in scale */
    int solv_maxextit; /* SCRF MaxExtIt/MxIter cap; 0 keeps the engine default */
    double solv_qconv, solv_pdens;
    int nmr_sel; /* NMR atom selection: 0 all atoms, 1 Atoms list, 2 NotAtoms exclusion list */
    int nmr_nsel; /* staged NMR selection count; 0 keeps the all-atom default */
    int nmr_sel_idx[GJF_MAXATM]; /* staged 0-based NMR atom indices from route Atoms=/NotAtoms= or section lines */ /* SCRF QConv/PDens thresholds; 0 keeps the engine defaults */
    /* overlay options from IOp(ov/op=value) across Overlays 1-11 and 99 */
    gjf_iop iops[GJF_MAXIOP];
    int niops;
    /* resolved custom DFT (overlay 3): 1 with HF/range-separated fractions, ScaDFX, and PT2 scaling */
    int iop_custom;
    double iop_hfx, iop_sr_hfx, iop_lr_hfx, iop_omega, iop_dfx[4], iop_pt2;
    /* resolved opt convergence (overlay 1 op 7): RMS-force threshold, 0 for the 3e-4 default */
    double opt_conv;
    /* additional IOp-controlled semantic knobs across Overlays 1-11 and 99 */
    int opt_hess_upd, opt_cart, opt_noeigentest;
    int scf_noconv, scf_diis_max, scf_diis_mode;
    double scf_vshift;
    int disp_ovr_mask; /* bitmask: 1=s6, 2=s8, 4=a1, 8=a2, 16=disp mode */
    double disp_s6, disp_s8, disp_a1, disp_a2;
    int guess_mode; /* 0 default/SAD, 2 Core, 3 Huckel, 4 Harris, 5 INDO */
    int pop_level; /* 0 default/regular, -1 None, 1 Minimal, 2 Full */
    int freq_hpmodes, freq_noprint_fc;
    double td_print_cut, td_conv;
    int td_maxit;
    int no_archive, iop_print_dist;
} gjf_job;

/* library name of a basis set the route can name, or null */
const char *gjf_basis_key(const char *name);

/* element symbol of atomic number z, "X" outside the table */
const char *g16_symbol(int z);

/* Parses the step starting at *cur and moves *cur past it. Returns 1 for a job, 0 at the end of the input and -1
 * with a message in err. Anything the drivers cannot honor is an error, never silently dropped. */
int gjf_next(const char **cur, gjf_job *job, char *err, size_t cap);
/* Charge, multiplicity and distance checks of a molecule taken from a checkpoint; 0 or -1 with a message. */
int gjf_check(gjf_job *job, char *err, size_t cap);
/* Consumer-side range check of staged NMR atom indices against the parsed molecule: 0, or -1 with a
 * message when a staged list names an atom past natm. Section-line lists are already range-checked
 * at parse time, so this is redundant-safe for them; it is the only natm guard for route inline lists. */
int gjf_nmr_check(const gjf_job *in, char *err, size_t cap);
