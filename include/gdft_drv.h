#pragma once
/* Molecular drivers: basis setup, grid, SCF, gradients, excited states and optimization.
 * libgdft links neither libcint nor libxc, so integrals arrive through gdft_cint and functionals through gdft_func.
 * Included by gdft.h. */
#include "gdft/gdft_blas.h"
#include "gdft/gdft_ckpt.h"
#include "gdft/gdft_gic.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** orbitals of one space closer than this (Hartree) are not rotated into each other canonically in the nuclear response;
 * the correlated derivatives carry their off-diagonal perturbed Fock elements instead */
#define GDFT_ROT_GAP 1e-3

/** @brief Compacted atomic-orbital shell table for DFT grid quadrature. */
typedef struct {
    const double *ctrs; /* (nshell, 3) */
    const int64_t *atoms; /* (nshell,) */
    const int64_t *lmom; /* (nshell,) */
    const int64_t *prim0, *nprim, *c0, *nctr;
    const double *expn, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const double *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nao, nmono_tot;
    double exp_cut;
    int64_t cartd; /* row_offs entry of Cartesian d shells; 0 when d shells are spherical */
} gdft_xcbas;

/** @brief Molecular numerical integration grid blocked for XC evaluation. */
typedef struct {
    int64_t nblk;
    const int64_t *blks; /* (nblocks + 1,) point boundaries */
    const double *pts; /* (npoint, 3) */
    const double *wts; /* (npoint,) */
    const int64_t *act; /* (nblocks,) function count, from gdft_xc_select */
    const int64_t *fns; /* function lists of all blocks, block b at starts[b] */
    const int64_t *starts; /* (nblocks,) */
    const int64_t *offs; /* (nblocks,) offset into cache, or -1 */
    double *cache;
    int64_t cache_ord;
} gdft_xcgrid;

/** @brief Exchange-correlation functional specification and exact-exchange mixing metadata. */
typedef struct {
    int64_t cnt;
    const int64_t *kind; /* XC_* */
    const double *wt;
    void *const *handle;
    void *const *fn; /* exc_vxc entry (libxc) or callback (custom) */
} gdft_xcfun;

/** @brief Contracted Gaussian shell definition for one element basis. */
typedef struct {
    int l, nprim, nctr;
    const double *expn, *coeffs; /* libcint env data (double) */
} gdft_sh;

/** semilocal effective core potential: term k adds coeff r^(power - 2) exp(-expn r^2) to channel ang, the local one
 * when ang is lmax and the projector onto that angular momentum below it */
typedef struct {
    int ncore, lmax, nterm;
    const int64_t *ang, *power;
    const double *expn, *coeff;
} gdft_ecp;

/** @brief Per-element basis, ECP, and atomic metadata table entry. */
typedef struct {
    int z;
    const char *basis;
    int nshell;
    const gdft_sh *shs;
    const gdft_ecp *ecp; /* potential replacing core electrons; null for all electrons */
} gdft_elem;

/* functions of a shell of angular momentum l; cart counts the Cartesian monomials, else the spherical harmonics */
static inline int gdft_nfn(int l, int cart) { return cart ? (l + 1) * (l + 2) / 2 : 2 * l + 1; }

/* functional component kinds: libxc by rung, the built-in kernels, and a caller callback */
enum {
    GDFT_XC_LDA = 1,
    GDFT_XC_GGA,
    GDFT_XC_MGGA,
    GDFT_XC_SLATER,
    GDFT_XC_PW92,
    GDFT_XC_PBE_X,
    GDFT_XC_PBE_C,
    GDFT_XC_CUSTOM,
    GDFT_XC_B3LYP
};

/** libcint entry points; integrals are passed as integer addresses like the kernels take them */
typedef void (*gdft_optfn)(void **opt, int *atm, int natm, int *bas, int nbas, double *env);

/** @brief libcint integral and optimizer function-pointer table. */
typedef struct {
    int64_t ovlp, kin, nuc, rinv, pnucp, ipovlp, ipkin, ipnuc, iprinv;
    int64_t eri, iperi, eri2c, eri3c, iperi2c, iperi3c;
    int64_t r; /* dipole integrals <i|r|j> (int1e_r_sph); 0 leaves transition moments and strengths uncomputed */
    int64_t rr, rrr, rrrr; /* <i|r r|j> and higher (int1e_rr_sph, ...) for the moments; 0 stops at that rank */
    int64_t irp, rxp; /* <i|r nabla|j> (int1e_irp_sph) and <i|r x nabla|j> (int1e_cg_irxp_sph); 0 leaves the
                       * quadrupoles, magnetic moments and rotatory strengths zero */
    /* second derivatives of GDFT_FREQ: int1e_ipkinip, _ipnucip, _ipovlpip, _ipiprinv, _iprinvip, int3c2e_ipip1,
     * _ipvip1, int2c2e_ipip1, _ip1ip2; zero without frequencies */
    int64_t ipkinip, ipnucip, ipovlpip, ipiprinv, iprinvip, eri3c_ipip, eri3c_ipvip, eri2c_ipip, eri2c_ipvip;
    int64_t giao_irjxp, giao_a11, prinvxp, igovlp, igkin, ignuc;
    gdft_optfn opt_eri, opt_iperi, opt_eri3c, opt_iperi3c;
    void (*opt_del)(void **opt);
} gdft_cint;

/** @brief Second/third-derivative XC kernel table (`fxc`/`kxc`) for linear and quadratic response. */
typedef struct {
    int cnt;
    const double *wt;
    const int *kind;
    void *const *handle, *const *vxc, *const *fxc, *const *kxc;
} gdft_xcfxc;

/** @brief Resolved functional table entry combining libxc IDs, dispersion, and hybrid weights. */
typedef struct {
    int is_dft;
    int level; /* 0 = LDA, 1 = GGA */
    double hyb_x;
    gdft_xcfun xc;
    gdft_xcfxc fxc; /* the same functional for the response of excited states; needed by is_dft jobs with them */
    double hyb_lr, omega, mp2_wt;
} gdft_func;

/** molecule tables a caller-supplied backend sees */
typedef struct {
    int natm, nbas;
    int64_t n; /* orbitals */
    int *atm, *bas;
    double *env;
    const int64_t *ao_offs, *sh_atm;
} gdft_tbls;

/** Two-electron backend that replaces fitting; the library ships none (benchmarks/exact is one). `open` keeps the
 * tables and bounds it is given. Matrices are (n, n); fock writes J then K; resp writes J(sym), K(tr), K(trT) as
 * (3 nv, n, n); grad adds into (natm, 3). */
typedef struct {
    void *(*open)(const gdft_tbls *t, const gdft_cint *ci, const double *schwarz, int is_dft, int nthreads);
    void (*fock)(void *state, int it, int with_k, const double *dens, double *jk);
    void (*resp)(void *state, const double *sym, const double *tr, const double *trt, int64_t nv, int with_k,
        double *jk);
    void (*grad)(void *state, const double *dens, double hyb_x, int tight, double *grad);
    void (*close)(void *state);
} gdft_ref;

/** limits the job uses when it gives none */
#define GDFT_SCF_MAXIT 128
/** @brief Default maximum geometry-optimization steps when unspecified. */
#define GDFT_OPT_MAXIT 100

/** @brief Per-iteration SCF progress callback receiving cycle index, total energy (Ha), and DIIS error. */
typedef void (*gdft_scf_hook)(void *ctx, int cycle, double energy, double diis_err);

/** one iteration of the excited-state solver; the arrays are valid during the call */
typedef struct {
    int mult; /* 1 or 3 */
    int iter; /* from 1 */
    int64_t dim, nnew; /* vectors in the subspace, of which this iteration applied nnew */
    int64_t cap, npair; /* largest subspace and orbital pairs */
    int nroot;
    const double *ha, *delta; /* (nroot) excitation energies and largest residual elements */
    double tol; /* delta at convergence */
    int done; /* the iteration converged every root */
} gdft_td_iter;

/** @brief Per-iteration TD-DFT Davidson progress callback. */
typedef void (*gdft_td_hook)(void *ctx, const gdft_td_iter *it);
/** @brief Per-iteration CPHF linear-response progress callback. */
typedef void (*gdft_cphf_hook)(void *ctx, int phase, int iter, double err, double tol, int conv, int total);

/** excited states of a closed-shell reference: singlets, triplets, or nstates of each */
typedef enum { GDFT_SINGLET = 0,
    GDFT_TRIPLET,
    GDFT_BOTH } gdft_mult;

/** redundant internal coordinate or scan specification */
typedef struct {
    int kind; /* 'B': bond (2), 'A': angle (3), 'D': dihedral (4), 'F': freeze, 'X': expression */
    int atm[4]; /* 0-based atom indices */
    int nsteps; /* >0 for scan, 0 for freeze */
    double step; /* bohr for bond, radians for angle/dihedral */
    gdft_mexop x[GDFT_MEXPR_OPS]; /* RPN program when kind is X */
    int nx; /* operations used */
} gdft_mod;

/** @brief Complete molecular job specification, physics parameters, and solver tolerances (initialize via gdft_job_init). */
typedef struct {
    const gdft_blas *bl;
    const gdft_cint *ci;
    const gdft_func *func;
    int natm;
    const int *z;
    const double *xyz; /* bohr, (natm, 3) */
    int charge;
    int smult; /* spin multiplicity 2 S + 1; 0 means 1 */
    int unres; /* separate alpha and beta orbitals; needed when smult is above 1, without excited states or ref */
    int rohf; /* restricted open-shell: single MO set with nel[0] alpha and nel[1] beta occupied */
    int cartd; /* six Cartesian functions per d shell; the orbital shells then stop at d and ci holds Cartesian
                * integrals, its fitting integrals taking Cartesian orbital and spherical fitting shells */
    const char *basis;
    const gdft_elem *elems;
    int nelem;
    const gdft_elem *aux; /* fitting basis */
    int naux;
    const gdft_elem *aux_ri; /* optional RI-MP2 auxiliary basis (NULL reuses aux) */
    int naux_ri;
    const gdft_ref *ref; /* J, K and their gradient come from here instead of fitting */
    const gdft_ref *chk; /* compare the fitted two-electron gradient with this one */
    double scf_err; /**< Largest DIIS error element at convergence (default 1e-7 in gdft_job_init; 0 means 2e-4). */
    int nthreads;
    int scf_maxit; /**< Maximum SCF iterations (default 128 in gdft_job_init). */
    int scf_qc; /**< Quadratically convergent SCF flag: 0 off, nonzero on (default 0). */
    int grid_lvl; /**< Quadrature grid accuracy preset level (default 0). */
    double scf_fermi, efield[3]; /* SCF iteration limit; 0 means GDFT_SCF_MAXIT */
    int opt_maxit; /* optimization steps of one gdft_opt_run; 0 means GDFT_OPT_MAXIT */
    int opt_maxtot; /* reported step total of a chunked gdft_opt_run; 0 keeps done+maxit */
    double opt_maxstep; /* step-size cap in bohr; 0 means TRUST_MAX */
    int opt_restart; /* continue gdft_opt_run from the optimizer state held in ck */
    int opt_ts, opt_conical; /* 1 for saddle-point (TS), opt_conical for CI seam */
    int nac; /* compute nonadiabatic coupling vector into res->nac_vec */
    const int *ghost; /* optional (natm,) 0/1 ghost flags for Counterpoise */
    const double *qst_xyz2, *qst_xyz3; /* optional reactant/product/TS guess geometries for QST2/QST3 */
    const gdft_mod *mods;
    int nmods, scan_mode; /* 0: none, 1: rigid scan, 2: relaxed Opt=ModRedundant scan */
    int prop_flags; /* bitmask of GDFT_PROP_NMR/EPR/VCD/ROA/NBO */
    int nchg;
    const double *chg_xyz, *chg_q; /* external point charges: bohr (nchg, 3) and charge (nchg) */
    int n_tv; /**< Number of periodic lattice translation vectors (default 0). */
    int pbc_nk; /**< Number of k-points for periodic calculations (default 1 in gdft_job_init). */
    double tv[9]; /* lattice translation vectors in bohr (n_tv <= 3) */
    int opt_calcfc; /* 1: analytic Hessian at step 1, 2: at every optimization step */
    int guess_mix; /* mix HOMO and LUMO of initial guess orbitals for UHF symmetry breaking */
    const int *guess_alter; /* (n_alter, 3) triples (spin, a, b) of 0-based MO indices to swap */
    int n_alter;
    const gdft_ckpt *guess; /* SCF starting density of the same molecule and basis; null means atomic densities */
    gdft_ckpt *ck; /* receives the wave function and optimizer state */
    const char *ck_path; /* when set, ck is saved here after every SCF, gradient and optimization step */
    int nstates; /* excited states per multiplicity; 0 means GDFT_NSTATES */
    gdft_mult mult; /* spin of the excited states */
    int nfrozen; /* lowest occupied orbitals that take no part in the excited states */
    int root; /* excited state (from 1, in energy order) whose gradient GDFT_FORCE and gdft_opt_run
               * take; 0 takes the ground state */
    int root_tda; /* the root is a Tamm-Dancoff state */
    int td_noneq; /* non-equilibrium (optical) PCM response; 0 only for TD(EqSolv); route SCRF(NonEq) selects td_eq=0 so this stays 1 */
    int nosymm; /* no symmetry labels */
    int rel; /* 0: non-relativistic, 1: X2C, 2: DKH2 */
    int nddo; /* 0: ab initio, 1: PM7, 2: PM6, 3: AM1, 4: MNDO, 5: PM3, 6: ZINDO, 7: INDO, 8: CNDO, 9: DFTB */
    int comp; /* 0: none, 1: G3, 2: G4, 3: CBS-QB3, 4: W1U */
    int disp; /* 0: none, 1: GD3, 2: GD3BJ */
    double disp_s6, disp_s8, disp_a1, disp_a2;
    int post_hf; /* 0: none, 1: MP2, 2: CCSD, 3: CCSD(T), 4: CASSCF, 5: MRCI, 6: MP3, 7: MP4, 8: MP4SDQ, 9: CISD, 10: QCISD, 11: QCISD(T), 12: EOMCCSD, 13: SAC-CI */
    int cas_elec, cas_orb;
    /* Caps and tolerances for the correlated, response, fitting, dynamics, and continuum legs. Each keeps
     * the engine default at 0 (or 0.0); the route maps the reader-backed knobs, and the remaining staged knobs
     * (oniom_scale, nzcore) reject at the route until their owners wire the reads. Values below name the
     * exact engine constant and read site. */
    int cc_maxcyc; /* CC/QCI/CI MaxCyc; 0 keeps CC_MAXIT=80 (src/drv/cc.c:13, read at cc.c:483) */
    double cc_tol; /* CC/QCI/CI Convergence residual; 0.0 keeps CC_TOL=1e-6 (cc.c:15, read at cc.c:484) */
    int eom_maxcyc; /* EOM-CCSD MaxCyc; 0 keeps the reused CC_MAXIT=80, not the CC-job cap (cc.c:490-491) */
    double eom_conv; /* EOM-CCSD Convergence/CCConvergence residual; 0.0 keeps CC_TOL=1e-6 (cc.c:492) */
    int nzcore; /* Gen NZCore frozen-core orbital count for the dynamic-correlation legs; 0 keeps the
                 * excited-state nfrozen default (mp2.c:34 plus cc.c:82 ground solve and cc.c:508 EOM gaps read
                 * max(nfrozen, nzcore), so 0 feeds the legacy value bit-identically; staged until the Gen
                 * route reader lands, Gen still rejects loud at the route) */
    int cas_maxcyc; /**< CASSCF MaxCyc macro-iteration override alias for cas_maxit; 0 defers to cas_maxit (default 64). */
    double cas_conv; /* CASSCF orbital-gradient tolerance (raw); 0 keeps _CAS_GTOL=1e-4 (cas.c:16, read at
                     * cas.c:486 and checked at cas.c:507) */
    int cas_nroot; /* CASSCF state-average/target root count; 0/1 keeps the lowest-root-specific path
                    * bit-identically (cas.c:383 resolves nroot; the nroot == 1 legs at cas.c:482 and cas.c:514
                    * run the legacy solve verbatim). k > 1 averages the lowest-k RDMs with equal weights
                    * (cas.c:320) and reports root k; NRoot stays rejected loud at the route until A wires it */
    int cphf_maxit; /**< CPHF Krylov iteration cap; 0 defers to default 64. */
    double cphf_conv; /**< CPHF residual override alias for cphf_tol; 0.0 defers to cphf_tol (default 1e-9, or 1e-11 for correlated derivatives). */
    double dfit_tol; /**< Density-fitting integral screening tolerance (default 1e-11 in gdft_job_init). */
    double dfit_metric_tol; /**< Density-fitting metric inverse tolerance (default 1e-10 in gdft_job_init). */
    double int_acc2e; /* Integral Acc2E 2e screening cutoff; 0.0 keeps _COSX_PAIR_TOL=1e-7 (cosx.c:444, read at
                       * scf.c:763 through gdft_cosx_pair_tol); DF-path screening stays under dfit_tol above. Staged values
                       * re-gate shell-pair packing in gdft_cosx_init (cosx.c:543-559) */
    double int_ecpacc; /* ECP ECPAcc radial-shell screen; 0.0 keeps ECP_SCREEN=1e-12 (ecpq.c:12, read at
                        * scf.c:565 and guess.c:69 into gdft_ecp_add at ecpq.c:100, consumed at ecpq.c:65); the force path
                        * keeps the default screen (ecpq.c:137) until its own leg lands */
    double int_basistransform; /**< Basis-transform linear-dependence eigenvalue cutoff (default 1e-7 in gdft_job_init). */
    double admp_mass; /* ADMP ElectronMass in amu; 0 keeps _ADMP_MU_E=180.0 a.u. (about 0.0987 amu through
                       * AMU_ME=1822.888486209, the nominal 0.1 amu default); the engine multiplies by AMU_ME (md.c:140) */
    double md_dke; /* BOMD/ADMP initial nuclear kinetic energy in Hartree; 0 keeps vel_in/Temperature
                    * behavior (md.c init_vel rescales to the DKE target when staged) */
    int md_ntraj; /* BOMD/ADMP sampling trajectory count; 0/1 keeps the current single trajectory (md.c) */
    uint64_t md_seed; /* sampling RNG stream seed; 0 keeps the fixed LCG seed (reproducible default) */
    double md_rtemp; /* NVT reservoir temperature in K; 0 keeps md_temp (md.c sampling thermostat target) */
    int solv_radii_model; /* SCRF Radii model (GDFT_SOLV_RADII_*); 0 keeps the engine default, SMD Coulomb radius
                           * under SMD else UFF (solv.c:59-64, stored at solv.c:260) */
    double solv_radii_scale; /* SCRF Alpha/OFac scale; 0 keeps RADII_SCALE=1.1 (solv.c:12, stored at solv.c:260) */
    int solv_maxextit; /**< SCRF MaxExtIt/MxIter cap; 0 defers to _solv_dflt_maxit=64, read in the SCF
                        * external-iteration trace (scf.c:878-879); staged values steer the stop through extit_done */
    double solv_qconv, solv_pdens; /* SCRF QConv/PDens; 0 keeps 1e-8 each (solv.c:73), read beside maxextit
                                    * at scf.c:878-879; staged values steer the residual thresholds */
    double solv_a0; /* SCRF A0 radii offset in angstrom; 0 keeps the current surface (cavity_radius in solv.c) */
    int solv_nsph; /* SCRF NSph cap on atom-centered spheres; 0 keeps all natm spheres (nsph_eff in solv.c) */
    int solv_sphere_on_h; /* SCRF SphereOnH: 0 keeps H spheres (default), nonzero excludes them (has_sphere) */
    int solv_surface; /* SCRF Surface switching: 0 SWIG (default), nonzero ISWIG (surface_mode in solv.c) */
    int solv_nextra; /* SCRF ExtraSph count; 0 keeps no additional spheres (nextra_eff in solv.c) */
    const double *solv_extra_xyz; /* ExtraSph centers in angstrom, (nextra, 3); null keeps none (borrowed) */
    const double *solv_extra_rad; /* ExtraSph radii in angstrom, (nextra,); null keeps none (borrowed) */
    double solv_rsolv; /* SCRF RSolv probe radius in angstrom; 0 keeps the 0.40 SMD default (probe_radius in smd.c) */
    double solv_rmin; /* SCRF RMin smallest cavity radius in angstrom; 0 keeps no floor (floor_radius in solv.c) */
    double oniom_scale; /* ONIOM ScaleCharge factor; 0 keeps _ONIOM_SCALE_CHARGE=1.0 (oniom.c:6, read at oniom.c:113) */
    int pbc_ncell_dft, pbc_ncell_max, pbc_ncell_min; /* PBC NCellDFT/NCellMax/NCellMin; 0 keeps the mlim default
                                                      * from _PBC_MLIM_1D=2/_PBC_MLIM_LAT=1 under hard caps 13/2/1 (pbc.c:10-15, read at pbc.c:98-103) */
    double pbc_cell_range; /* PBC CellRange; 0 keeps the default, widening mlim only when above it (pbc.c:96-97) */
    double polar_step; /* Polar Step=N electric-field step in a.u. (0.0001N); 0 keeps _FIELD_FD_STEP=1e-4 (field_fd.c:14, read at field_fd.c:17) */
    int pop_mo; /* Pop Orbitals-style per-MO Mulliken analysis; 0 skips the mopop fill (prop.c:115, read at prop.c:207) */
    double vpt2_k11min; /* VPT2 type-I Fermi (2wi≈wj) resonance threshold in cm-1 (route K11Min); 0 keeps the
                         * hard 1e-6 au denominator clip (vib_ext.c gdft_vpt2_finalize, read at the chi assembly) */
    double vpt2_k11mini; /* VPT2 minimum-interaction floor in cm-1: variational promotion needs |W| >= k11mini;
                          * 0 disables the floor (vib_ext.c gdft_vpt2_finalize, read in the promotion loop) */
    double vpt2_k12min; /* VPT2 type 1-2 threshold in cm-1 (|wi+wj-wk|, route K12Min); flagged triples veto
                         * variational promotion of overlapping Fermi pairs (vib_ext.c gdft_vpt2_finalize) */
    double vpt2_k13min; /* VPT2 type 1-3 threshold in cm-1 (|3wi-wj|, route K13Min); flagged pairs veto
                         * variational promotion of overlapping Fermi pairs (vib_ext.c gdft_vpt2_finalize) */
    double vpt2_k13mini; /* VPT2 minimum-interaction floor in cm-1 for the 1-3 veto: weak-coupling pairs
                          * (|W| < k13mini) proceed despite the overlap (vib_ext.c gdft_vpt2_finalize) */
    double scf_vshift; /* SCF virtual level shift in Hartree (IOp 5/14 in mHa); 0 keeps dynamic shift only */
    int scf_diis_max; /**< SCF DIIS subspace depth (default 16 in gdft_job_init). */
    int scf_diis_mode; /* SCF DIIS mode (IOp 5/22): 0 default, 1 NoDIIS/damp, 2 force DIIS */
    double td_print_cut; /* TD-DFT orbital-pair print cutoff (IOp 9/40 = 10^-N); 0 keeps GDFT_EXC_CUT */
    double td_conv; /**< TD-DFT Davidson residual override alias for td_tol (IOp 9/42 = 10^-N); default 1e-7 synced in gdft_job_init. */
    int td_maxit; /**< TD-DFT Davidson iteration cap (default 64 in gdft_job_init). */
    int opt_hess_upd; /* Opt Hessian update (IOp 1/9): 0 default, 1 BFGS, 2 Bofill */
    int opt_cart; /* Opt coordinate system (IOp 1/11): 0 default internals, 1 Cartesians */
    double vpt2_k22min; /* VPT2 Darling-Dennison threshold in cm-1 (|wi-wj|, route K22Min); flagged pairs
                         * veto variational promotion of overlapping Fermi pairs (vib_ext.c gdft_vpt2_finalize) */
    int vpt2_reddim_n; /* VPT2 RedDim active-mode count; 0 (or NULL indices) means the full set, and the
                        * finite-difference assembly plus finalize treat exactly the default path (vib_ext.c) */
    const int *vpt2_reddim_idx; /* optional 0-based RedDim active mode indices, length vpt2_reddim_n; frozen
                                 * modes keep harmonic fundamentals and harmonic ZPE weight (vib_ext.c) */
    double eps; /* static permittivity of a polarizable continuum around the molecule; 0 means none */
    double eps_inf; /* optical permittivity for non-equilibrium excited-state response; 0 means eps */
    int cpcm, scrf_mode; /* 0: IEFPCM/CPCM/SMD, 1: ExtIter, 2: SCIPCM, 3: IPCM, 4: Onsager, 5: COSMORS */
    int out_wfn, cube_kind; /* Output=WFN/WFX/MOLDEN (1..3), Cube=Density/Orbitals/Potential (1..3) */
    int smd; /* SMD continuum solvation (SMD-Coulomb radii + CDS non-electrostatic term) */
    int smd_aq; /* aqueous SMD-CDS parameterization */
    double smd_a, smd_b, smd_g, smd_phi, smd_psi; /* SMD solvent descriptors */
    gdft_scf_hook on_scf; /* called once per SCF iteration */
    void *scf_ctx;
    gdft_td_hook on_td; /* called once per excited-state iteration */
    void *td_ctx;
    gdft_cphf_hook on_cphf; /* called per analytic Hessian sub-phase and CPHF Krylov iteration */
    void *cphf_ctx;
    double opt_conv; /**< Optimization threshold scale on GDFT_OPT_FMAX/FRMS/DMAX/DRMS (default 1.0 in gdft_job_init). */
    /* Centralized solver tolerances, screening cutoffs, and iteration caps (initialized in gdft_job_init) */
    double grid_prune_tol; /* quadrature grid pruning tolerance (default 1e-12) */
    double xc_ao_cut; /* AO basis screening cutoff on XC grid blocks (default 1e-10) */
    double xc_dens_cut; /* density screening cutoff on XC grid points (default 1e-12) */
    double xc_fxc_cut; /* XC kernel fxc screening cutoff (default 1e-8) */
    double scf_e_tol; /* SCF energy convergence tolerance in Hartree (default 1e-10) */
    double scf_diis_cmax; /* SCF Pulay DIIS max coefficient norm (default 10.0) */
    int scf_inc_max; /**< SCF incremental DF-J reset interval (default 16 in gdft_job_init). */
    int cosx; /* COSX seminumerical exchange flag: 0 default, 1 force on, -1 force off */
    double dfit_grad_tol; /* density-fitting nuclear gradient screening tolerance (default 1e-11) */
    double cosx_screen_tol; /* COSX seminumerical exchange screening tolerance (default 1e-8) */
    double becke_cut; /* Becke partitioning weight cutoff (default 1e-14) */
    int cc_diis_max; /* coupled-cluster DIIS subspace depth (default 8) */
    double cc_schwarz_tol; /* coupled-cluster Schwarz screening tolerance (default 1e-12) */
    double cphf_tol; /**< CPHF residual convergence tolerance (default 1e-9). */
    double td_tol; /**< TD-DFT/TDA Davidson residual tolerance (default 1e-7). */
    double nmr_tol; /**< GIAO-NMR CPHF residual tolerance (default 1e-9). */
    int cas_maxit; /**< CASSCF macro-iteration cap (default 64). */
    int scan_maxit; /**< Relaxed scan BFGS step cap per point (default 32). */
    double scan_gtol; /**< Relaxed scan projected gradient tolerance in Hartree/bohr (default 1e-4). */
    double scf_grid_grad_min; /**< Minimum gradient threshold for coarse-to-fine grid promotion (default 1e-5). */
    double scf_grid_grad_rel; /**< Relative gradient multiplier on scf_err for coarse-to-fine grid promotion (default 1e1). */
    double scf_grid_de_min; /**< Minimum energy-change threshold in Hartree for coarse-to-fine grid promotion (default 1e-6). */
    double scf_grid_de_rel; /**< Relative energy-change multiplier on scf_e_tol for coarse-to-fine grid promotion (default 1e4). */
    int scf_grid_fine_reserve; /**< Minimum SCF iterations reserved for the fine grid (default 16). */
    int scf_grid_diis_keep; /**< Maximum DIIS history vectors retained across coarse-to-fine grid promotion (default 8). */
    double scf_inc_k_reset; /**< Incremental COSX-K density-norm ratio triggering a full K rebuild (default 1e-3). */
    double scf_inc_k_dd_min; /**< Minimum incremental density norm for COSX-K update (default 1e-14). */
    double scf_cosx_inc_min_tol; /**< Minimum screening tolerance for incremental COSX-K steps (default 1e-12). */
    double scf_cosx_inc_rel_tol; /**< Relative screening factor on density-change norm for incremental COSX-K (default 1e-1). */
    double scf_floor_err_ratio; /**< DFT grid-floor convergence ratio on previous gradient error (default 0.5). */
    double scf_floor_de_fac; /**< DFT grid-floor energy-change multiplier on scf_e_tol (default 0.1). */
    double scf_floor_rmsd_fac; /**< DFT grid-floor RMS density-change multiplier on scf_err (default 4.0). */
    double scf_floor_err_fac; /**< DFT grid-floor gradient-error multiplier on scf_err (default 10.0). */
    int grid_coarse_rad_h; /**< Coarse two-grid radial shell count for H/He atoms (default 32). */
    int grid_coarse_rad_x; /**< Coarse two-grid radial shell count for heavy atoms (default 32). */
    int grid_coarse_nang; /**< Coarse two-grid Lebedev angular order: 50, 74, 110, 194, 302, or 590 (default 110). */
    int grid_coarse_unpruned; /**< Coarse two-grid pruning mode: 0 Bragg-Slater pruned, nonzero unpruned (default 0). */
    double stream_qqr_ext_fac; /**< Streaming Direct-RI-J Gaussian extent multiplier for QQR bounds (default 2.0). */
    double stream_dtol_fac; /**< Streaming Direct-RI-J density-screened QQR threshold factor relative to dfit_tol (default 1e-1). */
    double marij_cell_h; /**< MARIJ spatial cell edge length in bohr (default 2.0). */
    double marij_ovlp_max; /**< MARIJ maximum Gaussian overlap extent factor for pair binning (default 4.8). */
    double marij_mp_fac; /**< MARIJ multipole radius multiplier on inverse-exponent extent (default 1.45). */
    double marij_ws[5]; /**< MARIJ well-separatedness factors ws(l_k) for auxiliary angular momenta l = 0..4 (default {2.50, 3.10, 3.65, 4.20, 4.75}). */
    int cc_dlpno; /**< Coupled-cluster DLPNO flag: 0 canonical, 1 DLPNO (default 0). */
    int cc_pno_preset; /**< DLPNO-CC PNO preset: 0 normal, 1 loose, 2 tight, 3 verytight (default 0). */
    int cas_solver; /**< Active-space solver: 0 FCI, 1 DMRG, 2 SHCI (default 0). */
    int td_ris; /**< TDDFT-ris seminumerical RI screening flag: 0 off, 1 on (default 0). */
} gdft_job;

/** @brief Initialize a gdft_job with centralized power-of-2 and power-of-10 solver defaults.
 *  @param job Job configuration struct to initialize. */
void gdft_job_init(gdft_job *job);

/** @brief Reference-counted enter for single-threaded BLAS clamping across concurrent jobs.
 *  @param bl BLAS function table (no-op if NULL or without set_threads). */
void gdft_blas_clamp_enter(const gdft_blas *bl);

/** @brief Reference-counted leave restoring the saved BLAS thread count when the last job exits.
 *  @param bl BLAS function table (no-op if NULL or without set_threads). */
void gdft_blas_clamp_leave(const gdft_blas *bl);

/** @brief Reset runtime pinning and BLAS clamp state in a child process after fork(). */
void gdft_runtime_after_fork(void);

/** @brief Top-level calculation task selector passed to gdft_job_run. */
typedef enum { GDFT_SP = 0,
    GDFT_FORCE,
    GDFT_TDA,
    GDFT_RPA,
    GDFT_FREQ,
    GDFT_STAB,
    GDFT_STAB_OPT,
    GDFT_POLAR } gdft_work;

enum {
    GDFT_ST_GRID,
    GDFT_ST_SETUP,
    GDFT_ST_JK,
    GDFT_ST_XC,
    GDFT_ST_LINALG,
    GDFT_ST_GRAD1,
    GDFT_ST_GRAD2,
    GDFT_ST_GRADXC,
    GDFT_ST_TD,
    GDFT_ST_COUNT
};

/** excited states computed when the job names no number */
#define GDFT_NSTATES 3
/** orbital pairs listed per excited state: those with |coefficient| above GDFT_EXC_CUT */
#define GDFT_NCONT 50
/** @brief Minimum orbital-pair amplitude printed per excited state. */
#define GDFT_EXC_CUT 0.1

/** one orbital pair of an excited state; coefficients are normalized so that sum(X^2) - sum(Y^2) = 1/2 */
typedef struct {
    int32_t occ, virt; /* 0-based molecular orbitals */
    double coeff;
} gdft_excont;

/** one excited state; moments are zero for triplets */
typedef struct {
    double ha; /* excitation energy */
    int mult; /* 1 or 3 */
    double dip[3]; /* <0|r|n>, length gauge (atomic units) */
    double vel[3]; /* <0|nabla|n>, velocity gauge */
    double mag[3]; /* <0|r x nabla|n>, about the center of nuclear charge */
    double quad[6]; /* <0|r_a nabla_b + r_b nabla_a|n>: xx, yy, zz, xy, xz, yz */
    /* rotatory strengths in 1e-40 erg esu cm / gauss; each entry is three times one Cartesian term, so that the
     * strength is their mean */
    double rot_len[3], rot_vel[3];
    double em_angle; /* degrees between the velocity and magnetic moments; 90 when either vanishes */
    char sym[8]; /* irrep of the abelian point group, or "?Sym" */
    double osc, oscv; /* oscillator strength, length and velocity gauge */
    int ncont;
    gdft_excont cont[GDFT_NCONT];
} gdft_state;

/** gdft_opt_run thresholds on the largest and root mean square Cartesian force and displacement (atomic units) */
#define GDFT_OPT_FMAX 4.5e-4
/** @brief Standard RMS force convergence threshold in Hartree/bohr. */
#define GDFT_OPT_FRMS 3.0e-4
/** @brief Standard maximum displacement convergence threshold in bohr. */
#define GDFT_OPT_DMAX 1.8e-3
/** @brief Standard RMS displacement convergence threshold in bohr. */
#define GDFT_OPT_DRMS 1.2e-3

/** Initialization mode for `gdft_scf_state` passed into `gdft_job_run` / `gdft_scf_run`. */
typedef enum {
    GDFT_SCF_INIT_NONE = 0,
    GDFT_SCF_INIT_DENSITY = 1,
    GDFT_SCF_INIT_WFN = 2
} gdft_scf_init_mode;

/** Carried SCF density or converged wavefunction state; zero-initialize and free dm when owned. */
typedef struct {
    gdft_scf_init_mode mode;
    double *dm;
    int64_t size;
    const double *mo_coeff;
    const double *mo_energy;
    double e_tot;
    double s2;
    int grid_lvl;
} gdft_scf_state;

/** moments of ranks one to four in Gaussian's order */
#define GDFT_NMOM 34

/** properties of the ground state; the caller gives the buffers */
typedef struct {
    double *eps; /* orbital energies (cap,); alpha ones of an unrestricted job */
    int *irr; /* irrep of every orbital (cap,), -1 without one */
    double *cond; /* Mulliken overlap populations condensed to atoms (natm, natm) */
    int cap, nmo, nocc;
    int *guess; /* optional (cap,): irrep of every orbital of the initial guess, filled when nirr is set */
    int nirr; /* irreps of the abelian group; 0 without orbital symmetries */
    char irr_name[8][4];
    unsigned char prod[8][8]; /* irrep of the product of two irreps */
    /* unrestricted jobs need the next four; nocc counts the alpha electrons and nbeta equals it otherwise */
    double *eps_b; /* (cap,) */
    int *irr_b; /* (cap,) */
    int *guess_b; /* optional (cap,) */
    double *spin; /* alpha less beta overlap populations condensed to atoms (natm, natm) */
    double *mopop; /* optional (nspin*nmo, natm) fractional per-MO atom weights, NULL skips; caller buffer */
    int nbeta, nspin;
    double sym_ke[8]; /* kinetic energy of the occupied orbitals of every irrep */
    double ke, en; /* kinetic and electron-nuclear energy */
    double r2; /* electronic spatial extent */
    double mom[GDFT_NMOM]; /* nuclear minus electronic moments about the coordinate origin, atomic units */
} gdft_prop;

/* magnetic, chiroptical, and NBO property bitmask and output buffers */
enum {
    GDFT_PROP_NMR = 1,
    GDFT_PROP_EPR = 2,
    GDFT_PROP_VCD = 4,
    GDFT_PROP_ROA = 8,
    GDFT_PROP_NBO = 16,
    GDFT_PROP_CHELPG = 32,
    GDFT_PROP_MK = 64,
    GDFT_PROP_HIRSH = 128,
    GDFT_PROP_CM5 = 256,
    GDFT_PROP_AIM = 512,
    GDFT_PROP_DIEL = 1024,
    GDFT_PROP_BOYS = 2048
};
/** @brief Molecular geometry, charge, multiplicity, basis, and environment specification. */
typedef struct {
    double nmr_iso[512]; /* GIAO isotropic shielding (ppm) per atom */
    double nmr_aniso[512]; /* shielding anisotropy (ppm) per atom */
    double epr_aiso[512]; /* Fermi contact A_iso (MHz) per atom */
    double epr_dg[3]; /* principal g-tensor shifts (ppm) */
    double vcd_r[1536]; /* VCD rotational strengths (1e-44 esu^2 cm^2) per mode */
    double roa_cid[1536]; /* ROA Delta_z intensity per mode */
    double nbo_chg[512]; /* NAO/NBO atomic charges */
    double pop_chg[512]; /* ChelpG, MK, Hirshfeld, CM5, or AIM atomic charges */
    int nbo_nbond; /* number of 2-center Lewis bonds found */
    int nbo_b_atm[1024]; /* (nbo_nbond, 2) bonded atom pairs */
    double nbo_b_occ[512]; /* bond occupancies */
    double nbo_e2_max; /* largest E(2) donor-acceptor interaction (kcal/mol) */
    double diel_eps_inf; /* Shimazaki RPA isotropic static dielectric constant eps_inf (q = 0.001 bohr^-1) */
    double diel_eps_sos; /* exact q -> 0 dipole SOS static dielectric constant */
    double diel_volume; /* isodensity molecular volume in bohr^3 (rho > 1e-3) */
    double diel_eps_atm[512]; /* atom-decomposed local dielectric constants */
    double boys_spread; /* Foster-Boys localization functional L = sum_i |<i|r|i>|^2 */
    int boys_nocc; /* number of localized occupied orbitals */
    int boys_iters; /* Jacobi sweeps performed by Foster-Boys localization */
    int boys_ncent[512]; /* assigned atomic center count per LMO */
    int boys_cent[1024]; /* (boys_nocc, 2) primary bonded atom centers per LMO */
} gdft_spec;

/** analytic second derivatives of GDFT_FREQ in atomic units, in caller buffers */
typedef struct {
    double *hess; /* (3 natm, 3 natm) */
    double *dipd; /* dipole derivatives (3 natm, 3): coordinate, then dipole component */
    double *polard; /* optional (3 natm, 9) polarizability derivatives, or NULL */
    double polar[9];
} gdft_freq;

/** @brief Top-level output container for single-point, gradient, Hessian, and property runs. */
typedef struct {
    double energy, e_corr;
    double s2, s2a; /* <S**2> of an unrestricted determinant, and with the first contaminant annihilated */
    double grad_max;
    double stab_eig; /* lowest orbital stability Hessian eigenvalue when GDFT_STAB* ran */
    int stab_unstable; /* 1 if an instability was found, 2 if RHF->UHF */
    double energy_root; /* total energy of job->root; energy stays the ground state */
    double *grad; /* optional caller buffer (natm, 3), filled by GDFT_FORCE and gdft_opt_run */
    double *nac_vec; /* optional caller buffer (natm, 3), filled by gdft_nac_run */
    gdft_prop *prop; /* optional ground-state properties */
    gdft_freq *freq;
    gdft_spec *spec;
    double *chg_grad; /* optional (3 * nchg) gradient on external point charges */ /* required by GDFT_FREQ, which also fills grad */
    gdft_state *states; /* optional caller buffer of state_cap excited states, ordered by energy */
    int state_cap;
    int n_ex; /* states written */
    int has_osc; /* transition moments and strengths are filled (cint table has r) */
    int td_unconv; /* excited roots left above the residual limit */
    int iters; /* SCF iterations, summed over steps by gdft_opt_run */
    int scf_unconv; /* SCF runs that stopped at the iteration limit, summed by gdft_opt_run */
    int64_t nmo; /* orbitals left after the removal of linear dependencies */
    double s_kept, s_dropped; /* smallest overlap eigenvalue kept, largest dropped or -1 */
    double scf_rmsd; /* RMS change of the density in the last diagonalization */
    double scf_etol; /* energy change the SCF converged to */
    int steps, converged; /* gdft_opt_run */
    int ck_fail; /* checkpoint writes that failed */
    double gradchk_err; /* max |fitted - exact| when job->gradchk is set */
    double smd_cds; /* SMD cavity-dispersion-solvent-structure energy in Hartree */
    double e_disp; /* empirical dispersion energy in Hartree */
    double stage_ms[GDFT_ST_COUNT]; /* accumulated; zeroed by gdft_job_run and gdft_opt_run */
} gdft_res;

/* coordinates of the optimizer: lengths in bohr, angles in radians. A linear bend comes in two components, zero when
 * the three atoms are collinear. */
enum { GDFT_IC_BOND,
    GDFT_IC_ANGLE,
    GDFT_IC_LIN,
    GDFT_IC_TORS,
    GDFT_IC_CART };

/** @brief Internal coordinate record (bond, angle, or dihedral) used by geometry drivers. */
typedef struct {
    int kind;
    int at[4]; /* atoms; GDFT_IC_CART holds the atom and the axis */
} gdft_coord;

/** the quadratic model behind one step */
typedef struct {
    int nq, neig, nbx;
    const gdft_coord *crd;
    const double *q, *grad, *dq; /* (nq): values at the geometry evaluated, dE/dq and the step taken */
    const double *hess; /* (nq, nq) model Hessian after the update */
    const double *eig; /* (neig) eigenvalues of the Hessian within the non-redundant space, ascending */
    /* (nbx) per back-transformation iteration: RMS change of the Cartesians and RMS residual of the coordinates */
    const double *bx_cart, *bx_int;
    double lambda; /* rational-function shift; 0 when the plain gradient step was taken */
    double trust; /* radius the step was held to */
    double scale; /* factor applied to a step beyond the radius, 1 otherwise */
    double pred; /* predicted energy change of this step */
    double de, depred; /* energy change since the previous step and its prediction; zero on the first */
} gdft_opt_model;

/** one finished optimization step; the arrays are valid during the call */
typedef struct {
    int step, maxstep, iters, scf_unconv;
    double opt_conv; /* threshold scale of this run; 1 is standard */
    double energy; /* ground state */
    double energy_root; /* total energy of job->root, which is what is minimized */
    int n_ex, has_osc;
    const gdft_state *states; /* excited states of this geometry when job->root is set */
    double fmax, frms, dmax, drms;
    const double *xyz, *grad; /* (natm, 3): geometry evaluated and its gradient, null when the SCF did not converge */
    int converged;
    const gdft_opt_model *model; /* null when the SCF did not converge */
    const gdft_res *res; /* the result of this geometry */
} gdft_opt_step;

/** @brief Per-step geometry optimization progress callback. */
typedef void (*gdft_opt_trace)(void *ctx, const gdft_opt_step *step);

/** label of a stage_ms entry */
const char *gdft_stage_name(int stage);
/** the van der Waals radius in angstrom that scales the solvation sphere of an element up to Kr, else 0 */
double gdft_solv_radius(int z);
/* SCRF cavity radii models for gdft_solv_radius_model (route Radii=): UFF is the cavity default, Bondi (1964)
 * matches the SMD table of smd.c, SMD reuses gdft_smd_radius at H-bond acidity alpha. */
enum { GDFT_SOLV_RADII_UFF = 0,
    GDFT_SOLV_RADII_BONDI = 1,
    GDFT_SOLV_RADII_SMD = 2 };
/** Reaction-field prefactor f(eps): (eps - 1)/eps for the conductor (CPCM/COSMO), (eps - 1)/(eps + 1) for
 * IEFPCM, the Onsager 2(eps-1)/(2eps+1) and COSMO-RS (eps-1)/(eps+0.5) forms for scrf_mode 4/5; the caller
 * rejects eps below vacuum. cpcm selects the conductor branch for scrf_mode 0. */
double gdft_solv_feps(double eps, int cpcm, int scrf_mode);
/** Unscaled cavity radius in angstrom for element z: UFF by default, Bondi, or the SMD Coulomb radius at
 * H-bond acidity alpha; unknown elements return 0.0 and unknown models fall back to UFF. The caller applies
 * the Alpha/OFac scale. */
double gdft_solv_radius_model(int model, int z, double alpha);
/** SCRF external-iteration stop (route MaxExtIt/MxIter caps, QConv/PDens thresholds): done once the cycle cap
 * is reached or both the charge residual dq and the polarization-density residual dp clear their thresholds.
 * Non-positive maxit/qconv/pdens fall back to built-in defaults. */
int gdft_solv_extit_done(int cycle, int maxit, double dq, double qconv, double dp, double pdens);
/** Single point, forces or excited states; returns 0 on success. */
int gdft_job_run(const gdft_job *job, gdft_work work, gdft_scf_state *state, gdft_res *res);
/** Numerical electric-field static polarizabilities by central finite differences of the dipole moment. */
int gdft_field_fd_run(const gdft_job *job, double field, double *alpha);
/** Semi-diagonal VPT2 anharmonic frequencies and ZPE from finite differences of analytical gradients along normal
 * modes. */
int gdft_vpt2_run(const gdft_job *job, const double *hess, const double *modes, const double *wnum, int nmode,
    const double *masses, double *anharm_wnum, double *anharm_zpe);
/** @brief Compute deperturbed (GVPT2/HDCPT2-style) VPT2 anharmonic fundamentals and ZPE from cubic and diagonal quartic force constants; returns 0 on success, -1 on an invalid RedDim subset. */
int gdft_vpt2_finalize(const gdft_job *job, int nmode, const double *wnum, const double *f3, const double *f4,
    double *anharm_wnum, double *anharm_zpe);
/** Franck-Condon/Herzberg-Teller vibronic spectrum from ground- and excited-state geometries, modes and the
 * adiabatic gap; fills Huang-Rhys factors and per-mode band positions and intensities. Returns 0 on success. */
int gdft_fcht_run(const gdft_blas *bl, int natm, int nmode, const double *masses, const double *xyz_gs,
    const double *xyz_ex, const double *modes_gs, const double *modes_ex, const double *wnum_ex,
    double de_00, int mode_kind, double *hr_fac, double *band_wnum, double *band_int);
/** Nonadiabatic coupling vector between excited states i and j and their energy gap; returns 0 on success. */
int gdft_nac_run(const gdft_job *job, int state_i, int state_j, double *nac_vec, double *de_ij);
/** Composite thermochemistry protocols (G3, G4, CBS-QB3, W1U); returns 0 on success. */
int gdft_comp_run(const gdft_job *job, int kind, gdft_res *res);
/** The coordinates gdft_opt_run starts from (those of job->ck when restarting) and their values at the starting
 * geometry. Returns their number, filling crd and q only when it fits cap, or -1. */
int gdft_opt_coords(const gdft_job *job, int cap, gdft_coord *crd, double *q);
/** BFGS minimization from job->xyz; the final structure goes to xyz_out (bohr). */
int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res);
/** @brief One point along an intrinsic reaction coordinate (IRC) path. */
typedef struct {
    int point, dir, path; /* dir: +1 forward, -1 reverse */
    double energy, rxcoord, grad_max;
    const double *xyz;
} gdft_irc_pt;
/** @brief Per-point IRC progress callback. */
typedef void (*gdft_irc_trace)(void *ctx, const gdft_irc_pt *pt);
/** Mass-weighted IRC path following from a transition state (dir: 1 forward, -1 reverse, 0 both). */
int gdft_irc_run(const gdft_job *job, int dir, int maxpoints, double stepsize, gdft_irc_trace trace, void *ctx,
    double *xyz_out, gdft_res *res);
/* Multi-scale 2-layer or 3-layer ONIOM specification and driver. */
/** @brief ONIOM multi-layer partitioning and sub-job specification. */
typedef struct {
    int nlayers; /* 2 or 3 */
    int embed; /* 1 for electrostatic embedding of Low-layer charges into High layer */
    const gdft_func *funcs[3];
    const char *bases[3];
    const gdft_elem *elems[3];
    int nelems[3];
    int nddo[3];
    const int *layer; /* (natm) 0=High, 1=Medium, 2=Low */
    const int *link_host; /* (natm) 0-based host atom index for link cap, or -1 */
    const int *link_z; /* (natm) atomic number of link cap (default 1 = H) */
    const double *link_scale; /* (natm) link bond scale factor g (default 0.723886) */
} gdft_oniom_spec;

/* Ab initio molecular dynamics (BOMD / ADMP) trajectory point and driver. */
/** @brief One step of an ab initio molecular dynamics trajectory. */
typedef struct {
    int step;
    double time_fs;
    double e_pot, e_kin, e_tot, temp_k, e_fict;
} gdft_md_pt;
/** @brief Per-step molecular dynamics progress callback. */
typedef void (*gdft_md_trace)(void *ctx, const gdft_md_pt *pt);

/** Periodic boundary conditions (Gamma and Monkhorst-Pack k-point) SCF and force driver. */
int gdft_pbc_run(const gdft_job *job, gdft_work work, gdft_res *res);

/** Ab initio molecular dynamics trajectory (BOMD, or ADMP when admp is set, NVT when nvt is set); returns 0 on
 * success. */
int gdft_md_run(const gdft_job *job, int admp, int nvt, int maxpoints, double stepsize_fs, double temp_k,
    const double *vel_in, gdft_md_trace trace, void *ctx, double *xyz_out, gdft_res *res);

/** Multi-trajectory BOMD/ADMP sampling: NTraj independent gdft_md_run trajectories with per-trajectory initial
 * velocities (see gdft_md_sample in md.c); xyz_out, when given, holds (ntraj, dof) rows. */
int gdft_md_sample(const gdft_job *job, int admp, int nvt, int maxpoints, double stepsize_fs, double temp_k,
    const double *vel_in, gdft_md_trace trace, void *ctx, double *xyz_out, gdft_res *res);

/** Multi-scale 2-layer or 3-layer ONIOM single point (opt runs the layered optimization); returns 0 on success. */
int gdft_oniom_run(const gdft_job *job, const gdft_oniom_spec *spec, gdft_work work, int opt, double *xyz_out, gdft_res *res);

/** Run rigid or relaxed PES scan along internal coordinate(s); writes coords_out and e_out (len >= nsteps + 1).
 * Returns 0 on success. */
int gdft_scan_run(const gdft_job *job, double *coords_out, double *e_out, double *xyz_out, gdft_res *res);

/* Shimazaki self-consistent dielectric-dependent hybrid (DDH) SCF options and results */
/** @brief Options for range-separated dielectric-dependent hybrid (DDH) tuning. */
typedef struct {
    int kind; /* gdft_ddh_kind (GDFT_DDH_SVWN .. GDFT_DDH_DDFT_VWN) */
    int sc_eps; /* 1: self-consistent eps_inf outer loop, 0: fixed eps_init */
    int max_outer; /* max outer dielectric iterations (<= 0 uses 12) */
    double eps_init; /* initial static dielectric constant (<= 1 uses 2.0) */
    double eps_tol; /* convergence threshold on |eps_new - eps_old| (<= 0 uses 1e-3) */
    double b_bechstedt; /* Bechstedt screening constant (<= 0 uses method default) */
} gdft_ddh_opt;

/** @brief Output summary from dielectric-dependent hybrid (DDH) tuning. */
typedef struct {
    double eps_inf, eps_sos, volume, omega;
    double hyb_x, hyb_lr;
    double w_slater, w_b88, w_vwn, w_lyp;
    int outer_iters, converged;
    double eps_atm[512];
} gdft_ddh_res;

/** Run a dielectric-dependent hybrid (DDH) self-consistent calculation with options `opt`, writing `dres` and `res`; returns 0 on success. */
int gdft_ddh_run(const gdft_job *job, const gdft_ddh_opt *opt, gdft_ddh_res *dres, gdft_res *res);


/** @brief Built-in exchange-correlation functional and correlation method identifiers. */
typedef enum {
    GDFT_FUNC_HF = 0,
    GDFT_FUNC_SVWN5,
    GDFT_FUNC_PBE,
    GDFT_FUNC_BLYP,
    GDFT_FUNC_BP86,
    GDFT_FUNC_OLYP,
    GDFT_FUNC_PW91,
    GDFT_FUNC_B3LYP,
    GDFT_FUNC_PBE0,
    GDFT_FUNC_B3PW91,
    GDFT_FUNC_B3P86,
    GDFT_FUNC_O3LYP,
    GDFT_FUNC_BHANDHLYP,
    GDFT_FUNC_CAM_B3LYP,
    GDFT_FUNC_WB97XD,
    GDFT_FUNC_B2PLYP,
    GDFT_FUNC_B2PLYPD3,
    GDFT_FUNC_MP2,
    GDFT_FUNC_CCSD,
    GDFT_FUNC_CCSDT,
    GDFT_FUNC_CASSCF,
    GDFT_FUNC_MRCI,
    GDFT_FUNC_MP3,
    GDFT_FUNC_MP4,
    GDFT_FUNC_MP4SDQ,
    GDFT_FUNC_CISD,
    GDFT_FUNC_QCISD,
    GDFT_FUNC_QCISDT,
    GDFT_FUNC_EOMCCSD,
    GDFT_FUNC_SACCI,
    GDFT_FUNC_G3,
    GDFT_FUNC_G4,
    GDFT_FUNC_CBSQB3,
    GDFT_FUNC_W1U,
    GDFT_FUNC_TPSS,
    GDFT_FUNC_SCAN,
    GDFT_FUNC_M06L,
    GDFT_FUNC_TPSSH,
    GDFT_FUNC_M06,
    GDFT_FUNC_M062X,
    GDFT_FUNC_LC_WPBE,
    GDFT_FUNC_LC_WHPBE,
    GDFT_FUNC_LC_BLYP,
    GDFT_FUNC_HSE06,
    GDFT_FUNC_B97D,
    GDFT_FUNC_B97D3,
    GDFT_FUNC_MPW1PW91,
    GDFT_FUNC_MPW1PBE,
    GDFT_FUNC_MPW1LYP,
    GDFT_FUNC_MPW1K,
    GDFT_FUNC_R2SCAN,
    GDFT_FUNC_BMK,
    GDFT_FUNC_MN15,
    GDFT_FUNC_MN15L,
    GDFT_FUNC_M11,
    GDFT_FUNC_M11L,
    GDFT_FUNC_M06HF,
    GDFT_FUNC_M05,
    GDFT_FUNC_M052X,
    GDFT_FUNC_WB97X,
    GDFT_FUNC_WB97,
    GDFT_FUNC_X3LYP,
    GDFT_FUNC_SOGGA11,
    GDFT_FUNC_SOGGA11X,
    GDFT_FUNC_PBE0DH,
    GDFT_FUNC_MPW2PLYP,
    GDFT_FUNC_PM7,
    GDFT_FUNC_PM6,
    GDFT_FUNC_AM1,
    GDFT_FUNC_MNDO,
    GDFT_FUNC_PM3,
    GDFT_FUNC_ZINDO,
    GDFT_FUNC_INDO,
    GDFT_FUNC_CNDO,
    GDFT_FUNC_DFTB,
    GDFT_FUNC_DD_SVWN,
    GDFT_FUNC_DD_BLYP,
    GDFT_FUNC_DS_SVWN,
    GDFT_FUNC_DS_EX_VWN,
    GDFT_FUNC_DS_EX_LYP,
    GDFT_FUNC_DDFT_VWN,
    GDFT_FUNC_FUNC_COUNT
} gdft_func_id;

/** @brief Opaque libxc functional handle owning spin-restricted, spin-polarized, and response evaluators. */
typedef struct gdft_func_handle gdft_func_handle;

/** @brief Open a libxc functional handle for functional identifier `id`; returns NULL on failure. */
gdft_func_handle *gdft_func_open(gdft_func_id id);

/** @brief Open a libxc functional handle by case-insensitive name `name`; returns NULL if unknown. */
gdft_func_handle *gdft_func_open_name(const char *name);

/** @brief Release all libxc resources owned by functional handle `f`. */
void gdft_func_close(gdft_func_handle *f);

/** @brief Return the restricted (`unres == 0`) or unrestricted (`unres != 0`) `gdft_func` table from handle `f`. */
const gdft_func *gdft_func_get(const gdft_func_handle *f, int unres);

/** @brief Resolve a case-insensitive functional name `name` into `out`; returns 1 if recognized, else 0. */
int gdft_func_resolve(const char *name, gdft_func_id *out);

/** @brief Return 1 if `name` is a supported exchange-correlation functional alias, else 0. */
int gdft_func_exists(const char *name);

/** @brief Map a case-insensitive basis set name `name` to its canonical library key, or NULL if unknown. */
const char *gdft_basis_key(const char *name);

/** @brief Return 1 if `name` is a recognized built-in basis set name, else 0. */
int gdft_basis_exists(const char *name);

/** @brief Override the directory searched for `.gbs` and `.ecp` basis files; pass NULL or empty string to reset. */
void gdft_basis_set_dir(const char *dir);

/** @brief Return the number of noble-gas frozen core orbitals for atomic number `z`. */
int gdft_core_orbs(int z);

/** @brief Load auxiliary density-fitting basis set `name` into `elems` and `nelem`; returns 0 on success. */
int gdft_aux_load(const char *name, const gdft_elem **elems, int *nelem, char *err, size_t cap);

/** @brief Return the default compiled BLAS/LAPACK dispatch table for CPU linear algebra. */
const gdft_blas *gdft_default_blas(void);

#ifdef __cplusplus
}
#endif
