/* Kernels of src/nddo.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute the PM7 D3-style pairwise dispersion energy and Cartesian gradient.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] constants Pointer to `DispersionConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[out] gradient Dispersion nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return Dispersion energy in Hartree.
 */
double gdft_disp(const void *atoms, const void *csts, const double *xyz, double *grad);
/**
 * @brief Compute the PM7 hydrogen-bond correction energy and numerical Cartesian gradient.
 * @param[in] sites Pointer to the `Sites` hydrogen-bonding site descriptor.
 * @param[in] constants Pointer to `BondConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[out] gradient Hydrogen-bond nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return Hydrogen-bond correction energy in Hartree.
 */
double gdft_hbonds(const void *sites, const void *csts, const double *xyz, double *grad);
/**
 * @brief Compute NDDO two-center one-electron core matrix, two-electron repulsion blocks, and monopoles.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] settings Pointer to `PairSettings` integral parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] core_mat One-electron core Hamiltonian matrix in Hartree, shape `(norb, norb)`.
 * @param[out] repulsion Packed two-center two-electron repulsion integrals.
 * @param[out] monopoles Pairwise core-core monopole values, shape `(natom, natom)`.
 */
void gdft_pair_ints(const void *atoms, const void *cfg, const double *xyz, int nthreads, double *core_mat, double *rep, double *monops);
/**
 * @brief Build the NDDO two-electron Fock contribution (Coulomb and exchange) from packed repulsion integrals.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] total Total AO density matrices, shape `(sets, norb, norb)`.
 * @param[in] spin Spin-resolved AO density matrices (or same as `total` for restricted).
 * @param[in] repulsion Packed two-center two-electron repulsion integrals from `gdft_pair_ints`.
 * @param[in] sets Number of density/Fock matrix sets.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Two-electron Fock matrices in Hartree, shape `(sets, norb, norb)`.
 */
void gdft_coul_ex(const void *atoms, const double *total, const double *spin, const double *rep, int64_t sets, int nthreads, double *output);
/**
 * @brief Evaluate the PM7 pairwise core-core repulsion energy.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] constants Pointer to `CoreConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] monopoles Pairwise monopole integrals from `gdft_pair_ints`, shape `(natom, natom)`.
 * @return Total core-core repulsion energy in Hartree.
 */
double gdft_core_rep(const void *atoms, const void *csts, const double *xyz, const double *monops);
/**
 * @brief Compute the NDDO electronic + core-repulsion nuclear gradient.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] settings Pointer to `PairSettings` integral parameters.
 * @param[in] constants Pointer to `CoreConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] total Total AO density matrix, shape `(norb, norb)`.
 * @param[in] spin Spin-resolved AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] spins Number of spin channels (1 or 2).
 * @param[in] spin_wt Exchange spin-channel weight factor.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] gradient Nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 */
void gdft_pair_grad(const void *atoms, const void *cfg, const void *csts, const double *xyz, const double *total, const double *spin, int64_t spins, double spin_wt, int nthreads, double *grad);
/**
 * @brief Run a full PM7 semiempirical SCF single-point calculation (and optional gradient).
 *
 * Builds geometry integrals, runs SCF with DIIS and stability checks, and writes energy, densities, MO coefficients, orbital energies, Fock matrices, dipole, and gradient.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] restart Optional initial AO density matrices for restart, shape `(spins, norb, norb)`, or `NULL`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] summary Scalar summary array (energy in Hartree at index 0, etc.).
 * @param[out] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[out] coefficients Converged MO coefficients, shape `(spins, norb, norb)`.
 * @param[out] mo_eps MO eigenvalues in Hartree, shape `(spins, norb)`.
 * @param[out] fock Converged AO Fock matrices, shape `(spins, norb, norb)`.
 * @param[out] dip Molecular dipole moment in atomic units, length 3.
 * @param[out] grad Optional nuclear gradient in Hartree/bohr, shape `(natom, 3)`, or `NULL`.
 * @param[out] converged Convergence flag (`1` if converged, `0` otherwise).
 * @param[out] iterations Number of SCF iterations performed.
 */
void gdft_pm7_run(const void *model, const double *xyz, const double *restart, int nthreads, double *summary, double *dens, double *coeffs, double *mo_eps, double *fock, double *dip, double *grad, int64_t *converged, int64_t *iters);
/**
 * @brief Compute the PM7 semi-numerical Cartesian nuclear Hessian.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] hessian Symmetrized Cartesian Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)`.
 */
void gdft_pm7_hess(const void *model, const double *xyz, const double *dens, int nthreads, double *hess);
/**
 * @brief Perform a PM7 wavefunction stability-check orbital rotation along the lowest Hessian mode.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] coefficients Current MO coefficients, shape `(spins, norb, norb)`.
 * @param[in] mo_eps Current MO eigenvalues in Hartree, shape `(spins, norb)`.
 * @param[in] angle Orbital rotation angle in radians.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rotated Rotated MO coefficients, shape `(spins, norb, norb)`.
 * @return Lowest stability Hessian eigenvalue (curvature) in Hartree.
 */
double gdft_pm7_lrot(const void *model, const double *xyz, const double *coeffs, const double *mo_eps, double angle, int nthreads, double *rot);
/**
 * @brief Assemble the PM7 Fock matrix from core, repulsion, and density matrices.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] matrix One-electron core Hamiltonian matrix, shape `(norb, norb)`.
 * @param[in] repulsion Packed two-center repulsion integrals.
 * @param[in] densities AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] fock Assembled AO Fock matrices in Hartree, shape `(spins, norb, norb)`.
 */
void gdft_pm7_fock(const void *model, const double *mat, const double *rep, const double *dens, int nthreads, double *fock);
/**
 * @brief Compute the total PM7 nuclear gradient for a given density matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] grad Total PM7 nuclear gradient in Hartree/bohr, shape `(natom, 3)`.
 */
void gdft_pm7_grad(const void *model, const double *xyz, const double *dens, int nthreads, double *grad);
/**
 * @brief Add PM7 one-center core energies @f$ U_{ss}, U_{pp}, U_{dd} @f$ to the diagonal of the core matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in,out] matrix Core Hamiltonian matrix updated in place, shape `(norb, norb)`.
 */
void gdft_pm7_1c(const void *model, double *mat);
/**
 * @brief Transform diatomic NDDO integrals from the local diatomic frame into the molecular Cartesian frame.
 * @param[in] displacement Internuclear displacement vector @f$ \mathbf{R}_B - \mathbf{R}_A @f$, length 3.
 * @param[in] distance Internuclear distance @f$ R_{AB} @f$ in bohr.
 * @param[in] width Orbital block width on the center.
 * @param[in] forms Orbital angular-momentum/form descriptors.
 * @param[out] out Local-to-molecular frame rotation matrix, shape `(width, width)`.
 */
void gdft_loc_frame(const double *disp, double dist, int64_t width, const double *forms, double *out);


/** @brief Default maximum GFN2-xTB SCC iterations. */
#define GDFT_XTB_DEF_MAXIT 128
/** @brief Default GFN2-xTB DIIS subspace depth. */
#define GDFT_XTB_DEF_DIIS_MAX 8
/** @brief Default GFN2-xTB BCSR block dimension. */
#define GDFT_XTB_DEF_BCSR_BLK 128
/** @brief Default GFN2-xTB Newton-Schulz inverse square root maximum iterations. */
#define GDFT_XTB_DEF_NS_MAXIT 64
/** @brief Default GFN2-xTB SP2 purification maximum iterations. */
#define GDFT_XTB_DEF_SP2_MAXIT 128
/** @brief Default GFN2-xTB SP2 iteration threshold for degenerate Fermi-level projection. */
#define GDFT_XTB_DEF_SP2_DEGEN_ITER 32
/** @brief Default GFN2-xTB Lanczos subspace size for spectral bound estimation. */
#define GDFT_XTB_DEF_LANCZOS_K 16
/** @brief Default GFN2-xTB maximum Fermi-Dirac chemical-potential bisection iterations. */
#define GDFT_XTB_DEF_FERMI_MAXIT 64
/** @brief Default GFN2-xTB Newton-Schulz inversion iterations per Fermi recursion step. */
#define GDFT_XTB_DEF_FERMI_NS_ITER 8
/** @brief Default GFN2-xTB maximum Fermi-Dirac recursive expansion depth. */
#define GDFT_XTB_DEF_FERMI_MAX_DEPTH 32
/** @brief Default GFN2-xTB minimum spatial hash-table capacity. */
#define GDFT_XTB_DEF_HASH_CAP 64
/** @brief Default GFN2-xTB SCC energy convergence threshold in Hartree. */
#define GDFT_XTB_DEF_ETOL 1e-11
/** @brief Default GFN2-xTB SCC shell-charge RMS convergence threshold. */
#define GDFT_XTB_DEF_QTOL 1e-10
/** @brief Default GFN2-xTB minimum squared internuclear distance cutoff in bohr^2. */
#define GDFT_XTB_DEF_R_TOL 1e-12
/** @brief Default GFN2-xTB DIIS diagonal regularization threshold. */
#define GDFT_XTB_DEF_DIIS_REG 1e-12
/** @brief Default GFN2-xTB BCSR block Frobenius pruning threshold. */
#define GDFT_XTB_DEF_BCSR_TAU 1e-11
/** @brief Default GFN2-xTB Newton-Schulz convergence tolerance. */
#define GDFT_XTB_DEF_NS_TOL 1e-10
/** @brief Default GFN2-xTB Newton-Schulz initial scaling numerator. */
#define GDFT_XTB_DEF_NS_DAMP 1.6
/** @brief Default GFN2-xTB SP2 idempotency convergence tolerance. */
#define GDFT_XTB_DEF_SP2_TOL 1e-9
/** @brief Default GFN2-xTB SP2 trace convergence tolerance per orbital. */
#define GDFT_XTB_DEF_SP2_TRACE_TOL 1e-12
/** @brief Default GFN2-xTB SP2 degenerate cycle trace-difference tolerance. */
#define GDFT_XTB_DEF_SP2_DEGEN_TOL 1e-11
/** @brief Default GFN2-xTB adaptive SP2 tolerance multiplier relative to charge RMS. */
#define GDFT_XTB_DEF_SP2_ADAPT_SCALE 1e-2
/** @brief Default GFN2-xTB adaptive SP2 tolerance upper cap. */
#define GDFT_XTB_DEF_SP2_ADAPT_CAP 1e-6
/** @brief Default GFN2-xTB Lanczos breakdown tolerance. */
#define GDFT_XTB_DEF_LANCZOS_TOL 1e-12
/** @brief Default GFN2-xTB Lanczos relative spectral padding fraction. */
#define GDFT_XTB_DEF_LANCZOS_PAD 1e-1
/** @brief Default GFN2-xTB Fermi-Dirac trace bisection tolerance. */
#define GDFT_XTB_DEF_FERMI_TOL 1e-10
/** @brief Default GFN2-xTB Fermi-Dirac half-width scaling cutoff. */
#define GDFT_XTB_DEF_FERMI_HW_CUT 0.25
/** @brief Default GFN2-xTB Gaussian overlap pair cutoff in bohr. */
#define GDFT_XTB_DEF_OVLP_CUT 64.0
/** @brief Default GFN2-xTB pairwise repulsion cutoff in bohr. */
#define GDFT_XTB_DEF_REP_CUT 64.0

/** @brief Configuration parameters for a GFN2-xTB single-point or gradient calculation. */
typedef struct {
    int charge;             /**< Total molecular charge in elementary charges. */
    int spin;               /**< Number of unpaired electrons (n_alpha - n_beta). */
    int max_iter;           /**< Maximum SCC iterations (0 uses GDFT_XTB_DEF_MAXIT). */
    int nthreads;           /**< Number of OpenMP worker threads (0 uses 1). */
    int diis_max;           /**< DIIS subspace depth (0 uses GDFT_XTB_DEF_DIIS_MAX). */
    int bcsr_blk;           /**< BCSR block dimension (0 uses GDFT_XTB_DEF_BCSR_BLK). */
    int ns_maxit;           /**< Maximum Newton-Schulz iterations (0 uses GDFT_XTB_DEF_NS_MAXIT). */
    int sp2_maxit;          /**< Maximum SP2 purification iterations (0 uses GDFT_XTB_DEF_SP2_MAXIT). */
    int sp2_degen_iter;     /**< SP2 iteration threshold for degenerate cycle projection (0 uses GDFT_XTB_DEF_SP2_DEGEN_ITER). */
    int lanczos_k;          /**< Lanczos steps for spectral bounds (0 uses GDFT_XTB_DEF_LANCZOS_K). */
    int fermi_maxit;        /**< Maximum Fermi-Dirac bisection iterations (0 uses GDFT_XTB_DEF_FERMI_MAXIT). */
    int fermi_ns_iter;      /**< Newton-Schulz inversion iterations per Fermi step (0 uses GDFT_XTB_DEF_FERMI_NS_ITER). */
    int fermi_max_depth;    /**< Maximum Fermi-Dirac recursive depth (0 uses GDFT_XTB_DEF_FERMI_MAX_DEPTH). */
    int hash_cap;           /**< Minimum spatial hash-table capacity (0 uses GDFT_XTB_DEF_HASH_CAP). */
    double etol;            /**< SCC energy convergence threshold in Hartree (0 uses GDFT_XTB_DEF_ETOL). */
    double qtol;            /**< SCC shell-charge RMS convergence threshold (0 uses GDFT_XTB_DEF_QTOL). */
    double temp_k;          /**< Electronic Fermi smearing temperature in Kelvin (0 disables smearing). */
    double r_tol;           /**< Minimum squared internuclear distance cutoff in bohr^2 (0 uses GDFT_XTB_DEF_R_TOL). */
    double diis_reg;        /**< DIIS diagonal regularization threshold (0 uses GDFT_XTB_DEF_DIIS_REG). */
    double bcsr_tau;        /**< BCSR block Frobenius pruning threshold (0 uses GDFT_XTB_DEF_BCSR_TAU). */
    double ns_tol;          /**< Newton-Schulz convergence tolerance (0 uses GDFT_XTB_DEF_NS_TOL). */
    double ns_damp;         /**< Newton-Schulz initial scaling numerator (0 uses GDFT_XTB_DEF_NS_DAMP). */
    double sp2_tol;         /**< SP2 idempotency convergence tolerance (0 uses GDFT_XTB_DEF_SP2_TOL). */
    double sp2_trace_tol;   /**< SP2 trace tolerance per orbital (0 uses GDFT_XTB_DEF_SP2_TRACE_TOL). */
    double sp2_degen_tol;   /**< SP2 degenerate cycle trace tolerance (0 uses GDFT_XTB_DEF_SP2_DEGEN_TOL). */
    double sp2_adapt_scale; /**< Adaptive SP2 tolerance multiplier on charge RMS (0 uses GDFT_XTB_DEF_SP2_ADAPT_SCALE). */
    double sp2_adapt_cap;   /**< Adaptive SP2 tolerance upper cap (0 uses GDFT_XTB_DEF_SP2_ADAPT_CAP). */
    double lanczos_tol;     /**< Lanczos breakdown tolerance (0 uses GDFT_XTB_DEF_LANCZOS_TOL). */
    double lanczos_pad;     /**< Lanczos relative spectral padding fraction (0 uses GDFT_XTB_DEF_LANCZOS_PAD). */
    double fermi_tol;       /**< Fermi-Dirac trace bisection tolerance (0 uses GDFT_XTB_DEF_FERMI_TOL). */
    double fermi_hw_cut;    /**< Fermi-Dirac half-width scaling cutoff (0 uses GDFT_XTB_DEF_FERMI_HW_CUT). */
    double ovlp_cut;        /**< Gaussian overlap pair cutoff in bohr (0 uses GDFT_XTB_DEF_OVLP_CUT). */
    double rep_cut;         /**< Pairwise nuclear repulsion cutoff in bohr (0 uses GDFT_XTB_DEF_REP_CUT). */
} gdft_xtb_cfg;

/**
 * @brief Initialize a @ref gdft_xtb_cfg structure with default GFN2-xTB algorithmic constants.
 * @param[out] cfg Configuration structure to populate.
 */
void gdft_xtb_cfg_init(gdft_xtb_cfg *cfg);

/** @brief Results of a GFN2-xTB single-point or gradient calculation. */
typedef struct {
    double e_tot;     /**< Total GFN2-xTB energy in Hartree. */
    double e_h0;      /**< Extended Huckel zero-order energy in Hartree. */
    double e_scc;     /**< Self-consistent electrostatic energy (2nd + 3rd order) in Hartree. */
    double e_rep;     /**< Pairwise nuclear repulsion energy in Hartree. */
    double e_disp;    /**< Coordination-dependent D4-style dispersion energy in Hartree. */
    double dipole[3]; /**< Molecular electric dipole moment in atomic units (e*bohr). */
    int iters;        /**< Number of SCC iterations performed. */
    int converged;    /**< 1 if SCC converged within tolerances, 0 otherwise. */
    int nao;          /**< Total number of valence atomic orbitals. */
} gdft_xtb_res;

/**
 * @brief Evaluate GFN2-xTB energy, Mulliken charges, dipole, and optional analytic nuclear gradient.
 *
 * Uses a minimal valence STO-nG Gaussian basis, coordination-number-dependent extended Huckel
 * Hamiltonian, shell-resolved 2nd-order and atomic 3rd-order SCC electrostatics with DIIS/Broyden
 * acceleration, pairwise nuclear repulsion, and D4-style coordination-dependent dispersion.
 * All hot-path scratch buffers are allocated from the per-thread arena.
 *
 * @param[in]  bl      BLAS/LAPACK dispatch table (must provide dgemm and dsyevd).
 * @param[in]  natm    Number of atoms.
 * @param[in]  z       Atomic numbers, length @p natm (supported: 1..36).
 * @param[in]  xyz     Nuclear coordinates in bohr, shape `(natm, 3)` row-major.
 * @param[in]  cfg     Optional calculation configuration (NULL uses defaults).
 * @param[out] res     Output energy components, dipole, and convergence metadata.
 * @param[out] charges Optional output Mulliken atomic partial charges, length @p natm (may be NULL).
 * @param[out] grad    Optional output analytic nuclear gradient in Hartree/bohr, shape `(natm, 3)` (may be NULL).
 * @return 0 on success, negative error code on invalid input or non-convergence.
 */
int gdft_xtb_run(const gdft_blas *bl, int natm, const int *z, const double *xyz,
    const gdft_xtb_cfg *cfg, gdft_xtb_res *res, double *charges, double *grad);

#ifdef __cplusplus
}
#endif
