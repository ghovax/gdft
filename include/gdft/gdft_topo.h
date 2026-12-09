/**
 * @file gdft_topo.h
 * @brief Native C11 real-space electron-density topology: QTAIM (Bader), ELF, and NCI.
 */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief QTAIM critical point classification by Hessian (rank, signature). */
typedef enum {
    GDFT_CP_NCP = 0, /**< Nuclear critical point (3, -3): local density maximum. */
    GDFT_CP_BCP = 1, /**< Bond critical point (3, -1): saddle point along a bond path. */
    GDFT_CP_RCP = 2, /**< Ring critical point (3, +1): saddle point at a ring center. */
    GDFT_CP_CCP = 3  /**< Cage critical point (3, +3): local density minimum inside a cage. */
} gdft_cp_kind;

/**
 * @brief Configurable tolerances and numerical limits for real-space topology kernels.
 *
 * Initialize with gdft_topo_cfg_init() before overriding fields. All lengths are in bohr
 * and densities/gradients in atomic units.
 */
typedef struct {
    double cp_grad_tol;        /**< Newton-Raphson gradient norm tolerance in a.u. (default 1e-10). */
    int cp_max_iter;           /**< Maximum Newton-Raphson iterations per seed (default 64). */
    double cp_step_max;        /**< Trust-region maximum Newton step length in bohr (default 0.25). */
    double cp_dedup_bohr;      /**< Euclidean deduplication radius in bohr (default 1e-3). */
    double ascent_step;        /**< RK4 steepest-ascent step size in bohr (default 0.0625). */
    int ascent_max_steps;      /**< Maximum RK4 steepest-ascent steps per trajectory (default 256). */
    double elf_rho_cut;        /**< Minimum density cutoff in a.u. for ELF evaluation (default 1e-12). */
    double nci_rho_cut;        /**< Minimum density cutoff in a.u. for NCI evaluation (default 1e-8). */
    double seed_bond_max;      /**< Maximum interatomic distance in bohr for CP seeding (default 8.0). */
    double basin_capture_bohr; /**< Nuclear attractor capture radius in bohr (default 0.25). */
    int grid_lvl;              /**< Becke quadrature grid level for Bader integration (0=default, 3=ultrafine, 4=superfine). */
} gdft_topo_cfg;

/**
 * @brief Critical point record populated by gdft_topo_cp_find().
 *
 * All coordinates are in bohr and density/energy quantities in atomic units.
 */
typedef struct {
    double xyz[3];      /**< Critical point coordinates in bohr. */
    double rho;         /**< Total electron density rho(r) in a.u. */
    double lap;         /**< Laplacian of electron density nabla^2 rho(r) in a.u. */
    double eig[3];      /**< Sorted Hessian eigenvalues (lambda_1 <= lambda_2 <= lambda_3) in a.u. */
    double ellipticity; /**< Bond ellipticity (lambda_1 / lambda_2 - 1), or 0 for non-BCPs. */
    double g_kin;       /**< Positive-definite kinetic energy density G(r) in Hartree / bohr^3. */
    double v_pot;       /**< Local virial potential energy density V(r) = 0.25 lap - 2 G in Hartree / bohr^3. */
    double h_tot;       /**< Total local energy density H(r) = G(r) + V(r) in Hartree / bohr^3. */
    int rank;           /**< Number of nonzero Hessian eigenvalues. */
    int sig;            /**< Hessian signature (sum of eigenvalue signs: -3, -1, +1, or +3). */
    int kind;           /**< Critical point classification (gdft_cp_kind). */
    int atom_a;         /**< Primary atom index (0-based), or first bonded atom for BCPs. */
    int atom_b;         /**< Second bonded atom index (0-based) for BCPs, or -1 otherwise. */
} gdft_topo_cp;

/**
 * @brief Initialize a topology configuration struct with standard default tolerances.
 *
 * @param[out] cfg Configuration struct to initialize; ignored if NULL.
 */
void gdft_topo_cfg_init(gdft_topo_cfg *cfg);

/**
 * @brief Evaluate real-space electron density, gradient, Hessian, Laplacian, kinetic, and local energy densities.
 *
 * Supports both spin-restricted (@p nspin = 1) and spin-unrestricted (@p nspin = 2) AO density matrices,
 * and both spherical and Cartesian GTO basis sets. Any output pointer may be NULL if not needed.
 *
 * @param[in]  job   Initialized molecular job descriptor providing geometry, basis, BLAS, and thread count.
 * @param[in]  cfg   Topology configuration, or NULL to use gdft_topo_cfg_init() defaults.
 * @param[in]  nspin Number of spin density matrices (1 for restricted, 2 for unrestricted).
 * @param[in]  dm    AO density matrix buffer, shape `(nspin, nao, nao)` row-major.
 * @param[in]  npt   Number of evaluation points.
 * @param[in]  pts   Cartesian coordinates in bohr, shape `(npt, 3)` row-major.
 * @param[out] rho   Total electron density, length `npt`, or NULL.
 * @param[out] grad  Total density gradient, shape `(npt, 3)`, or NULL.
 * @param[out] hess  Total density Hessian, shape `(npt, 3, 3)` row-major, or NULL.
 * @param[out] lap   Total density Laplacian, length `npt`, or NULL.
 * @param[out] tau   Positive-definite kinetic energy density, length `npt`, or NULL.
 * @param[out] g_kin Local kinetic energy density G(r) = tau(r), length `npt`, or NULL.
 * @param[out] v_pot Local potential energy density V(r) = 0.25 lap - 2 G, length `npt`, or NULL.
 * @param[out] h_tot Total local energy density H(r) = G(r) + V(r), length `npt`, or NULL.
 * @return 0 on success, or non-zero on invalid arguments or allocation failure.
 */
int gdft_topo_eval(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    int64_t npt, const double *pts, double *rho, double *grad, double *hess, double *lap,
    double *tau, double *g_kin, double *v_pot, double *h_tot);

/**
 * @brief Evaluate the Becke-Edgecombe Electron Localization Function ELF(r) in [0, 1].
 *
 * Computes exact spin-restricted (@p nspin = 1) or spin-unrestricted (@p nspin = 2) ELF at arbitrary 3D points.
 *
 * @param[in]  job   Initialized molecular job descriptor.
 * @param[in]  cfg   Topology configuration (uses `elf_rho_cut`), or NULL for defaults.
 * @param[in]  nspin Number of spin density matrices (1 or 2).
 * @param[in]  dm    AO density matrix buffer, shape `(nspin, nao, nao)` row-major.
 * @param[in]  npt   Number of evaluation points.
 * @param[in]  pts   Cartesian coordinates in bohr, shape `(npt, 3)` row-major.
 * @param[out] elf   Electron localization function values in [0, 1], length `npt`.
 * @return 0 on success, or non-zero on error.
 */
int gdft_topo_elf(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    int64_t npt, const double *pts, double *elf);

/**
 * @brief Evaluate Non-Covalent Interaction (NCI) reduced density gradient and signed second Hessian eigenvalue.
 *
 * Computes @f$ s(r) = |\nabla\rho| / [2 (3\pi^2)^{1/3} \rho^{4/3}] @f$ and @f$ \mathrm{sign}(\lambda_2)\rho(r) @f$.
ho| / [2 (3\pi^2)^{1/3} 
ho^{4/3}] @f$ and @f$ \mathrm{sign}(\lambda_2)
ho(r) @f$.
 *
 * @param[in]  job         Initialized molecular job descriptor.
 * @param[in]  cfg         Topology configuration (uses `nci_rho_cut`), or NULL for defaults.
 * @param[in]  nspin       Number of spin density matrices (1 or 2).
 * @param[in]  dm          AO density matrix buffer, shape `(nspin, nao, nao)` row-major.
 * @param[in]  npt         Number of evaluation points.
 * @param[in]  pts         Cartesian coordinates in bohr, shape `(npt, 3)` row-major.
 * @param[out] rdg         Reduced density gradient s(r), length `npt`, or NULL.
 * @param[out] sign_l2_rho Signed second Hessian eigenvalue times density, length `npt`, or NULL.
 * @return 0 on success, or non-zero on error.
 */
int gdft_topo_nci(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    int64_t npt, const double *pts, double *rdg, double *sign_l2_rho);

/**
 * @brief Locate and classify QTAIM critical points of the electron density.
 *
 * Runs seeded trust-region Newton-Raphson searches from nuclei, interatomic segments,
 * triangle centroids, and tetrahedron centroids, deduplicates coincident points, classifies
 * (3,-3) NCP, (3,-1) BCP, (3,+1) RCP, and (3,+3) CCP, and traces BCP bond paths to nuclei.
 *
 * @param[in]  job     Initialized molecular job descriptor.
 * @param[in]  cfg     Topology configuration, or NULL for defaults.
 * @param[in]  nspin   Number of spin density matrices (1 or 2).
 * @param[in]  dm      AO density matrix buffer, shape `(nspin, nao, nao)` row-major.
 * @param[in]  max_cp  Capacity of the @p cps output array.
 * @param[out] cps     Output array of critical point records, length at least @p max_cp.
 * @param[out] ncp_out Number of unique critical points found (capped at @p max_cp).
 * @return 0 on success, or non-zero on error.
 */
int gdft_topo_cp_find(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    int max_cp, gdft_topo_cp *cps, int *ncp_out);

/**
 * @brief Integrate QTAIM atomic basins (Bader populations, net charges, and atomic dipoles).
 *
 * Generates the molecular Becke quadrature grid and traces steepest-ascent RK4 gradient paths
 * from each grid point to its nuclear attractor. Any output pointer may be NULL if unused.
 *
 * @param[in]  job     Initialized molecular job descriptor.
 * @param[in]  cfg     Topology configuration, or NULL for defaults.
 * @param[in]  nspin   Number of spin density matrices (1 or 2).
 * @param[in]  dm      AO density matrix buffer, shape `(nspin, nao, nao)` row-major.
 * @param[out] pop     Atomic electron populations N(Omega_A), length `natm`, or NULL.
 * @param[out] charges Bader net atomic charges q_A = Z_eff_A - N(Omega_A), length `natm`, or NULL.
 * @param[out] dipoles Atomic electronic dipole moments in e*bohr, shape `(natm, 3)`, or NULL.
 * @return 0 on success, or non-zero on error.
 */
int gdft_topo_bader(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    double *pop, double *charges, double *dipoles);

#ifdef __cplusplus
}
#endif
