/* Kernels of src/nddo.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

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
float gdft_disp(const void * atoms, const void * csts, const float * xyz, float * grad);
/**
 * @brief Compute the PM7 hydrogen-bond correction energy and numerical Cartesian gradient.
 * @param[in] sites Pointer to the `Sites` hydrogen-bonding site descriptor.
 * @param[in] constants Pointer to `BondConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[out] gradient Hydrogen-bond nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return Hydrogen-bond correction energy in Hartree.
 */
float gdft_hbonds(const void * sites, const void * csts, const float * xyz, float * grad);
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
void gdft_pair_ints(const void * atoms, const void * cfg, const float * xyz, int nthreads, float * core_mat, float * rep, float * monops);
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
void gdft_coul_ex(const void * atoms, const float * total, const float * spin, const float * rep, int64_t sets, int nthreads, float * output);
/**
 * @brief Evaluate the PM7 pairwise core-core repulsion energy.
 * @param[in] atoms Pointer to the NDDO `Atoms` descriptor.
 * @param[in] constants Pointer to `CoreConstants` parameters.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] monopoles Pairwise monopole integrals from `gdft_pair_ints`, shape `(natom, natom)`.
 * @return Total core-core repulsion energy in Hartree.
 */
float gdft_core_rep(const void * atoms, const void * csts, const float * xyz, const float * monops);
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
void gdft_pair_grad(const void * atoms, const void * cfg, const void * csts, const float * xyz, const float * total, const float * spin, int64_t spins, float spin_wt, int nthreads, float * grad);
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
void gdft_pm7_run(const void * model, const float * xyz, const float * restart, int nthreads, float * summary, float * dens, float * coeffs, float * mo_eps, float * fock, float * dip, float * grad, int64_t * converged, int64_t * iters);
/**
 * @brief Compute the PM7 semi-numerical Cartesian nuclear Hessian.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] hessian Symmetrized Cartesian Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)`.
 */
void gdft_pm7_hess(const void * model, const float * xyz, const float * dens, int nthreads, float * hess);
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
float gdft_pm7_lrot(const void * model, const float * xyz, const float * coeffs, const float * mo_eps, float angle, int nthreads, float * rot);
/**
 * @brief Assemble the PM7 Fock matrix from core, repulsion, and density matrices.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] matrix One-electron core Hamiltonian matrix, shape `(norb, norb)`.
 * @param[in] repulsion Packed two-center repulsion integrals.
 * @param[in] densities AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] fock Assembled AO Fock matrices in Hartree, shape `(spins, norb, norb)`.
 */
void gdft_pm7_fock(const void * model, const float * mat, const float * rep, const float * dens, int nthreads, float * fock);
/**
 * @brief Compute the total PM7 nuclear gradient for a given density matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in] coordinates Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] densities Converged AO density matrices, shape `(spins, norb, norb)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] grad Total PM7 nuclear gradient in Hartree/bohr, shape `(natom, 3)`.
 */
void gdft_pm7_grad(const void * model, const float * xyz, const float * dens, int nthreads, float * grad);
/**
 * @brief Add PM7 one-center core energies @f$ U_{ss}, U_{pp}, U_{dd} @f$ to the diagonal of the core matrix.
 * @param[in] model Pointer to the PM7 `Model` struct.
 * @param[in,out] matrix Core Hamiltonian matrix updated in place, shape `(norb, norb)`.
 */
void gdft_pm7_1c(const void * model, float * mat);
/**
 * @brief Transform diatomic NDDO integrals from the local diatomic frame into the molecular Cartesian frame.
 * @param[in] displacement Internuclear displacement vector @f$ \mathbf{R}_B - \mathbf{R}_A @f$, length 3.
 * @param[in] distance Internuclear distance @f$ R_{AB} @f$ in bohr.
 * @param[in] width Orbital block width on the center.
 * @param[in] forms Orbital angular-momentum/form descriptors.
 * @param[out] out Local-to-molecular frame rotation matrix, shape `(width, width)`.
 */
void gdft_loc_frame(const float * disp, float dist, int64_t width, const float * forms, float * out);

#ifdef __cplusplus
}
#endif
