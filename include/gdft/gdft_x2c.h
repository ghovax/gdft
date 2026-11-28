/* Kernels of src/integrals/x2c.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Construct the spin-free one-electron X2C (exact two-component) core Hamiltonian.
 *
 * Solves the modified Dirac equation in the kinetically balanced basis, extracts the decoupling matrix @f$ X = C_S C_L^+ @f$ via one-sided Jacobi SVD of @f$ C_L @f$, builds the folded metric @f$ \tilde{S} = S + (2c^2)^{-1} X^\top T X @f$ and renormalization factor @f$ R = S^{-1/2} (S^{1/2} \tilde{S}^{-1} S^{1/2})^{1/2} S^{1/2} @f$, and returns the symmetrized scalar-relativistic Hamiltonian @f$ H_{\text{X2C}} = R^\top (V + T X + X^\top T + X^\top (\tfrac{1}{4c^2} W - T) X) R @f$ in Hartree.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table providing `dgemm` and `dsyevd` (via `gdft_eigh`).
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major symmetric.
 * @param[in] kin AO non-relativistic kinetic energy matrix @f$ T @f$ in Hartree, shape `(n, n)` row-major symmetric.
 * @param[in] nuc AO nuclear-electron attraction potential matrix @f$ V @f$ in Hartree, shape `(n, n)` row-major symmetric.
 * @param[in] rel_vpot Small-component relativistic potential matrix @f$ W = \langle \mathbf{p} V \cdot \mathbf{p} \rangle @f$ in atomic units, shape `(n, n)` row-major symmetric.
 * @param[in] n Number of spatial AO basis functions.
 * @param[in] light_speed Speed of light @f$ c @f$ in atomic units (approximately 137.036).
 * @param[in] tol Eigenvalue threshold below which near-linearly-dependent modes are dropped in symmetric matrix powers.
 * @param[out] out Symmetrized X2C one-electron core Hamiltonian in Hartree, shape `(n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; parallelism is handled by BLAS).
 */
void gdft_x2c_ham(const void * blas, const double * ovlp, const double * kin, const double * nuc, const double * rel_vpot, int64_t n, double light_speed, double tol, double * out, int64_t nthreads);
/**
 * @brief Construct the spin-free second-order Douglas-Kroll-Hess (DKH2) one-electron core Hamiltonian.
 */
void gdft_dkh2_ham(const void * blas, const double * ovlp, const double * kin, const double * nuc, const double * rel_vpot, int64_t n, double light_speed, double tol, double * out, int64_t nthreads);

#ifdef __cplusplus
}
#endif
