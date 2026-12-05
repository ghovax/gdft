/**
 * @file gdft_boys.h
 * @brief Foster-Boys orbital localization and Mulliken bond assignment.
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Localize a set of molecular orbitals by maximizing the Foster-Boys functional.
 *
 * Maximizes L = sum_{i=0}^{norb-1} |<i|r|i>|^2 via 2x2 Jacobi sweeps using AO dipole integrals.
 * Every 2x2 rotation uses the exact analytic global maximum angle theta = 0.25 * atan2(B_ij, -A_ij),
 * guaranteeing monotonic increase of L.
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] norb Number of orbitals to localize (columns of cmo_in).
 * @param[in] cmo_in Input MO coefficients, shape (nao, norb) row-major.
 * @param[in] dip_ao AO dipole integrals <mu|r_a|nu>, shape (3, nao, nao) row-major.
 * @param[in] maxiter Maximum Jacobi sweeps (<= 0 uses 100).
 * @param[in] tol Convergence tolerance on max |sin(theta)| (<= 0 uses 1e-6f).
 * @param[out] lmo_out Output localized MO coefficients, shape (nao, norb) row-major.
 * @param[out] u_out Optional orthogonal rotation matrix U (L = C U), shape (norb, norb), or NULL.
 * @param[out] spread_out Optional final Boys functional value L = sum_i |<i|r|i>|^2, or NULL.
 * @param[out] iters_out Optional number of Jacobi sweeps performed, or NULL.
 * @return 0 on convergence, 1 if maxiter reached without full convergence, < 0 on invalid input.
 */
int gdft_boys_localize(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict cmo_in,
    const double *restrict dip_ao, int maxiter, double tol, double *restrict lmo_out, double *restrict u_out,
    double *restrict spread_out, int *restrict iters_out);

/**
 * @brief Compute per-orbital Mulliken atomic populations for a set of MOs/LMOs.
 *
 * Evaluates pop[i, a] = sum_{mu in atom a} C[mu, i] * (S C)[mu, i] (sum_a pop[i, a] = 1 for normalized MOs).
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] norb Number of orbitals.
 * @param[in] natm Number of atoms.
 * @param[in] ao_atm Owning atom index per AO of length nao.
 * @param[in] mo Orbital coefficients, shape (nao, norb) row-major.
 * @param[in] ovlp AO overlap matrix S, shape (nao, nao) row-major.
 * @param[out] pop_out Per-orbital Mulliken atomic populations, shape (norb, natm) row-major.
 * @return 0 on success, < 0 on invalid input.
 */
int gdft_boys_mulliken_pop(const gdft_blas *blas, int64_t nao, int64_t norb, int natm,
    const int64_t *restrict ao_atm, const double *restrict mo, const double *restrict ovlp,
    double *restrict pop_out);

/**
 * @brief Assign each localized orbital to its dominant atomic centers by Mulliken population threshold.
 *
 * @param[in] pop Per-orbital Mulliken populations, shape (norb, natm) row-major.
 * @param[in] norb Number of orbitals.
 * @param[in] natm Number of atoms.
 * @param[in] thresh Population threshold (<= 0 uses default 0.2f).
 * @param[in] max_centers Maximum number of centers recorded per orbital.
 * @param[out] ncenters Number of assigned centers per orbital, length norb.
 * @param[out] centers Assigned atom indices sorted by descending population, shape (norb, max_centers).
 * @return 0 on success, < 0 on invalid input.
 */
int gdft_boys_assign_bonds(const double *restrict pop, int64_t norb, int natm, double thresh, int max_centers,
    int *restrict ncenters, int *restrict centers);

/**
 * @brief Compute orbital centroids R_i = <i|r|i> for a set of MOs or LMOs.
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] norb Number of orbitals.
 * @param[in] mo Orbital coefficients, shape (nao, norb) row-major.
 * @param[in] dip_ao AO dipole integrals <mu|r_a|nu>, shape (3, nao, nao) row-major.
 * @param[out] centers_out Orbital centroids <i|r_a|i>, shape (norb, 3) row-major.
 * @return 0 on success, < 0 on invalid input.
 */
int gdft_boys_centers(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict mo,
    const double *restrict dip_ao, double *restrict centers_out);


/* Pair-screened sparse O(N) Foster-Boys localization (exact full off-diagonal dmo updates). */
int gdft_boys_localize_sparse(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict cmo_in,
    const double *restrict dip_ao, double pair_tol, int maxiter, double tol, double *restrict lmo_out,
    double *restrict u_out, double *restrict spread_out, int *restrict iters_out);

/* Pipek-Mezey / IBO orbital localization maximizing sum_i sum_A (Q_ii^A)^2. */
int gdft_ibo_localize(const gdft_blas *blas, int64_t nao, int64_t norb, int natm, const int64_t *restrict ao_atm,
    const double *restrict cmo_in, const double *restrict ovlp, int maxiter, double tol, double *restrict lmo_out,
    double *restrict u_out, double *restrict spread_out, int *restrict iters_out);

#ifdef __cplusplus
}
#endif
