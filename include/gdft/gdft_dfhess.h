/* Kernels of src/integrals/dfhess.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Accumulate one auxiliary block of density-fitted Coulomb derivative terms for the Hessian.
 *
 * Contracts the 3-center integral first derivatives @f$ (\nabla \mu\nu | P) @f$ with density and fitting coefficients, exploiting translational invariance @f$ (\mu\nu | \nabla P) = -(\nabla \mu\nu | P) - (\mu \nabla\nu | P) @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] nb Number of auxiliary functions in this block `[b0, b0 + nb)`.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] b0 Starting global auxiliary index of this block.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] h0 First-derivative 3-center integrals @f$ (\partial_x \mu\nu | P) @f$, shape `(3, n, n, nb)` row-major.
 * @param[in] unused1 Unused parameter retained for interface symmetry (may be `NULL`).
 * @param[in] dens Symmetric AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] coeff Coulomb fitting coefficients @f$ c_P @f$ for this block, length `nb`.
 * @param[in] owners Atom owner index for each auxiliary function in the block, length `nb`.
 * @param[in,out] proj Accumulated AO-projected Coulomb derivative @f$ \sum_P (\partial_x \mu\nu | P) c_P @f$, shape `(3, n, n)`.
 * @param[out] df_orb Orbital-pair derivative contractions @f$ \sum_\nu D_{\mu\nu} (\partial_x \mu\nu | P) @f$, shape `(3, n, naux)`.
 * @param[out] df_aux Auxiliary derivative sums @f$ -2 \sum_\mu \text{df\_orb}[x, \mu, P] @f$, shape `(3, naux)`.
 * @param[in,out] aux_coul Atom-resolved auxiliary Coulomb derivative matrices, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_jblk(const void * blas, int64_t n, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * h0, const float * unused1, const float * dens, const float * coeff, const int64_t * own, float * proj, float * df_orb, float * df_aux, float * aux_coul);
/**
 * @brief Accumulate one auxiliary block of density-fitted exchange derivative intermediates.
 *
 * Contracts @f$ (\partial_x \mu\nu | P) @f$ with occupied MO coefficients @f$ C_{\mu i} @f$ and Cholesky/fitted factors @f$ B_{P \mu i} @f$ into half-transformed intermediates, auxiliary-pair tensors, and orbital/atom exchange gradient parts.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs in this spin channel.
 * @param[in] nb Number of auxiliary functions in this block `[b0, b0 + nb)`.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] b0 Starting global auxiliary index of this block.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] h0 First-derivative 3-center integrals, shape `(3, n, n, nb)` row-major.
 * @param[in] unused1 Unused parameter retained for interface symmetry (may be `NULL`).
 * @param[in] occ Occupied MO coefficients @f$ C_{\mu i} @f$, shape `(n, o)` row-major.
 * @param[in] df_blk Fitted 3-center block @f$ B_{P\mu i} @f$, shape `(nb, n, o)` row-major.
 * @param[in] owners Atom owner index for each auxiliary function in the block, length `nb`.
 * @param[in] fn_atm Atom owner index for each AO basis function, length `n`.
 * @param[out] half Half-transformed derivative integrals, shape `(3, naux, n, o)`.
 * @param[out] aux_pairs Occupied-pair derivative integrals, shape `(3, naux, o, o)`.
 * @param[in,out] orb_part Accumulated AO-orbital exchange derivative contribution, shape `(3, n, n)`.
 * @param[in,out] atom_part Accumulated atom-resolved exchange derivative contribution, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_chacc(const void * blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * h0, const float * unused1, const float * occ, const float * df_blk, const int64_t * own, const int64_t * fn_atm, float * half, float * aux_pairs, float * orb_part, float * atom_part);
/**
 * @brief Assemble the nuclear exchange-matrix derivative @f$ \partial K / \partial R_{Ax} @f$ for one spin channel.
 *
 * Combines `atom_part`, `orb_part` for functions on atom @f$ A @f$, and the auxiliary metric-derivative contraction @f$ (\partial_x V_{PQ}) B_{Q\mu i} @f$, then symmetrizes the resulting AO matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Total number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs in this spin channel.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] metric Auxiliary metric first-derivative matrices @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] df Fitted 3-center tensor @f$ B_{P\mu i} @f$, shape `(naux, n, o)`.
 * @param[in] atom_part Atom-resolved exchange derivative part, shape `(natom, 3, n, n)`.
 * @param[in] orb_part Orbital-resolved exchange derivative part, shape `(3, n, n)`.
 * @param[in] fn_atm Atom owner index for each AO function, length `n`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[out] out Assembled symmetric exchange derivatives @f$ \partial K / \partial R_{Ax} @f$, shape `(natom, 3, n, n)`.
 * @return 0 on success.
 */
int gdft_df_chd(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads, const float * metric, const float * df, const float * atom_part, const float * orb_part, const int64_t * fn_atm, const int64_t * aux_atm, float * out);
/**
 * @brief Accumulate two-center auxiliary metric second-derivative contributions into the nuclear Hessian.
 *
 * Contracts @f$ \text{same}_{c, P, Q} @f$ and @f$ \text{mixed}_{c, P, Q} @f$ with fitting weight products @f$ W_{PQ} @f$ into the diagonal-atom and off-diagonal-atom Cartesian blocks of @p hess.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[in] same Same-center metric second-derivative tensor, shape `(9, naux, naux)`.
 * @param[in] mixed Mixed-center metric second-derivative tensor, shape `(9, naux, naux)`.
 * @param[in] weights Symmetric auxiliary pair weights @f$ W_{PQ} @f$, shape `(naux, naux)`.
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)` row-major.
 * @return 0 on success.
 */
int gdft_df_mhess(int64_t naux, int64_t natom, int nthreads, const int64_t * aux_atm, const float * same, const float * mixed, const float * wts, double * hess);
/**
 * @brief Assemble nuclear Coulomb derivatives @f$ \partial J / \partial R_{Ax} @f$ and the Coulomb fitting-response Gram matrix.
 *
 * Forms the auxiliary response vectors @f$ R_{Ax, P} @f$, transforms by @f$ V^{-1/2} @f$ (`rm12`), updates @p coul_out via @f$ B \cdot R @f$, subtracts symmetrized AO projections, and computes @f$ G_{Ax, By} = \sum_k \tilde{R}_{Ax, k} \tilde{R}_{By, k} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes (columns of `rm12`).
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] rm12 Inverse square root of the auxiliary metric @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] facs Coulomb fitting factors @f$ B_{k, \mu\nu} @f$, shape `(nfit, n * n)`.
 * @param[in] metric_deriv Auxiliary metric first derivatives @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] coeff Coulomb fitting coefficients @f$ c_P @f$, length `naux`.
 * @param[in] df_orb Orbital Coulomb derivative sums from `gdft_df_jblk`, shape `(3, n, naux)`.
 * @param[in] df_aux Auxiliary Coulomb derivative sums from `gdft_df_jblk`, shape `(3, naux)`.
 * @param[in] projected AO-projected Coulomb derivatives, shape `(3, n, n)`.
 * @param[in] aux_coul Auxiliary Coulomb derivative contribution, shape `(natom, 3, n, n)`.
 * @param[in] fn_atm Atom owner index for each AO function, length `n`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[out] coul_out Assembled Coulomb derivative matrices @f$ \partial J / \partial R_{Ax} @f$, shape `(natom, 3, n, n)`.
 * @param[out] gram_out Coulomb fitting-response Gram matrix, shape `(natom, natom, 3, 3)` row-major.
 * @return 0 on success.
 */
int gdft_df_jd(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t natom, int nthreads, const float * rm12, const float * facs, const float * metric_deriv, const float * coeff, const float * df_orb, const float * df_aux, const float * projected, const float * aux_coul, const int64_t * fn_atm, const int64_t * aux_atm, float * coul_out, double * gram_out);
/**
 * @brief Apply the nuclear derivative of the auxiliary metric @f$ V^x @f$ to a block of vectors.
 *
 * Computes @f$ (V^{Ax} v)_P = -\delta_{P \in A} (D_x v)_P - \sum_{Q \in A} D_x[Q, P] v_Q @f$ for all atoms @f$ A @f$ and Cartesian axes @f$ x @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] k Number of columns in @p vecs.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] metric Auxiliary metric first-derivative matrices @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] vecs Input auxiliary vectors @f$ v @f$, shape `(naux, k)` row-major.
 * @param[in] atoms Atom owner index for each auxiliary function, length `naux`.
 * @param[out] out Output metric-response tensor @f$ V^{Ax} v @f$, shape `(3 * natom, naux, k)` row-major.
 * @return 0 on success, or `1` if temporary allocation fails.
 */
int gdft_df_mresp(const void * blas, int64_t naux, int64_t k, int64_t natom, int nthreads, const float * metric, const float * vecs, const int64_t * atoms, float * out);
/**
 * @brief Compute the exchange fitting-response Gram matrix @f$ G_{Ax, By} = \sum_{ij} \mathbf{f}^{Ax}_{ij} \cdot \mathbf{f}^{By}_{ij} @f$.
 *
 * Evaluates occupied-pair fitting responses in blocks of size @p block along @f$ i @f$ without materializing the full @f$ (3 N_{\text{at}}, N_{\text{fit}}, o, o) @f$ tensor, accumulating @f$ G = F F^\top @f$ via `ssyrk`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] natom Number of atoms.
 * @param[in] block Block size along the first occupied index @f$ i @f$.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] root Auxiliary metric inverse square root @f$ R @f$ (@f$ R R^\top = V^{-1} @f$), shape `(naux, nfit)`.
 * @param[in] metric Auxiliary metric first derivatives @f$ D_x @f$, shape `(3, naux, naux)`.
 * @param[in] half Half-transformed 3-center derivatives, shape `(3, naux, n, o)`.
 * @param[in] pairs Occupied-pair 3-center derivatives, shape `(3, naux, o, o)`.
 * @param[in] coeff Occupied-pair fitting coefficients @f$ c_{P ij} @f$, shape `(naux, o, o)`.
 * @param[in] occ Occupied MO coefficients @f$ C_{\mu i} @f$, shape `(n, o)`.
 * @param[in] aux_atm Atom owner index for each auxiliary function, length `naux`.
 * @param[in] fn_atm Atom owner index for each AO function, length `n`.
 * @param[out] gram Symmetric exchange fitting-response Gram matrix, shape `(3 * natom, 3 * natom)` row-major.
 * @return 0 on success, or `1` if temporary allocation fails.
 */
int gdft_df_gram(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t o, int64_t natom, int64_t blk, int nthreads, const float * root, const float * metric, const float * half, const float * pairs, const float * coeff, const float * occ, const int64_t * aux_atm, const int64_t * fn_atm, float * gram);
/**
 * @brief Accumulate 3-center and 2-center density-fitted second-derivative contributions into the nuclear Hessian.
 *
 * Reduces per-atom-pair and per-range second-derivative blocks (`same`, `pair`, `mixed`, `auxiliary`) contracted with @p weights across threads into @p hess.
 * @param[in] size Leading dimension (number of AO or auxiliary functions) for the contraction blocks.
 * @param[in] block Block size along the primary index.
 * @param[in] atom_count Number of atoms.
 * @param[in] range_count Number of contiguous atom-owned basis ranges.
 * @param[in] nthreads Number of worker threads.
 * @param[in] fn_atm Atom owner index per function, length `size`.
 * @param[in] range_atoms Atom index per range, length `range_count`.
 * @param[in] range_starts Start function index per range, length `range_count`.
 * @param[in] range_stops Exclusive stop function index per range, length `range_count`.
 * @param[in] weights Contraction density/fitting weights.
 * @param[in] same Same-center second-derivative integral blocks.
 * @param[in] pair Pair-center second-derivative integral blocks.
 * @param[in] mixed Mixed-center second-derivative integral blocks.
 * @param[in] auxiliary Auxiliary second-derivative contribution blocks.
 * @param[in,out] hess Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(atom_count, atom_count, 3, 3)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_df_hess2(int64_t size, int64_t blk, int64_t atom_count, int64_t range_count, int nthreads, const int64_t * fn_atm, const int64_t * range_atoms, const int64_t * range_starts, const int64_t * range_stops, const float * wts, const float * same, const float * pair, const float * mixed, const float * aux, double * hess);

#ifdef __cplusplus
}
#endif
