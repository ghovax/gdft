/**
 * @file gdft_coupling.h
 * @brief Fragment electronic coupling and charge-transfer integrals (DIPRO / Valeev-Bredas / Shimazaki).
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute fragment electronic coupling matrices via the Dimer Projection (DIPRO) method.
 *
 * Projects monomer A MOs (na x ma) and monomer B MOs (nb x mb) onto the dimer Fock matrix F_ab and
 * overlap matrix S_ab. Supports optional H-cap AO removal masks for covalently linked fragments:
 * masked cap rows are zeroed in C_a/C_b (which are re-normalized against S_a/S_b), while F_ab and S_ab
 * of dimension (na_uncap + nb_uncap) are expanded with zeros at the cap positions.
 *
 * Computes:
 *  - Raw projected Hamiltonian H = C_blk^T F_ab C_blk and overlap S_mo = C_blk^T S_ab C_blk.
 *  - Pairwise symmetrically orthogonalized transfer integrals
 *    J_eff[i, j] = (H_ij - 0.5 * (e_i + e_j) * S_ij) / (1 - S_ij^2).
 *  - Optional full multi-orbital Lowdin orthogonalized effective Hamiltonian H_eff = S_mo^(-1/2) H S_mo^(-1/2).
 *
 * @param[in] blas BLAS/LAPACK dispatch table.
 * @param[in] na Number of AOs on monomer A (including any cap AOs).
 * @param[in] ma Number of selected MOs on monomer A.
 * @param[in] ca Monomer A MO coefficients, shape (na, ma) row-major.
 * @param[in] ea Optional monomer A orbital energies (length ma) for diagonal block; if NULL uses dimer projection.
 * @param[in] sa Optional monomer A overlap (na, na), required when cap_mask_a != NULL.
 * @param[in] cap_mask_a Optional int8 mask of length na (1 = cap AO removed in dimer, 0 = kept), or NULL.
 * @param[in] nb Number of AOs on monomer B (including any cap AOs).
 * @param[in] mb Number of selected MOs on monomer B.
 * @param[in] cb Monomer B MO coefficients, shape (nb, mb) row-major.
 * @param[in] eb Optional monomer B orbital energies (length mb) for diagonal block; if NULL uses dimer projection.
 * @param[in] sb Optional monomer B overlap (nb, nb), required when cap_mask_b != NULL.
 * @param[in] cap_mask_b Optional int8 mask of length nb (1 = cap AO removed in dimer, 0 = kept), or NULL.
 * @param[in] nab Number of AOs in the dimer (must equal unmasked count of A + B).
 * @param[in] f_ab Dimer Fock matrix, shape (nab, nab) row-major.
 * @param[in] s_ab Dimer overlap matrix, shape (nab, nab) row-major.
 * @param[out] h_out Projected Hamiltonian H, shape (ma + mb, ma + mb) row-major.
 * @param[out] s_out Projected overlap S_mo, shape (ma + mb, ma + mb) row-major.
 * @param[out] jeff_out Pairwise effective transfer integrals J_eff, shape (ma, mb) row-major.
 * @param[out] heff_out Optional full Lowdin effective Hamiltonian S_mo^(-1/2) H S_mo^(-1/2), shape (ma + mb, ma + mb), or NULL.
 * @return 0 on success, < 0 on invalid input or singular overlap.
 */
int gdft_coupling_dipro(const gdft_blas *blas, int64_t na, int64_t ma, const double *restrict ca,
    const double *restrict ea, const double *restrict sa, const int8_t *restrict cap_mask_a, int64_t nb, int64_t mb,
    const double *restrict cb, const double *restrict eb, const double *restrict sb, const int8_t *restrict cap_mask_b,
    int64_t nab, const double *restrict f_ab, const double *restrict s_ab, double *restrict h_out,
    double *restrict s_out, double *restrict jeff_out, double *restrict heff_out);

/**
 * @brief Prune orbitals with unphysically large inter-fragment overlap (|S_ij| > thresh).
 *
 * Identifies fragment orbitals whose off-block overlap exceeds @p thresh (default 0.15) and copies the
 * surviving submatrices of @p h_in and @p s_in into @p h_out and @p s_out.
 *
 * @param[in] nfrag Number of fragments.
 * @param[in] frag_nmo Number of orbitals per fragment (length nfrag).
 * @param[in] h_in Full multi-fragment coupling Hamiltonian, shape (N, N) where N = sum(frag_nmo).
 * @param[in] s_in Full multi-fragment overlap matrix, shape (N, N).
 * @param[in] thresh Off-block overlap threshold (<= 0 uses default 0.15f).
 * @param[out] keep_mask Output mask of length N (1 = kept, 0 = pruned).
 * @param[out] h_out Pruned Hamiltonian, shape (N_kept, N_kept) packed row-major (caller allocates N*N).
 * @param[out] s_out Pruned overlap, shape (N_kept, N_kept) packed row-major (caller allocates N*N).
 * @return Number of kept orbitals N_kept >= 0, or < 0 on invalid input.
 */
int64_t gdft_coupling_prune(int nfrag, const int64_t *restrict frag_nmo, const double *restrict h_in,
    const double *restrict s_in, double thresh, int8_t *restrict keep_mask, double *restrict h_out,
    double *restrict s_out);

#ifdef __cplusplus
}
#endif
