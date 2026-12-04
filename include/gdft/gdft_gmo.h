/**
 * @file gdft_gmo.h
 * @brief Generalized Molecular Orbitals (GMO) fragment group-localized SCF kernels.
 */
#pragma once
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute overlap matrix S_gmo = C^T S C between group molecular orbitals.
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] norb Number of group orbitals.
 * @param[in] gmo Group MO coefficients, shape (nao, norb) row-major.
 * @param[in] ovlp AO overlap matrix S, shape (nao, nao) row-major.
 * @param[out] s_gmo Output orbital overlap matrix, shape (norb, norb) row-major.
 * @return 0 on success, < 0 on invalid input.
 */
int gdft_gmo_overlap(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict gmo,
    const double *restrict ovlp, double *restrict s_gmo);

/**
 * @brief Orthonormalize group molecular orbitals via symmetric Lowdin or canonical orthogonalization.
 *
 * Computes C_orth = C U where U = S_gmo^(-1/2) (lowdin != 0) or U = V Lambda^(-1/2) (lowdin == 0),
 * satisfying C_orth^T S C_orth = I.
 *
 * @param[in] blas BLAS/LAPACK dispatch table.
 * @param[in] nao Number of atomic orbitals.
 * @param[in] norb Number of group orbitals.
 * @param[in] gmo Input group MO coefficients, shape (nao, norb) row-major.
 * @param[in] ovlp AO overlap matrix S, shape (nao, nao) row-major.
 * @param[in] lowdin Non-zero for symmetric Lowdin S^(-1/2), 0 for canonical V Lambda^(-1/2).
 * @param[out] gmo_orth Output orthonormalized MO coefficients, shape (nao, norb) row-major.
 * @return 0 on success, < 0 on invalid input or singular overlap.
 */
int gdft_gmo_orthonorm(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict gmo,
    const double *restrict ovlp, int lowdin, double *restrict gmo_orth);

/**
 * @brief Accumulate Huzinaga-Cantu / Adams-Gilbert level-shift projection matrix for one overlapping group.
 *
 * Adds P_g += (-alpha / 4) * M (F_j D_j S_j + S_j D_j F_j) M^T into @p p_ig, where M maps basis function
 * ib of neighbor group j to map_idx[ib] in target group g (skipping entries with map_idx[ib] < 0).
 *
 * @param[in] blas BLAS dispatch table.
 * @param[in] nao_g Number of AOs in target group g.
 * @param[in] nao_j Number of AOs in overlapping neighbor group j.
 * @param[in] map_idx Basis mapping from group j to group g of length nao_j (< 0 means unmapped).
 * @param[in] s_j Neighbor group overlap matrix S_j, shape (nao_j, nao_j).
 * @param[in] d_j Neighbor group density matrix D_j, shape (nao_j, nao_j).
 * @param[in] f_j Neighbor group Fock matrix F_j, shape (nao_j, nao_j).
 * @param[in] alpha Level-shift scaling parameter (default 2.0f if <= 0).
 * @param[in,out] p_g Target group projection matrix, shape (nao_g, nao_g) row-major.
 * @return 0 on success, < 0 on invalid input.
 */
int gdft_gmo_proj_add(const gdft_blas *blas, int64_t nao_g, int64_t nao_j, const int64_t *restrict map_idx,
    const double *restrict s_j, const double *restrict d_j, const double *restrict f_j, double alpha,
    double *restrict p_g);

/**
 * @brief Classify which localized orbitals belong to a fragment group using Mulliken populations.
 *
 * An LMO belongs to the group if the sum of its Mulliken populations on group atoms (excluding
 * boundary-acceptor atoms) is >= thre_pop (default 1.8 for doubly occupied / 0.9 for unit-normalized),
 * or if it is a boundary bond orbital meeting the boundary-donor/acceptor thresholds.
 *
 * @param[in] pop Per-orbital Mulliken atomic populations, shape (norb, natm) row-major.
 * @param[in] norb Number of localized orbitals.
 * @param[in] natm Number of atoms.
 * @param[in] grp_mask Atom mask of length natm (1 = belongs to group, 0 = outside).
 * @param[in] bd_mask Optional boundary-donor atom mask of length natm (1 = donor), or NULL.
 * @param[in] ba_mask Optional boundary-acceptor atom mask of length natm (1 = acceptor), or NULL.
 * @param[in] thre_pop Group population threshold (<= 0 uses default 0.9f for unit-normalized LMOs).
 * @param[in] thre_b1 Primary boundary-bond threshold (<= 0 uses default 0.4f).
 * @param[in] thre_b2 Secondary boundary-bond threshold (<= 0 uses default 0.1f).
 * @param[out] is_grp Output mask of length norb (1 = belongs to group, 0 = external).
 * @return Number of orbitals assigned to the group, or < 0 on invalid input.
 */
int64_t gdft_gmo_find_group_lmos(const double *restrict pop, int64_t norb, int natm,
    const int8_t *restrict grp_mask, const int8_t *restrict bd_mask, const int8_t *restrict ba_mask,
    double thre_pop, double thre_b1, double thre_b2, int8_t *restrict is_grp);

/**
 * @brief Compute intra-group nuclear-nuclear repulsion energy in Hartree.
 *
 * @param[in] natm Number of atoms in the group.
 * @param[in] z Nuclear charges of length natm.
 * @param[in] xyz Atomic coordinates in bohr, shape (natm, 3) row-major.
 * @return Intra-group nuclear repulsion energy sum_{a < b} Z_a Z_b / |R_a - R_b|.
 */
double gdft_gmo_nn_intra(int natm, const double *restrict z, const double *restrict xyz);

/**
 * @brief Compute inter-group nuclear-nuclear repulsion energy between two disjoint atom groups in Hartree.
 *
 * @param[in] natm_a Number of atoms in group A.
 * @param[in] z_a Nuclear charges of group A (length natm_a).
 * @param[in] xyz_a Coordinates of group A in bohr, shape (natm_a, 3).
 * @param[in] natm_b Number of atoms in group B.
 * @param[in] z_b Nuclear charges of group B (length natm_b).
 * @param[in] xyz_b Coordinates of group B in bohr, shape (natm_b, 3).
 * @return Inter-group nuclear repulsion energy sum_{a in A, b in B} Z_a Z_b / |R_a - R_b|.
 */
double gdft_gmo_nn_inter(int natm_a, const double *restrict z_a, const double *restrict xyz_a, int natm_b,
    const double *restrict z_b, const double *restrict xyz_b);

#ifdef __cplusplus
}
#endif
