/* Kernels of src/chem.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute center of mass, principal moments of inertia, and principal axes.
 *
 * Forms the mass-weighted inertia tensor @f$ I_{\alpha\beta} = \sum_A m_A (|\Delta \mathbf{r}_A|^2 \delta_{\alpha\beta} - \Delta r_{A\alpha} \Delta r_{A\beta}) @f$ and diagonalizes it via `gdft_eigh`.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] masses Optional atomic weights/masses of length `natom`, or `NULL` for unit weights.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[out] ctr_out Center of mass (or geometric centroid if `masses == NULL`), length 3.
 * @param[out] evals_out Principal moments of inertia in ascending order, length 3.
 * @param[out] axes_out Principal axis eigenvectors as rows, shape `(3, 3)` row-major.
 * @return 0 on success, `-1` on invalid arguments, or non-zero LAPACK error code.
 */
int gdft_chem_iaxes(int64_t natom, const float * xyz, const float * masses, const void * blas, float * ctr_out, float * evals_out, float * axes_out);
/**
 * @brief Generate candidate symmetry rotation/reflection axes from molecular geometry.
 *
 * Collects normalized radial atom vectors, pairwise cross products, and principal inertia axes, deduplicating antiparallel/collinear directions within @p deg_len.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] blas Optional `gdft_blas` dispatch table to include principal inertia axes, or `NULL`.
 * @param[in] deg_len Minimum vector norm / cross-product tolerance for non-degeneracy.
 * @param[in] max_axes Maximum capacity of `axes_out` (number of 3-vectors).
 * @param[out] axes_out Unique unit candidate axes, shape `(max_axes, 3)` row-major.
 * @param[out] naxes_out Number of unique candidate axes written.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_caxes(int64_t natom, const float * xyz, const void * blas, float deg_len, int64_t max_axes, float * axes_out, int64_t * naxes_out);
/**
 * @brief Verify whether a 3x3 orthogonal transformation is a molecular symmetry operation.
 *
 * Applies @p rot to @p xyz, greedily matches each transformed atom to the nearest same-element atom within @p tol, and optionally computes the RMSD.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] nums Atomic numbers, length `natom`.
 * @param[in] rot 3x3 Cartesian transformation matrix, row-major.
 * @param[in] tol Maximum allowed atomic position mismatch in bohr.
 * @param[out] perm_out Atom mapping permutation array, length `natom`.
 * @param[out] rmsd_out Optional root-mean-square deviation in bohr, or `NULL`.
 * @return 1 if @p rot is a symmetry operation, 0 if any atom fails to match within @p tol, or -1 on invalid arguments.
 */
int gdft_chem_mop(int64_t natom, const float * xyz, const int64_t * nums, const float * rot, float tol, int64_t * perm_out, float * rmsd_out);
/**
 * @brief Apply an affine Cartesian transformation @f$ \mathbf{r}' = R \mathbf{r} + \mathbf{s} @f$ to atomic coordinates.
 * @param[in] natom Number of atoms.
 * @param[in] xyz Input coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] rot 3x3 rotation/reflection matrix @f$ R @f$, row-major.
 * @param[in] sh Optional 3-vector translation shift @f$ \mathbf{s} @f$ in bohr, or `NULL` for zero shift.
 * @param[out] out Transformed coordinates in bohr, shape `(natom, 3)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_xform(int64_t natom, const float * xyz, const float * rot, const float * sh, float * out);
/**
 * @brief Build symmetry equivalence map for 3N Cartesian displacement coordinates.
 *
 * Partitions the @f$ 3N @f$ Cartesian degrees of freedom into symmetry orbits under @p nops point-group operations, returning orbit representatives, slots, signs, and generating operations.
 * @param[in] natom Number of atoms.
 * @param[in] nops Number of point-group symmetry operations.
 * @param[in] permutations Atom permutation table for each operation, shape `(nops, natom)` row-major.
 * @param[in] rots 3x3 Cartesian matrices for each operation, shape `(nops, 3, 3)` row-major.
 * @param[out] rep_out Unique representative coordinate indices, length at most `3 * natom`.
 * @param[out] nrep_out Number of unique displacement orbits.
 * @param[out] slot_out Orbit index in `[0, nrep_out)` for each coordinate, length `3 * natom`.
 * @param[out] sign_out Relative sign/scale factor mapping each coordinate to its orbit representative, length `3 * natom`.
 * @param[out] op_out Operation index mapping each coordinate to its representative, length `3 * natom`.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_dmap(int64_t natom, int64_t nops, const int64_t * perms, const float * rots, int64_t * rep_out, int64_t * nrep_out, int64_t * slot_out, float * sign_out, int64_t * op_out);
/**
 * @brief Build symmetry equivalence map for the upper triangle of a 3N x 3N Hessian.
 *
 * Groups the @f$ 3N(3N+1)/2 @f$ upper-triangular Cartesian Hessian entries into symmetry-unique orbits under @p nops point-group operations.
 * @param[in] natom Number of atoms.
 * @param[in] nops Number of point-group symmetry operations.
 * @param[in] permutations Atom permutation table, shape `(nops, natom)` row-major.
 * @param[in] rots 3x3 Cartesian matrices, shape `(nops, 3, 3)` row-major.
 * @param[out] label_out Orbit label for each upper-triangular pair, length `3 * natom * (3 * natom + 1) / 2`.
 * @param[out] sign_out Relative sign/scale factor for each pair, length `3 * natom * (3 * natom + 1) / 2`.
 * @param[out] rep_out Representative pair index for each orbit.
 * @param[out] nrep_out Number of unique Hessian pair orbits.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pmap(int64_t natom, int64_t nops, const int64_t * perms, const float * rots, int64_t * label_out, float * sign_out, int64_t * rep_out, int64_t * nrep_out);
/**
 * @brief Reduce a symmetric matrix to symmetry-unique orbit averages.
 *
 * Averages upper-triangular entries of @p mat belonging to each orbit @p label with weights @p sign.
 * @param[in] cnt Matrix dimension (`3 * natom`).
 * @param[in] nrep Number of unique orbits.
 * @param[in] label Orbit labels for upper-triangular entries from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] sign Sign factors for upper-triangular entries, length `cnt * (cnt + 1) / 2`.
 * @param[in] mat Symmetric matrix, shape `(cnt, cnt)` row-major.
 * @param[out] unique_out Orbit-averaged unique values, length `nrep`.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pred(int64_t cnt, int64_t nrep, const int64_t * label, const float * sign, const float * mat, float * unique_out);
/**
 * @brief Expand symmetry-unique orbit values into a full symmetric matrix.
 *
 * Reconstructs @f$ M_{rc} = M_{cr} = \text{sign}_p \cdot \text{unique}[\text{label}_p] @f$ for all upper-triangular pairs @f$ p = (r, c) @f$.
 * @param[in] cnt Matrix dimension (`3 * natom`).
 * @param[in] label Orbit labels from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] sign Sign factors from `gdft_chem_pmap`, length `cnt * (cnt + 1) / 2`.
 * @param[in] unique Unique orbit values, length `nrep`.
 * @param[out] mat_out Reconstructed full symmetric matrix, shape `(cnt, cnt)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_pexp(int64_t cnt, const int64_t * label, const float * sign, const float * unique, float * mat_out);
/**
 * @brief Construct a Lindh-style model internal-coordinate Cartesian Hessian.
 *
 * Builds exponential bond-damping weights @f$ \rho_{ij} = \exp(\alpha_{r_i r_j}(R_{\text{ref}}^2 - r_{ij}^2)) @f$ and accumulates bond-stretch, angle-bend, and torsion force-constant projections into @p hess_out.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers, length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] k_str Bond-stretch force constant in atomic units.
 * @param[in] bend_cst Angle-bend force constant in atomic units.
 * @param[in] tor_cst Torsion force constant in atomic units.
 * @param[in] expn 3x3 row-pair exponential decay table @f$ \alpha @f$ in bohr@f$^{-2}@f$.
 * @param[in] ref_dists 3x3 row-pair reference bond lengths in bohr.
 * @param[in] term_tol Neighbor/term damping cutoff threshold.
 * @param[in] bend_min_sine Minimum @f$ \sin\theta @f$ threshold for bend terms.
 * @param[in] tor_min_sine Minimum @f$ \sin\theta @f$ threshold for torsion terms.
 * @param[out] hess_out Model Cartesian Hessian in Hartree/bohr@f$^2@f$, shape `(3 * natom, 3 * natom)` row-major.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_chem_mhess(int64_t natom, const int64_t * nums, const float * xyz, float k_str, float bend_cst, float tor_cst, const float * expn, const float * ref_dists, float term_tol, float bend_min_sine, float tor_min_sine, float * hess_out);
/**
 * @brief Evaluate the error function @f$ \operatorname{erf}(x) @f$ elementwise in single precision.
 * @param[in] vals Input values, length `cnt`.
 * @param[in] cnt Number of elements.
 * @param[out] out Output values @f$ \operatorname{erf}(\text{vals}[i]) @f$, length `cnt`.
 */
void gdft_erf(const float * vals, int64_t cnt, float * out);
/**
 * @brief Compute geometric counterpoise (gCP) basis-set superposition correction energy and gradient.
 *
 * Evaluates pairwise Slater-overlap-based repulsion @f$ E_{\text{gCP}} = \sigma \sum_{i \neq j} e_i^{\text{miss}} \exp(-\alpha R_{ij}^\beta) / \sqrt{S_{ij} n_j^{\text{virt}}} @f$ and its nuclear gradient.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers (1-based), length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] slater Per-element Slater exponents indexed by `Z - 1`.
 * @param[in] incompleteness Per-element atomic basis-set incompleteness parameters @f$ e_i^{\text{miss}} @f$.
 * @param[in] virt_cnts Per-element virtual orbital counts @f$ n_j^{\text{virt}} @f$.
 * @param[in] sigma Global gCP scaling factor @f$ \sigma @f$.
 * @param[in] alpha Exponential distance damping parameter @f$ \alpha @f$.
 * @param[in] beta Exponential distance power @f$ \beta @f$.
 * @param[in] eta Slater exponent scaling factor @f$ \eta @f$.
 * @param[in] cut Pairwise distance cutoff in bohr.
 * @param[in] tol Numerical tolerance for small-exponent Slater overlap evaluation.
 * @param[out] e_out gCP correction energy in Hartree.
 * @param[out] grad gCP nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return 0 on success.
 */
int gdft_gcp_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * slater, const float * incomp, const float * virt_cnts, float sigma, float alpha, float beta, float eta, float cut, float tol, double * e_out, float * grad);
/**
 * @brief Compute short-range basis (SRB) correction energy and nuclear gradient.
 *
 * Evaluates @f$ E_{\text{SRB}} = -s \sum_{i < j} (Z_i Z_j)^{3/2} \exp(-\gamma (R_i + R_j)^{3/4} R_{ij}) @f$ and its nuclear gradient.
 * @param[in] natom Number of atoms.
 * @param[in] nums Atomic numbers (1-based), length `natom`.
 * @param[in] xyz Nuclear coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] radii Per-element atomic radii in bohr indexed by `Z - 1`.
 * @param[in] scale Global SRB energy scaling factor @f$ s @f$.
 * @param[in] gamma SRB exponential decay constant @f$ \gamma @f$.
 * @param[in] cut Pairwise distance cutoff in bohr.
 * @param[out] e_out SRB correction energy in Hartree.
 * @param[out] grad SRB nuclear gradient in Hartree/bohr, shape `(natom, 3)` row-major.
 * @return 0 on success.
 */
int gdft_srb_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * radii, float scl, float gamma, float cut, double * e_out, float * grad);
/**
 * @brief Compute Axilrod-Teller-Muto (ATM) three-body dispersion energy, gradient, and CN derivative.
 *
 * Evaluates the damped ATM triple-dipole dispersion sum over unique atom triples @f$ (i, j, k) @f$ with Becke-Johnson/rational damping and accumulates Cartesian gradients and coordination-number derivatives @p dcn.
 * @param[in] n Number of atoms.
 * @param[in] x Nuclear coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] distances Pairwise internuclear distances in bohr, shape `(n, n)` row-major.
 * @param[in] c6 Pairwise @f$ C_6 @f$ dispersion coefficients in Hartree@f$\cdot@f$bohr@f$^6@f$, shape `(n, n)` row-major.
 * @param[in] slope Derivatives @f$ \partial C_{6, ij} / \partial \text{CN}_i @f$, shape `(n, n)` row-major.
 * @param[in] radii Cutoff radii @f$ R_{0, ij} @f$ in bohr, shape `(n, n)` row-major.
 * @param[in] scale Global three-body scaling factor @f$ s_9 @f$.
 * @param[in] rad_scl Damping radius scaling factor @f$ a_1 @f$ / @f$ R_0 @f$ multiplier.
 * @param[in] alpha Steepness exponent @f$ \alpha @f$ in the rational damping function.
 * @param[in] nthreads Number of worker threads.
 * @param[out] e Three-body dispersion energy in Hartree.
 * @param[out] grad Three-body dispersion nuclear gradient in Hartree/bohr, shape `(n, 3)` row-major.
 * @param[out] dcn Energy derivative with respect to atomic coordination numbers @f$ \partial E_9 / \partial \text{CN}_i @f$, length `n`.
 * @return 0 on success.
 */
int gdft_3body(int64_t n, const float * x, const float * dists, const float * c6, const float * slp, const float * radii, float scl, float rad_scl, float alpha, int nthreads, float * e, float * grad, float * dcn);

#ifdef __cplusplus
}
#endif
