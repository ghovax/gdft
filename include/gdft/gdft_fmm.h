/* Kernels of src/integrals/fmm.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute 1D Obara-Saika multipole integral recurrence tables along all three Cartesian axes.
 * @param[in] cen0 Bra Gaussian center coordinates in bohr, length 3.
 * @param[in] cen1 Ket Gaussian center coordinates in bohr, length 3.
 * @param[in] expnd Multipole expansion center coordinates in bohr, length 3.
 * @param[in] expn0 Bra primitive Gaussian exponent in bohr@f$^{-2}@f$.
 * @param[in] expn1 Ket primitive Gaussian exponent in bohr@f$^{-2}@f$.
 * @param[in] pw0 Maximum bra Cartesian angular momentum.
 * @param[in] pw1 Maximum ket Cartesian angular momentum.
 * @param[in] order Maximum multipole order.
 * @param[out] tables 1D recurrence tables, shape `(3, order + 1, pw0 + 1, pw1 + 1)`.
 */
void gdft_axis_tbls(const double *ctr0, const double *ctr1, const double *expnd, double expn0, double expn1, int64_t pw0, int64_t pw1, int64_t order, double *tables);
/**
 * @brief Evaluate 8-lane SIMD McMurchie-Davidson @f$ 1/r @f$ interaction tensor recurrence levels.
 * @param[in] separation Vectorized 3D separation vectors @f$ \mathbf{R}_{\text{tgt}} - \mathbf{R}_{\text{src}} @f$, shape `(3, 8)`.
 * @param[in] comp Multi-index Cartesian component tuples `(lx, ly, lz)`, shape `(count, 3)`.
 * @param[in] lo Lower-order parent component indices for recurrence, shape `(count, 3)`.
 * @param[in] ld Stride/leading-order indices for recurrence, shape `(count, 3)`.
 * @param[in] count Number of Cartesian multipole components.
 * @param[in] maximum Maximum total multipole order.
 * @param[out] levels Recurrence tensor levels, shape `(maximum + 1, count, 8)`.
 */
void gdft_inter_levels(const double (*sep)[8], const int64_t *comp, const int64_t *lo, const int64_t *ld, int64_t count, int64_t maximum, double *levels);
/**
 * @brief Find the minimum primitive Gaussian exponent for each AO shell.
 * @param[in] expn Packed primitive exponents across all shells.
 * @param[in] prim0 Starting primitive index per shell, length `nshells`.
 * @param[in] nprim Number of primitives per shell, length `nshells`.
 * @param[in] nshells Number of AO shells.
 * @param[out] out Minimum primitive exponent per shell, length `nshells`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_min_exp(const double *expn, const int64_t *prim0, const int64_t *nprim, int64_t nshell, double *out, int64_t nthreads);
/**
 * @brief Compute exponent-weighted Gaussian product centers for shell pairs.
 *
 * Evaluates @f$ \mathbf{P}_{st} = (\alpha_s \mathbf{R}_s + \alpha_t \mathbf{R}_t) / (\alpha_s + \alpha_t) @f$.
 * @param[in] centers Shell center coordinates in bohr, shape `(nshells, 3)`.
 * @param[in] h0 First shell index of each pair, length `npairs`.
 * @param[in] h1 Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] min_val Minimum exponent per shell from `gdft_min_exp`, length `nshells`.
 * @param[out] out Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_ctrs(const double *ctrs, const int64_t *h0, const int64_t *h1, int64_t npairs, const double *min_val, double *out, int64_t nthreads);
/**
 * @brief Contract shell-pair multipole moments with the AO density matrix to form pair multipole charges.
 * @param[in] moms Shell-pair AO multipole moments, shape `(npairs, max, max, cnt)`.
 * @param[in] h0 First shell index of each pair, length `npairs`.
 * @param[in] h1 Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] offs AO function offset per shell, length `nshells + 1`.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] max Maximum number of functions in a shell.
 * @param[in] cnt Number of multipole components per pair.
 * @param[out] output Contracted pair multipole charges, shape `(npairs, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_chgs(const double *moms, const int64_t *h0, const int64_t *h1, int64_t npairs, const int64_t *offs, const double *dens, int64_t n, int64_t max, int64_t cnt, double *output, int64_t nthreads);
/**
 * @brief Contract local FMM potentials with shell-pair multipole moments into the AO Coulomb matrix.
 * @param[in] moms Shell-pair AO multipole moments, shape `(npairs, max, max, cnt)`.
 * @param[in] h0 First shell index of each pair, length `npairs`.
 * @param[in] h1 Second shell index of each pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] offs AO function offset per shell, length `nshells + 1`.
 * @param[in] vpot Local multipole potentials at pair centers, shape `(npairs, cnt)`.
 * @param[in,out] half AO Coulomb matrix accumulated in place, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] max Maximum number of functions in a shell.
 * @param[in] cnt Number of multipole components per pair.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_field(const double *moms, const int64_t *h0, const int64_t *h1, int64_t npairs, const int64_t *offs, const double *vpot, double *half, int64_t n, int64_t max, int64_t cnt, int64_t nthreads);
/**
 * @brief Project AO density onto near-field auxiliary blocks by shell-pair group.
 * @param[in] blks Precomputed near-field auxiliary 3-center integral blocks.
 * @param[in] blk0 Starting offset of each group in `blks`, length `ngroups`.
 * @param[in] h0 First shell index per pair.
 * @param[in] h1 Second shell index per pair.
 * @param[in] aux Auxiliary function count per group.
 * @param[in] order Pair ordering index per group.
 * @param[in] bnds Group pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] offs AO function offset per shell.
 * @param[in] origin Starting auxiliary index offset.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Projected auxiliary coefficients.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_near_proj(const double *blks, const int64_t *blk0, const int64_t *h0, const int64_t *h1, const int64_t *aux, const int64_t *order, const int64_t *bnds, int64_t ngrp, const int64_t *offs, int64_t origin, const double *dens, int64_t n, double *out, int64_t nthreads);
/**
 * @brief Expand near-field auxiliary fitting coefficients back into the AO Coulomb matrix.
 * @param[in] blks Precomputed near-field auxiliary 3-center integral blocks.
 * @param[in] blk0 Starting offset of each group in `blks`, length `ngroups`.
 * @param[in] h0 First shell index per pair.
 * @param[in] h1 Second shell index per pair.
 * @param[in] aux Auxiliary function count per group.
 * @param[in] bnds Group pair bounds, length `ngroups + 1`.
 * @param[in] ngroups Number of near-field groups.
 * @param[in] offs AO function offset per shell.
 * @param[in] origin Starting auxiliary index offset.
 * @param[in] coeff Auxiliary fitting coefficients.
 * @param[in,out] half AO Coulomb matrix accumulated in place, shape `(n, n)`.
 * @param[in] n Number of AO basis functions.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_near_field(const double *blks, const int64_t *blk0, const int64_t *h0, const int64_t *h1, const int64_t *aux, const int64_t *bnds, int64_t ngrp, const int64_t *offs, int64_t origin, const double *coeff, double *half, int64_t n, int64_t nthreads);
/**
 * @brief Traverse dual FMM octrees to build far-field (M2L) and near-field interaction lists.
 *
 * Classifies node pairs `(src, tgt)` by the multipole acceptance criterion @f$ (R_{\text{src}} + R_{\text{tgt}}) / |\mathbf{C}_{\text{src}} - \mathbf{C}_{\text{tgt}}| < \theta @f$.
 * @param[in] src_ctrs Source tree node centers in bohr.
 * @param[in] src_rad Source tree node bounding radii in bohr.
 * @param[in] src_children Source tree child index ranges.
 * @param[in] src_starts Source tree leaf start indices.
 * @param[in] src_stops Source tree leaf stop indices.
 * @param[in] src_ord Source tree leaf ordering.
 * @param[in] tgt_ctrs Target tree node centers in bohr.
 * @param[in] tgt_rad Target tree node bounding radii in bohr.
 * @param[in] tgt_children Target tree child index ranges.
 * @param[in] tgt_starts Target tree leaf start indices.
 * @param[in] tgt_stops Target tree leaf stop indices.
 * @param[in] tgt_ord Target tree leaf ordering.
 * @param[in] opening_ang FMM opening angle threshold @f$ \theta @f$.
 * @param[out] far_srcs Far-field source node indices.
 * @param[out] far_tgts Far-field target node indices.
 * @param[out] near_srcs Near-field source node indices.
 * @param[out] near_tgts Near-field target node indices.
 * @param[out] cnts Two-element array `[n_far, n_near]` giving interaction list lengths.
 */
void gdft_inter_lists(const double *src_ctrs, const double *src_rad, const int64_t *src_children, const int64_t *src_starts, const int64_t *src_stops, const int64_t *src_ord, const double *tgt_ctrs, const double *tgt_rad, const int64_t *tgt_children, const int64_t *tgt_starts, const int64_t *tgt_stops, const int64_t *tgt_ord, double opening_ang, int64_t *far_srcs, int64_t *far_tgts, int64_t *near_srcs, int64_t *near_tgts, int64_t *cnts);
/**
 * @brief Evaluate Cartesian multipole interaction tensors @f$ T^{(n)}(\mathbf{r}) @f$ for a batch of separation vectors.
 * @param[in] seps Separation vectors in bohr, shape `(items, 3)` row-major.
 * @param[in] items Number of separation vectors.
 * @param[in] max Maximum multipole order.
 * @param[in] comp Multi-index Cartesian component tuples, shape `(cnt, 3)`.
 * @param[in] lo Recurrence parent component indices, shape `(cnt, 3)`.
 * @param[in] ld Recurrence stride indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[out] out Evaluated interaction tensors, shape `(items, cnt)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_inter_tensor(const double *seps, int64_t items, int64_t max, const int64_t *comp, const int64_t *lo, const int64_t *ld, int64_t cnt, double *out, int64_t nthreads);
/**
 * @brief Evaluate Cartesian multipole moment integrals for AO Gaussian shell pairs.
 * @param[in] centers Shell center coordinates in bohr, shape `(nshell, 3)`.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] h0 First shell index per pair, length `npairs`.
 * @param[in] h1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] expnd Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] max Maximum spherical functions per shell.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$ for Taylor normalization.
 * @param[out] output Shell-pair multipole integrals, shape `(npairs, max, max, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_moms(const double *ctrs, const int64_t *lmom, const int64_t *prim0, const int64_t *nprim, const int64_t *nctr, const int64_t *c0, const double *expn, const double *coeff, const double *xform, const int64_t *powers, int64_t max_cart, int64_t max_sph, const int64_t *h0, const int64_t *h1, int64_t npairs, const double *expnd, const int64_t *comp, int64_t cnt, int64_t order, int64_t max, const double *inv_fact, double *output, int64_t nthreads);
/**
 * @brief Compute nuclear gradient contributions from shell-pair multipole moments and local FMM fields.
 * @param[in] centers Shell center coordinates in bohr.
 * @param[in] ao_off AO function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] h0 First shell index per pair.
 * @param[in] h1 Second shell index per pair.
 * @param[in] npairs Number of shell pairs.
 * @param[in] expnd Pair expansion centers in bohr, shape `(npairs, 3)`.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] dens AO density matrix, shape `(n, n)`.
 * @param[in] n Total number of AO basis functions.
 * @param[in] vpot Local multipole potentials at pair centers, shape `(npairs, cnt)`.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] out Per-AO nuclear gradient rows, shape `(n, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pmom_grad(const double *ctrs, const int64_t *ao_off, const int64_t *lmom, const int64_t *prim0, const int64_t *nprim, const int64_t *nctr, const int64_t *c0, const double *expn, const double *coeff, const double *xform, const int64_t *powers, int64_t max_cart, int64_t max_sph, const int64_t *h0, const int64_t *h1, int64_t npairs, const double *expnd, const int64_t *comp, int64_t cnt, int64_t order, const double *dens, int64_t n, const double *vpot, const double *inv_fact, double *out, int64_t nthreads);
/**
 * @brief Screen shell pairs by Gaussian overlap extent and compute pair bounding extents.
 * @param[in] centers Shell center coordinates in bohr.
 * @param[in] min_val Minimum exponent per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] h0 First shell index per pair, length `npairs`.
 * @param[in] h1 Second shell index per pair, length `npairs`.
 * @param[in] npairs Number of shell pairs.
 * @param[in] pair_tol Overlap screening threshold.
 * @param[in] logarithm Logarithm of extent threshold.
 * @param[out] keep Per-pair keep flag (`1` or `0`), length `npairs`.
 * @param[out] extents Computed spatial extent per pair in bohr, length `npairs`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_pair_scr(const double *ctrs, const double *min_val, const int64_t *lmom, const int64_t *h0, const int64_t *h1, int64_t npairs, double pair_tol, double logarithm, int8_t *keep, double *extents, int64_t nthreads);
/**
 * @brief Compute the maximum Gaussian basis extent per atom.
 * @param[in] min_val Minimum exponent per shell, length `nshells`.
 * @param[in] momenta Angular momentum per shell, length `nshells`.
 * @param[in] sh_atm Atom owner index per shell, length `nshells`.
 * @param[in] nshells Number of AO shells.
 * @param[in] logarithm Logarithm of extent threshold.
 * @param[in] natoms Number of atoms.
 * @param[out] extents Maximum basis extent per atom in bohr, length `natoms`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_atom_extents(const double *min_val, const int64_t *lmom, const int64_t *sh_atm, int64_t nshell, double logarithm, int64_t natoms, double *extents, int64_t nthreads);
/**
 * @brief Compute the inverse Cholesky factor @f$ L^{-\top} @f$ of a symmetric positive-definite metric matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dpotrf`, `dtrtri`).
 * @param[in] metric Symmetric positive-definite metric matrix, shape `(n, n)` row-major.
 * @param[in] n Matrix dimension.
 * @param[out] inv_fac Upper-triangular inverse Cholesky factor @f$ L^{-\top} @f$, shape `(n, n)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_metric_ichol(const gdft_blas *blas, const double *metric, int64_t n, double *inv_fac);
/**
 * @brief Accumulate auxiliary-fitted multipole moments onto atomic centers.
 * @param[in] coeff Auxiliary fitting coefficients, length `cnt`.
 * @param[in] moms Auxiliary multipole moments, shape `(cnt, comp)`.
 * @param[in] atoms Atom owner index per auxiliary function, length `cnt`.
 * @param[in] cnt Number of auxiliary functions.
 * @param[in] comp Number of multipole components.
 * @param[in] natoms Number of atoms.
 * @param[out] out Atomic multipole moments, shape `(natoms, comp)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_atom_srcs(const double *coeff, const double *moms, const int64_t *atoms, int64_t cnt, int64_t comp, int64_t natoms, double *out, int64_t nthreads);
/**
 * @brief Contract auxiliary multipole moments with atomic local potentials.
 * @param[in] moms Auxiliary multipole moments, shape `(cnt, comp)`.
 * @param[in] vpot Atomic local multipole potentials, shape `(natoms, comp)`.
 * @param[in] atoms Atom owner index per auxiliary function, length `cnt`.
 * @param[in] cnt Number of auxiliary functions.
 * @param[in] comp Number of multipole components.
 * @param[out] out Contracted auxiliary potential projections, length `cnt`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_gather_proj(const double *moms, const double *vpot, const int64_t *atoms, int64_t cnt, int64_t comp, double *out, int64_t nthreads);
/**
 * @brief Symmetrize a stack of square matrices in place/out: @f$ M_{\text{out}} = \tfrac{1}{2}(M + M^\top) @f$.
 * @param[in] half Input matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of matrices in the stack.
 * @param[in] n Matrix dimension.
 * @param[out] out Symmetrized output matrices, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sym_stack(const double *half, int64_t cnt, int64_t n, double *out, int64_t nthreads);
/**
 * @brief Sum rows `(cnt, wid)` into `(groups, wid)` by owner index in parallel.
 * @param[in] rows Input rows, shape `(cnt, wid)` row-major.
 * @param[in] owners Group owner index per row, length `cnt`.
 * @param[in] cnt Number of input rows.
 * @param[in] wid Row width.
 * @param[in] groups Number of output groups.
 * @param[out] out Group-summed output, shape `(groups, wid)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_grp_rows(const double *rows, const int64_t *own, int64_t cnt, int64_t wid, int64_t grps, double *out, int64_t nthreads);
/**
 * @brief Evaluate Cartesian multipole moments for single auxiliary/AO shells around their own centers.
 * @param[in] ao_off Function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] nshell Number of shells.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] output Shell multipole moments, shape `(nfunc, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_moms(const int64_t *ao_off, const int64_t *lmom, const int64_t *prim0, const int64_t *nprim, const int64_t *nctr, const int64_t *c0, const double *expn, const double *coeff, const double *xform, const int64_t *powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t *comp, int64_t cnt, int64_t order, const double *inv_fact, double *output, int64_t nthreads);
/**
 * @brief Compute nuclear gradient contributions from single-shell multipole moments and local potentials.
 * @param[in] ao_off Function offset per shell.
 * @param[in] momenta Angular momentum per shell.
 * @param[in] prim0 Starting primitive index per shell.
 * @param[in] nprim Number of primitives per shell.
 * @param[in] nctr Number of contractions per shell.
 * @param[in] c0 Starting contraction coefficient index per shell.
 * @param[in] expn Primitive Gaussian exponents.
 * @param[in] coeff Contraction coefficients.
 * @param[in] xform Cartesian-to-spherical transformation matrices.
 * @param[in] powers Cartesian monomial power table.
 * @param[in] max_cart Maximum Cartesian shell size.
 * @param[in] max_sph Maximum spherical shell size.
 * @param[in] nshell Number of shells.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] cnt Number of multipole components.
 * @param[in] order Maximum multipole order.
 * @param[in] fitting Auxiliary fitting coefficients, length `nfunc`.
 * @param[in] vpot Local multipole potentials at shell centers.
 * @param[in] inv_fact Reciprocal factorials @f$ 1/k! @f$.
 * @param[out] out Per-shell-function nuclear gradient rows, shape `(nfunc, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_mgrad(const int64_t *ao_off, const int64_t *lmom, const int64_t *prim0, const int64_t *nprim, const int64_t *nctr, const int64_t *c0, const double *expn, const double *coeff, const double *xform, const int64_t *powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t *comp, int64_t cnt, int64_t order, const double *fit, const double *vpot, const double *inv_fact, double *out, int64_t nthreads);
/**
 * @brief Translate multipole moments (M2M) by shift vectors @p sh and accumulate onto parent nodes.
 * @param[in] moms Child multipole moments, shape `(items, cnt)`.
 * @param[in] sh Translation shift vectors @f$ \mathbf{R}_{\text{child}} - \mathbf{R}_{\text{parent}} @f$ in bohr, shape `(items, 3)`.
 * @param[in] owners Parent node index for each child item, length `items`.
 * @param[in] items Number of child items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table for Taylor shift.
 * @param[in] cnt Number of multipole components.
 * @param[in,out] output Parent node multipole moments accumulated in place.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_grp_moms(const double *moms, const double *sh, const int64_t *own, int64_t items, const int64_t *comp, const int64_t *diff, int64_t cnt, double *output, int64_t nthreads);
/**
 * @brief Translate local multipole expansions (L2L) by shift vectors @p sh.
 * @param[in] locs Parent local expansions, shape `(items, cnt)`.
 * @param[in] sh Translation shift vectors in bohr, shape `(items, 3)`.
 * @param[in] items Number of items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table for Taylor shift.
 * @param[in] cnt Number of multipole components.
 * @param[out] output Translated local expansions, shape `(items, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_locs(const double *locs, const double *sh, int64_t items, const int64_t *comp, const int64_t *diff, int64_t cnt, double *output, int64_t nthreads);
/**
 * @brief Translate local multipole expansions (L2L) indexed by @p owners, optionally accumulating into @p output.
 * @param[in] locs Parent local expansions.
 * @param[in] sh Translation shift vectors in bohr, shape `(items, 3)`.
 * @param[in] owners Source parent node index for each item, length `items`.
 * @param[in] items Number of items.
 * @param[in] comp Multipole component multi-indices, shape `(cnt, 3)`.
 * @param[in] diff Component difference index table.
 * @param[in] cnt Number of multipole components.
 * @param[in] acc Non-zero to accumulate (`+=`) into `output`; 0 to overwrite.
 * @param[in,out] output Output local expansions, shape `(items, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_sh_locsi(const double *locs, const double *sh, const int64_t *own, int64_t items, const int64_t *comp, const int64_t *diff, int64_t cnt, int64_t acc, double *output, int64_t nthreads);
/**
 * @brief Compute pairwise center shift vectors @f$ \mathbf{c}_{\text{first}[i]} - \mathbf{c}_{\text{second}[i]} @f$.
 * @param[in] centers Center coordinates in bohr, shape `(ncenters, 3)`.
 * @param[in] h0 First center indices, length `cnt`.
 * @param[in] h1 Second center indices, length `cnt`.
 * @param[in] cnt Number of pairs.
 * @param[out] out Shift vectors in bohr, shape `(cnt, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ctr_sh(const double *ctrs, const int64_t *h0, const int64_t *h1, int64_t cnt, double *out, int64_t nthreads);
/**
 * @brief Compute center shift vectors @f$ \mathbf{c}_{\text{first}[i]} - \text{second}_i @f$ against explicit target vectors.
 * @param[in] centers Source center coordinates in bohr, shape `(ncenters, 3)`.
 * @param[in] h0 Source center indices, length `cnt`.
 * @param[in] h1 Explicit target coordinates in bohr, shape `(cnt, 3)`.
 * @param[in] cnt Number of pairs.
 * @param[out] out Shift vectors in bohr, shape `(cnt, 3)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ctr_shf(const double *ctrs, const int64_t *h0, const double *h1, int64_t cnt, double *out, int64_t nthreads);
/**
 * @brief Perform FMM far-field multipole-to-local (M2L) translations across the interaction list.
 * @param[in] bnds CSR-like interaction list bounds per target node, length `ntargets + 1`.
 * @param[in] ntargets Number of target FMM nodes.
 * @param[in] srcs Source node indices in the interaction list.
 * @param[in] node_moms Source node multipole moments, shape `(nsrc, cnt)`.
 * @param[in] src_ctrs Source node centers in bohr, shape `(nsrc, 3)`.
 * @param[in] tgt_ctrs Target node centers in bohr, shape `(ntargets, 3)`.
 * @param[in] tensor_comps Interaction tensor component multi-indices, shape `(tensor_cnt, 3)`.
 * @param[in] lo Recurrence parent component indices.
 * @param[in] ld Recurrence stride indices.
 * @param[in] tensor_cnt Number of interaction tensor components.
 * @param[in] max Maximum multipole order.
 * @param[in] sum_idx Component sum index table mapping `(alpha, beta) -> alpha + beta`.
 * @param[in] parity Sign parity factors @f$ (-1)^{|\alpha|} @f$.
 * @param[in] cnt Number of multipole components.
 * @param[in,out] node_locs Target node local expansions accumulated in place, shape `(ntargets, cnt)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_far(const int64_t *bnds, int64_t ntgt, const int64_t *srcs, const double *node_moms, const double *src_ctrs, const double *tgt_ctrs, const int64_t *tensor_comps, const int64_t *lo, const int64_t *ld, int64_t tensor_cnt, int64_t max, const int64_t *sum_idx, const double *parity, int64_t cnt, double *node_locs, int64_t nthreads);


/* Multipole-Accelerated RI-J (MARI-J) context for far-field Coulomb evaluation in SCF,
 * analytic gradients, and analytic Hessians (Sierka, Hogekamp, Ahlrichs, JCP 2003). */
typedef struct gdft_marij {
    int64_t natm;
    int64_t lmax;
    int64_t ncomp;
    int64_t ntens;
    int64_t n_far_pairs;
    int64_t *comp;        /* (ncomp, 3) multi-indices */
    int64_t *tcomp;       /* (ntens, 3) interaction tensor multi-indices up to 2*lmax + 2 */
    int64_t *tlo;         /* (ntens,) recurrence parent */
    int64_t *tld;         /* (ntens,) recurrence stride */
    int64_t *sum_idx;     /* (ncomp, ncomp) alpha + beta -> tensor index */
    double *parity;       /* (ncomp,) (-1)^|alpha| */
    double *extents;      /* (natm,) atomic Gaussian extents */
    int64_t *far_bnds;    /* (natm + 1,) CSR bounds of well-separated far-field atom pairs */
    int64_t *far_srcs;    /* (n_far_pairs,) source atom indices */
    double *atom_xyz;     /* (natm, 3) atomic coordinates */
} gdft_marij;

/* Return 1 if the multipole-accelerated RI-J (MARIJ) far-field partition is applicable for `natm` atoms at `xyz`, else 0. */
int gdft_fmm_marij_should_use(int64_t natm, const double *xyz);
/* Initialize a MARIJ far-field partition plan `mj` for `natm` atoms with coordinates `xyz`, shell `extents` (bohr), and order `lmax`; returns 0 on success. */
int gdft_fmm_marij_init(gdft_marij *mj, int64_t natm, const double *xyz, const double *extents, int64_t lmax);
/* Release all buffers owned by a MARIJ far-field plan `mj`. */
void gdft_fmm_marij_free(gdft_marij *mj);
/* Evaluate far-field Coulomb local expansions `atom_locs` and far-field energy `e_far` (Ha) from atomic multipoles `atom_moms`; returns 0 on success. */
int gdft_fmm_marij_coul(const gdft_marij *mj, const double *atom_moms, int nthreads, double *atom_locs, double *e_far);
/* Evaluate far-field MARIJ nuclear gradient `grad_far` (Ha/bohr) from atomic multipoles `atom_moms`; returns 0 on success. */
int gdft_fmm_marij_grad(const gdft_marij *mj, const double *atom_moms, int nthreads, double *grad_far);
/* Evaluate far-field MARIJ nuclear Hessian `hess_far` (Ha/bohr^2) from atomic multipoles `atom_moms`; returns 0 on success. */
int gdft_fmm_marij_hess(const gdft_marij *mj, const double *atom_moms, int nthreads, double *hess_far);


/* Solid-harmonic FMM (Lmax <= 12) for well-separated far-field point/multipole interactions and derivatives. */
int gdft_fmm_sh_coul(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const double *dipoles, const int64_t *far_bnds, const int64_t *far_srcs, int nthreads,
    double *phi_out, double *efield_out, double *e_far_out);
/* Compute far-field solid-harmonic electrostatic nuclear gradient `grad_out` (Ha/bohr) from monopoles and dipoles; returns 0 on success. */
int gdft_fmm_sh_grad(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const double *dipoles, const int64_t *far_bnds, const int64_t *far_srcs, int nthreads, double *grad_out);
/* Compute far-field solid-harmonic electrostatic nuclear Hessian `hess_out` (Ha/bohr^2) from atomic monopoles; returns 0 on success. */
int gdft_fmm_sh_hess(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const int64_t *far_bnds, const int64_t *far_srcs, int nthreads, double *hess_out);

/* Production MARI-J near-field RI + far-field FMM Coulomb build replacing dense far-field DF-J. */
int gdft_fmm_marij_coul_apply(const gdft_marij *mj, const void *blas, int64_t n, int64_t nfit,
    const double *dfb, const int64_t *ao_atm, const int64_t *aux_atm, const double *ovlp,
    const double *D, int nthreads, double *J_out);
/* Accumulate far-field MARIJ nuclear gradient into `grad_out` (Ha/bohr) from AO overlap `ovlp` and density matrix `D`; returns 0 on success. */
int gdft_fmm_marij_grad_apply(const gdft_marij *mj, int64_t n, const int64_t *ao_atm,
    const double *ovlp, const double *D, int nthreads, double *grad_out);
/* Accumulate far-field MARIJ nuclear Hessian into `hess_out` (Ha/bohr^2) from AO overlap `ovlp` and density matrix `D`; returns 0 on success. */
int gdft_fmm_marij_hess_apply(const gdft_marij *mj, int64_t n, const int64_t *ao_atm,
    const double *ovlp, const double *D, int nthreads, double *hess_out);

#ifdef __cplusplus
}
#endif
