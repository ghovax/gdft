/* Kernels of src/integrals/ecp.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Evaluate real spherical harmonics @f$ Y_{\ell m}(\hat{\mathbf{r}}) @f$ without Condon-Shortley phase.
 *
 * Computes @f$ Y_{\ell m} @f$ for @f$ m = -\ell, \dots, +\ell @f$ on unit direction vectors @p dirs using associated Legendre recurrences, optionally scaled by quadrature weights @p ang_wt.
 * @param[in] ang_mom Angular momentum quantum number @f$ \ell \in [0, 20] @f$.
 * @param[in] dirs Unit direction vectors on the sphere, shape `(count, 3)` row-major.
 * @param[in] count Number of angular quadrature points.
 * @param[in] ang_wt Optional angular quadrature weights of length `count`, or `NULL` for unscaled harmonics.
 * @param[out] output Real spherical harmonic values, shape `(count, 2 * ang_mom + 1)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_harm(int64_t ang_mom, const double * dirs, int64_t count, const double * ang_wt, double * output, int64_t nthreads);
/**
 * @brief Generate 3D Cartesian quadrature points for active radial shells around an ECP center.
 *
 * Computes @f$ \mathbf{r}_{s, g} = \mathbf{R}_C + r_s \hat{\mathbf{u}}_g @f$ in bohr for each radial shell @f$ s @f$ and angular direction @f$ g @f$.
 * @param[in] center ECP atomic center coordinates in bohr, length 3.
 * @param[in] radii Active radial shell radii @f$ r_s @f$ in bohr, length `nsh`.
 * @param[in] dirs Unit angular quadrature directions @f$ \hat{\mathbf{u}}_g @f$, shape `(nang, 3)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per radial shell.
 * @param[out] output Quadrature point coordinates in bohr, shape `(nsh * nang, 3)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_pts(const double * ctr, const double * radii, const double * dirs, int64_t nsh, int64_t nang, double * output, int64_t nthreads);
/**
 * @brief Screen and compact radial ECP quadrature shells above a strength threshold.
 *
 * Retains radial shells where either @f$ |U_{\text{loc}}(r_s)| > \text{screening} @f$ or any projected channel @f$ |U_\ell(r_s)| > \text{screening} @f$, packing surviving radii, weights, and channel strengths.
 * @param[in] radii Radial grid points @f$ r_s @f$ in bohr, length `npts`.
 * @param[in] rad_wt Radial quadrature weights, length `npts`.
 * @param[in] npts Total number of radial grid points.
 * @param[in] local Local ECP radial potential values @f$ U_{\text{loc}}(r_s) @f$, length `npts`.
 * @param[in] proj Projected ECP radial channel values @f$ U_\ell(r_s) @f$, shape `(nch, npts)` row-major.
 * @param[in] nch Number of non-local angular momentum channels.
 * @param[in] screening Magnitude screening threshold.
 * @param[out] sh_radii Compacted active radial shell radii, length at most `npts`.
 * @param[out] sh_wts Compacted active radial quadrature weights, length at most `npts`.
 * @param[out] loc_str Compacted local potential strengths, length at most `npts`.
 * @param[out] active Per-shell flag (`1` if `|local| > screening`, else `0`), length at most `npts`.
 * @param[out] str Compacted projected channel strengths, shape `(nact, nch)` row-major.
 * @param[in] nthreads Thread count parameter (unused; loop is serial).
 * @return Number of surviving active radial shells (`nact`).
 */
int64_t gdft_ecp_act(const double * radii, const double * rad_wt, int64_t npts, const double * local, const double * proj, int64_t nch, double screen, double * sh_radii, double * sh_wts, double * loc_str, int8_t * act, double * str, int64_t nthreads);
/**
 * @brief Evaluate Gaussian-expanded local and projected radial ECP potentials on a radial grid.
 *
 * Accumulates @f$ U_\ell(r) = \sum_k d_k r^{n_k - 2} e^{-\zeta_k r^2} @f$ into @p local for @f$ \ell = \text{local\_angular} @f$ and into @p proj for each channel in @p channels.
 * @param[in] angular Angular momentum @f$ \ell_k @f$ of each Gaussian ECP term, length `term_count`.
 * @param[in] powers Radial power @f$ n_k @f$ of each term (contributes @f$ r^{n_k - 2} @f$), length `term_count`.
 * @param[in] expn Gaussian exponents @f$ \zeta_k @f$ in bohr@f$^{-2}@f$, length `term_count`.
 * @param[in] coeff Expansion coefficients @f$ d_k @f$ in Hartree, length `term_count`.
 * @param[in] term_count Number of Gaussian ECP terms.
 * @param[in] radii Radial grid distances @f$ r @f$ in bohr, length `npts`.
 * @param[in] npts Number of radial points.
 * @param[in] local_ang Angular momentum index designated as the local ECP channel.
 * @param[in] channels Non-local channel angular momenta to evaluate, length `nch`.
 * @param[in] nch Number of non-local channels.
 * @param[out] local Evaluated local potential @f$ U_{\text{loc}}(r) @f$, length `npts`.
 * @param[out] proj Evaluated non-local channel potentials @f$ U_\ell(r) @f$, shape `(nch, npts)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_radial(const int64_t * ang, const int64_t * powers, const double * expn, const double * coeff, int64_t term_count, const double * radii, int64_t npts, int64_t local_ang, const int64_t * chans, int64_t nch, double * local, double * proj, int64_t nthreads);
/**
 * @brief Scatter selected AO basis value/derivative rows into full-basis grid arrays.
 *
 * Copies `values[ord, row, :]` into `output[ord, indices[row], :]` for each derivative order and selected basis function.
 * @param[in] values Compact AO values, shape `(order_count, selected, points)` row-major.
 * @param[in] indices Global AO indices for each selected row, length `selected`.
 * @param[in] order_count Number of derivative components/orders.
 * @param[in] selected Number of selected AO functions.
 * @param[in] n Total number of AO basis functions.
 * @param[in] points Number of quadrature points per function.
 * @param[out] output Zero-initialized full AO value tensor, shape `(order_count, n, points)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_scatter(const double * vals, const int64_t * idxs, int64_t order_count, int64_t sel, int64_t n, int64_t pts, double * output, int64_t nthreads);
/**
 * @brief Accumulate one ECP center's quadrature contribution into the AO core Hamiltonian.
 *
 * Integrates local @f$ w_s U_{\text{loc}}(r_s) \sum_g w_g \chi_\mu \chi_\nu @f$ and projected @f$ w_s U_\ell(r_s) \sum_m (\sum_g w_g \chi_\mu Y_{\ell m})(\sum_{g'} w_{g'} \chi_\nu Y_{\ell m}) @f$ terms into @p matrix.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO basis values at quadrature points, shape `(n, nsh * nang)` row-major.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths @f$ U_{\text{loc}}(r_s) @f$, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics @f$ w_g Y_{\ell m}(\hat{\mathbf{u}}_g) @f$, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] matrix AO ECP potential matrix in Hartree accumulated in place, shape `(n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_ecp_cmat(const void * blas, const double * vals, const double * ang_wt, const double * loc_str, const int8_t * act, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * mat, int64_t nthreads);
/**
 * @brief Symmetrize a square double-precision matrix in place.
 *
 * Replaces @f$ M_{ij} @f$ and @f$ M_{ji} @f$ with @f$ \tfrac{1}{2}(M_{ij} + M_{ji}) @f$ for all @f$ i < j @f$.
 * @param[in,out] matrix Square matrix of shape `(n, n)` row-major.
 * @param[in] n Matrix dimension.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ecp_sym(double * mat, int64_t n, int64_t nthreads);
/**
 * @brief Accumulate bra-derivative ECP quadrature gradient rows for one center.
 *
 * Computes @f$ \text{rows}_{\mu, x} \mathrel{-}= 2 \sum_{s, g} (\partial_x \chi_\mu) [w_s U_{\text{loc}} w_g (\chi^\top D)_g + \sum_{\ell m} w_s U_\ell (D Y_{\ell m}) Y_{\ell m}] @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO values and first derivatives `(phi, d_x, d_y, d_z)`, shape `(4, n, nsh * nang)`.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] rows Per-AO Cartesian gradient rows accumulated in place, shape `(n, 3)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_cgrad(const void * blas, const double * vals, const double * ang_wt, const double * loc_str, const int8_t * act, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * dens, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * rows, int64_t nthreads);
/**
 * @brief Evaluate first- and second-derivative AO ECP quadrature intermediates for one center.
 *
 * Computes @f$ \langle \partial_x \chi_\mu | U_{\text{ECP}} | \chi_\nu \rangle @f$ (`bra_i0`), @f$ \langle \partial_x \chi_\mu | U_{\text{ECP}} | \partial_y \chi_\nu \rangle @f$ (`bra_ket`), and density-contracted diagonal second derivatives (`bra_bra`).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] values AO values, first derivatives, and second derivatives (10 components), shape `(10, n, nsh * nang)`.
 * @param[in] ang_wt Angular quadrature weights, length `nang`.
 * @param[in] loc_str Active-shell local ECP strengths, length `nsh`.
 * @param[in] active Per-shell local activity flags, length `nsh`.
 * @param[in] rad_wt Active-shell radial quadrature weights, length `nsh`.
 * @param[in] str Active-shell projected channel strengths, shape `(nsh, nch)` row-major.
 * @param[in] ylm Weighted real spherical harmonics, shape `(nang, harm_ld)` row-major.
 * @param[in] harm_off Prefix-sum offsets into `ylm` columns per channel, length `nch + 1`.
 * @param[in] harm_ld Leading dimension of `ylm`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] nsh Number of active radial shells.
 * @param[in] nang Number of angular points per shell.
 * @param[in] nch Number of projected angular channels.
 * @param[in] n Number of AO basis functions.
 * @param[out] bra_i0 First-bra ECP derivative matrices, shape `(3, n, n)` row-major.
 * @param[out] bra_ket Mixed bra-ket ECP second-derivative matrices, shape `(3, 3, n, n)` row-major.
 * @param[out] bra_bra Density-contracted bra-bra second-derivative rows, shape `(n, 9)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_chess(const void * blas, const double * vals, const double * ang_wt, const double * loc_str, const int8_t * act, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * dens, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * bra_i0, double * bra_ket, double * bra_bra, int64_t nthreads);
/**
 * @brief Reduce per-AO ECP gradient rows into atomic Cartesian forces using translational invariance.
 *
 * Accumulates `rows[i, :]` onto non-center atoms `ao_atm[i] != ctr_atom` and assigns the negated total @f$ -\sum_{A \neq C} \mathbf{F}_A @f$ to `ctr_atom`.
 * @param[in] rows Per-AO gradient contributions from `gdft_ecp_cgrad`, shape `(n, 3)` row-major.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] ctr_atom Atom index of the ECP center.
 * @param[in,out] grad Nuclear ECP gradient in Hartree/bohr accumulated in place, shape `(natom, 3)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_agrad(const double * rows, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t ctr_atom, double * grad, int64_t nthreads);
/**
 * @brief Assemble one ECP center's nuclear Hessian and AO first-derivative matrices.
 *
 * Maps off-center `bra_bra` and density-weighted `bra_ket` terms into `hessian` and symmetrized off-center `bra_i0` into `derivatives`, recovering the ECP center's rows and columns by translational invariance.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (unused).
 * @param[in] bra_i0 First-bra ECP derivative matrices from `gdft_ecp_chess`, shape `(3, n, n)`.
 * @param[in] bra_ket Mixed bra-ket second-derivative matrices from `gdft_ecp_chess`, shape `(3, 3, n, n)`.
 * @param[in] bra_bra Density-contracted bra-bra second-derivative rows from `gdft_ecp_chess`, shape `(n, 9)`.
 * @param[in] density AO density matrix @f$ D_{\mu\nu} @f$, shape `(n, n)` row-major.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] ctr_atom Atom index of the ECP center.
 * @param[in,out] hessian Nuclear Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)`.
 * @param[in,out] derivatives AO ECP first-derivative matrices accumulated in place, shape `(natom, 3, n, n)`.
 * @param[in] nthreads Thread count parameter (unused).
 */
void gdft_ecp_hprep(const void * blas, const double * bra_i0, const double * bra_ket, const double * bra_bra, const double * dens, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t ctr_atom, double * hess, double * derivs, int64_t nthreads);

#ifdef __cplusplus
}
#endif
