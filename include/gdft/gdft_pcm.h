/* Kernels of src/pcm.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute per-point PCM single-layer Coulomb forces between surface charges.
 *
 * Evaluates @f$ \mathbf{F}_i = \sum_j (q^{(1)}_i q^{(2)}_j + q^{(2)}_i q^{(1)}_j) \nabla_i G_{ij} @f$ for Gaussian-smeared PCM surface tesserae.
 * @param[in] points Cavity surface tesserae coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_i @f$ in bohr@f$^{-1}@f$, length `n`.
 * @param[in] h0 First surface charge/potential vector @f$ q^{(1)} @f$, length `n`.
 * @param[in] h1 Second surface charge/potential vector @f$ q^{(2)} @f$, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Per-point force vectors, shape `(n, 3)` row-major.
 */
void gdft_coul_frc(const double *pts, const double *expn, const double *h0, const double *h1, int64_t n, int nthreads, double *out);
/**
 * @brief Compute per-point PCM double-layer forces between surface charges and dipoles.
 * @param[in] points Cavity surface tesserae coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)` row-major.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] h0 First surface vector, length `n`.
 * @param[in] h1 Second surface vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Per-point double-layer force vectors, shape `(n, 3)` row-major.
 */
void gdft_dl_frc(const double *pts, const double *nrms, const double *expn, const double *h0, const double *h1, int64_t n, int nthreads, double *out);
/**
 * @brief Accumulate second-derivative PCM Coulomb operator contributions into the nuclear Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each surface point, length `n`.
 * @param[in] h0 First surface charge vector, length `n`.
 * @param[in] h1 Second surface charge vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_coul_hess(const double *pts, const double *expn, const int64_t *own, const double *h0, const double *h1, int64_t n, int64_t natom, int nthreads, double *out);
/**
 * @brief Accumulate second-derivative PCM double-layer operator contributions into the nuclear Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each surface point, length `n`.
 * @param[in] h0 First surface vector, length `n`.
 * @param[in] h1 Second surface vector, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_dl_hess(const double *pts, const double *nrms, const double *expn, const int64_t *own, const double *h0, const double *h1, int64_t n, int64_t natom, int nthreads, double *out);
/**
 * @brief Compute the LU factorization of the PCM system matrix via `sgetrf`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgetrf`).
 * @param[in] n Number of cavity surface points (matrix dimension).
 * @param[in] mat PCM system matrix, shape `(n, n)` row-major.
 * @param[out] facs LU factors overwritten in place, shape `(n, n)`.
 * @param[out] pivots Pivot indices from `sgetrf`, length `n`.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_pcm_fac(const void *blas, int64_t n, const double *mat, double *facs, int64_t *pivots);
/**
 * @brief Solve a linear system using LU factors from `gdft_pcm_fac` via `sgetrs`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgetrs`).
 * @param[in] n Matrix dimension.
 * @param[in] count Number of right-hand side columns.
 * @param[in] facs LU factors from `gdft_pcm_fac`, shape `(n, n)`.
 * @param[in] pivots Pivot indices from `gdft_pcm_fac`, length `n`.
 * @param[in,out] right Right-hand side matrix overwritten with solution, shape `(count, n)` or `(n, count)`.
 * @param[in] trans 0 to solve @f$ A x = b @f$ of the row-major matrix given to `gdft_pcm_fac`; non-zero to solve
 * @f$ A^\top x = b @f$.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_pcm_solve(const void *blas, int64_t n, int64_t count, const double *facs, const int64_t *pivots, double *right, int64_t trans);
int gdft_pcm_solve_iter(const void *blas, int64_t n, int64_t count, const double *mat, double *right, double tol, int maxit, int64_t trans);
/**
 * @brief Evaluate the Gaussian-smeared nuclear electrostatic potential at PCM cavity points.
 *
 * Computes @f$ V_{\text{nuc}}(\mathbf{r}_p) = \sum_A Z_A \operatorname{erf}(\zeta_p r_{pA}) / r_{pA} @f$ in Hartree/@f$e@f$.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_p @f$, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Nuclear electrostatic potential at each point, length `npoint`.
 */
void gdft_nuc_vpot(const double *pts, const double *expn, const double *ctrs, const double *chgs, int64_t npt, int64_t natom, int nthreads, double *out);
/**
 * @brief Compute nuclear and cavity-point forces from the nuclear-PCM interaction.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges @f$ Z_A @f$, length `natom`.
 * @param[in] wts Apparent surface charge weights @f$ q_p @f$, length `npoint`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[out] atom_rows Forces on nuclei, shape `(natom, 3)` row-major.
 * @param[out] pt_rows Forces on cavity points, shape `(npoint, 3)` row-major.
 */
void gdft_nuc_frc(const double *pts, const double *expn, const double *ctrs, const double *chgs, const double *wts, int64_t npt, int64_t natom, double *atom_rows, double *pt_rows);
/**
 * @brief Evaluate first nuclear derivatives of the nuclear electrostatic potential at cavity points.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] owners Parent atom index for each cavity point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges, length `natom`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Nuclear potential derivatives @f$ \partial V_p / \partial R_{Ax} @f$, shape `(3 * natom, npoint)`.
 */
void gdft_nuc_v1(const double *pts, const double *expn, const int64_t *own, const double *ctrs, const double *chgs, int64_t npt, int64_t natom, int nthreads, double *out);
/**
 * @brief Accumulate second nuclear derivatives of the nuclear-PCM interaction into the Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] owners Parent atom index for each cavity point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] chgs Nuclear charges, length `natom`.
 * @param[in] wts Apparent surface charge weights, length `npoint`.
 * @param[in] npoint Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_nuc_vh(const double *pts, const double *expn, const int64_t *own, const double *ctrs, const double *chgs, const double *wts, int64_t npt, int64_t natom, int nthreads, double *out);
/**
 * @brief Build the Gaussian-smeared PCM single-layer Coulomb matrix @f$ S_{ij} @f$.
 *
 * Evaluates @f$ S_{ij} = \operatorname{erf}(\xi_{ij} r_{ij}) / r_{ij} @f$ off-diagonal and @f$ \sqrt{2/\pi}\,\zeta_i / \text{sw}_i @f$ on the diagonal.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents @f$ \zeta_i @f$, length `n`.
 * @param[in] sw Switching function values @f$ F_i @f$ (SWIG/ISWIG), length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Symmetric Coulomb matrix @f$ S @f$, shape `(n, n)` row-major.
 */
void gdft_coul_op(const double *pts, const double *expn, const double *sw, int64_t n, int nthreads, double *output);
/**
 * @brief Build the Gaussian-smeared PCM double-layer (normal-derivative) matrix @f$ D_{ij} @f$.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] rad Parent sphere radii in bohr for diagonal self-terms, length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Double-layer matrix @f$ D @f$, shape `(n, n)` row-major.
 */
void gdft_dl_op(const double *pts, const double *nrms, const double *expn, const double *rad, int64_t n, int nthreads, double *output);
/**
 * @brief Evaluate SWIG polynomial switching functions, log-gradients, and curvatures for cavity points.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent sphere/atom index for each point, length `npoint`.
 * @param[in] ctrs Sphere center coordinates in bohr, shape `(natom, 3)`.
 * @param[in] inner_rad Inner switching radii in bohr, length `natom`.
 * @param[in] widths Switching shell widths in bohr, length `natom`.
 * @param[in] cut Switching cutoff threshold below which points are zeroed.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of spheres/atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[out] ratios Log-derivative radial factors @f$ (1/r)\,\partial \ln F_p / \partial r @f$, shape `(npoint, natom)`.
 * @param[out] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 */
void gdft_swig_sw(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad, const double *widths, double cut, int64_t npt, int64_t natom, int nthreads, double *sw, double *ratios, double *curv);
/**
 * @brief Evaluate ISWIG error-function switching functions, log-gradients, and curvatures.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent sphere/atom index for each point, length `npoint`.
 * @param[in] ctrs Sphere center coordinates in bohr, shape `(natom, 3)`.
 * @param[in] rad Sphere radii in bohr, length `natom`.
 * @param[in] expn Gaussian smearing exponents, length `npoint`.
 * @param[in] cut Switching cutoff threshold.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of spheres/atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[out] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[out] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 */
void gdft_iswig_sw(const double *pts, const int64_t *own, const double *ctrs, const double *rad, const double *expn, double cut, int64_t npt, int64_t natom, int nthreads, double *sw, double *ratios, double *curv);
/**
 * @brief Compute nuclear gradient contributions from the PCM cavity switching function.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] weighted Weighted switching sensitivity per point, length `npoint`.
 * @param[in] ratios Log-derivative radial factors from `gdft_swig_sw`/`gdft_iswig_sw`, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[out] out Switching-function nuclear gradient, shape `(natom, 3)` row-major.
 */
void gdft_sw_grad(const double *pts, const int64_t *own, const double *ctrs, const double *wtd, const double *ratios, int64_t npt, int64_t natom, double *out);
/**
 * @brief Evaluate nuclear derivatives @f$ \partial F_p / \partial R_{Ax} @f$ of the switching function.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] sw Switching function values @f$ F_p @f$, length `npoint`.
 * @param[in] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Switching derivatives, shape `(3 * natom, npoint)` row-major.
 */
void gdft_switch_deriv(const double *pts, const int64_t *own, const double *ctrs, const double *sw, const double *ratios, int64_t npt, int64_t natom, int nthreads, double *out);
/**
 * @brief Accumulate second nuclear derivatives of the PCM switching function into the Hessian.
 * @param[in] points Cavity surface coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] owners Parent atom index for each point, length `npoint`.
 * @param[in] ctrs Nuclear coordinates in bohr, shape `(natom, 3)`.
 * @param[in] weighted Weighted switching sensitivity per point, length `npoint`.
 * @param[in] ratios Log-derivative radial factors, shape `(npoint, natom)`.
 * @param[in] curv Second-derivative curvature factors, shape `(npoint, natom)`.
 * @param[in] npoint Number of cavity points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] out Nuclear Hessian accumulated in place, shape `(natom, natom, 3, 3)`.
 */
void gdft_sw_hess(const double *pts, const int64_t *own, const double *ctrs, const double *wtd, const double *ratios, const double *curv, int64_t npt, int64_t natom, int nthreads, double *out);
/**
 * @brief Assemble the IEF-PCM system matrix @f$ K = S - \text{scl} \cdot D A S @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of cavity surface points.
 * @param[in] coul Single-layer Coulomb matrix @f$ S @f$, shape `(n, n)`.
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas @f$ A_i @f$ in bohr@f$^2@f$, length `n`.
 * @param[in] scl Dielectric factor @f$ (\varepsilon - 1) / (2\pi(\varepsilon + 1)) @f$.
 * @param[out] out IEF-PCM system matrix @f$ K @f$, shape `(n, n)` row-major.
 */
void gdft_pcm_system(const void *blas, int64_t n, const double *coul, const double *dl, const double *areas, double scl, double *out);
/**
 * @brief Assemble the IEF-PCM right-hand-side reaction operator @f$ R_{ij} = \frac{\text{scl}}{2\pi} D_{ij} A_j - \text{scl}\,\delta_{ij} @f$.
 * @param[in] n Number of cavity surface points.
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas @f$ A_j @f$, length `n`.
 * @param[in] scl Dielectric factor @f$ (\varepsilon - 1) / (\varepsilon + 1) @f$.
 * @param[out] out IEF-PCM reaction operator matrix @f$ R @f$, shape `(n, n)` row-major.
 */
void gdft_pcm_rxn(int64_t n, const double *dl, const double *areas, double scl, double *out);
/**
 * @brief Apply the IEF-PCM reaction operator @f$ R @f$ (or @f$ R^\top @f$) in place to surface potential/charge vectors.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of cavity surface points.
 * @param[in] count Number of vectors (rows of `vals`).
 * @param[in] dl Double-layer matrix @f$ D @f$, shape `(n, n)`.
 * @param[in] areas Tesserae surface areas, length `n`.
 * @param[in] scl Dielectric scaling factor.
 * @param[in] trans Non-zero to apply @f$ R^\top @f$; 0 to apply @f$ R @f$.
 * @param[in,out] vals Vectors transformed in place, shape `(count, n)` row-major.
 */
void gdft_pcm_apply(const void *blas, int64_t n, int64_t count, const double *dl, const double *areas, double scl, int64_t trans, double *vals);
/**
 * @brief Compute matrix-vector product @f$ \text{out} = \alpha \operatorname{op}(\text{mat}) \text{vec} + \beta \text{out} @f$ via `sgemm`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Matrix dimension.
 * @param[in] mat Square matrix, shape `(n, n)` row-major.
 * @param[in] vec Input vector, length `n`.
 * @param[in] alpha Scalar multiplier on the matrix product.
 * @param[in] beta Scalar multiplier on the existing `out` vector.
 * @param[in] trans Non-zero to transpose `mat`.
 * @param[in,out] out Output vector, length `n`.
 */
void gdft_pcm_mul(const void *blas, int64_t n, const double *mat, const double *vec, double alpha, double beta, int64_t trans, double *out);
/**
 * @brief Contract nuclear derivatives of the PCM Coulomb matrix @f$ S @f$ with a surface vector.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each point, length `n`.
 * @param[in] vec Surface vector of length `n`.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Derivative contractions @f$ (\partial S / \partial R_{Ax}) v @f$, shape `(3 * natom, n)`.
 */
void gdft_coul_vec(const double *pts, const double *expn, const int64_t *own, const double *vec, int64_t n, int64_t natom, int nthreads, double *out);
/**
 * @brief Contract nuclear derivatives of the PCM double-layer matrix @f$ D @f$ (or @f$ D^\top @f$) with a surface vector.
 * @param[in] points Cavity surface coordinates in bohr, shape `(n, 3)`.
 * @param[in] normals Outward unit surface normal vectors, shape `(n, 3)`.
 * @param[in] expn Gaussian smearing exponents, length `n`.
 * @param[in] owners Parent atom index for each point, length `n`.
 * @param[in] vec Surface vector of length `n`.
 * @param[in] trans Non-zero to contract @f$ \partial D^\top / \partial R_{Ax} @f$; 0 for @f$ \partial D / \partial R_{Ax} @f$.
 * @param[in] n Number of cavity surface points.
 * @param[in] natom Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] out Derivative contractions, shape `(3 * natom, n)`.
 */
void gdft_dl_vec(const double *pts, const double *nrms, const double *expn, const int64_t *own, const double *vec, int64_t trans, int64_t n, int64_t natom, int nthreads, double *out);

#ifdef __cplusplus
}
#endif
