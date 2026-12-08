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
/* Solve the dense PCM linear system for `count` right-hand sides iteratively to tolerance `tol`; returns 0 on success. */
int gdft_pcm_solve_iter(const void *blas, int64_t n, int64_t count, const double *mat, double *right, double tol, int maxit, int64_t trans);
/* Apply the PCM single-layer cavity operator S to vector `x`, writing `y` across `nthreads` threads. */
void gdft_pcm_s_matvec(const double *pts, const double *expn, const double *sw, int64_t n, int nthreads, const double *x, double *y);
/* Apply the PCM double-layer cavity operator D (or D^T when `trans` is non-zero) to `x`, writing `y`. */
void gdft_pcm_d_matvec(const double *pts, const double *nrms, const double *expn, const double *rad, int64_t n, int64_t trans, int nthreads, const double *x, double *y);
/* Apply the matrix-free PCM operator to `count` column vectors in-place in `vals` with scaling `scl`. */
void gdft_pcm_apply_mf(const double *pts, const double *nrms, const double *expn, const double *rad, const double *areas, int64_t n, int64_t count, double scl, int64_t trans, int nthreads, double *vals);
/* Solve the matrix-free CPCM or IEFPCM cavity linear system for `count` right-hand sides `rhs` to tolerance `tol`; returns 0 on success. */
int gdft_pcm_solve_mf(const double *pts, const double *nrms, const double *expn, const double *sw, const double *rad, const double *areas, int64_t n, int64_t count, int cpcm, double scl, int64_t trans, double tol, int maxit, int nthreads, double *rhs);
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

/* Evaluate SWIG cavity switching weights `sw` and count nonzero atom-point neighbor offsets `off`; returns 0 on success. */
int gdft_swig_sw_count(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad,
    const double *widths, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    double *sw, int64_t *off);

/* Populate sparse SWIG switching derivative tables `atm`, `rat`, and `curv` using neighbor offsets `off`; returns 0 on success. */
int gdft_swig_sw_fill(const double *pts, const int64_t *own, const double *ctrs, const double *inner_rad,
    const double *widths, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    const int64_t *off, int64_t *atm, double *rat, double *curv);

/* Evaluate ISWIG cavity switching weights `sw` and count nonzero atom-point neighbor offsets `off`; returns 0 on success. */
int gdft_iswig_sw_count(const double *pts, const int64_t *own, const double *ctrs, const double *rad,
    const double *expn, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    double *sw, int64_t *off);

/* Populate sparse ISWIG switching derivative tables `atm`, `rat`, and `curv` using neighbor offsets `off`; returns 0 on success. */
int gdft_iswig_sw_fill(const double *pts, const int64_t *own, const double *ctrs, const double *rad,
    const double *expn, double cut, int64_t npt, int64_t nsrc, int64_t natm_keep, int nthreads,
    const int64_t *off, int64_t *atm, double *rat, double *curv);

/* Accumulate sparse cavity switching nuclear gradient contributions into `out` (Ha/bohr) for `natom` atoms. */
void gdft_sw_grad_sparse(const double *pts, const int64_t *own, const double *ctrs, const double *wtd,
    const int64_t *off, const int64_t *atm, const double *rat, int64_t npt, int64_t natom, double *out);

/* Evaluate sparse derivatives of cavity switching weights `sw` with respect to nuclear coordinates into `out`. */
void gdft_switch_deriv_sparse(const double *pts, const int64_t *own, const double *ctrs, const double *sw,
    const int64_t *off, const int64_t *atm, const double *rat, int64_t npt, int64_t natom, int nthreads, double *out);

/* Accumulate sparse cavity switching nuclear Hessian contributions into `out` (Ha/bohr^2) for `natom` atoms. */
void gdft_sw_hess_sparse(const double *pts, const int64_t *owners, const double *ctrs, const double *wtd,
    const int64_t *off, const int64_t *atm, const double *rat, const double *curv, int64_t npt, int64_t natom,
    int nthreads, double *out);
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

enum {
    GDFT_SCRF_DDCOSMO = 6,
    GDFT_SCRF_DDPCM = 7
};

/**
 * @brief Sparse domain-decomposition COSMO/PCM cavity and spherical-harmonic operator context.
 */
typedef struct gdft_ddcosmo {
    int64_t natm;
    int lmax;
    int nlm;
    int ngrid;
    double eta;
    int is_ddpcm;
    int nthreads;
    double *ctrs;
    double *rad;
    double *pts_1sph;
    double *wts_1sph;
    double *ylm_1sph;
    double *fi;
    double *ui;
    double *part_w;
    int64_t *nbr_off;
    int64_t *nbr_idx;
    int64_t nnz;
    double *L_diag;
    double *L_inv_diag;
    double *L_off;
    double *A_diag;
    double *A_off;
} gdft_ddcosmo_t;

/**
 * @brief Evaluate orthonormal real regular solid harmonics r^l Y_l^m(r_hat) and optional 1st/2nd derivatives.
 * @param[in] x, y, z Cartesian coordinates of vector v.
 * @param[in] lmax Maximum angular momentum (0 <= lmax <= 12).
 * @param[out] rlm Solid harmonics, length (lmax+1)^2.
 * @param[out] drlm Optional first derivatives (3, nlm) row-major, or NULL.
 * @param[out] d2rlm Optional symmetric second derivatives (6, nlm) ordered (xx,xy,xz,yy,yz,zz), or NULL.
 */
void gdft_ddcosmo_solid_harm(double x, double y, double z, int lmax, double *rlm, double *drlm, double *d2rlm);

/**
 * @brief Evaluate smooth C^2 quintic ddCOSMO switching function chi_eta(t) and optional 1st/2nd derivatives.
 */
void gdft_ddcosmo_switch(double t, double eta, double *val, double *d1, double *d2);

/**
 * @brief Initialize sparse O(N) domain-decomposition COSMO/PCM context and assemble sparse L (and A for ddPCM).
 */
int gdft_ddcosmo_init(gdft_ddcosmo_t *ctx, int64_t natm, const double *ctrs, const double *rad, int lmax,
    double eta, int ngrid, const double *pts_1sph, const double *wts_1sph, int is_ddpcm, int nthreads);

/**
 * @brief Release all memory held by a gdft_ddcosmo_t context.
 */
void gdft_ddcosmo_free(gdft_ddcosmo_t *ctx);

/**
 * @brief Apply sparse block operator L (trans == 0) or L^T (trans != 0) to vector x in O(N) time.
 */
void gdft_ddcosmo_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y);

/**
 * @brief Solve L x = rhs (trans == 0) or L^T x = rhs (trans != 0) in O(N) time using Jacobi + DIIS.
 */
int gdft_ddcosmo_solve(const gdft_ddcosmo_t *ctx, const double *rhs, double *x, int trans, double tol,
    int maxit, int *niter_out);

/**
 * @brief Apply ddPCM dielectric operator (A + 2*pi*(eps+1)/(eps-1) I)^{-1} (A + 2*pi I) (or transpose) in O(N) time.
 */
int gdft_ddpcm_apply_A_ratio(const gdft_ddcosmo_t *ctx, double eps, const double *rhs, double *out,
    int trans, double tol, int maxit, int *niter_out);

/**
 * @brief Accumulate -scale * S^T (dL / dR_A) X into nuclear gradient grad (natm, 3) in O(N) time.
 */
void gdft_ddcosmo_grad_L(const gdft_ddcosmo_t *ctx, const double *S, const double *X, double scale, double *grad);

/**
 * @brief Accumulate switching-weight derivative contribution of scale * S . dPhi/dR into grad (natm, 3) in O(N) time.
 */
void gdft_ddcosmo_grad_ui(const gdft_ddcosmo_t *ctx, const double *S, const double *v_phi, double scale, double *grad);

/**
 * @brief Apply nuclear derivative (dL / dR_{atom,axis}) vec (or transpose) into out (natm * nlm) in O(1) time per atom.
 */
void gdft_ddcosmo_L1_vec(const gdft_ddcosmo_t *ctx, const double *vec, int trans, int64_t atom, int axis, double *out);

/**
 * @brief Accumulate -scale * S^T (d^2 L / (dR_A dR_B)) X into nuclear Hessian hess (natm, natm, 3, 3) in O(N) time.
 */
void gdft_ddcosmo_hess_L(const gdft_ddcosmo_t *ctx, const double *S, const double *X, double scale, double *hess);

#ifdef __cplusplus
}
#endif
