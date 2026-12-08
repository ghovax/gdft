/* Kernels of src/integrals/becke.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute Becke fuzzy-Voronoi molecular quadrature partition weights.
 *
 * Evaluates atomic cell functions @f$ P_A(\mathbf{r}) = \prod_{B \neq A} s(\mu_{AB}(\mathbf{r})) @f$ using the heteronuclear confocal coordinate @f$ \mu_{AB} = (r_A - r_B)/R_{AB} + a_{AB}(1 - ((r_A - r_B)/R_{AB})^2) @f$ and @p niter iterations of the smoothing polynomial @f$ p(\mu) = \tfrac{3}{2}\mu - \tfrac{1}{2}\mu^3 @f$, @f$ s(\mu) = \tfrac{1}{2}(1 - p^{(k)}(\mu)) @f$, returning @f$ w_i = P_{\text{owners}[i]}(\mathbf{r}_i) / \sum_A P_A(\mathbf{r}_i) @f$.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] owners Parent atom index in `[0, natom)` for each grid point, length `npoint`.
 * @param[in] npoint Number of quadrature grid points.
 * @param[in] atoms Nuclear Cartesian coordinates in bohr, shape `(natom, 3)` row-major.
 * @param[in] natom Number of atoms.
 * @param[in] inv_dist Reciprocal internuclear distances @f$ 1/R_{AB} @f$ in bohr@f$^{-1}@f$, shape `(natom, natom)` row-major.
 * @param[in] adjustment Becke atomic-size adjustment parameters @f$ a_{AB} @f$, shape `(natom, natom)` row-major.
 * @param[in] niter Number of polynomial smoothing iterations (typically 3).
 * @param[out] out Normalized Becke partition weights of length `npoint`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_becke(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter, double *out, int64_t nthreads);

/* First derivatives dw[(3*C + a)*npt + p] of Becke quadrature weights w_p = rad_wts[p] * W_own(r_p) for a block of points. */
void gdft_becke_pts_d1(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter, double *dw);

/* Accumulate sum_p (dw_p / dR_{C,a}) * vals[p] into grad[3*C + a]. */
void gdft_becke_grad(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter,
    const double *vals, double *grad, int64_t nthreads);

/* Accumulate sum_p (d^2 w_p / (dR_{C,a} dR_{D,b})) * vals[p] into hess[((C*natom + D)*3 + a)*3 + b]. */
void gdft_becke_hess(const double *pts, const int64_t *own, const double *rad_wts, int64_t npt,
    const double *atoms, int64_t natom, const double *inv_dist, const double *adj, int64_t niter,
    const double *vals, double *hess, int64_t nthreads);


/* Compute Becke nuclear partition weights for `npt` grid points using octree spatial screening across `nthreads` threads. */
void gdft_becke_octree(const double *pts, const int64_t *own, int64_t npt, const double *atoms, int64_t natom,
    const double *inv_dist, const double *adj, int64_t niter, double *out, int64_t nthreads);

#ifdef __cplusplus
}
#endif
