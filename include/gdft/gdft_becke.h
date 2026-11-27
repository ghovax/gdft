/* Kernels of src/integrals/becke.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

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
void gdft_becke(const float * pts, const int64_t * own, int64_t npt, const float * atoms, int64_t natom, const float * inv_dist, const float * adj, int64_t niter, float * out, int64_t nthreads);

#ifdef __cplusplus
}
#endif
