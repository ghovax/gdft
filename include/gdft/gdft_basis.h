/* Kernels of src/basis.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Allocate and initialize a compiled GTO basis evaluation plan.
 *
 * Stores a copy of the caller-owned `gdft_bas` descriptor, precomputes derivative component counts up to @p order, and allocates scratch index arrays for shell and function screening.
 * @param[in] record Pointer to a populated `gdft_bas` struct whose backing arrays outlive the plan.
 * @param[in] order Maximum Cartesian derivative order in `[0, 7]`.
 * @param[in] comp0 Lowest derivative component index consumed by the caller (clamped to `>= 0`).
 * @return Newly allocated `gdft_bas_plan` handle, or `NULL` if `order` is out of range or allocation fails.
 */
void * gdft_bas_new(const void * record, int order, int comp0);
/**
 * @brief Free a basis evaluation plan allocated by `gdft_bas_new`.
 *
 * Releases the internal screening arrays and the plan struct itself; safe to call with `NULL`.
 * @param[in,out] plan Pointer to the `gdft_bas_plan` to destroy (or `NULL`).
 */
void gdft_bas_free(void * plan);
/**
 * @brief Screen GTO shells against a grid-point block bounding sphere.
 *
 * Computes the centroid and radius @f$ R @f$ of @p points and retains shells satisfying @f$ \alpha_{\min} \max(0, \|\mathbf{r}_s - \mathbf{c}\| - R)^2 \le \text{exp\_cut} @f$, populating the plan's active shell/function lists and widest-atom count.
 * @param[in,out] plan Basis evaluation plan updated with the active shell/function lists.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points in the block.
 * @return Number of active AO basis functions (`nactive`) surviving screening.
 */
int64_t gdft_bas_scr(void * plan, const float * pts, int64_t npt);
/**
 * @brief Return the active shell index array from the last screening pass.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Borrowed pointer to the array of `nact_sh` active shell indices.
 */
const int64_t * gdft_bas_sh(const void * plan);
/**
 * @brief Return the active global AO function index array from the last screening pass.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Borrowed pointer to the array of `nactive` global AO indices.
 */
const int64_t * gdft_bas_fn(const void * plan);
/**
 * @brief Return the maximum number of active AO functions on any single atom.
 * @param[in] plan Basis evaluation plan previously screened with `gdft_bas_scr`.
 * @return Maximum active function count on a single atom from the last `gdft_bas_scr` call.
 */
int64_t gdft_bas_maxatm(const void * plan);
/**
 * @brief Evaluate active GTO basis functions and Cartesian derivatives on a grid-point block.
 *
 * Computes @f$ \phi_\mu(\mathbf{r}_p) @f$ and its Cartesian derivatives up to the plan's order for all active functions from `gdft_bas_scr` across @p npoint points in parallel.
 * @param[in] plan Screened `gdft_bas_plan` handle.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width (clamped to `[1, 256]`).
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Output tensor of shape `(ncomponent, nactive, npoint)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_bas_eval(void * plan, const float * pts, int64_t npt, int64_t width, int nthreads, float * out);
/**
 * @brief Evaluate basis derivatives on the fly and project against XC grid densities/gradients.
 *
 * Fuses GTO evaluation with grid contraction to accumulate first- or second-derivative XC nuclear gradient/Hessian contributions without materializing the full basis tensor.
 * @param[in] plan Screened `gdft_bas_plan` handle.
 * @param[in] points Grid point Cartesian coordinates in bohr, shape `(npoint, 3)` row-major.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width (clamped to `[1, 256]`).
 * @param[in] splits Component-to-axis/pair mapping table indexed by derivative component.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] gradient Orbital-grid first-derivative target array of shape `(nspin, nactive, npoint)`.
 * @param[in] hessian Optional orbital-grid second-derivative target array of shape `(nspin, nactive, npoint)`, or `NULL`.
 * @param[in] weights Grid GGA gradient weights of shape `(nspin, 3, npoint)`.
 * @param[in] axis_tgts Optional axis-resolved target array of shape `(nspin, 3, nactive, npoint)`, or `NULL`.
 * @param[in] h1 Non-zero to accumulate 6 symmetric second-derivative rows; 0 for 3 first-derivative rows.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Reduced projection output of shape `(3, nactive)` if `h1 == 0`, or `(6, nactive)` otherwise.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_bas_proj(void * plan, const float * pts, int64_t npt, int64_t width, const int64_t * splits, int nspin, const float * grad, const float * hess, const float * wts, const float * axis_tgts, int h1, int nthreads, float * out);

#ifdef __cplusplus
}
#endif
