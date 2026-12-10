/* Kernels of src/xc.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Form linear combinations of basis derivative components across grid points.
 *
 * Computes @f$ \text{out}[i, f, p] = \sum_{k=0}^{\text{ncomp}-1} \text{vals}[k, f, p]\,\text{weights}[i, k, p] @f$.
 * @param[in] vals Basis values and derivatives, shape `(ncomp, nf, np)` row-major.
 * @param[in] ncomp Number of derivative components.
 * @param[in] nf Number of active basis functions.
 * @param[in] np Number of grid points.
 * @param[in] weights Combination weights, shape `(nitem, ncomp, np)` row-major.
 * @param[in] nitem Number of output linear combinations.
 * @param[out] out Combined function arrays, shape `(nitem, nf, np)` row-major.
 */
void gdft_xc_combine(const double *vals, int64_t ncomp, int64_t nf, int64_t np, const double *wts, int64_t nitem, double *out);
/**
 * @brief Scatter-add active sub-blocks into full square AO matrices.
 *
 * Accumulates `tgt[c, idx[i], idx[j]] += blk[c, i, j]` for each matrix `c` in `[0, count)`.
 * @param[in,out] tgt Target full AO matrices, shape `(count, n, n)` row-major.
 * @param[in] n Total number of AO basis functions.
 * @param[in] idx Global AO indices of the active subset, length `m`.
 * @param[in] m Number of active AO functions in the block.
 * @param[in] blk Active sub-blocks to scatter-add, shape `(count, m, m)` row-major.
 * @param[in] count Number of matrices in the stack.
 */
void gdft_xc_sadd(double *tgt, int64_t n, const int64_t *idx, int64_t m, const double *blk, int64_t count);
/**
 * @brief Evaluate electron density @f$ \rho @f$, gradient @f$ \nabla\rho @f$, and kinetic energy density @f$ \tau @f$ on a DFT grid.
 *
 * Streams over grid blocks in parallel, evaluates active AOs, and contracts with @p density up to derivative @p level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nmat Number of density matrices (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nmat, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] output Grid density quantities `(rho, gx, gy, gz, tau)`, shape `(nmat, 5, npoint)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_dens(const void *basis, const void *grid, const void *blas, int64_t nmat, int level, const double *dens, int nthreads, double *output);
/**
 * @brief Evaluate a given list of active GTO shells and derivatives on a grid-point block.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] points Grid point coordinates in bohr, shape `(3, npoint)`.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width.
 * @param[in] order Maximum Cartesian derivative order.
 * @param[in] shells Active shell indices, length `nact_sh`.
 * @param[in] nact_sh Number of active shells.
 * @param[in] nactive Total number of active AO functions across `shells`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Evaluated AO values and derivatives, shape `(ncomp, nactive, npoint)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_bas_eval(const void *b, const double *pts, int64_t npt, int64_t width, int order, const int64_t *shs, int64_t nact_sh, int64_t nact, int nthreads, double *out);
/**
 * @brief Evaluate active GTO derivatives on the fly and project against XC grid targets.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] points Grid point coordinates in bohr, shape `(npoint, 3)`.
 * @param[in] npoint Number of grid points.
 * @param[in] width Preferred point batch width.
 * @param[in] order Maximum Cartesian derivative order.
 * @param[in] h1 Non-zero to accumulate 6 second-derivative rows; 0 for 3 first-derivative rows.
 * @param[in] shells Active shell indices, length `nact_sh`.
 * @param[in] nact_sh Number of active shells.
 * @param[in] nactive Number of active AO functions.
 * @param[in] axes Component-to-axis/pair mapping table.
 * @param[in] nspin Number of spin channels.
 * @param[in] gradient Orbital-grid first-derivative target array, shape `(nspin, nactive, npoint)`.
 * @param[in] hessian Optional orbital-grid second-derivative target array, or `NULL`.
 * @param[in] weights Grid GGA gradient weights, shape `(nspin, 3, npoint)`.
 * @param[in] axis_tgts Optional axis-resolved target array, or `NULL`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Reduced projection output, shape `(3, nactive)` or `(6, nactive)`.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_bas_proj(const void *b, const double *pts, int64_t npt, int64_t width, int order, int h1, const int64_t *shs, int64_t nact_sh, int64_t nact, const int64_t *axes, int64_t nspin, const double *grad, const double *hess, const double *wts, const double *axis_tgts, int nthreads, double *out);
/**
 * @brief Evaluate exchange-correlation energy density and functional derivatives via libxc.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] np Number of grid points.
 * @param[in] rho Electron spin densities, shape `(nspin, np)`.
 * @param[in] sigma Contracted density gradients @f$ \nabla\rho_\alpha \cdot \nabla\rho_\beta @f$, shape `(1 or 3, np)` (or `NULL` for LDA).
 * @param[in] tau Kinetic energy density @f$ \tau @f$, shape `(nspin, np)` (or `NULL` for LDA/GGA).
 * @param[out] exc Energy density per electron @f$ \epsilon_{\text{xc}} @f$ in Hartree, length `np`.
 * @param[out] vr First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \rho_\sigma @f$, shape `(nspin, np)`.
 * @param[out] vs First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \sigma @f$, shape `(1 or 3, np)` (or `NULL` for LDA).
 * @param[out] vt First derivative @f$ \partial (\rho\epsilon_{\text{xc}}) / \partial \tau_\sigma @f$, shape `(nspin, np)` (or `NULL` for LDA/GGA).
 * @param[in] nthreads Number of worker threads.
 */
void gdft_xc_eval(const void *xc, int64_t nspin, int64_t np, const double *rho, const double *sigma, const double *tau, double *exc, double *vr, double *vs, double *vt, int nthreads);
/**
 * @brief Evaluate first and second XC functional derivatives (`vxc`, `fxc`) via libxc in double precision.
 *
 * Widens @p rho and @p sigma to double precision for the libxc call and narrows the resulting derivatives back to float32.
 * @param[in] handle Opaque `xc_func_type` libxc functional handle.
 * @param[in] gga Non-zero for GGA functional; 0 for LDA.
 * @param[in] np Number of grid points.
 * @param[in] rho Spin densities, shape `(2, np)`.
 * @param[in] sigma Contracted density gradients, shape `(3, np)` (or `NULL` for LDA).
 * @param[in] vxc_fn Function pointer to `xc_lda_vxc` or `xc_gga_vxc`.
 * @param[in] fxc_fn Function pointer to `xc_lda_fxc` or `xc_gga_fxc`.
 * @param[out] potential First density derivative @f$ v_\rho @f$, shape `(2, np)`.
 * @param[out] grad_deriv First gradient derivative @f$ v_\sigma @f$, shape `(3, np)` (if `gga != 0`).
 * @param[out] d2rho Second density derivative @f$ f_{\rho\rho} @f$, shape `(3, np)`.
 * @param[out] drho_dsig Mixed density-gradient derivative @f$ f_{\rho\sigma} @f$, shape `(6, np)` (if `gga != 0`).
 * @param[out] d2sig Second gradient derivative @f$ f_{\sigma\sigma} @f$, shape `(6, np)` (if `gga != 0`).
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_xc_kernel(const void *handle, int gga, int64_t np, const double *rho, const double *sigma, const void *vxc_fn, const void *fxc_fn, double *vpot, double *grad_deriv, double *d2rho, double *drho_dsig, double *d2sig);
/**
 * @brief Directional third derivative of a spin-resolved LDA or GGA via libxc in double precision.
 * @param[in] handle Opaque `xc_func_type` libxc functional handle.
 * @param[in] gga Non-zero for GGA functional; 0 for LDA.
 * @param[in] np Number of grid points.
 * @param[in] rho Spin densities, shape `(np, 2)`.
 * @param[in] sigma Contracted density gradients, shape `(np, 3)`.
 * @param[in] drho Density direction, shape `(np, 2)`.
 * @param[in] dsig Contracted gradient direction, shape `(np, 3)`.
 * @param[in] kxc_fn Function pointer to `xc_lda_kxc` or `xc_gga_kxc`.
 * @param[out] d_rr Change of the density second derivative, shape `(np, 3)`.
 * @param[out] d_rs Change of the mixed derivative, shape `(np, 6)`.
 * @param[out] d_ss Change of the gradient second derivative, shape `(np, 6)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_xc_kxc_dir(const void *handle, int gga, int64_t np, const double *rho, const double *sigma, const double *drho, const double *dsig, const void *kxc_fn, double *d_rr, double *d_rs, double *d_ss);
/* Evaluate directional third-order XC derivatives `d_rr`, `d_rs`, `d_ss` on `np` points by central finite differences of `fxc_fn`; returns 0 on success. */
int gdft_xc_kxc_dir_fd(const void *handle, int gga, int64_t np, const double *rho, const double *sigma, const double *drho, const double *dsig, const void *fxc_fn, double *d_rr, double *d_rs, double *d_ss);
/* Evaluate meta-GGA XC first and second functional derivatives on `np` grid points from `rho`, `sigma`, `tau`; returns 0 on success. */
int gdft_xc_mgga_kernel(const void *handle, int64_t np, const double *rho, const double *sigma, const double *tau, const void *vxc_fn, const void *fxc_fn, double *vpot, double *grad_deriv, double *vtau, double *d2rho, double *drho_dsig, double *d2rhotau, double *d2sig, double *d2sigtau, double *d2tau2);
/**
 * @brief Compute the XC nuclear gradient contribution by integrating on the molecular grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] occupied Array of `nspin` pointers to occupied MO coefficients.
 * @param[in] nocc Occupied MO counts per spin channel, length `nspin`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rows Per-AO XC nuclear gradient rows, shape `(n, 3)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_grad(const void *basis, const void *grid, const void *xc, const void *blas, int64_t nspin, int level, const double *dens, const double *const *occ, const int64_t *nocc, int nthreads, double *rows);
/* Compute analytical molecular XC nuclear gradient `grad` (Ha/bohr) for `natom` atoms across `nthreads` threads; returns 0 on success. */
int gdft_xc_grad_mol(const void *basis, const void *grid, const void *xc, const void *blas, int64_t nspin, int level, int64_t natom, const int64_t *fn_atm, const int64_t *own, const double *dens, const double *fields, const double *const *occ, const int64_t *nocc, int nthreads, double *grad);
/**
 * @brief Compute the XC nuclear gradient contribution for a given set of grid-integrated scalar/vector fields.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nterm Number of field terms.
 * @param[in] level XC derivative level.
 * @param[in] density AO density matrices.
 * @param[in] fields Pre-evaluated grid fields.
 * @param[in] nthreads Number of worker threads.
 * @param[out] rows Per-AO nuclear gradient rows, shape `(n, 3)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_gfld(const void *basis, const void *grid, const void *blas, int64_t nterm, int level, const double *dens, const double *fields, int nthreads, double *rows);
/**
 * @brief Screen AO basis shells per grid block and record active function counts.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] g Pointer to the `Grid` descriptor.
 * @param[in] nthreads Number of worker threads.
 * @param[out] active Active AO function count per grid block, length `nblocks`.
 * @return 0 on success, or non-zero if screening failed.
 */
int gdft_xc_scr(const void *b, const void *g, int nthreads, int64_t *act);
/**
 * @brief Select active AO basis functions per grid block using a magnitude cutoff.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in] g Pointer to the `Grid` descriptor.
 * @param[in] nthreads Number of worker threads.
 * @param[in] cutoff Basis value screening cutoff.
 * @param[out] functions Packed active function index list across grid blocks.
 * @param[out] active Active AO function count per grid block, length `nblocks`.
 * @return 0 on success, or non-zero if selection failed.
 */
int gdft_xc_select(const void *b, const void *g, int nthreads, double cut, int64_t *fns, int64_t *act);
/**
 * @brief Precompute and cache screened AO basis values across all grid blocks.
 * @param[in] b Pointer to the `Basis` descriptor.
 * @param[in,out] g Pointer to the `Grid` descriptor whose basis cache is populated.
 * @param[in] nthreads Number of worker threads.
 * @return 0 on success, or non-zero if caching failed.
 */
int gdft_xc_cache(const void *b, const void *g, int nthreads);
/**
 * @brief Return the float32 workspace element count required by `gdft_xc_nuc`.
 * @param[in] n Number of AO basis functions.
 * @param[in] natom Number of atoms.
 * @param[in] nspin Number of spin channels.
 * @return Total number of float32 elements needed in the `gdft_xc_nuc` reduction buffer.
 */
int64_t gdft_xc_nsz(int64_t n, int64_t natom, int64_t nspin);
/**
 * @brief Evaluate nuclear-displacement XC Hessian and Fock-derivative (`vpot`) contributions on the grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels.
 * @param[in] gga Non-zero for GGA; 0 for LDA.
 * @param[in] natom Number of atoms.
 * @param[in] atoms Atom owner index for each AO function, length `n`.
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] h0 First-derivative XC potential/density intermediates on the grid.
 * @param[in] map Second-derivative kernel map, shape `(nspin * nc, nspin * nc, npoint)`.
 * @param[in] nthreads Number of worker threads.
 * @param[in,out] hessian Nuclear XC Hessian in Hartree/bohr@f$^2@f$ accumulated in place, shape `(natom, natom, 3, 3)`.
 * @param[out] vpot Nuclear-derivative XC Fock matrices, shape `(nspin, 3 * natom, n, n)`.
 * @return 0 on success, or non-zero if a worker or allocation failed.
 */
int gdft_xc_nuc(const void *basis, const void *grid, const void *blas, int64_t nspin, int gga, int64_t natom, const int64_t *atoms, const double *dens, const double *h0, const double *map, int nthreads, double *hess, double *vpot);
/* Accumulate nuclear-coordinate derivative contributions to XC Hessian `hess` and response potential `vpot`; returns 0 on success. */
int gdft_xc_nuc_mov(const void *basis, const void *grid, const void *blas, int64_t nspin, int gga, int64_t natom, const int64_t *atoms, const int64_t *own, const double *dens, const double *h0, const double *map, int nthreads, double *hess, double *vpot);
/* Accumulate Becke quadrature-weight second-derivative contributions to XC Hessian `hess` and `vpot`; returns 0 on success. */
int gdft_xc_wt_hess(const void *basis, const void *grid, const void *blas, int64_t nspin, int level, int64_t natom, const int64_t *atoms, const double *atom_xyz, const int64_t *own, const double *rad_wts, const double *inv_dist, const double *adj, const double *dens, const double *pot, int nthreads, double *hess, double *vpot);
/**
 * @brief Integrate the AO exchange-correlation potential matrix @f$ V^{\text{XC}} @f$ and total XC energy.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] xc Pointer to the `Functionals` libxc descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nspin Number of spin channels (1 or 2).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] density AO density matrices, shape `(nspin, n, n)`.
 * @param[in] occupied Array of `nspin` pointers to occupied MO coefficients.
 * @param[in] nocc Occupied MO counts per spin channel, length `nspin`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] potential AO XC potential matrices @f$ V^{\text{XC}}_s @f$ in Hartree, shape `(nspin, n, n)`.
 * @param[out] tot Two-element array receiving total XC energy in Hartree (`tot[0]`) and integrated electron count (`tot[1]`).
 * @return 0 on success, or non-zero if a worker or allocation failed.
 */
/* Symmetry-reduced XC quadrature over the irreducible atom wedge with signed-permutation
 * symmetrization; falls back to full-grid gdft_xc_vpot if density breaks point-group symmetry. */
int gdft_xc_vpot_sym(const void *basis, const void *grid, const void *xc, const void *blas,
    int64_t nspin, int level, const double *dens, const double *const *occ, const int64_t *nocc,
    int nirr, const int *atm_orbit, const int *rep_atm, const int *orb_mult,
    const int64_t *ao_perm, const signed char *ao_sign, int nthreads, double *vpot, double *tot);

/* Evaluate the AO exchange-correlation potential matrix `vpot` and total XC energy `tot` (Ha) on the quadrature grid; returns 0 on success. */
int gdft_xc_vpot(const void *basis, const void *grid, const void *xc, const void *blas, int64_t nspin, int level, const double *dens, const double *const *occ, const int64_t *nocc, int nthreads, double *vpot, double *tot);
/**
 * @brief Integrate arbitrary grid-evaluated scalar/gradient fields into symmetric AO matrices.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] nmat Number of matrices/fields.
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=meta-GGA).
 * @param[in] fields Grid field values, shape `(nmat, 5, npoint)`.
 * @param[in] nthreads Number of worker threads.
 * @param[out] out Integrated symmetric AO matrices, shape `(nmat, n, n)` row-major.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_integrate(const void *basis, const void *grid, const void *blas, int64_t nmat, int level, const double *fields, int nthreads, double *out);
/**
 * @brief Compute the TDDFT/CPSCF XC response kernel contraction in MO space on the grid.
 * @param[in] basis Pointer to the `Basis` descriptor.
 * @param[in] grid Pointer to the `Grid` descriptor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] gga Non-zero for GGA response; 0 for LDA.
 * @param[in] nchannel Number of spin channels.
 * @param[in] occupied Array of `nchannel` pointers to occupied MO coefficients.
 * @param[in] no Occupied MO counts per channel, length `nchannel`.
 * @param[in] count Number of trial/response vectors.
 * @param[in] left Array of `nchannel` pointers to trial MO/AO matrices.
 * @param[in] kernel Second-derivative kernel map, shape `(nc * nchannel, nc * nchannel, npoint)`.
 * @param[in] nthreads Number of worker threads.
 * @param[in] batch Trial vector batch size.
 * @param[out] out Array of `nchannel` pointers to output MO-space XC response contractions.
 * @return 0 on success, or non-zero if a worker failed.
 */
int gdft_xc_resp(const void *basis, const void *grid, const void *blas, int gga, int64_t nchan, const double *const *occ, const int64_t *no, int64_t count, const double *const *left, const double *kernel, int nthreads, int64_t batch, double *const *out);
/* Contract `count` perturbed AO density matrices `sym` with the XC response kernel into `out` across `nthreads` threads; returns 0 on success. */
int gdft_xc_resp_ao(const void *basis, const void *grid, const void *blas, int gga, int nspin, int64_t count, const double *sym, const double *kernel, int nthreads, int64_t batch, double *out);
/**
 * @brief Add the spin-resolved first and second derivatives of one built-in functional.
 *
 * Inputs and outputs are array-major with the arrays @p stride apart: @p rho (a, b), @p sigma (aa, ab, bb), @p v0
 * (a, b), @p h0 the sigma derivatives (aa, ab, bb), @p rr (aa, ab, bb), @p rs (six, density first) and @p ss (six,
 * upper triangle by rows), in the order of libxc. Points of total density below 1e-8 add nothing.
 * @param[in] kind `GDFT_XC_SLATER`, `GDFT_XC_PBE_X`, `GDFT_XC_PBE_C` or `GDFT_XC_B3LYP` (without exact exchange).
 * @param[in] wt Weight of the component.
 * @param[in] np Number of points.
 * @param[in] rho Spin densities.
 * @param[in] sigma Gradient invariants.
 * @param[in] stride Distance between arrays.
 * @param[in,out] v0 Density derivatives.
 * @param[in,out] h0 Gradient-invariant derivatives.
 * @param[in,out] rr Second density derivatives.
 * @param[in,out] rs Mixed second derivatives.
 * @param[in,out] ss Second gradient-invariant derivatives.
 * @param[in] nthreads Number of worker threads.
 * @return 0 on success, or -1 for a kind without a built-in kernel.
 */
int gdft_xc_fxc(int kind, double wt, int64_t np, const double *rho, const double *sigma, int64_t stride, double *v0,
    double *h0, double *rr, double *rs, double *ss, int nthreads);
/**
 * @brief Apply a pointwise kernel map: `out[u][p] = sum_v map[(u * dim + v) * mstride + p] * in[v][p]`.
 * @param[in] dim Number of input and output components.
 * @param[in] np Number of points.
 * @param[in] map Kernel map, `dim * dim` arrays `mstride` elements apart.
 * @param[in] mstride Distance between the arrays of the map.
 * @param[in] in `dim` input arrays of `np` values.
 * @param[out] out `dim` output arrays of `np` values, distinct from the inputs.
 */
void gdft_xc_map(int64_t dim, int64_t np, const double *map, int64_t mstride, const double *const *in, double *const *out);
/**
 * @brief Evaluate XC response potential and gradient vector on grid points from first-order densities.
 * @param[in] h0 First-derivative XC potential intermediates on the grid.
 * @param[in] rr Second density derivative @f$ f_{\rho\rho} @f$ on the grid.
 * @param[in] rs Mixed density-gradient derivative @f$ f_{\rho\sigma} @f$ on the grid.
 * @param[in] ss Second gradient derivative @f$ f_{\sigma\sigma} @f$ on the grid.
 * @param[in] ground Ground-state grid density and gradient.
 * @param[in] nin Number of input spin channels.
 * @param[in] count Number of response vectors.
 * @param[in] np Number of grid points.
 * @param[in] sign Spin-symmetry sign factor.
 * @param[in] rho First-order perturbed densities @f$ \delta\rho @f$ on the grid.
 * @param[in] gradient First-order perturbed density gradients @f$ \nabla\delta\rho @f$ on the grid.
 * @param[in] nthreads Number of worker threads.
 * @param[out] potential Output perturbed scalar XC potential @f$ \delta v_\rho @f$ on the grid.
 * @param[out] vector Output perturbed GGA vector potential @f$ \delta \mathbf{v}_{\nabla\rho} @f$ on the grid.
 */
void gdft_xc_rvec(const double *h0, const double *rr, const double *rs, const double *ss, const double *ground, int64_t nin, int64_t count, int64_t np, double sign, const double *rho, const double *grad, int nthreads, double *vpot, double *vec);
/**
 * @brief Evaluate the VV10 non-local van der Waals correlation energy on a quadrature grid.
 *
 * Computes the double-grid integral @f$ E_c^{\text{VV10}} = \tfrac{1}{2} \sum_{i,j} w_i \rho_i \Phi(\mathbf{r}_i, \mathbf{r}_j) \rho_j w_j + \beta \sum_i w_i \rho_i @f$.
 * @param[in] x Grid point Cartesian coordinates in bohr, shape `(n, 3)` row-major.
 * @param[in] density Weighted electron density @f$ w_i \rho_i @f$ at each grid point, length `n`.
 * @param[in] omega Local VV10 frequency parameter @f$ \omega_0(\mathbf{r}_i) @f$, length `n`.
 * @param[in] kappa Local VV10 @f$ \kappa(\mathbf{r}_i) @f$ parameter, length `n`.
 * @param[in] n Number of grid points.
 * @param[in] nthreads Number of worker threads.
 * @return VV10 non-local correlation energy in Hartree.
 */
double gdft_xc_vv10(const double *x, const double *dens, const double *omega, const double *kappa, int64_t n, int nthreads);

/**
 * @brief Compute single-precision row-major general matrix multiplication inside `libgdft`.
 *
 * Evaluates @f$ C \leftarrow \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C @f$ in
 * single precision using SIMD-vectorized loops compiled with native target flags.
 *
 * @param[in] ta Transpose flag for @p a (`0` for @f$ A @f$, nonzero for @f$ A^T @f$).
 * @param[in] tb Transpose flag for @p b (`0` for @f$ B @f$, nonzero for @f$ B^T @f$).
 * @param[in] m Number of rows of @p c and @f$ \mathrm{op}(A) @f$.
 * @param[in] n Number of columns of @p c and @f$ \mathrm{op}(B) @f$.
 * @param[in] k Shared inner contraction dimension.
 * @param[in] alpha Scalar multiplier on @f$ \mathrm{op}(A)\,\mathrm{op}(B) @f$.
 * @param[in] a Input matrix `a` in row-major order.
 * @param[in] lda Leading dimension (row stride) of @p a.
 * @param[in] b Input matrix `b` in row-major order.
 * @param[in] ldb Leading dimension (row stride) of @p b.
 * @param[in] beta Scalar multiplier on existing entries of @p c.
 * @param[in,out] c Output matrix `c` of shape `(m, n)` with row stride @p ldc.
 * @param[in] ldc Leading dimension (row stride) of @p c.
 */
void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc);

/**
 * @brief Compute single-precision row-major symmetric rank-k update inside `libgdft`.
 *
 * Evaluates @f$ C \leftarrow \alpha\,\mathrm{op}(A)\,\mathrm{op}(A)^T + \beta C @f$ updating
 * only the triangle selected by @p upper.
 *
 * @param[in] upper Nonzero to update the upper triangle of @p c; `0` for the lower triangle.
 * @param[in] trans Transpose flag (`0` for @f$ A A^T @f$, nonzero for @f$ A^T A @f$).
 * @param[in] n Dimension of the symmetric matrix @p c.
 * @param[in] k Inner contraction dimension.
 * @param[in] alpha Scalar multiplier on @f$ \mathrm{op}(A)\,\mathrm{op}(A)^T @f$.
 * @param[in] a Input matrix `a` in row-major order.
 * @param[in] lda Leading dimension (row stride) of @p a.
 * @param[in] beta Scalar multiplier on existing entries of @p c.
 * @param[in,out] c Output symmetric matrix `c` of shape `(n, n)` with row stride @p ldc.
 * @param[in] ldc Leading dimension (row stride) of @p c.
 */
void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, float beta, float *c, int64_t ldc);


/* Real 3D FFT Roman-Perez-Soler / Sabatini rVV10 nonlocal correlation O(N_g log N_g). */
double gdft_xc_rvv10_fft(const double *restrict x, const double *restrict dens, const double *restrict omega,
    const double *restrict kappa, int64_t n, int nthreads);

/**
 * @brief Batched ML-XC callback signature receiving density descriptors and local exact-exchange energy density.
 *
 * Evaluates XC energy density per particle @p exc and potentials @p vr, @p vs, @p vt, @p vex_hf
 * on a contiguous chunk of @p np grid points.
 */
typedef void (*gdft_mlxc_cb)(int64_t np, int64_t nspin, const double *rho, const double *sigma,
    const double *tau, const double *ex_hf, double *exc, double *vr, double *vs, double *vt,
    double *vex_hf, void *ctx);

/**
 * @brief Evaluate exact-exchange energy density e_x^HF(r) on grid points and optionally accumulate local-hybrid V_ex.
 *
 * Uses exact 1-electron rinv integrals per grid point with zero hot-path malloc.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (may be NULL).
 * @param[in] rinv_fn Function pointer (cast to int64_t) to `cint1e_rinv_sph` or `cint1e_rinv_cart`.
 * @param[in] atm libcint atom table.
 * @param[in] natm Number of atoms.
 * @param[in] bas libcint shell table.
 * @param[in] nbas Number of shells.
 * @param[in] env libcint environment buffer.
 * @param[in] env_len Length of @p env in doubles.
 * @param[in] ao_offs Shell AO offsets, length `nbas + 1` with `nao = ao_offs[nbas]`.
 * @param[in] nspin Number of spin channels (1 for RKS/RHF, 2 for UKS/UHF).
 * @param[in] dens AO density matrices, shape `(nspin, nao, nao)` row-major.
 * @param[in] ao AO values on grid, shape `(npt, nao)` row-major.
 * @param[in] pts Grid coordinates in bohr, shape `(npt, 3)` row-major.
 * @param[in] wts Optional quadrature weights, length `npt` (required when @p vpot is non-NULL).
 * @param[in] vex_hf Optional local-hybrid potential weights d(rho*exc)/d(ex_hf), shape `(nspin, npt)`.
 * @param[in] npt Number of grid points.
 * @param[in] nthreads Number of worker threads.
 * @param[out] ex_hf Exact-exchange energy density e_x^HF(r), shape `(nspin, npt)` row-major.
 * @param[in,out] vpot Optional local-hybrid exact-exchange potential matrix, shape `(nspin, nao, nao)` row-major.
 * @return 0 on success, or non-zero on invalid input or scratch allocation failure.
 */
int gdft_xc_ex_hf(const void *blas, int64_t rinv_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int64_t env_len, const int64_t *ao_offs, int64_t nspin, const double *dens,
    const double *ao, const double *pts, const double *wts, const double *vex_hf, int64_t npt,
    int nthreads, double *ex_hf, double *vpot);

/**
 * @brief Batched local-hybrid ML-XC evaluator streaming (rho, sigma, tau, ex_hf) chunks to a callback.
 *
 * Accumulates total XC energy and full AO XC potential matrix (including local-hybrid exact exchange)
 * in a single pass with zero hot-path heap allocations.
 */
int gdft_xc_mlxc_eval(const void *blas, int64_t rinv_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int64_t env_len, const int64_t *ao_offs, int64_t nspin, int level,
    const double *dens, const double *ao, const double *pts, const double *wts, int64_t npt,
    int64_t batch_size, gdft_mlxc_cb cb, void *ctx, int nthreads,
    double *exc_tot, double *vxc, double *ex_hf_out);

/**
 * @brief Compute contracted density gradients @f$ \sigma @f$ on a grid for spin-unpolarized or spin-polarized DFT.
 * @param[in] npt Number of grid points.
 * @param[in] nspin Number of spin channels (1 for RKS, 2 for UKS).
 * @param[in] ga Spin-alpha (or total) density gradient `(gx, gy, gz)`, shape `(3, npt)` row-major.
 * @param[in] gb Spin-beta density gradient `(gx, gy, gz)`, shape `(3, npt)` row-major (required when `nspin == 2`).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] sigma_out Output contracted gradients, shape `(npt,)` for `nspin == 1` or `(npt, 3)` for `nspin == 2`.
 * @return 0 on success, or non-zero on invalid arguments.
 */
int gdft_xc_sigma_grid(int64_t npt, int nspin, const double *ga, const double *gb, int nthreads, double *sigma_out);

/**
 * @brief Evaluate electron density @f$ \rho @f$ (and optionally gradient, Laplacian, and kinetic energy density @f$ \tau @f$) on a grid.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] npt Number of grid points.
 * @param[in] nao Number of AO basis functions.
 * @param[in] ncomp Number of AO derivative components provided in `ao` (1 for LDA, >= 4 for GGA/MGGA, >= 10 for Laplacian).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=MGGA).
 * @param[in] with_lapl Non-zero to include the Laplacian row in MGGA output (6 rows vs 5 rows).
 * @param[in] ao Evaluated AO values and derivatives, shape `(ncomp, npt, nao)` row-major.
 * @param[in] dm AO density matrix, shape `(nao, nao)` row-major (used when `cpos == NULL`).
 * @param[in] cpos Optional weighted occupied MO matrix `C * sqrt(occ)`, shape `(nao, nocc)` row-major.
 * @param[in] nocc Number of occupied MOs (columns of `cpos`, ignored when `cpos == NULL`).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] rho_out Output grid density array: `(npt,)` for LDA, `(4, npt)` for GGA, `(5 or 6, npt)` for MGGA.
 * @return 0 on success, or non-zero on invalid arguments or allocation failure.
 */
int gdft_xc_rho_grid(const void *blas, int64_t npt, int64_t nao, int64_t ncomp, int level, int with_lapl,
    const double *ao, const double *dm, const double *cpos, int64_t nocc, int nthreads, double *rho_out);

/**
 * @brief Assemble integrated electron count, XC energy, and AO XC potential matrix on a grid via BLAS-3 DGEMM.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] npt Number of grid points.
 * @param[in] nao Number of AO basis functions.
 * @param[in] ncomp Number of AO derivative components provided in `ao` (1 for LDA, >= 4 for GGA/MGGA).
 * @param[in] nspin Number of spin channels (1 for RKS, 2 for UKS).
 * @param[in] level XC derivative level (0=LDA, 1=GGA, 2=MGGA).
 * @param[in] ao Evaluated AO values and derivatives, shape `(ncomp, npt, nao)` row-major.
 * @param[in] weights Quadrature weights, length `npt`.
 * @param[in] rho_a Spin-alpha (or total) density array: `(npt,)` for LDA or `(>= 4, npt)` for GGA/MGGA.
 * @param[in] rho_b Spin-beta density array (required when `nspin == 2`, else `NULL`).
 * @param[in] exc XC energy density per electron, length `npt`.
 * @param[in] vrho First density derivative, shape `(npt,)` for `nspin == 1` or `(npt, 2)` for `nspin == 2`.
 * @param[in] vsigma First gradient derivative, shape `(npt,)` or `(npt, 3)` (required when `level >= 1`).
 * @param[in] vtau Optional kinetic energy derivative, shape `(npt,)` or `(npt, 2)` (for `level >= 2`).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] nelec_out Integrated electron count per spin channel, length `nspin`.
 * @param[out] exc_out Total integrated XC energy in Hartree, length 1.
 * @param[out] vmat_out Output AO XC potential matrices, shape `(nspin, nao, nao)` row-major.
 * @return 0 on success, or non-zero on invalid arguments or allocation failure.
 */
int gdft_xc_vxc_grid(const void *blas, int64_t npt, int64_t nao, int64_t ncomp, int nspin, int level,
    const double *ao, const double *weights, const double *rho_a, const double *rho_b, const double *exc,
    const double *vrho, const double *vsigma, const double *vtau, int nthreads, double *nelec_out,
    double *exc_out, double *vmat_out);

#ifdef __cplusplus
}
#endif
