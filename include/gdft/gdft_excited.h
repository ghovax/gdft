/* Kernels of src/excited.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Orthonormalize candidate Davidson trial vectors against an existing basis.
 *
 * Normalizes @p dirs, projects out @p basis twice (classical Gram-Schmidt reorthogonalization), diagonalizes the residual Gram matrix, and keeps linear-independent vectors with eigenvalue @f$ > \text{tol}^2 @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] m Number of candidate vectors.
 * @param[in] k Number of existing orthonormal basis vectors.
 * @param[in] dim Vector dimension.
 * @param[in] nthreads Thread count parameter.
 * @param[in] tol Norm/singularity threshold; modes with Gram eigenvalue @f$ \le \text{tol}^2 @f$ are dropped.
 * @param[in] dirs Candidate vectors as rows, shape `(m, dim)` row-major.
 * @param[in] basis Existing orthonormal basis vectors as rows, shape `(k, dim)` row-major.
 * @param[out] out Surviving orthonormalized vectors as rows, shape `(out_cnt, dim)` row-major.
 * @param[out] out_cnt Number of linearly independent vectors written to `out`.
 * @return 0 on success, or `1` if Gram matrix eigendecomposition fails.
 */
int gdft_dav_orth(const void *blas, int64_t m, int64_t k, int64_t dim, int nthreads, double tol, const double *dirs, const double *basis, double *out, int64_t *out_cnt);
/**
 * @brief Solve the Tamm-Dancoff (Hermitian) Davidson subspace problem and form residuals.
 *
 * Projects @f$ H_{\text{sub}} = B (A B^\top) @f$, diagonalizes for the lowest @p blk Ritz pairs @f$ (\omega_k, X_k) @f$, and computes residuals @f$ R_k = A X_k - \omega_k X_k @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] size Current Davidson subspace dimension.
 * @param[in] dim Full excitation vector dimension.
 * @param[in] blk Number of lowest excited states requested.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] basis Subspace basis vectors as rows, shape `(size, dim)`.
 * @param[in] image Matrix-vector products @f$ A B^\top @f$ as rows, shape `(size, dim)`.
 * @param[out] energies Lowest @p blk Ritz excitation energies in Hartree, length `blk`.
 * @param[out] coeff Ritz expansion coefficients, shape `(size, blk)` row-major.
 * @param[out] vecs Reconstructed Ritz vectors @f$ X_k @f$, shape `(blk, dim)` row-major.
 * @param[out] res Residual vectors @f$ R_k = A X_k - \omega_k X_k @f$, shape `(blk, dim)` row-major.
 * @return 0 on success, or `1` if subspace diagonalization fails.
 */
int gdft_dav_tda(const void *blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const double *basis, const double *image, double *energies, double *coeff, double *vecs, double *res);
/**
 * @brief Apply diagonal orbital-energy-gap preconditioner to pending Davidson residuals.
 *
 * Computes @f$ \delta_{k, j} = r_{k, j} / (\Delta \varepsilon_j - \omega_k) @f$ (clamping denominator magnitude to @p flr_val) for pending states; handles both TDA (`paired == 0`) and RPA (`paired != 0`) residual pairs.
 * @param[in] blk Number of target states.
 * @param[in] dim Excitation vector dimension.
 * @param[in] paired Non-zero for paired @f$ (X, Y) @f$ RPA residuals (`res0`, `res1`); 0 for TDA (`res0` only).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] flr_val Minimum denominator magnitude floor in Hartree.
 * @param[in] energies Current Ritz excitation energies @f$ \omega_k @f$ in Hartree, length `blk`.
 * @param[in] pending Per-state flag (`1` if not yet converged, else `0`), length `blk`.
 * @param[in] gaps Orbital energy differences @f$ \varepsilon_a - \varepsilon_i @f$ in Hartree, length `dim`.
 * @param[in] res0 Primary residual vectors (`R` for TDA, `R_+` for RPA), shape `(blk, dim)`.
 * @param[in] res1 Secondary residual vectors (`R_-` for RPA), shape `(blk, dim)` (unused if `paired == 0`).
 * @param[out] out Preconditioned correction vectors, shape `(out_cnt, dim)` row-major.
 * @param[out] out_cnt Number of correction vectors written (`p_cnt` for TDA, `2 * p_cnt` for RPA).
 * @return 0 on success.
 */
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, double flr_val, const double *energies, const int8_t *pending, const double *gaps, const double *res0, const double *res1, double *out, int64_t *out_cnt);
/**
 * @brief Solve the non-Hermitian Casida TDDFT/RPA Davidson subspace problem.
 *
 * Forms the reduced @f$ (A+B) @f$ and @f$ (A-B) @f$ matrices, Cholesky/eigen-factorizes @f$ (A-B) = L L^\top @f$, diagonalizes @f$ L^\top (A+B) L @f$ for positive excitation energies @f$ \omega_k @f$, and reconstructs @f$ X+Y @f$, @f$ X-Y @f$, and residuals.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] size Current subspace dimension.
 * @param[in] dim Excitation vector dimension.
 * @param[in] blk Number of lowest excited states requested.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] basis Subspace basis vectors as rows, shape `(size, dim)`.
 * @param[in] img_sum Matrix-vector products @f$ (A+B) B^\top @f$ products as rows, shape `(size, dim)`.
 * @param[in] img_diff Matrix-vector products @f$ (A-B) B^\top @f$ products as rows, shape `(size, dim)`.
 * @param[out] e Lowest @p blk excitation energies @f$ \omega_k @f$ in Hartree, length `blk`.
 * @param[out] plus_coeff Subspace coefficients for @f$ X+Y @f$, shape `(size, blk)`.
 * @param[out] minus_coeff Subspace coefficients for @f$ X-Y @f$, shape `(size, blk)`.
 * @param[out] plus Reconstructed @f$ X+Y @f$ vectors, shape `(blk, dim)`.
 * @param[out] minus Reconstructed @f$ X-Y @f$ vectors, shape `(blk, dim)`.
 * @param[out] res_plus Residuals @f$ (A+B)(X+Y) - \omega (X-Y) @f$, shape `(blk, dim)`.
 * @param[out] res_minus Residuals @f$ (A-B)(X-Y) - \omega (X+Y) @f$, shape `(blk, dim)`.
 * @return 0 on success, or `1` if matrix factorization or diagonalization fails.
 */
int gdft_dav_rpa(const void *blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const double *basis, const double *img_sum, const double *img_diff, double *e, double *plus_coeff, double *minus_coeff, double *plus, double *minus, double *res_plus, double *res_minus);
/**
 * @brief Contract MO-space density-fitting factors with trial vectors for TDDFT/CPKS exchange.
 *
 * Evaluates @f$ \text{res}_{c, i, v} = \sum_{P, x, y} \text{left}_{P, i, x} \text{op}(\text{trial}_c)_{x, y} \text{right}_{P, y, v} @f$ in auxiliary chunks.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of auxiliary fitting modes.
 * @param[in] o Output row dimension (e.g. occupied MOs).
 * @param[in] x First trial dimension.
 * @param[in] y Second trial dimension.
 * @param[in] v Output column dimension (e.g. virtual MOs).
 * @param[in] cnt Number of trial vectors.
 * @param[in] left Left 3-center MO factors, shape `(naux, o, x)`.
 * @param[in] trial Trial vectors, shape `(cnt, x, y)` (or `(cnt, y, x)` if `trial_trans != 0`).
 * @param[in] trial_trans Non-zero to transpose each trial matrix before contraction.
 * @param[in] right Optional right 3-center MO factors, shape `(naux, y, v)`, or `NULL` to build from `full` and `virt_`.
 * @param[in] full Full AO fitting factors, shape `(naux, n, n)`, used if `right == NULL`.
 * @param[in] virt_ MO coefficient matrix, shape `(n, v)`, used if `right == NULL`.
 * @param[in] n Number of AO basis functions.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] res Accumulated exchange contraction output, shape `(cnt, o, v)`.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_mo_ex(const void *blas, int64_t naux, int64_t o, int64_t x, int64_t y, int64_t v, int64_t cnt, const double *left, const double *trial, int trial_trans, const double *right, const double *full, const double *virt_, int64_t n, int64_t chunk, int nthreads, double *res);
/**
 * @brief Build unrelaxed excited-state density blocks and symmetric/antisymmetric transition densities.
 *
 * From TDA/RPA amplitudes @f$ X @f$ (`exc`) and @f$ Y @f$ (`deexc`), computes @f$ P_{oo} @f$, @f$ P_{vv} @f$, and transforms unrelaxed difference @f$ P_{\Delta} @f$, symmetric @f$ T_{\text{sym}} @f$, and antisymmetric @f$ T_{\text{asym}} @f$ matrices to AO basis.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)` row-major.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)` row-major.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)` row-major.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)` row-major.
 * @param[out] p_oo Occupied-occupied unrelaxed difference density block, shape `(o, o)`.
 * @param[out] p_vv Virtual-virtual unrelaxed difference density block, shape `(v, v)`.
 * @param[out] unrel AO unrelaxed difference density matrix, shape `(n, n)`.
 * @param[out] sym_tr AO symmetrized transition density matrix, shape `(n, n)`.
 * @param[out] asym_tr AO antisymmetrized transition density matrix, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_chblk(const void *blas, int64_t n, int64_t o, int64_t v, int nthreads, const double *occ, const double *virt, const double *exc, const double *deexc, double *p_oo, double *p_vv, double *unrel, double *sym_tr, double *asym_tr);
/**
 * @brief Assemble the right-hand side of the Z-vector (CPKS) equation for excited-state gradients.
 *
 * Combines the response potential of the unrelaxed density, the transition potentials and the third-derivative XC term into the occupied-virtual Z-vector RHS. The canonical Fock terms vanish from it.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] p_oo Occupied-occupied unrelaxed difference block, shape `(o, o)`.
 * @param[in] p_vv Virtual-virtual unrelaxed difference block, shape `(v, v)`.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)`.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)`.
 * @param[in] vpot_unrel AO Fock-like response potential of `unrel`, shape `(n, n)`.
 * @param[in] d3exc Third-derivative XC contribution in AO basis, shape `(n, n)`.
 * @param[in] vpot_sym AO response potential of symmetric transition density, shape `(n, n)`.
 * @param[in] vpot_asym AO response potential of antisymmetric transition density, shape `(n, n)`.
 * @param[out] half_occ Half-transformed occupied potential intermediate, shape `(n, o)`.
 * @param[out] half_virt Half-transformed virtual potential intermediate, shape `(n, v)`.
 * @param[out] rhs Z-vector right-hand side in MO space, shape `(o, v)`.
 * @return 0 on success.
 */
int gdft_exg_zrhs(const void *blas, int64_t n, int64_t o, int64_t v, int nthreads, const double *occ, const double *virt, const double *p_oo, const double *p_vv, const double *exc, const double *deexc, const double *vpot_unrel, const double *d3exc, const double *vpot_sym, const double *vpot_asym, double *half_occ, double *half_virt, double *rhs);
/**
 * @brief Transform Z-vector orbital rotation amplitudes @f$ Z_{ia} @f$ into AO relaxed density matrices.
 *
 * Computes @f$ P_Z = C_{\text{occ}} Z C_{\text{virt}}^\top + C_{\text{virt}} Z^\top C_{\text{occ}}^\top @f$ (`resp_ao`) and @f$ P_{\text{tot}} = P_{\text{unrel}} + P_Z @f$ (`diff`).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] rot Solved Z-vector amplitudes @f$ Z @f$, shape `(o, v)`.
 * @param[in] unrel AO unrelaxed difference density matrix, shape `(n, n)`.
 * @param[out] resp_ao AO relaxed orbital-response density @f$ P_Z @f$, shape `(n, n)`.
 * @param[out] diff Total AO excited-state difference density @f$ P_{\text{unrel}} + P_Z @f$, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_zdm(const void *blas, int64_t n, int64_t o, int64_t v, int nthreads, const double *occ, const double *virt, const double *rot, const double *unrel, double *resp_ao, double *diff);
/**
 * @brief Assemble the excited-state energy-weighted difference density matrix @f$ W @f$ in AO basis.
 *
 * Combines `half_occ`, `half_virt`, the orbital-energy terms of the unrelaxed blocks and of @f$ Z @f$, and @f$ H^+[P_Z] @f$ (`vpot_resp`) into the Pulay energy-weighted density matrix @f$ W @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] eps Canonical orbital energies, the @p o occupied then the @p v virtual ones, length `o + v`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] p_oo Occupied-occupied unrelaxed difference block, shape `(o, o)`.
 * @param[in] p_vv Virtual-virtual unrelaxed difference block, shape `(v, v)`.
 * @param[in] rot Solved Z-vector amplitudes @f$ Z @f$, shape `(o, v)`.
 * @param[in] half_occ Half-transformed occupied intermediate from `gdft_exg_zrhs`, shape `(n, o)`.
 * @param[in] half_virt Half-transformed virtual intermediate from `gdft_exg_zrhs`, shape `(n, v)`.
 * @param[in] vpot_resp AO Fock-like response potential of `resp_ao`, shape `(n, n)`.
 * @param[out] ew Energy-weighted difference density matrix @f$ W @f$ in AO basis, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_w(const void *blas, int64_t n, int64_t o, int64_t v, int nthreads, const double *eps, const double *occ, const double *virt, const double *p_oo, const double *p_vv, const double *rot, const double *half_occ, const double *half_virt, const double *vpot_resp, double *ew);
/**
 * @brief Contract one-electron core and overlap derivatives with excited-state difference densities.
 *
 * Accumulates @f$ g_{A x} \mathrel{+}= 2 \sum_{\mu \in A, \nu} (P^{\text{diff}}_{\mu\nu} h^{(x)}_{\mu\nu} - W_{\mu\nu} S^{(x)}_{\mu\nu}) @f$ into @p grad.
 * @param[in] n Number of AO basis functions.
 * @param[in] natoms Number of atoms.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] core_deriv Half-derivative core Hamiltonian integrals @f$ \langle \partial_x \mu | h | \nu \rangle @f$, shape `(3, n, n)`.
 * @param[in] ovlp_deriv Half-derivative overlap integrals @f$ \langle \partial_x \mu | \nu \rangle @f$, shape `(3, n, n)`.
 * @param[in] tot_diff Total AO excited-state difference density @f$ P^{\text{diff}} @f$, shape `(n, n)`.
 * @param[in] ew Energy-weighted difference density @f$ W @f$, shape `(n, n)`.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in,out] grad Nuclear gradient in Hartree/bohr accumulated in place, shape `(natoms, 3)`.
 * @return 0 on success.
 */
int gdft_exg_1e(int64_t n, int64_t natoms, int nthreads, const double *core_deriv, const double *ovlp_deriv, const double *tot_diff, const double *ew, const int64_t *ao_atm, double *grad);
/**
 * @brief Coulomb weights of an excited gradient from fit coefficients, for fitted and packed integral storage alike.
 *
 * Adds @f$ W_P = c^g_P P^{diff} + c^d_P D + c^t_P T @f$ and @f$ M = c^g c^{dT} + c^d c^{gT} + c^t c^{tT} @f$.
 * @p c_t and @p sym_trans are null together.
 */
void gdft_exg_jwts(int64_t naux, int64_t n, int nthreads, const double *c_g, const double *c_d, const double *c_t, const double *dens, const double *diff, const double *sym_trans, double *three_ctr, double *metric);

/**
 * @brief Compute density-fitted Coulomb 3-center and 2-center metric contraction weights for excited-state gradients.
 *
 * Contracts @p facs and @p inv_root with ground-state density @p dens, relaxed difference density @p diff, and optional @p sym_trans to produce auxiliary fitting weights.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] facs AO density-fitting factors @f$ B @f$, shape `(nfit, n, n)`.
 * @param[in] inv_root Metric inverse square root @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] dens Ground-state AO density matrix, shape `(n, n)`.
 * @param[in] diff Total excited-state difference density, shape `(n, n)`.
 * @param[in] sym_trans Optional symmetric transition density, shape `(n, n)`, or `NULL`.
 * @param[out] three_ctr Three-center Coulomb contraction weights, shape `(naux, n, n)` or packed per implementation.
 * @param[out] metric Two-center auxiliary metric contraction weights, shape `(naux, naux)`.
 * @return 0 on success.
 */
int gdft_exg_dfjw(const void *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads, const double *facs, const double *inv_root, const double *dens, const double *diff, const double *sym_trans, double *three_ctr, double *metric);
/**
 * @brief Compute density-fitted exact-exchange 3-center and 2-center metric weights for excited-state gradients.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] facs AO density-fitting factors @f$ B @f$, shape `(nfit, n, n)`.
 * @param[in] inv_root Metric inverse square root @f$ V^{-1/2} @f$, shape `(naux, nfit)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] diff Total excited-state difference density, shape `(n, n)`.
 * @param[in] exc Excitation amplitudes @f$ X @f$, shape `(o, v)`.
 * @param[in] deexc De-excitation amplitudes @f$ Y @f$, shape `(o, v)`.
 * @param[in] has_deexc Non-zero if @p deexc is active (RPA); 0 for TDA.
 * @param[out] three_ctr Three-center exchange contraction weights.
 * @param[out] metric Two-center auxiliary metric exchange weights, shape `(naux, naux)`.
 * @return 0 on success.
 */
int gdft_exg_dfk(const void *blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, double xfrac, const double *facs, const double *inv_root, const double *occ, const double *virt, const double *diff, const double *exc, const double *deexc, int has_deexc, double *three_ctr, double *metric);
/**
 * @brief Solve spin-flip TDA excited states using a conventional 4-index AO ERI tensor.
 *
 * Transforms @p eri to @f$ (i_\alpha j_\alpha | a_\beta b_\beta) @f$, builds the spin-flip exchange-only matrix, diagonalizes it, and returns lowest @p cnt excitation energies and amplitudes.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] o_a Number of alpha occupied MOs.
 * @param[in] v_b Number of beta virtual MOs.
 * @param[in] cnt Number of lowest spin-flip states requested.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] eri Four-center AO ERI tensor, shape `(n, n, n, n)`.
 * @param[in] alpha_occ Alpha occupied MO coefficients, shape `(n, o_a)`.
 * @param[in] beta_virt Beta virtual MO coefficients, shape `(n, v_b)`.
 * @param[in] alpha_e Alpha occupied orbital energies in Hartree, length `o_a`.
 * @param[in] beta_e Beta virtual orbital energies in Hartree, length `v_b`.
 * @param[out] out_e Spin-flip excitation energies in Hartree, length `cnt`.
 * @param[out] out_amps Spin-flip excitation amplitudes, shape `(cnt, o_a, v_b)`.
 * @return 0 on success, or non-zero if diagonalization fails.
 */
int gdft_exg_sfconv(const void *blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, double xfrac, const double *eri, const double *alpha_occ, const double *beta_virt, const double *alpha_e, const double *beta_e, double *out_e, double *out_amps);
/**
 * @brief Solve spin-flip TDA excited states using density-fitted 3-center factors.
 *
 * Contracts @p facs into @f$ B^{\alpha\alpha} @f$ and @f$ B^{\beta\beta} @f$, forms the spin-flip TDA matrix, diagonalizes it, and returns lowest @p cnt excitation energies and amplitudes.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o_a Number of alpha occupied MOs.
 * @param[in] v_b Number of beta virtual MOs.
 * @param[in] cnt Number of lowest spin-flip states requested.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] xfrac Exact-exchange mixing fraction.
 * @param[in] facs AO density-fitting factors, shape `(naux, n, n)`.
 * @param[in] alpha_occ Alpha occupied MO coefficients, shape `(n, o_a)`.
 * @param[in] beta_virt Beta virtual MO coefficients, shape `(n, v_b)`.
 * @param[in] alpha_e Alpha occupied orbital energies in Hartree, length `o_a`.
 * @param[in] beta_e Beta virtual orbital energies in Hartree, length `v_b`.
 * @param[out] out_e Spin-flip excitation energies in Hartree, length `cnt`.
 * @param[out] out_amps Spin-flip excitation amplitudes, shape `(cnt, o_a, v_b)`.
 * @return 0 on success, or non-zero if diagonalization fails.
 */
int gdft_exg_sfdf(const void *blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, double xfrac, const double *facs, const double *alpha_occ, const double *beta_virt, const double *alpha_e, const double *beta_e, double *out_e, double *out_amps);
/**
 * @brief Accumulate the symmetrized transition density between two excited states for NACME.
 *
 * Adds @f$ \tfrac{1}{2} C_{\text{virt}} (X_1^\top X_2 + X_2^\top X_1) C_{\text{virt}}^\top - \tfrac{1}{2} C_{\text{occ}} (X_1 X_2^\top + X_2 X_1^\top) C_{\text{occ}}^\top @f$ into @p sym_trans.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] amp1 First state excitation amplitudes @f$ X_1 @f$, shape `(o, v)`.
 * @param[in] amp2 Second state excitation amplitudes @f$ X_2 @f$, shape `(o, v)`.
 * @param[in,out] sym_trans Symmetrized AO transition density accumulated in place, shape `(n, n)`.
 * @return 0 on success.
 */
int gdft_exg_nacdm(const void *blas, int64_t n, int64_t o, int64_t v, int nthreads, const double *occ, const double *virt, const double *amp1, const double *amp2, double *sym_trans);
/**
 * @brief Compute one atom's non-adiabatic coupling vector contribution from one-electron derivatives.
 *
 * Contracts @p sym_trans with nuclear attraction derivatives @p nuc_deriv and bra core-Hamiltonian derivatives @p core_dbra (on @p atom) and divides by @f$ \Delta E @f$.
 * @param[in] n Number of AO basis functions.
 * @param[in] atom Target atom index.
 * @param[in] e_gap Energy gap @f$ E_J - E_I @f$ in Hartree.
 * @param[in] ao_atm Atom owner index for each AO function, length `n`.
 * @param[in] sym_trans Symmetrized AO transition density, shape `(n, n)`.
 * @param[in] core_dbra Bra-derivative core Hamiltonian integrals, shape `(3, n, n)`.
 * @param[in] nuc_deriv Nuclear-attraction derivative integrals for `atom`, shape `(3, n, n)`.
 * @param[out] out_atom_3 Atomic non-adiabatic coupling vector @f$ d_{IJ}^{(A)} @f$ in bohr@f$^{-1}@f$, length 3.
 * @return 0 on success.
 */
int gdft_exg_nacatm(int64_t n, int64_t atom, double e_gap, const int64_t *ao_atm, const double *sym_trans, const double *core_dbra, const double *nuc_deriv, double *out_atom_3);
/**
 * @brief Transform AO density-fitting factors into MO blocks @f$ B^{\text{oo}}, B^{\text{ov}}, B^{\text{vv}} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] storage Full AO fitting factors @f$ B_P @f$, shape `(naux, n, n)`.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[out] b_oo Optional occupied-occupied factors @f$ B^{\text{oo}} @f$, shape `(naux, o, o)`, or `NULL`.
 * @param[out] b_ov Optional occupied-virtual factors @f$ B^{\text{ov}} @f$, shape `(naux, o, v)`, or `NULL`.
 * @param[out] b_vv Optional virtual-virtual factors @f$ B^{\text{vv}} @f$, shape `(naux, v, v)`, or `NULL`.
 * @return 0 on success.
 */
int gdft_mo_facs(const void *blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, const double *stor, const double *occ, const double *virt, double *b_oo, double *b_ov, double *b_vv);
/**
 * @brief Compute density-fitted MO-space Coulomb contractions across one or more spin channels.
 *
 * Forms auxiliary fitting coefficients @f$ \gamma_{P, c} = \sum_s B_{\text{in}, s} T_{s, c}^\top @f$ and expands @f$ \text{out}_{a, s} = \text{wt} \cdot \gamma^\top B_{a, s} @f$ (and optionally @p out_b).
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of fitting modes.
 * @param[in] cnt Number of trial vectors.
 * @param[in] nchannel Number of spin channels.
 * @param[in] wt Coulomb scaling weight (e.g. `2.0f` for singlet RKS, `1.0f` for UKS).
 * @param[in] nthreads Number of BLAS threads.
 * @param[in] m_in Input MO-pair dimensions per channel, length `nchannel`.
 * @param[in] b_in Array of `nchannel` pointers to input fitting factors, each `(naux, m_in[s])`.
 * @param[in] trials Array of `nchannel` pointers to trial vectors, each `(cnt, m_in[s])`.
 * @param[in] m_a Output A MO-pair dimensions per channel, length `nchannel`.
 * @param[in] b_a Array of `nchannel` pointers to output A fitting factors, each `(naux, m_a[s])`.
 * @param[out] out_a Array of `nchannel` pointers to output A contractions, each `(cnt, m_a[s])`.
 * @param[in] m_b Optional output B MO-pair dimensions per channel, or `NULL`.
 * @param[in] b_b Optional array of `nchannel` pointers to output B fitting factors, or `NULL`.
 * @param[out] out_b Optional array of `nchannel` pointers to output B contractions, or `NULL`.
 * @return 0 on success.
 */
int gdft_mo_coul(const void *blas, int64_t naux, int64_t cnt, int nchan, double wt, int nthreads, const int64_t *m_in, const double *const *b_in, const double *const *trials, const int64_t *m_a, const double *const *b_a, double *const *out_a, const int64_t *m_b, const double *const *b_b, double *const *out_b);
/**
 * @brief Combine diagonal orbital-energy-gap and weighted Coulomb/exchange/XC trial products.
 *
 * Computes @f$ \text{out}_{c,k} = \Delta\varepsilon_k b_{c,k} + c_w J_{c,k} + d_w K^{\text{dir}}_{c,k} + t_w K^{\text{tr}}_{c,k} + x_w V^{\text{XC}}_{c,k} @f$, skipping `NULL` terms.
 * @param[in] cnt Number of trial vectors.
 * @param[in] dim Excitation vector dimension.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] gaps Orbital energy differences @f$ \varepsilon_a - \varepsilon_i @f$ in Hartree, length `dim`.
 * @param[in] blk Trial vectors, shape `(cnt, dim)`.
 * @param[in] cw Coulomb weight.
 * @param[in] coul Optional Coulomb contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] dw Direct exchange weight.
 * @param[in] dir Optional direct exchange contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] tw Transposed exchange weight.
 * @param[in] tr Optional transposed exchange contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[in] xw XC kernel weight.
 * @param[in] xc Optional XC kernel contribution, shape `(cnt, dim)`, or `NULL`.
 * @param[out] out Combined sigma vectors, shape `(cnt, dim)`.
 * @return 0 on success.
 */
int gdft_mo_comb(int64_t cnt, int64_t dim, int nthreads, const double *gaps, const double *blk, double cw, const double *coul, double dw, const double *dir, double tw, const double *tr, double xw, const double *xc, double *out);

/**
 * @brief Transition moments @f$ m_{s k} = c \sum_{ia} Z_{s, ia} \langle i | O_k | a \rangle @f$ of a one-electron operator.
 * @param[in] occ Occupied MO coefficients, shape `(n, o)`.
 * @param[in] virt Virtual MO coefficients, shape `(n, v)`.
 * @param[in] ints AO integrals of the operator, shape `(3, n, n)`.
 * @param[in] trans Non-zero to use the transpose of each component, as for nabla from bra-derivative integrals.
 * @param[in] amps Amplitudes @f$ Z @f$ (`X + Y` for length, `X - Y` for velocity), shape `(cnt, o, v)`.
 * @param[in] scl Prefactor @f$ c @f$, @f$ \sqrt 2 @f$ for a closed-shell singlet.
 * @param[out] out Moments, shape `(cnt, 3)`.
 * @return 0, or 1 for an empty problem.
 */
int gdft_exg_tmom(const void *blas, int64_t n, int64_t o, int64_t v, int64_t cnt, int nthreads, const double *occ, const double *virt, const double *ints, int trans, const double *amps, double scl, double *out);

/**
 * @brief Apply the TDDFT-ris minimal-auxiliary-basis response operator in MO space.
 *
 * Evaluates @f$ (A+B) X @f$ and @f$ (A-B) X @f$ (when @p paired != 0) or @f$ A X @f$ (when @p paired == 0)
 * using the minimal @f$ N_{\text{at}} @f$-mode Coulomb-metric MO factors @p b_oo, @p b_ov, @p b_vv with no grid XC term.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of minimal auxiliary fitting modes.
 * @param[in] o Number of active occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] cnt Number of trial vectors.
 * @param[in] triplet Non-zero for triplet response (omits Coulomb term).
 * @param[in] paired Non-zero for full RPA `(A+B)` / `(A-B)`; 0 for TDA `A`.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 * @param[in] hyb Exact-exchange mixing fraction.
 * @param[in] gaps Orbital energy differences @f$ \varepsilon_a - \varepsilon_i @f$, length `o * v`.
 * @param[in] b_oo Occupied-occupied auxiliary factors, shape `(naux, o, o)` (may be NULL when `hyb == 0`).
 * @param[in] b_ov Occupied-virtual auxiliary factors, shape `(naux, o, v)`.
 * @param[in] b_vv Virtual-virtual auxiliary factors, shape `(naux, v, v)` (may be NULL when `hyb == 0`).
 * @param[in] vecs Trial vectors, shape `(cnt, o * v)`.
 * @param[out] sum Output `(A+B) X` (paired) or `A X` (TDA), shape `(cnt, o * v)`.
 * @param[out] diff Optional output `(A-B) X` (paired only), shape `(cnt, o * v)`, or NULL.
 * @return 0 on success, or non-zero on error.
 */
int gdft_ris_apply(const void *blas, int64_t naux, int64_t o, int64_t v, int64_t cnt, int triplet, int paired,
    int nthreads, double hyb, const double *gaps, const double *b_oo, const double *b_ov, const double *b_vv,
    const double *vecs, double *sum, double *diff);

/**
 * @brief Scatter compact irrep-block trial vectors into full particle-hole space.
 * @param[in] cnt Number of vectors.
 * @param[in] sub_dim Irrep subspace dimension.
 * @param[in] full_dim Full `o * v` dimension.
 * @param[in] idx Mapping from compact index to full index, length `sub_dim`.
 * @param[in] src Compact vectors, shape `(cnt, sub_dim)`.
 * @param[out] dst Zero-initialized full vectors, shape `(cnt, full_dim)`.
 */
void gdft_dav_scatter(int64_t cnt, int64_t sub_dim, int64_t full_dim, const int64_t *idx, const double *src, double *dst);

/**
 * @brief Gather compact irrep-block response vectors from full particle-hole space.
 * @param[in] cnt Number of vectors.
 * @param[in] sub_dim Irrep subspace dimension.
 * @param[in] full_dim Full `o * v` dimension.
 * @param[in] idx Mapping from compact index to full index, length `sub_dim`.
 * @param[in] src Full vectors, shape `(cnt, full_dim)`.
 * @param[out] dst Compact vectors, shape `(cnt, sub_dim)`.
 */
void gdft_dav_gather(int64_t cnt, int64_t sub_dim, int64_t full_dim, const int64_t *idx, const double *src, double *dst);

/**
 * @brief Run ground-state SCF followed by minimal-auxiliary-basis TDDFT-ris (Zhou, Della Sala, Parker 2023).
 * @param[in] job Job specification.
 * @param[in] paired Non-zero for full RPA TDDFT-ris; 0 for TDA-ris.
 * @param[in,out] res Result structure populated with ground-state energy and excited states.
 * @return 0 on success, non-zero on failure.
 */
int gdft_td_ris_run(const gdft_job *job, int paired, gdft_res *res);

/**
 * @brief Configuration for matrix-free density-fitted strict ADC(2) excitation energies.
 */
typedef struct {
    int nstates;     /**< Number of excited states to compute (> 0). */
    int triplet;     /**< 0 for closed-shell singlet states; non-zero for triplet states. */
    int frozen;      /**< Number of frozen core occupied orbitals (>= 0). */
    int max_cycle;   /**< Maximum Davidson iterations per macro step (<= 0 uses 80). */
    int max_macro;   /**< Maximum Newton-accelerated omega iterations per root (<= 0 uses 12). */
    double conv_tol; /**< Residual and self-consistent omega convergence tolerance in Hartree (<= 0 uses 1e-6). */
} gdft_adc2_cfg;

/**
 * @brief Compute matrix-free density-fitted strict EE-ADC(2) excitation energies and singles amplitudes.
 *
 * Solves the exact Löwdin doubles-folded effective Hamiltonian @f$ M_{\text{eff}}(\omega) r_1 = \omega r_1 @f$
 * via unified `gdft_krylov_davidson` with exact Newton @f$ \omega @f$-updates, using 3-center DF factors
 * `facs` and BLAS-3 contractions without allocating @f$ O^2 V^2 @f$ tensors.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] naux Number of auxiliary density-fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] nocc Total number of occupied MOs (including frozen core).
 * @param[in] nvirt Number of virtual MOs.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] facs AO 3-center DF factors @f$ B^P_{\mu\nu} @f$, shape `(naux, n, n)`.
 * @param[in] c_occ Occupied MO coefficients, shape `(n, nocc)` row-major.
 * @param[in] c_virt Virtual MO coefficients, shape `(n, nvirt)` row-major.
 * @param[in] eps_occ Occupied MO energies in Hartree, length `nocc`.
 * @param[in] eps_virt Virtual MO energies in Hartree, length `nvirt`.
 * @param[in] dip_ao Optional AO dipole integrals @f$ \langle \mu | \mathbf{r} | \nu \rangle @f$, shape `(3, n, n)`, or `NULL`.
 * @param[in] cfg ADC(2) solver configuration.
 * @param[out] exc_out Converged excitation energies in Hartree, length `cfg->nstates`.
 * @param[out] amps_out Optional normalized singles amplitudes @f$ r_1 @f$, shape `(cfg->nstates, (nocc - frozen) * nvirt)`, or `NULL`.
 * @param[out] osc_out Optional oscillator strengths, length `cfg->nstates`, or `NULL`.
 * @param[out] tdip_out Optional transition dipole moments in atomic units, shape `(cfg->nstates, 3)`, or `NULL`.
 * @param[out] r2_norm_out Optional doubles norm squared @f$ \|r_2\|^2 @f$ per root, length `cfg->nstates`, or `NULL`.
 * @param[out] conv_out Optional convergence flag (1 if all roots converged, 0 otherwise), or `NULL`.
 * @return 0 on success, or non-zero on invalid input or solver failure.
 */
int gdft_adc2_df(const void *blas, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt,
    int nthreads, const double *facs, const double *c_occ, const double *c_virt,
    const double *eps_occ, const double *eps_virt, const double *dip_ao,
    const gdft_adc2_cfg *cfg, double *exc_out, double *amps_out,
    double *osc_out, double *tdip_out, double *r2_norm_out, int *conv_out);

/**
 * @brief Spin-orbit coupling operator approximation mode.
 */
typedef enum {
    GDFT_SOC_BP1E = 0, /**< Pure 1-electron Breit-Pauli nuclear spin-orbit operator (`int1e_prinvxp`). */
    GDFT_SOC_ZEFF = 1, /**< Effective nuclear charge (Koseki) 1-electron spin-orbit operator. */
    GDFT_SOC_SOMF = 2  /**< Breit-Pauli 1-electron plus 1-center atomic mean-field 2-electron SOMF-1X operator. */
} gdft_soc_mode;

/**
 * @brief Compute AO-basis Breit-Pauli, effective-charge, or SOMF-1X spin-orbit integrals.
 *
 * Evaluates the real antisymmetric spin-orbit integral matrices @f$ W_{\alpha,\mu\nu} @f$
 * (@f$ \alpha \in \{x, y, z\} @f$) in Hartree including the @f$ \alpha_{\text{FS}}^2 / 2 @f$ prefactor,
 * such that the Hermitian spin-orbit spatial operator is @f$ h^{\text{SO}}_\alpha = i W_\alpha @f$.
 * @param[in] job Job descriptor carrying geometry, basis, `gdft_cint` (`prinvxp`), and thread count.
 * @param[in] dm_ao Optional total SCF AO density matrix `P`, shape `(n, n)`, used by `GDFT_SOC_SOMF`.
 * @param[in] mode Spin-orbit operator mode (`GDFT_SOC_BP1E`, `GDFT_SOC_ZEFF`, or `GDFT_SOC_SOMF`).
 * @param[in] fn_p1vxp1 Optional `libcint` function address for `int2e_p1vxp1_sph` / `int2e_p1vxp1_cart` (required non-zero for `GDFT_SOC_SOMF`; ignored for 1-electron modes).
 * @param[out] h_so_xyz Output real antisymmetric AO spin-orbit matrices, shape `(3, n, n)`.
 * @return 0 on success, or non-zero on error.
 */
int gdft_soc_ao_ints(const gdft_job *job, const double *dm_ao, gdft_soc_mode mode, int64_t fn_p1vxp1, double *h_so_xyz);

/**
 * @brief Compute complex singlet-triplet spin-orbit coupling matrix elements and RMS SOC.
 *
 * Evaluates @f$ \langle S_I | \hat{H}_{\text{SO}} | T_J(m_s) \rangle @f$ for @f$ m_s \in \{-1, 0, +1\} @f$
 * in Hartree and root-mean-square SOC @f$ \sqrt{\sum_{m_s} |\langle S_I | \hat{H}_{\text{SO}} | T_J(m_s) \rangle|^2} @f$
 * in @f$ \text{cm}^{-1} @f$ between TDA, RPA/TDDFT, or ADC(2) singlet and triplet states.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] n Number of AO basis functions.
 * @param[in] nocc Number of active occupied MOs matching the amplitude dimension.
 * @param[in] nvirt Number of virtual MOs matching the amplitude dimension.
 * @param[in] n_sing Number of excited singlet states (>= 0).
 * @param[in] n_trip Number of excited triplet states (> 0).
 * @param[in] include_s0 Non-zero to prepend ground state @f$ S_0 @f$ as row 0 (total rows `n_sing + 1`).
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in] c_occ Active occupied MO coefficients, shape `(n, nocc)`.
 * @param[in] c_virt Virtual MO coefficients, shape `(n, nvirt)`.
 * @param[in] h_so_xyz AO spin-orbit matrices @f$ W_\alpha @f$ from `gdft_soc_ao_ints`, shape `(3, n, n)`.
 * @param[in] x_sing Singlet excitation amplitudes @f$ X^S @f$, shape `(n_sing, nocc * nvirt)` (may be `NULL` if `n_sing == 0`).
 * @param[in] y_sing Optional singlet de-excitation amplitudes @f$ Y^S @f$ (RPA), shape `(n_sing, nocc * nvirt)`, or `NULL`.
 * @param[in] x_trip Triplet excitation amplitudes @f$ X^T @f$, shape `(n_trip, nocc * nvirt)`.
 * @param[in] y_trip Optional triplet de-excitation amplitudes @f$ Y^T @f$ (RPA), shape `(n_trip, nocc * nvirt)`, or `NULL`.
 * @param[out] soc_re Real parts of @f$ \langle S_I | \hat{H}_{\text{SO}} | T_J(m_s) \rangle @f$ in Hartree, shape `(n_rows, n_trip, 3)` (`m_s = -1, 0, +1`).
 * @param[out] soc_im Imaginary parts in Hartree, shape `(n_rows, n_trip, 3)` (`m_s = -1, 0, +1`).
 * @param[out] soc_rms_cm Root-mean-square SOC in @f$ \text{cm}^{-1} @f$, shape `(n_rows, n_trip)`.
 * @return 0 on success, or non-zero on error.
 */
int gdft_soc_st(const void *blas, int64_t n, int64_t nocc, int64_t nvirt,
    int64_t n_sing, int64_t n_trip, int include_s0, int nthreads,
    const double *c_occ, const double *c_virt, const double *h_so_xyz,
    const double *x_sing, const double *y_sing,
    const double *x_trip, const double *y_trip,
    double *soc_re, double *soc_im, double *soc_rms_cm);

/**
 * @brief Solve closed-shell TDA or RPA/TDDFT roots and return excitation energies and `(X, Y)` amplitudes.
 * @param[in] job Job descriptor carrying molecule, basis, functional, `gdft_blas`, and `gdft_cint`.
 * @param[in] nstates Number of excited states requested (> 0).
 * @param[in] triplet 0 for singlet states; non-zero for triplet states.
 * @param[in] paired 0 for TDA (`X` only); non-zero for full RPA/TDDFT (`X` and `Y`).
 * @param[in] frozen Number of frozen core occupied orbitals (>= 0).
 * @param[out] exc_out Excitation energies in Hartree, length `nstates`.
 * @param[out] x_out Excitation amplitudes @f$ X @f$, shape `(nstates, (nocc - frozen) * nvirt)`.
 * @param[out] y_out Optional de-excitation amplitudes @f$ Y @f$ (RPA), shape `(nstates, (nocc - frozen) * nvirt)`, or `NULL`.
 * @param[out] c_mo_out Optional converged MO coefficients in AO basis, shape `(n, nmo)` row-major, or `NULL`.
 * @param[out] n_out Optional actual number of solved roots, or `NULL`.
 * @return 0 on success, or non-zero on error.
 */
int gdft_td_xy_run(const gdft_job *job, int nstates, int triplet, int paired, int frozen,
    double *exc_out, double *x_out, double *y_out, double *c_mo_out, int *n_out);

/**
 * @brief Transform AO multipole integrals to MO basis and contract with TD excitation amplitudes.
 *
 * Transforms each AO integral slice @f$ M^{(c)}_{\text{AO}} @f$ to the occupied-virtual MO block
 * @f$ M^{(c)}_{ia} = (C_{\text{occ}}^\top M^{(c)}_{\text{AO}} C_{\text{virt}})_{ia} @f$ via BLAS-3 `dgemm`,
 * and contracts with all states' `x_amp` (and optionally `y_amp` with `+scale` if `hermi != 0`
 * or `-scale` if `hermi == 0`) in a single BLAS-3 `dgemm`.
 * @param[in] nao Number of AO basis functions.
 * @param[in] nocc Number of active occupied MOs.
 * @param[in] nvirt Number of virtual MOs.
 * @param[in] ncomp Number of multipole components (e.g. 3 for dipole, 9 for quadrupole).
 * @param[in] nstates Number of excited states.
 * @param[in] hermi Non-zero for Hermitian operators (`X + Y`), 0 for anti-Hermitian operators (`X - Y`).
 * @param[in] scale Prefactor applied to the contraction (e.g. `2.0` for restricted singlets, `1.0` per spin for unrestricted).
 * @param[in] ints_ao AO multipole integrals, shape `(ncomp, nao, nao)` row-major.
 * @param[in] c_occ Active occupied MO coefficients, shape `(nao, nocc)` row-major.
 * @param[in] c_virt Virtual MO coefficients, shape `(nao, nvirt)` row-major.
 * @param[in] x_amp Excitation amplitudes @f$ X @f$, shape `(nstates, nocc, nvirt)` row-major.
 * @param[in] y_amp De-excitation amplitudes @f$ Y @f$, shape `(nstates, nocc, nvirt)` row-major, or NULL for TDA/CIS.
 * @param[in] bl Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[out] out Output contracted transition multipoles, shape `(nstates, ncomp)` row-major.
 * @return 0 on success, or `-1` on invalid arguments or allocation failure.
 */
int gdft_td_contract_multipole(int nao, int nocc, int nvirt, int ncomp, int nstates,
    int hermi, double scale, const double *ints_ao, const double *c_occ, const double *c_virt,
    const double *x_amp, const double *y_amp, const gdft_blas *bl, double *out);

/**
 * @brief Compute dimensionless TDDFT/TDHF oscillator strengths in length or velocity gauge.
 *
 * In length gauge (`velocity_gauge == 0`), evaluates @f$ f_n = \tfrac{2}{3} \omega_n |\boldsymbol{\mu}_n|^2 @f$.
 * In velocity gauge (`velocity_gauge != 0`), evaluates @f$ f_n = \tfrac{2}{3} \omega_n^{-1} |\mathbf{p}_n|^2 @f$,
 * adding the order-2 magnetic dipole contribution @f$ \tfrac{\alpha^2}{6} \omega_n |\mathbf{m}_n|^2 @f$
 * when `order > 0` (where @f$ \mathbf{m}_n = \tfrac{1}{2}\langle 0 | \mathbf{r}\times\mathbf{p} | n \rangle @f$).
 * @param[in] nstates Number of excited states.
 * @param[in] velocity_gauge Non-zero for velocity gauge, 0 for length gauge.
 * @param[in] order Multipole expansion order (when `velocity_gauge != 0` and `order > 0`, adds magnetic dipole term).
 * @param[in] e_ha Excitation energies @f$ \omega_n @f$ in Hartree, length `nstates`.
 * @param[in] tdip Electric (length or velocity) transition dipoles, shape `(nstates, 3)` row-major.
 * @param[in] mdip Magnetic transition dipoles @f$ \mathbf{m}_n @f$, shape `(nstates, 3)` row-major (required when `velocity_gauge != 0 && order > 0`).
 * @param[out] f_out Output dimensionless oscillator strengths, length `nstates`.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_td_osc_strength(int nstates, int velocity_gauge, int order, const double *e_ha,
    const double *tdip, const double *mdip, double *f_out);

#ifdef __cplusplus
}
#endif
