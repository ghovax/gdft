/* Kernels of src/excited.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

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
int gdft_dav_orth(const void * blas, int64_t m, int64_t k, int64_t dim, int nthreads, float tol, const float * dirs, const float * basis, float * out, int64_t * out_cnt);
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
int gdft_dav_tda(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * image, float * energies, float * coeff, float * vecs, float * res);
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
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, float flr_val, const float * energies, const int8_t * pending, const float * gaps, const float * res0, const float * res1, float * out, int64_t * out_cnt);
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
int gdft_dav_rpa(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * img_sum, const float * img_diff, float * e, float * plus_coeff, float * minus_coeff, float * plus, float * minus, float * res_plus, float * res_minus);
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
int gdft_mo_ex(const void * blas, int64_t naux, int64_t o, int64_t x, int64_t y, int64_t v, int64_t cnt, const float * left, const float * trial, int trial_trans, const float * right, const float * full, const float * virt_, int64_t n, int64_t chunk, int nthreads, float * res);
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
int gdft_exg_chblk(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * exc, const float * deexc, float * p_oo, float * p_vv, float * unrel, float * sym_tr, float * asym_tr);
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
int gdft_exg_zrhs(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * p_oo, const float * p_vv, const float * exc, const float * deexc, const float * vpot_unrel, const float * d3exc, const float * vpot_sym, const float * vpot_asym, float * half_occ, float * half_virt, float * rhs);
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
int gdft_exg_zdm(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * rot, const float * unrel, float * resp_ao, float * diff);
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
int gdft_exg_w(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * eps, const float * occ, const float * virt, const float * p_oo, const float * p_vv, const float * rot, const float * half_occ, const float * half_virt, const float * vpot_resp, float * ew);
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
int gdft_exg_1e(int64_t n, int64_t natoms, int nthreads, const float * core_deriv, const float * ovlp_deriv, const float * tot_diff, const float * ew, const int64_t * ao_atm, float * grad);
/**
 * @brief Coulomb weights of an excited gradient from fit coefficients, for fitted and packed integral storage alike.
 *
 * Adds @f$ W_P = c^g_P P^{diff} + c^d_P D + c^t_P T @f$ and @f$ M = c^g c^{dT} + c^d c^{gT} + c^t c^{tT} @f$.
 * @p c_t and @p sym_trans are null together.
 */
void gdft_exg_jwts(int64_t naux, int64_t n, int nthreads, const float * c_g, const float * c_d, const float * c_t, const float * dens, const float * diff, const float * sym_trans, float * three_ctr, float * metric);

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
int gdft_exg_dfjw(const void * blas, int64_t nfit, int64_t naux, int64_t n, int nthreads, const float * facs, const float * inv_root, const float * dens, const float * diff, const float * sym_trans, float * three_ctr, float * metric);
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
int gdft_exg_dfk(const void * blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, float xfrac, const float * facs, const float * inv_root, const float * occ, const float * virt, const float * diff, const float * exc, const float * deexc, int has_deexc, float * three_ctr, float * metric);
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
int gdft_exg_sfconv(const void * blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * eri, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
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
int gdft_exg_sfdf(const void * blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * facs, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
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
int gdft_exg_nacdm(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * amp1, const float * amp2, float * sym_trans);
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
int gdft_exg_nacatm(int64_t n, int64_t atom, float e_gap, const int64_t * ao_atm, const float * sym_trans, const float * core_dbra, const float * nuc_deriv, float * out_atom_3);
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
int gdft_mo_facs(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, const float * stor, const float * occ, const float * virt, float * b_oo, float * b_ov, float * b_vv);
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
int gdft_mo_coul(const void * blas, int64_t naux, int64_t cnt, int nchan, float wt, int nthreads, const int64_t * m_in, const float *const * b_in, const float *const * trials, const int64_t * m_a, const float *const * b_a, float *const * out_a, const int64_t * m_b, const float *const * b_b, float *const * out_b);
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
int gdft_mo_comb(int64_t cnt, int64_t dim, int nthreads, const float * gaps, const float * blk, float cw, const float * coul, float dw, const float * dir, float tw, const float * tr, float xw, const float * xc, float * out);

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
int gdft_exg_tmom(const void * blas, int64_t n, int64_t o, int64_t v, int64_t cnt, int nthreads, const float * occ, const float * virt, const float * ints, int trans, const float * amps, float scl, float * out);

#ifdef __cplusplus
}
#endif
