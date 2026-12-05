/* Kernels of src/integrals/contract.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute double-precision matrix-vector product @f$ y = A x @f$.
 * @param[in] matrix Input matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input vector @f$ x @f$, length `columns`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[out] output Output vector @f$ y @f$, length `rows`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output, int64_t nthreads);
/**
 * @brief Compute mixed-precision matrix-vector product @f$ y = A x @f$ (float32 matrix, float64 vector/output).
 * @param[in] matrix Input single-precision matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input double-precision vector @f$ x @f$, length `columns`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[out] output Output double-precision vector @f$ y @f$, length `rows`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, double *output, int64_t nthreads);
/**
 * @brief Compute double-precision transposed matrix-vector product @f$ y = A^\top x @f$.
 *
 * Accumulates column blocks of width @p block in parallel without forming @f$ A^\top @f$.
 * @param[in] matrix Input matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input vector @f$ x @f$, length `rows`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[in] block Column tile width for parallelization.
 * @param[out] output Output vector @f$ y @f$, length `columns`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_mv_d(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk, double *output, int64_t nthreads);
/**
 * @brief Compute mixed-precision transposed matrix-vector product @f$ y = A^\top x @f$ (float32 matrix, float64 vector/output).
 *
 * Accumulates column blocks of width @p block in parallel without forming @f$ A^\top @f$.
 * @param[in] matrix Input single-precision matrix @f$ A @f$, shape `(rows, columns)` row-major.
 * @param[in] vector Input double-precision vector @f$ x @f$, length `rows`.
 * @param[in] rows Number of matrix rows.
 * @param[in] columns Number of matrix columns.
 * @param[in] block Column tile width for parallelization.
 * @param[out] output Output double-precision vector @f$ y @f$, length `columns`.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_mv_f(const double *mat, const double *vec, int64_t rows, int64_t cols, int64_t blk, double *output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed double matrices into full symmetric double matrices.
 * @param[in] packed Lower-triangular packed matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_d(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed double matrices into full symmetric float32 matrices.
 * @param[in] packed Lower-triangular packed double matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric float32 matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_f(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
/**
 * @brief Unpack row-major lower-triangular packed float32 matrices into full symmetric float32 matrices.
 * @param[in] packed Lower-triangular packed float32 matrices, shape `(count, size * (size + 1) / 2)`.
 * @param[in] count Number of packed matrices.
 * @param[in] size Matrix dimension.
 * @param[out] output Unpacked full symmetric float32 matrices, shape `(count, size, size)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_unpack_ff(const double *packed, int64_t count, int64_t size, double *output, int64_t nthreads);
/**
 * @brief Contract a 4-center ERI tensor with a density matrix to form the exchange matrix.
 *
 * Computes @f$ K_{ij} = \sum_{kl} (ik|jl) D_{kl} @f$ in double precision.
 * @param[in] eri Four-center electron repulsion integrals @f$ (ik|jl) @f$ in chemist's notation, shape `(n, n, n, n)` row-major.
 * @param[in] density Density matrix @f$ D_{kl} @f$, shape `(n, n)` row-major.
 * @param[in] n Number of AO basis functions.
 * @param[out] output Exchange matrix @f$ K_{ij} @f$, shape `(n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_ex_tensor(const double *eri, const double *dens, int64_t n, double *output, int64_t nthreads);
/**
 * @brief Build Coulomb matrices @f$ J_c @f$ for a stack of density matrices from an in-core 4-center ERI tensor.
 *
 * Computes @f$ J_{c, \mu\nu} = \sum_{\lambda\sigma} (\mu\nu|\lambda\sigma) D_{c, \lambda\sigma} @f$ via `dgemm`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] eri Four-center ERI tensor, shape `(n * n, n * n)` row-major.
 * @param[in] dm Stack of density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Output Coulomb matrices @f$ J_c @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_conv_coul(const void *blas, const double *eri, const double *dens, int64_t cnt, int64_t n, double *out, int64_t nthreads);
/**
 * @brief Build exchange matrices @f$ K_c @f$ for a stack of density matrices from an in-core 4-center ERI tensor.
 *
 * Calls `gdft_ex_tensor` for each density matrix @f$ D_c @f$ in the stack.
 * @param[in] eri Four-center ERI tensor, shape `(n, n, n, n)` row-major.
 * @param[in] dm Stack of density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[in] n Number of AO basis functions.
 * @param[out] out Output exchange matrices @f$ K_c @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_conv_k(const double *eri, const double *dens, int64_t cnt, int64_t n, double *out, int64_t nthreads);
/**
 * @brief Build exchange matrices for non-symmetric transition products @f$ T_c = L R_c^\top @f$ from an in-core ERI tensor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] eri Four-center ERI tensor, shape `(n, n, n, n)` row-major.
 * @param[in] left Left factor matrix @f$ L @f$, shape `(n, k)` row-major.
 * @param[in] right Stack of right factor matrices @f$ R_c @f$, shape `(cnt, n, k)` row-major.
 * @param[in] cnt Number of right-hand factor matrices.
 * @param[in] n Number of AO basis functions.
 * @param[in] k Inner contraction dimension (e.g. number of occupied MOs).
 * @param[out] out Output transition exchange matrices @f$ K(L R_c^\top) @f$, shape `(cnt, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_conv_tk(const void *blas, const double *eri, const double *left, const double *right, int64_t cnt, int64_t n, int64_t k, double *out, int64_t nthreads);
/**
 * @brief Compute density-fitted Coulomb fitting coefficients and @f$ J @f$ matrices for a density stack.
 *
 * Supports both full orthogonalized factor storage `(nfit, n, n)` and packed raw 3-center storage `(naux, n*(n+1)/2)`, which is contracted with @f$ V^{-1} @f$ of the metric factor.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] storage Stored float32 3-center integrals or orthogonalized fitting factors.
 * @param[in] mf Metric factor from `gdft_metfac_init` (`naux`, `nfit`); full storage uses only `nfit` unless @p coeffs_out is set.
 * @param[in] n Number of AO basis functions.
 * @param[in] pack Non-zero if `storage` is packed raw 3-center integrals; 0 if full orthogonalized factors.
 * @param[in] dm Stack of AO density matrices, shape `(cnt, n, n)` row-major.
 * @param[in] cnt Number of density matrices.
 * @param[out] coeffs_out Optional output fitting coefficients, shape `(cnt, naux)`, or `NULL`.
 * @param[out] coul Optional output Coulomb matrices @f$ J_c @f$, shape `(cnt, n, n)` row-major, or `NULL`.
 * @param[in] nthreads Number of OpenMP/BLAS threads.
 */
void gdft_df_coul(const void *blas, const double *stor, const gdft_metfac *mf, int64_t n, int64_t pack, const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads);
/**
 * @brief Transform packed 3-center integrals into unpacked orthogonalized density-fitting factors.
 *
 * Computes @f$ B_{k, \mu\nu} = \sum_P R_{Pk} (P|\mu\nu) @f$ via `sgemm` and unpacks lower triangles to full symmetric `(nfit, n, n)` tensors.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] storage Packed lower-triangular 3-center integrals @f$ (P|\mu\nu) @f$, shape `(naux, n*(n+1)/2)`.
 * @param[in] rm12 Metric inverse square-root factor @f$ R @f$, shape `(naux, nfit)` row-major.
 * @param[in] naux Number of auxiliary functions.
 * @param[in] nfit Number of orthonormalized fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[out] facs Output full symmetric fitting factors @f$ B @f$, shape `(nfit, n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_df_facs(const void *blas, const double *stor, const double *rm12, int64_t naux, int64_t nfit, int64_t n, double *facs, int64_t nthreads);
/**
 * @brief Compute direct and transposed MO-basis exchange contractions in single precision with double accumulation.
 *
 * Evaluates @f$ D_{c, ia} = \sum_{P, j, b} B^{\text{oo}}_{P, ij} T_{c, jb} B^{\text{vv}}_{P, ba} @f$ and @f$ X_{c, ia} = \sum_{P, j, b} B^{\text{ov}}_{P, ib} T^\top_{c, bj} B^{\text{ov}}_{P, ja} @f$ in auxiliary chunks.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] naux Number of auxiliary fitting modes.
 * @param[in] o Number of occupied MOs.
 * @param[in] v Number of virtual MOs.
 * @param[in] n Number of AO basis functions.
 * @param[in] count Number of trial vectors.
 * @param[in] boo Occupied-occupied fitting factors @f$ B^{\text{oo}} @f$, shape `(naux, o, o)`.
 * @param[in] bov Occupied-virtual fitting factors @f$ B^{\text{ov}} @f$, shape `(naux, o, v)`.
 * @param[in] trial Trial vectors @f$ T @f$, shape `(count, o, v)` row-major.
 * @param[in] bvv Optional virtual-virtual fitting factors @f$ B^{\text{vv}} @f$, shape `(naux, v, v)`, or `NULL` to build from `full`.
 * @param[in] full Full AO fitting factors @f$ B @f$, shape `(naux, n, n)`, used if `bvv == NULL`.
 * @param[in] virtual_ Virtual MO coefficients, shape `(n, v)` row-major, used if `bvv == NULL`.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] direct Direct exchange contraction output, shape `(count, o, v)` in double precision.
 * @param[out] transposed Transposed exchange contraction output, shape `(count, o, v)` in double precision.
 * @return 0 on success, or non-zero if scratch allocation fails.
 */
int gdft_mo_exf(const void *blas, int64_t naux, int64_t o, int64_t v, int64_t n, int64_t count, const double *boo, const double *bov, const double *trial, const double *bvv, const double *full, const double *virt_, int64_t chunk, int nthreads, double *direct, double *trans);
/**
 * @brief Compute single-precision transposed matrix product @f$ \text{out} = r^\top x @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] r Left matrix @f$ r @f$, shape `(naux, nfit)` row-major.
 * @param[in] x Right matrix @f$ x @f$, shape `(naux, m)` row-major.
 * @param[in] naux Shared inner dimension.
 * @param[in] nfit Number of output rows (columns of `r`).
 * @param[in] m Number of output columns (columns of `x`).
 * @param[out] out Output matrix @f$ r^\top x @f$, shape `(nfit, m)` row-major.
 * @param[in] nthreads Thread count parameter (unused; BLAS handles threading).
 */
void gdft_trans_mul(const void *blas, const double *r, const double *x, int64_t naux, int64_t nfit, int64_t m, double *out, int64_t nthreads);
/**
 * @brief Factorize the symmetric Coulomb metric @f$ V @f$ into a float32 inverse square-root factor @f$ R @f$.
 *
 * Applies Jacobi equilibration @f$ d_i = V_{ii}^{-1/2} @f$, takes the eigendecomposition and drops eigenvalues @f$ \le \text{tol} \cdot \lambda_{\max} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table.
 * @param[in] metric Symmetric positive-(semi)definite Coulomb metric @f$ V @f$ in double precision, shape `(n, n)` row-major.
 * @param[in] n Number of auxiliary basis functions.
 * @param[in] tol Relative eigenvalue cutoff threshold for linear dependence.
 * @param[out] fac Output float32 factor @f$ R @f$ such that @f$ R R^\top \approx V^{-1} @f$, shape `(n, nfit)` row-major.
 * @param[in] nthreads Thread count parameter (unused).
 * @return Number of retained fitting columns `nfit`, or `0` on failure.
 */
int64_t gdft_metric_ifac(const void *blas, const double *metric, int64_t n, double tol, double *fac, int64_t nthreads);
/**
 * @brief Transpose the leading two dimensions of a 3D double-precision array `(a, b, c) -> (b, a, c)`.
 * @param[in] vals Input array, shape `(a, b, c)` row-major.
 * @param[in] a First dimension size.
 * @param[in] b Second dimension size.
 * @param[in] c Trailing contiguous slice length.
 * @param[out] out Transposed output array, shape `(b, a, c)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_ld_d(const double *vals, int64_t a, int64_t b, int64_t c, double *out, int64_t nthreads);
/**
 * @brief Transpose the leading two dimensions of a 3D float32 array `(a, b, c) -> (b, a, c)`.
 * @param[in] vals Input array, shape `(a, b, c)` row-major.
 * @param[in] a First dimension size.
 * @param[in] b Second dimension size.
 * @param[in] c Trailing contiguous slice length.
 * @param[out] out Transposed output array, shape `(b, a, c)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_trans_ld_f(const double *vals, int64_t a, int64_t b, int64_t c, double *out, int64_t nthreads);
/**
 * @brief Weighted sum of a square matrix and its transpose, @f$ O = \alpha (A + \beta A^\top) @f$.
 *
 * Mirrored 4 x 4 tiles are transposed in registers, so neither operand is walked with a stride of @p n.
 * @param[in] n Matrix dimension.
 * @param[in] a Input, shape `(n, n)`.
 * @param[in] alpha Overall weight.
 * @param[in] beta Weight of the transpose.
 * @param[in] add Nonzero accumulates into @p out, which then must not alias @p a.
 * @param[in,out] out Result, shape `(n, n)`; may be @p a when @p add is zero.
 * @param[in] nthreads Number of OpenMP worker threads.
 */
void gdft_symz(int64_t n, const double *a, double alpha, double beta, int add, double *out, int nthreads);
/**
 * @brief Density-fitted exchange for non-symmetric transition products @f$ T_c = L R_c^\top @f$.
 *
 * Evaluates @f$ K_c = \sum_P (B_P L)(B_P R_c)^\top @f$ with float32 products and a double running sum.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] facs Fitting factors @f$ B_P @f$, shape `(nfit, n, n)`, each symmetric.
 * @param[in] nfit Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] left Left factor @f$ L @f$, shape `(n, k)`.
 * @param[in] k Inner contraction dimension.
 * @param[in] right Right factors @f$ R_c @f$, shape `(cnt, n, k)`.
 * @param[in] cnt Number of right factors.
 * @param[in] blk Auxiliary block size per worker.
 * @param[out] out Transition exchange matrices, shape `(cnt, n, n)`.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @return 0 on success, 1 if scratch allocation fails.
 */
int gdft_df_tk(const void *blas, const double *facs, int64_t nfit, int64_t n, const double *left, int64_t k, const double *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads);

/**
 * @brief Weights of the density-fitted Coulomb and exchange nuclear gradient.
 *
 * The derivative of the fitted two-electron energy is @f$ \sum_P W_{P\mu\nu} \partial(P|\mu\nu) - \tfrac12 \sum_{PQ} M_{PQ} \partial V_{PQ} @f$.
 * Contract @p wts with `gdft_3c_grad` and @p met with `gdft_metric_grad`.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] facs Fitting factors from `gdft_df_facs`, shape `(nfit, n, n)`.
 * @param[in] mf Metric factor from `gdft_metfac_init`.
 * @param[in] dens AO density @f$ D @f$, shape `(n, n)`.
 * @param[in] occ Occupied factors @f$ L_s @f$ of @p nset orbital sets, each of shape `(n, no[s])`; unused when @p hyb_x is zero.
 * @param[in] hyb_x Factor of the exchange energy @f$ -\tfrac14 \sum_s \mathrm{tr}(D_s K[D_s]) @f$ with @f$ D_s = L_s L_s^\top @f$.
 * @param[out] coeff Fitting coefficients, length `naux`.
 * @param[out] wts Three-center weights, shape `(naux, n, n)`; unused when @p hyb_x is zero (pass @p coeff and @p dens to `gdft_3c_grad`).
 * @param[out] met Two-center weights @f$ M @f$, shape `(naux, naux)`.
 * @return 0 on success, 1 if scratch allocation fails.
 */
int gdft_df_gwts(const void *blas, const double *facs, const gdft_metfac *mf, int64_t n, const double *dens, const double *const *occ, const int64_t *no, int64_t nset, double hyb_x, double *coeff, double *wts, double *metric, int64_t nthreads);


/* Lock-free sparse CSR occ-RI-K exchange contraction (zero omp critical over n*n) (N02/L07). */
int gdft_df_csr_occ_rik(const void *blas, int64_t nfit, int64_t n, int64_t nocc,
    const int64_t *row_ptr, const int64_t *col_idx, const double *b_vals,
    const double *c_occ, double occ_scale, int nthreads, double *K_out);

#ifdef __cplusplus
}
#endif
