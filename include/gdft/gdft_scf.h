/* Kernels of src/scf.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Build the density-fitted Hartree-Fock exchange matrix @f$ K @f$ in single precision with double accumulation.
 *
 * Computes @f$ K_{\mu\nu} = \sum_P (B_P C_{\text{occ}})(B_P C_{\text{occ}})^\top @f$ in auxiliary chunks using `sgemm` and `ssyrk`, accumulating in double precision.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `ssyrk`).
 * @param[in] naux Number of fitting modes.
 * @param[in] n Number of AO basis functions.
 * @param[in] o Number of occupied MOs.
 * @param[in] facs Stored float32 fitting factors @f$ B_P @f$, shape `(naux, n, n)` row-major.
 * @param[in] c Occupied MO coefficients @f$ C_{\text{occ}} @f$, shape `(n, o)` row-major.
 * @param[in] chunk Auxiliary block size per worker.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[out] ex Output exchange matrix @f$ K @f$ in double precision, shape `(n, n)` row-major.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_df_ex_f(const void *blas, int64_t naux, int64_t n, int64_t o, const double *facs, const double *c, int64_t chunk, int nthreads, double *ex);
/* Evaluate two-spin DF exchange matrices `ex0` and `ex1` from Cholesky factors `facs` and occupied orbitals `c0`, `c1`; returns 0 on success. */
int gdft_df_ex_pair(const void *blas, int64_t naux, int64_t n, int64_t o0, int64_t o1, const double *facs, const double *c0, const double *c1, int64_t chunk, int nthreads, double *ex0, double *ex1);
/* Evaluate occupied-space RI-K exchange matrix `ex` from DF factors `facs`, orbitals `c`, and overlap `ovlp`; returns 0 on success. */
int gdft_df_occ_rik_d(const void *blas, int64_t naux, int64_t n, int64_t o, const double *facs, const double *c, const double *ovlp, double occ_scale, int64_t chunk, int nthreads, double *ex);
/**
 * @brief Apply an upper-triangular transpose @f$ R^\top @f$ in place to a double-precision matrix @f$ X @f$.
 *
 * Overwrites @f$ X \leftarrow R^\top X @f$ in column blocks without extra full-matrix allocation.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] n Number of rows of `r` and `x`.
 * @param[in] m Number of columns of `x`.
 * @param[in] r Upper-triangular matrix @f$ R @f$, shape `(n, n)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads.
 * @param[in,out] x Matrix updated in place to @f$ R^\top X @f$, shape `(n, m)` row-major.
 * @return 0 on success, or `1` if scratch allocation fails.
 */
int gdft_tri_tmul(const void *blas, int64_t n, int64_t m, const double *r, int nthreads, double *x);
/**
 * @brief Compute a Pulay DIIS extrapolated vector in double precision.
 *
 * Builds the error-vector Gram matrix @f$ B_{ij} = \mathbf{e}_i \cdot \mathbf{e}_j @f$, solves the augmented Pulay equations, and returns @f$ \sum_i c_i \mathbf{v}_i @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgesv`).
 * @param[in] cnt Number of DIIS history vectors.
 * @param[in] vec_len Length of each state vector.
 * @param[in] err_len Length of each error vector.
 * @param[in] vecs Array of `cnt` pointers to float64 state vectors.
 * @param[in] errors Array of `cnt` pointers to float64 error vectors.
 * @param[out] out Extrapolated float64 state vector, length `vec_len`.
 * @return 0 on success, or non-zero LAPACK error code if the Pulay linear system is singular.
 */
int gdft_scf_diis_d(const void *blas, int64_t cnt, int64_t vec_len, int64_t err_len, const double *const *vecs, const double *const *errors, double *out);
/* Compute DIIS extrapolated vector `out` from `cnt` history vectors and errors with coefficient cap `cmax`; returns 0 on success. */
int gdft_scf_diis_cmax_d(const void *blas, int64_t cnt, int64_t vec_len, int64_t err_len, const double *const *vecs, const double *const *errors, double cmax, double *out);
/**
 * @brief Construct the canonical orthogonalization matrix @f$ X = U s^{-1/2} @f$ in double precision.
 *
 * Diagonalizes @p ovlp, retains eigenvalues @f$ s_k > \text{tol} @f$, and writes @f$ X_{j k} = U_{j k} s_k^{-1/2} @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dsyevd`).
 * @param[in] n Number of AO basis functions.
 * @param[in] ovlp Symmetric AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] tol Eigenvalue cutoff for dropping linearly dependent canonical orbitals.
 * @param[out] out Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major where `m` is the returned rank.
 * @return Number of retained orthogonal orbitals `m`, or `-1` if eigendecomposition fails.
 */
int64_t gdft_scf_orth_d(const void *blas, int64_t n, const double *ovlp, double tol, double *out, double *edge);
/**
 * @brief Solve the generalized Roothaan-Hall eigenvalue problem @f$ F C = S C \varepsilon @f$ via orthogonalizer @f$ X @f$ in float32.
 *
 * Transforms @f$ F' = X^\top F X @f$, diagonalizes @f$ F' @f$ in double precision, and back-transforms @f$ C = X U @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] nspin Number of spin channels (1 for RHF/RKS, 2 for UHF/UKS).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized MO basis functions.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] x Canonical orthogonalization matrix @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] coeff Output MO coefficient matrices @f$ C @f$, shape `(nspin, n, m)` row-major.
 * @param[out] evals Output MO eigenvalues in Hartree, shape `(nspin, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_diag_f(const void *blas, int64_t nspin, int64_t n, int64_t m, const double *fock, const double *x, double *coeff, double *evals);
/**
 * @brief Build a weighted AO density matrix @f$ D = \sum_{k \in \text{occ}} w_k^2 C_{\cdot k} C_{\cdot k}^\top @f$ in float32.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`ssyrk`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs (columns of `c`).
 * @param[in] occ_cnt Number of occupied orbitals listed in `occ_idx`.
 * @param[in] c MO coefficient matrix @f$ C @f$, shape `(n, m)` row-major.
 * @param[in] occ_idx Indices of occupied orbitals, length `occ_cnt`.
 * @param[in] occ_wts Square-root occupation weights @f$ w_k @f$ (e.g. @f$ \sqrt{2} @f$ for closed-shell), length `occ_cnt`.
 * @param[out] fac Scratch buffer for weighted occupied orbitals, shape `(n, occ_cnt)`.
 * @param[out] dens Symmetric AO density matrix @f$ D @f$, shape `(n, n)` row-major.
 */
void gdft_scf_dens_f(const void *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c, const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens);
/**
 * @brief Compute the orbital gradient / DIIS error matrix @f$ X^\top (F D S - S D F) X @f$ in float32.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized orbitals.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] error Antisymmetric orbital gradient matrices in the orthogonal basis, shape `(nspin, m, m)`.
 */
void gdft_scf_grad_f(const void *blas, int64_t nspin, int64_t n, int64_t m, const double *fock, const double *dens, const double *ovlp, const double *x, double *error);
/**
 * @brief Apply virtual-orbital level shifting to AO Fock matrices in float32.
 *
 * Computes @f$ F_{\text{shifted}} = F + \sigma (S - S D S / \text{occ}) @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nch Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] fock Input AO Fock matrices in Hartree, shape `(nch, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nch, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] sh Level-shift parameter @f$ \sigma @f$ in Hartree.
 * @param[in] occ Orbital occupation factor (2.0 for RHF/RKS, 1.0 for UHF/UKS).
 * @param[out] out Level-shifted AO Fock matrices in Hartree, shape `(nch, n, n)` row-major.
 */
void gdft_scf_lsh_f(const void *blas, int64_t nch, int64_t n, const double *fock, const double *dens, const double *ovlp, double sh, double occ, double *out);
/**
 * @brief Symmetrically orthonormalize the occupied MO block under the AO overlap metric @f$ S @f$.
 *
 * Computes @f$ C_{\text{occ}}' = C_{\text{occ}} (C_{\text{occ}}^\top S C_{\text{occ}})^{-1/2} @f$ and copies virtual orbitals unchanged.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`, `dsyevd`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Total number of MOs.
 * @param[in] occ Number of leading occupied orbitals to orthonormalize.
 * @param[in] c Input MO coefficients, shape `(n, m)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[out] out Output MO coefficients with orthonormalized occupied block, shape `(n, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_oocc_f(const void *blas, int64_t n, int64_t m, int64_t occ, const double *c, const double *ovlp, double *out);
/**
 * @brief Construct the Guest-Saunders ROKS effective AO Fock matrix and MO gradient.
 *
 * Assembles the unified MO Fock matrix from @f$ \alpha @f$ and @f$ \beta @f$ Fock matrices across doubly-occupied, singly-occupied, and virtual blocks, transforms back to AO basis, and projects the antisymmetric gradient into the orthogonal basis.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs.
 * @param[in] closed Number of doubly occupied orbitals.
 * @param[in] open_stop Exclusive upper index of singly occupied orbitals (`closed + nopen`).
 * @param[in] fock_a Alpha-spin AO Fock matrix in Hartree, shape `(n, n)`.
 * @param[in] fock_b Beta-spin AO Fock matrix in Hartree, shape `(n, n)`.
 * @param[in] orbs Current MO coefficients, shape `(n, m)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] z_eff Symmetrized ROKS effective AO Fock matrix, shape `(n, n)` row-major.
 * @param[out] error ROKS orbital gradient in the orthogonal basis, shape `(m, m)` row-major.
 */
void gdft_scf_roks_f(const void *blas, int64_t n, int64_t m, int64_t closed, int64_t open_stop, const double *fock_a, const double *fock_b, const double *orbs, const double *ovlp, const double *x, double *z_eff, double *error);
/**
 * @brief Return the maximum absolute value @f$ \max_i |a_i| @f$ of a float32 array.
 * @param[in] cnt Number of elements.
 * @param[in] a Input float32 array, length `cnt`.
 * @return Maximum absolute element value (`0.0f` if `cnt <= 0`).
 */
double gdft_scf_max_f(int64_t cnt, const double *a);
/**
 * @brief Compute the inner product / matrix trace @f$ \sum_i a_i b_i @f$ of two float32 arrays in double precision.
 * @param[in] cnt Number of elements.
 * @param[in] a First float32 array, length `cnt`.
 * @param[in] b Second float32 array, length `cnt`.
 * @return Double-precision inner product @f$ \sum_{i=0}^{\text{cnt}-1} a_i b_i @f$.
 */
double gdft_scf_tr_f(int64_t cnt, const double *a, const double *b);
/**
 * @brief Sum per-spin matrices into a single total matrix @f$ \text{out} = \sum_s a_s @f$.
 * @param[in] nspin Number of spin channels.
 * @param[in] nn Number of elements per spin channel (e.g. `n * n`).
 * @param[in] a Input per-spin arrays, shape `(nspin, nn)` row-major.
 * @param[out] out Summed output array, length `nn`.
 */
void gdft_scf_sspin_f(int64_t nspin, int64_t nn, const double *a, double *out);
/**
 * @brief Form half-contracted COSX grid vectors @f$ D \phi(g) @f$ and @f$ D B(g) @f$ for one grid batch.
 *
 * Contracts each spin density matrix with active AO grid values @p vals and fitted/exchange basis @p df at @p npts quadrature points.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Total number of AO basis functions.
 * @param[in] act Number of active AO basis functions in this grid batch.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] dm Spin density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] idx Global AO indices of active functions, length `act`.
 * @param[in] vals Active AO values on the grid, shape `(act, npts)` row-major.
 * @param[in] df Auxiliary/COSX basis values on the grid, shape `(n, npts)` row-major.
 * @param[out] vecs Output contracted grid vectors, shape `(2 * nspin, n, npts)` row-major.
 */
void gdft_cosx_vecs(const void *blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const double *dens, const int64_t *idx, const double *vals, const double *df, double *vecs);
/**
 * @brief Accumulate weighted COSX grid contractions into the spin exchange matrices @f$ K_s @f$.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`sgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Total number of AO basis functions.
 * @param[in] act Number of active AO basis functions in this grid batch.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] idx Global AO indices of active functions, length `act`.
 * @param[in] vals Active AO values on the grid, shape `(act, npts)` row-major.
 * @param[in] df_bas COSX/DF basis grid values, shape `(n, npts)` row-major.
 * @param[in] wts Quadrature weights for this grid batch, length `npts`.
 * @param[in] ctr Half-contracted grid vectors from `gdft_cosx_vecs`, shape `(2 * nspin, n, npts)`.
 * @param[in,out] out Spin exchange matrices accumulated in place, shape `(nspin, n, n)` row-major.
 */
void gdft_cosx_acc(const void *blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const int64_t *idx, const double *vals, const double *df_bas, const double *wts, const double *ctr, double *out);
/**
 * @brief Symmetrize and halve COSX exchange matrices @f$ K_s \leftarrow \tfrac{1}{4}(K_s + K_s^\top) @f$ (and @f$ \tfrac{1}{2} @f$ on diagonal).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in,out] out Spin exchange matrices symmetrized in place, shape `(nspin, n, n)` row-major.
 */
void gdft_cosx_sym(int64_t nspin, int64_t n, double *out);
/**
 * @brief Screen shell pairs for COSX grid evaluation using Schwarz-like pair bounds and vector maxima.
 *
 * Retains shell pairs @f$ (i, j) @f$ where @f$ \max(|\text{vecs}_i|, |\text{vecs}_j|) \cdot \text{pair\_bounds}[k] > \text{tol} @f$.
 * @param[in] nch Number of vector channels (`2 * nspin`).
 * @param[in] n Number of AO basis functions.
 * @param[in] npts Number of grid points in this batch.
 * @param[in] vecs Half-contracted grid vectors, shape `(nch, n, npts)`.
 * @param[in] nshells Total number of AO shells.
 * @param[in] fn_shs Shell index for each AO function, length `n`.
 * @param[in] npairs Total number of candidate shell pairs.
 * @param[in] sh0 First shell index of each candidate pair, length `npairs`.
 * @param[in] sh1 Second shell index of each candidate pair, length `npairs`.
 * @param[in] pair_bounds Precomputed shell-pair upper bounds, length `npairs`.
 * @param[in] tol Screening cutoff threshold.
 * @param[out] kp0 Surviving first shell indices, length at most `npairs`.
 * @param[out] kp1 Surviving second shell indices, length at most `npairs`.
 * @return Number of surviving shell pairs.
 */
int64_t gdft_cosx_pairs(int64_t nch, int64_t n, int64_t npts, const double *vecs, int64_t nshell, const int64_t *fn_shs, int64_t npairs, const int64_t *sh0, const int64_t *sh1, const double *pair_bounds, double tol, int64_t *kp0, int64_t *kp1);
/**
 * @brief Solve the generalized Roothaan-Hall eigenvalue problem @f$ F C = S C \varepsilon @f$ via orthogonalizer @f$ X @f$ in float64.
 *
 * Transforms @f$ F' = X^\top F X @f$, symmetrizes and diagonalizes @f$ F' @f$, and back-transforms @f$ C = X U @f$ for each spin channel.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`, `dsyevd`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized MOs.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] coeff Output MO coefficient matrices @f$ C @f$, shape `(nspin, n, m)` row-major.
 * @param[out] evals Output MO eigenvalues in Hartree, shape `(nspin, m)` row-major.
 * @return 0 on success, or non-zero LAPACK error code.
 */
int gdft_scf_diag_d(const void *blas, int64_t nspin, int64_t n, int64_t m, const double *fock, const double *x, double *coeff, double *evals);
/**
 * @brief Compute the orbital gradient / DIIS error matrix @f$ X^\top (F D S - S D F) X @f$ in float64.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[in] nspin Number of spin channels.
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of orthogonalized orbitals.
 * @param[in] fock AO Fock matrices in Hartree, shape `(nspin, n, n)` row-major.
 * @param[in] dm AO density matrices, shape `(nspin, n, n)` row-major.
 * @param[in] ovlp AO overlap matrix @f$ S @f$, shape `(n, n)` row-major.
 * @param[in] x Canonical orthogonalizer @f$ X @f$, shape `(n, m)` row-major.
 * @param[out] error Antisymmetric orbital gradient matrices in the orthogonal basis, shape `(nspin, m, m)`.
 */
void gdft_scf_grad_d(const void *blas, int64_t nspin, int64_t n, int64_t m, const double *fock, const double *dens, const double *ovlp, const double *x, double *error);
/**
 * @brief Build a weighted AO density matrix @f$ D = \sum_{k \in \text{occ}} w_k^2 C_{\cdot k} C_{\cdot k}^\top @f$ in float64.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dsyrk`).
 * @param[in] n Number of AO basis functions.
 * @param[in] m Number of MOs.
 * @param[in] occ_cnt Number of occupied orbitals listed in `occ_idx`.
 * @param[in] c MO coefficient matrix @f$ C @f$, shape `(n, m)` row-major.
 * @param[in] occ_idx Indices of occupied orbitals, length `occ_cnt`.
 * @param[in] occ_wts Square-root occupation weights @f$ w_k @f$, length `occ_cnt`.
 * @param[out] fac Scratch buffer for weighted occupied orbitals, shape `(n, occ_cnt)`.
 * @param[out] dens Symmetric AO density matrix @f$ D @f$, shape `(n, n)` row-major.
 */
/* Recursive second-order trace-correcting spectral projection (SP2) density-matrix purification
 * in the orthogonalized basis: maps symmetric F_orth (n, n) to idempotent P_orth (n, n) with Tr(P_orth) = nocc. */
/* Abelian point-group SOAO block-diagonal orthogonalization and Fock diagonalization. */
int64_t gdft_scf_orth_soao_d(const gdft_blas *blas, int64_t n, const double *S, double tol,
    int nirr, const int64_t *blk_off, const int64_t *blk_n, const double *U_so,
    double *X_out, int64_t *mo_off, int64_t *mo_n, double *edge);
/* Diagonalize symmetric Fock matrix `F` block-by-block in symmetry-adapted basis `X_so` into `C_out` and `eps_out` (Ha); returns 0 on success. */
int gdft_scf_diag_soao_d(const gdft_blas *blas, int64_t n, int64_t nmo, const double *F,
    const double *X_so, int nirr, const int64_t *mo_off, const int64_t *mo_n,
    double *C_out, double *eps_out);

/* Compute orthonormal density matrix `P_orth` for `nocc` orbitals via dense SP2 purification of `F_orth`; returns 0 on success. */
int gdft_scf_purify_sp2_d(const gdft_blas *blas, int64_t n, int64_t nocc, const double *F_orth,
    double *P_orth, int max_iter, double tol, int *out_iters);

/* Assemble density matrix `dens` from MO coefficients `c`, occupied indices `occ_idx`, and weights `occ_wts` using scratch `fac`. */
void gdft_scf_dens_d(const void *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c, const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens);

/**
 * @brief Evaluate the compact float32 MLP SCF damping/mixing controller.
 * @param[in] feat Input feature vector of length 12.
 * @param[out] out Output control probabilities of length 4.
 */
/**
 * @brief Evaluate the v2 float32 Pre-LN Residual SiLU MLP SCF convergence controller.
 * @param[in] feat Input 16-element dimensionless physical state vector (float32).
 * @param[out] out Output 4-element control probabilities [mix, damp, shift, qc] in (0, 1).
 */

int gdft_dav_sym_lowest(const gdft_blas *bl, int64_t dim, int nroots, const double *A, double *evals, double *evecs, int nthreads);

/**
 * @brief Build the restricted Hartree-Fock two-particle AO density matrix.
 *
 * Computes @f$ \Gamma_{ijkl} = D_{ij} D_{kl} - \tfrac{1}{2} D_{il} D_{jk} @f$
 * in double precision across all @f$ \text{nao}^4 @f$ elements using OpenMP.
 * @param[in] nao Number of AO basis functions.
 * @param[in] dm1 One-particle AO density matrix @f$ D @f$, shape `(nao, nao)` row-major.
 * @param[out] dm2 Output two-particle AO density matrix @f$ \Gamma @f$, shape `(nao, nao, nao, nao)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads (values <= 0 default to 1).
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_scf_rdm2_rhf(int nao, const double *dm1, double *dm2, int nthreads);

/**
 * @brief Build the unrestricted Hartree-Fock spin-resolved two-particle AO density matrices.
 *
 * Computes @f$ \Gamma^{\alpha\alpha}_{ijkl} = D^\alpha_{ij} D^\alpha_{kl} - D^\alpha_{il} D^\alpha_{jk} @f$,
 * @f$ \Gamma^{\alpha\beta}_{ijkl} = D^\alpha_{ij} D^\beta_{kl} @f$, and
 * @f$ \Gamma^{\beta\beta}_{ijkl} = D^\beta_{ij} D^\beta_{kl} - D^\beta_{il} D^\beta_{jk} @f$
 * in double precision using OpenMP.
 * @param[in] nao Number of AO basis functions.
 * @param[in] dm1a Alpha one-particle AO density matrix @f$ D^\alpha @f$, shape `(nao, nao)` row-major.
 * @param[in] dm1b Beta one-particle AO density matrix @f$ D^\beta @f$, shape `(nao, nao)` row-major.
 * @param[out] dm2aa Output alpha-alpha two-particle density, shape `(nao, nao, nao, nao)` row-major.
 * @param[out] dm2ab Output alpha-beta two-particle density, shape `(nao, nao, nao, nao)` row-major.
 * @param[out] dm2bb Output beta-beta two-particle density, shape `(nao, nao, nao, nao)` row-major.
 * @param[in] nthreads Number of OpenMP worker threads (values <= 0 default to 1).
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_scf_rdm2_uhf(int nao, const double *dm1a, const double *dm1b,
    double *dm2aa, double *dm2ab, double *dm2bb, int nthreads);

/**
 * @brief Evaluate one-electron and two-electron SCF energy contractions in atomic units.
 *
 * For restricted wavefunctions (`unres == 0`), evaluates
 * @f$ E_1 = \operatorname{Tr}(h_{1e} D) @f$ and @f$ E_2 = \tfrac{1}{2} \operatorname{Tr}(V_{\text{HF}} D) @f$.
 * For unrestricted wavefunctions (`unres != 0`), sums the alpha and beta contractions.
 * @param[in] nao Number of AO basis functions.
 * @param[in] unres Non-zero for spin-unrestricted (alpha/beta), 0 for restricted.
 * @param[in] dm_a Total (restricted) or alpha (unrestricted) AO density matrix, shape `(nao, nao)` row-major.
 * @param[in] dm_b Beta AO density matrix (required when `unres != 0`, ignored otherwise), shape `(nao, nao)` row-major.
 * @param[in] h1e Core Hamiltonian matrix @f$ h_{1e} @f$, shape `(nao, nao)` row-major.
 * @param[in] vhf_a Effective two-electron potential (total or alpha), shape `(nao, nao)` row-major; may be NULL if only `e1_out` is needed.
 * @param[in] vhf_b Beta effective two-electron potential (when `unres != 0`), shape `(nao, nao)` row-major.
 * @param[out] e1_out Output one-electron energy @f$ E_1 @f$ in Hartree.
 * @param[out] e2_out Output two-electron energy @f$ E_2 @f$ in Hartree.
 * @return 0 on success, or `-1` on invalid arguments.
 */
int gdft_scf_energy_elec(int nao, int unres, const double *dm_a, const double *dm_b,
    const double *h1e, const double *vhf_a, const double *vhf_b, double *e1_out, double *e2_out);

/**
 * @brief Compute the MO-basis electronic orbital gradient @f$ 2 C_{\text{virt}}^\top F C_{\text{occ}} @f$.
 *
 * Evaluates the virtual-occupied Fock block via BLAS-3 `dgemm` in double precision.
 * @param[in] nao Number of AO basis functions.
 * @param[in] nocc Number of occupied MOs.
 * @param[in] nvirt Number of virtual MOs.
 * @param[in] c_occ Occupied MO coefficients, shape `(nao, nocc)` row-major.
 * @param[in] c_virt Virtual MO coefficients, shape `(nao, nvirt)` row-major.
 * @param[in] fock AO Fock matrix @f$ F @f$, shape `(nao, nao)` row-major.
 * @param[in] bl Pointer to the `gdft_blas` dispatch table (`dgemm`).
 * @param[out] grad_out Output orbital gradient @f$ 2 C_{\text{virt}}^\top F C_{\text{occ}} @f$, shape `(nvirt, nocc)` row-major.
 * @return 0 on success, or `-1` on invalid arguments or allocation failure.
 */
int gdft_scf_orb_grad(int nao, int nocc, int nvirt, const double *c_occ, const double *c_virt,
    const double *fock, const gdft_blas *bl, double *grad_out);

/**
 * @brief Compute unrestricted spin expectation value <S^2> and multiplicity 2S+1 in double precision.
 * @param[in] blas Pointer to the `gdft_blas` dispatch table (`dgemm`), or NULL for default.
 * @param[in] nao Number of AO basis functions.
 * @param[in] na Number of occupied alpha MOs.
 * @param[in] nb Number of occupied beta MOs.
 * @param[in] mo_a Occupied alpha MO coefficients, shape `(nao, na)` row-major.
 * @param[in] mo_b Occupied beta MO coefficients, shape `(nao, nb)` row-major.
 * @param[in] ovlp AO overlap matrix, shape `(nao, nao)` row-major.
 * @param[out] s2_out Output <S^2> expectation value.
 * @param[out] mult_out Optional output multiplicity `sqrt(max(0, 1 + 4 * <S^2>))`.
 * @return 0 on success, or `-1` on invalid arguments or allocation failure.
 */
int gdft_scf_sspin_d(const void *blas, int64_t nao, int64_t na, int64_t nb,
    const double *mo_a, const double *mo_b, const double *ovlp, double *s2_out, double *mult_out);

#ifdef __cplusplus
}
#endif
