/**
 * @file gdft_bcsr.h
 * @brief Arena-backed Block-Compressed Sparse Row (BCSR) matrix engine and transpose-free tensor kernels.
 */
#pragma once
#include "gdft_blas.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Arena-backed block-compressed sparse row matrix in float64. */
typedef struct {
    int64_t n;       /**< Global matrix dimension (square n x n). */
    int64_t nblk;    /**< Number of row/column blocks. */
    int64_t blk_sz;  /**< Maximum block dimension. */
    int64_t nnz_blk; /**< Number of stored nonzero blocks. */
    int64_t *blk_off; /**< Block starting indices, length nblk + 1. */
    int64_t *blk_dim; /**< Block dimensions, length nblk. */
    int64_t *row_ptr; /**< CSR row block pointers, length nblk + 1. */
    int64_t *col_idx; /**< CSR column block indices, length nnz_blk. */
    int64_t *val_off; /**< Offset into data[] for each stored block, length nnz_blk + 1. */
    double *frob;     /**< Precomputed Frobenius norm of each stored block, length nnz_blk. */
    double *data;     /**< Contiguous float64 block payloads. */
} gdft_bcsr;

/* Convert dense n x n row-major matrix `A` to BCSR format with block size `blk_sz` dropping blocks below `tau_blk`; returns 0 on success. */
int gdft_bcsr_from_dense(int64_t n, int64_t blk_sz, const double *restrict A, double tau_blk, gdft_bcsr *out);
/* Scatter BCSR matrix `A` into caller-allocated dense n x n row-major buffer `out`; returns 0 on success. */
int gdft_bcsr_to_dense(const gdft_bcsr *A, double *restrict out);
/* Construct a scaled n x n BCSR identity matrix (`scale * I`) with block size `blk_sz`; returns 0 on success. */
int gdft_bcsr_eye(int64_t n, int64_t blk_sz, double scale, gdft_bcsr *out);
/* Deep-copy BCSR matrix `A` into `out`; returns 0 on success. */
int gdft_bcsr_copy(const gdft_bcsr *A, gdft_bcsr *out);
/* Compute the block transpose of BCSR matrix `A` into `At`; returns 0 on success. */
int gdft_bcsr_transpose(const gdft_bcsr *A, gdft_bcsr *At);
/* Compute C = alpha * A + beta * B in BCSR format, dropping output blocks with Frobenius norm below `tau_blk`; returns 0 on success. */
int gdft_bcsr_axpy(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B, double tau_blk, gdft_bcsr *C);
/* Compute C = alpha * A * B in BCSR format using `blas` and `nthreads`, pruning blocks below `tau_blk`; returns 0 on success. */
int gdft_bcsr_gemm(const gdft_blas *blas, const gdft_bcsr *A, const gdft_bcsr *B, double alpha, double tau_blk,
    gdft_bcsr *C, int nthreads);
/* Compute the AO commutator E = F * D * S - S * D * F in BCSR format using `blas` and `nthreads`; returns 0 on success. */
int gdft_bcsr_commutator(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D, const gdft_bcsr *S,
    double tau_blk, gdft_bcsr *E, int nthreads);
/* Return the trace of square BCSR matrix `A`. */
double gdft_bcsr_trace(const gdft_bcsr *A);
/* Return the Frobenius inner product Tr(A^T * B) of BCSR matrices `A` and `B`. */
double gdft_bcsr_trace_prod(const gdft_bcsr *A, const gdft_bcsr *B);
/* Return the Frobenius norm of BCSR matrix `A`. */
double gdft_bcsr_frob(const gdft_bcsr *A);
/* Return the maximum absolute entry of BCSR matrix `A`. */
double gdft_bcsr_max_abs(const gdft_bcsr *A);
/* Estimate Gershgorin eigenvalue bounds of BCSR matrix `A`, writing `[emin_out, emax_out]`. */
void gdft_bcsr_gershgorin(const gdft_bcsr *A, double *emin_out, double *emax_out);

/* Compute inverse square root Z = S^{-1/2} in BCSR format via Newton-Schulz iteration to tolerance `tol`; returns 0 on success. */
int gdft_bcsr_sinvhalf(const gdft_blas *blas, const gdft_bcsr *S, double tau_blk, double tol, int max_iter,
    gdft_bcsr *Z_out, int *iters_out, int nthreads);
/* Compute orthonormal-basis density matrix `P_out` for `nocc` orbitals via Niklasson SP2 purification in BCSR format; returns 0 on success. */
int gdft_bcsr_sp2(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tau_blk, double tol,
    int max_iter, gdft_bcsr *P_out, int *iters_out, int nthreads);


/* Transpose-free TBLIS-style strided tensor contraction and randomized SVD. */
int gdft_tensor_contract(int ndim_m, const int64_t *dims_m, const int64_t *str_am, const int64_t *str_cm,
    int ndim_n, const int64_t *dims_n, const int64_t *str_bn, const int64_t *str_cn,
    int ndim_k, const int64_t *dims_k, const int64_t *str_ak, const int64_t *str_bk,
    double alpha, const double *restrict A, const double *restrict B, double beta, double *restrict C, int nthreads);
/* Compute rank-`rank` randomized SVD A ~ U * diag(S) * Vt of m x n matrix `A` with `oversample` and `power_iters`; returns 0 on success. */
int gdft_tensor_rsvd(const gdft_blas *blas, int64_t m, int64_t n, const double *restrict A, int64_t rank,
    int oversample, int power_iters, double *restrict U, double *restrict S, double *restrict Vt);


/* AO-basis idempotent density-matrix CPHF/CPKS (D-CPSCF, Ochsenfeld/Beer). */
typedef int (*gdft_dcpscf_g_fn)(void *ctx, const double *D_ao, double *G_ao);
/* Solve density-matrix coupled-perturbed SCF for response density `Dx_ao` using `g_fn` Fock response callback; returns 0 on success. */
int gdft_dcpscf_solve(const gdft_blas *blas, int64_t n, const double *restrict F_ao, const double *restrict S_ao,
    const double *restrict X_orth, const double *restrict P_ao, const double *restrict Hx_ao,
    const double *restrict Sx_ao, gdft_dcpscf_g_fn g_fn, void *g_ctx, double tau_blk, double tol, int max_iter,
    double *restrict Dx_ao, int *iters_out);

#ifdef __cplusplus
}
#endif
