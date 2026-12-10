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

/** @brief Default block Frobenius pruning threshold for BCSR operations. */
#define GDFT_BCSR_DEF_TAU 1e-11
/** @brief Default Newton-Schulz inverse square root convergence tolerance. */
#define GDFT_BCSR_DEF_NS_TOL 1e-10
/** @brief Default maximum Newton-Schulz iterations. */
#define GDFT_BCSR_DEF_NS_MAXIT 64
/** @brief Default Newton-Schulz initial scaling numerator. */
#define GDFT_BCSR_DEF_NS_DAMP 1.6
/** @brief Default SP2 density-matrix purification idempotency tolerance. */
#define GDFT_BCSR_DEF_SP2_TOL 1e-9
/** @brief Default maximum SP2 purification iterations. */
#define GDFT_BCSR_DEF_SP2_MAXIT 128
/** @brief Default SP2 trace convergence tolerance per orbital. */
#define GDFT_BCSR_DEF_SP2_TRACE_TOL 1e-12
/** @brief Default SP2 iteration count before checking for degenerate Fermi-level cycles. */
#define GDFT_BCSR_DEF_SP2_DEGEN_ITER 32
/** @brief Default SP2 trace-difference tolerance for degenerate cycle detection. */
#define GDFT_BCSR_DEF_SP2_DEGEN_TOL 1e-11
/** @brief Default Lanczos subspace dimension for BCSR spectral bound estimation. */
#define GDFT_BCSR_DEF_LANCZOS_K 16
/** @brief Default Lanczos breakdown tolerance. */
#define GDFT_BCSR_DEF_LANCZOS_TOL 1e-12
/** @brief Default relative spectral padding fraction applied to Lanczos bounds. */
#define GDFT_BCSR_DEF_LANCZOS_PAD 1e-1
/** @brief Default Fermi-Dirac trace bisection tolerance. */
#define GDFT_BCSR_DEF_FERMI_TOL 1e-10
/** @brief Default maximum Fermi-Dirac chemical-potential bisection iterations. */
#define GDFT_BCSR_DEF_FERMI_MAXIT 64
/** @brief Default Newton-Schulz matrix-inversion iterations per Fermi recursion step. */
#define GDFT_BCSR_DEF_FERMI_NS_ITER 8
/** @brief Default maximum recursive expansion depth for Fermi-Dirac purification. */
#define GDFT_BCSR_DEF_FERMI_MAX_DEPTH 32
/** @brief Default half-width scaling cutoff controlling Fermi recursion depth. */
#define GDFT_BCSR_DEF_FERMI_HW_CUT 0.25
/** @brief Default minimum hash-table capacity for spatial neighbor grids. */
#define GDFT_BCSR_DEF_HASH_CAP 64

/** @brief Configuration parameters for scratch-backed BCSR iterative solvers. */
typedef struct {
    double tau_blk;       /**< Block Frobenius pruning threshold (default GDFT_BCSR_DEF_TAU). */
    double ns_tol;        /**< Newton-Schulz convergence tolerance (default GDFT_BCSR_DEF_NS_TOL). */
    int ns_maxit;         /**< Maximum Newton-Schulz iterations (default GDFT_BCSR_DEF_NS_MAXIT). */
    double ns_damp;       /**< Newton-Schulz initial scaling numerator (default GDFT_BCSR_DEF_NS_DAMP). */
    double sp2_tol;       /**< SP2 idempotency tolerance (default GDFT_BCSR_DEF_SP2_TOL). */
    int sp2_maxit;        /**< Maximum SP2 iterations (default GDFT_BCSR_DEF_SP2_MAXIT). */
    double sp2_trace_tol; /**< SP2 trace tolerance per orbital (default GDFT_BCSR_DEF_SP2_TRACE_TOL). */
    int sp2_degen_iter;   /**< SP2 iteration threshold for degenerate cycle projection (default GDFT_BCSR_DEF_SP2_DEGEN_ITER). */
    double sp2_degen_tol; /**< SP2 degenerate cycle trace tolerance (default GDFT_BCSR_DEF_SP2_DEGEN_TOL). */
    int lanczos_k;        /**< Lanczos steps for spectral bounds (default GDFT_BCSR_DEF_LANCZOS_K). */
    double lanczos_tol;   /**< Lanczos breakdown tolerance (default GDFT_BCSR_DEF_LANCZOS_TOL). */
    double lanczos_pad;   /**< Relative spectral padding fraction (default GDFT_BCSR_DEF_LANCZOS_PAD). */
    double fermi_tol;     /**< Fermi-Dirac trace bisection tolerance (default GDFT_BCSR_DEF_FERMI_TOL). */
    int fermi_maxit;      /**< Maximum Fermi-Dirac bisection iterations (default GDFT_BCSR_DEF_FERMI_MAXIT). */
    int fermi_ns_iter;    /**< Newton-Schulz inversion iterations per Fermi step (default GDFT_BCSR_DEF_FERMI_NS_ITER). */
    int fermi_max_depth;  /**< Maximum Fermi-Dirac recursive depth (default GDFT_BCSR_DEF_FERMI_MAX_DEPTH). */
    double fermi_hw_cut;  /**< Half-width scaling threshold for Fermi recursion (default GDFT_BCSR_DEF_FERMI_HW_CUT). */
    int slot_u;           /**< Persistent scratch slot for temporary BCSR payload storage. */
    int slot_panel;       /**< Persistent scratch slot for dense row accumulation panel. */
} gdft_bcsr_solv_cfg;

/** @brief Arena-backed 3D spatial hash grid for linear-scaling neighbor queries. */
typedef struct {
    int natm;        /**< Number of indexed points/atoms. */
    int hmask;       /**< Bitmask equal to hash-table capacity minus one. */
    double inv_cell; /**< Reciprocal cell edge length in inverse bohr. */
    double ox;       /**< Grid origin x-coordinate in bohr. */
    double oy;       /**< Grid origin y-coordinate in bohr. */
    double oz;       /**< Grid origin z-coordinate in bohr. */
    int *head;       /**< Hash bucket head indices, length hmask + 1. */
    int *next;       /**< Linked-list next-atom indices, length natm. */
    int *cxyz;       /**< Integer cell coordinates (cx, cy, cz) per atom, length 3 * natm. */
} gdft_spatial_grid;

/* Initialize `cfg` with standard default BCSR solver tolerances, iteration limits, and scratch slots. */
void gdft_bcsr_solv_cfg_init(gdft_bcsr_solv_cfg *cfg);
/* Hash 3D integer cell coordinates `(cx, cy, cz)` into a bucket index masked by `hmask`. */
static inline uint32_t gdft_spatial_cell_hash(int cx, int cy, int cz, int hmask) {
    uint32_t h = ((uint32_t)cx * 73856093u) ^ ((uint32_t)cy * 19349663u) ^ ((uint32_t)cz * 83492791u);
    return h & (uint32_t)hmask;
}
/* Build an arena-backed 3D spatial hash grid for `natm` coordinates `xyz` with cutoff `r_cut` and minimum capacity `min_hash_cap`. */
int gdft_spatial_grid_build(int natm, const double *xyz, double r_cut, int min_hash_cap, gdft_spatial_grid *grid);
/* Compute a 3D Morton (Z-order) permutation `perm` of length `natm` for coordinates `xyz` to maximize BCSR block sparsity. */
int gdft_morton_order(int natm, const double *xyz, int *perm);
/* Compute a 3D recursive coordinate bisection (RCB) permutation `perm` of length `natm` for coordinates `xyz`. */
int gdft_rcb_order(int natm, const double *xyz, int *perm);

/* Pack BCSR matrix `src` into persistent thread-local scratch slot `slot` so arena temporaries can be reclaimed. */
int gdft_bcsr_save(const gdft_bcsr *src, int slot, gdft_bcsr *dst);
/* Compute C = alpha * A * diag(b_rscale) * B into persistent scratch slot `out_slot` (`b_rscale` optional; `sym_sq` mirrors upper triangle). */
int gdft_bcsr_gemm_slot(const gdft_blas *blas, const gdft_bcsr *A, const gdft_bcsr *B, const double *b_rscale,
    double alpha, double tau_blk, int sym_sq, int out_slot, int scratch_u_slot, int scratch_panel_slot,
    gdft_bcsr *C_out);

/**
 * @brief Compute symmetric BCSR square C_out = alpha * A * A into scratch slot `out_slot`.
 *
 * Evaluates only the upper block triangle using BLAS dsyrk on diagonal blocks and dgemm on
 * off-diagonal blocks with Frobenius-norm pre-screening, then mirrors to full symmetric BCSR.
 *
 * @param blas               BLAS dispatch table.
 * @param A                  Symmetric input BCSR matrix.
 * @param alpha              Scalar multiplier.
 * @param tau_blk            Block Frobenius pruning threshold.
 * @param out_slot           Destination gdft_scratch slot index.
 * @param scratch_u_slot     Temporary scratch slot for upper-triangle values.
 * @param scratch_panel_slot Temporary scratch slot for per-thread row accumulators.
 * @param C_out              Output BCSR descriptor pointing into `out_slot`.
 * @param nthreads           Number of OpenMP worker threads (<= 0 uses OpenMP max threads).
 * @return 0 on success, negative error code on failure.
 */
int gdft_bcsr_syrk_slot(const gdft_blas *blas, const gdft_bcsr *A, double alpha, double tau_blk,
    int out_slot, int scratch_u_slot, int scratch_panel_slot, gdft_bcsr *C_out, int nthreads);
/* Compute C = alpha * A + beta * B into persistent scratch slot `out_slot` (aliasing `C_out` with `A` or `B` is supported). */
int gdft_bcsr_axpy_slot(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B, double tau_blk,
    int out_slot, int scratch_u_slot, gdft_bcsr *C_out);
/* Compute F_out = H0 + A + A^T in BCSR format directly into persistent scratch slot `out_slot`. */
int gdft_bcsr_add_sym_slot(const gdft_bcsr *H0, const gdft_bcsr *A, double tau_blk, int out_slot, gdft_bcsr *F_out);
/* Return a pointer to block `(bi, bj)` payload inside BCSR matrix `A`, or NULL if absent. */
const double *gdft_bcsr_find_blk(const gdft_bcsr *A, int64_t bi, int64_t bj);
/* Return scalar entry `A[i, j]` from BCSR matrix `A` (0.0 if absent). */
double gdft_bcsr_get(const gdft_bcsr *A, int64_t i, int64_t j);
/* Accumulate `diag[i] += scale * sum_k X[i, k] * B[k, i]` for BCSR matrices `X` and `B` with zero allocation. */
int gdft_bcsr_diag_prod(const gdft_bcsr *X, const gdft_bcsr *B, double scale, double *diag);
/* Compute sparse BCSR matrix-vector product `y = A * x`. */
void gdft_bcsr_matvec(const gdft_bcsr *A, const double *x, double *y);
/* Estimate spectral bounds `[emin_out, emax_out]` of symmetric BCSR matrix `A` via `lanczos_k`-step Lanczos clamped inside Gershgorin bounds. */
void gdft_bcsr_spec_bounds(const gdft_blas *blas, const gdft_bcsr *A, int lanczos_k, double lanczos_tol,
    double lanczos_pad, double *emin_out, double *emax_out);
/* Compute inverse square root `Z_out = S^{-1/2}` via arena-reclaiming Newton-Schulz iteration in scratch slots `slot_z`, `slot_y`, `slot_t`. */
int gdft_bcsr_sinvhalf_slot(const gdft_blas *blas, const gdft_bcsr *S, const gdft_bcsr_solv_cfg *cfg,
    int slot_z, int slot_y, int slot_t, gdft_bcsr *Z_out);
/* Compute orthonormal-basis density matrix `P_out` for `nocc` orbitals via arena-reclaiming SP2 purification with degeneracy projection. */
int gdft_bcsr_sp2_slot(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out);
/* Compute orthonormal-basis density matrix `P_out` via SP2 purification reusing and updating optional spectral bounds `[emin_io, emax_io]`. */
int gdft_bcsr_sp2_bounds_slot(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out,
    double *emin_io, double *emax_io);
/**
 * @brief Estimate HOMO and LUMO interior bounds of orthonormal-basis Fock matrix @p F_orth via projected Lanczos.
 *
 * Runs projected Lanczos iterations on @f$ P (F - e_{\min} I) P @f$ (occupied subspace) and
 * @f$ (I - P) (e_{\max} I - F) (I - P) @f$ (virtual subspace) to produce conservative interior bounds
 * for Rubensson accelerated SP2 purification.
 *
 * @param blas        BLAS/LAPACK dispatch table (must be non-NULL).
 * @param F_orth      Symmetric orthonormal-basis Fock matrix in BCSR format (Ha).
 * @param P           Orthonormal-basis idempotent density matrix in BCSR format.
 * @param emin        Lower spectral bound of @p F_orth (Ha).
 * @param emax        Upper spectral bound of @p F_orth (Ha).
 * @param kmax        Maximum Lanczos steps per subspace (clamped to [1, 16]).
 * @param ltol        Lanczos breakdown tolerance.
 * @param e_lumo_out  Output LUMO interior estimate (Ha); written when @p *have_hl_out == 1.
 * @param e_homo_out  Output HOMO interior estimate (Ha); written when @p *have_hl_out == 1.
 * @param have_hl_out Output flag set to 1 when valid @c emin < e_homo < e_lumo < emax bounds are found, else 0.
 */
void gdft_bcsr_hl_bounds(const gdft_blas *blas, const gdft_bcsr *F_orth, const gdft_bcsr *P,
    double emin, double emax, int kmax, double ltol,
    double *e_lumo_out, double *e_homo_out, int *have_hl_out);
/**
 * @brief Compute orthonormal-basis density matrix @p P_out via Weyl-bounded Rubensson accelerated SP2 purification.
 *
 * Reuses and updates optional spectral bounds @p [emin_io, emax_io] and, when @p have_hl is non-zero,
 * applies conservative Rubensson acceleration steps bounded by @p e_homo and @p e_lumo before finishing
 * with standard SP2 purification and degeneracy projection.
 *
 * @param blas     BLAS/LAPACK dispatch table (must be non-NULL).
 * @param nocc     Number of occupied orbitals (0 <= nocc <= F_orth->n).
 * @param F_orth   Symmetric orthonormal-basis Fock matrix in BCSR format (Ha).
 * @param tol      Idempotency convergence tolerance (<= 0 uses @c cfg->sp2_tol).
 * @param cfg      BCSR solver configuration (NULL uses defaults from gdft_bcsr_solv_cfg_init()).
 * @param slot_p   Persistent scratch slot index for @p P_out.
 * @param slot_x2  Persistent scratch slot index for @f$ X^2 @f$ workspace.
 * @param P_out    Output BCSR density matrix (may alias @p F_orth on entry for in-place scaling).
 * @param emin_io  Optional in/out lower spectral bound (Ha); computed via Lanczos when NULL or *emax_io <= *emin_io.
 * @param emax_io  Optional in/out upper spectral bound (Ha).
 * @param e_lumo   LUMO interior estimate (Ha), used when @p have_hl != 0.
 * @param e_homo   HOMO interior estimate (Ha), used when @p have_hl != 0.
 * @param have_hl  Non-zero when @p e_homo and @p e_lumo are valid interior bounds.
 * @return 0 on success, negative error code on failure.
 */
int gdft_bcsr_sp2_acc_slot(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out,
    double *emin_io, double *emax_io, double e_lumo, double e_homo, int have_hl);
/* Compute finite-temperature Fermi-Dirac density matrix `P_out` at inverse temperature `beta_ha` (Ha^-1) via recursive BCSR expansion. */
int gdft_bcsr_fermi_slot(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double beta_ha,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, gdft_bcsr *P_out, int nthreads);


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
