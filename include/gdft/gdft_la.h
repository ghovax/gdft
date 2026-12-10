#pragma once
/* Linear-scaling numerical kernels: NUFFT, separable kernels, DCPSCF, and ddLPB. */
#include "gdft_bcsr.h"
#include "gdft_blas.h"
#include "gdft_hmat.h"
#include <complex.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Maximum spreading kernel width for 3D FINUFFT. */
#define GDFT_FINUFFT_MAX_W 12
/** @brief Polynomial interpolation degree for 3D FINUFFT spreading kernel. */
#define GDFT_FINUFFT_POLY_DEG 7
/** @brief Maximum exponential-sum terms in a separable radial kernel. */
#define GDFT_MRA_MAX_TERMS 256
/** @brief Callback applying the two-electron response operator G[X] in BCSR format. */
typedef int (*gdft_dcpscf_bcsr_g_fn)(const gdft_bcsr *X, gdft_bcsr *GX, void *ctx, int nthreads);

/** @brief Plan and precomputed tables for nonuniform fast Fourier transforms. */
typedef struct {
    int64_t nx, ny, nz;
    int w;
    double beta;
    double origin[3];
    double box[3];
    double poly_es[GDFT_FINUFFT_MAX_W][GDFT_FINUFFT_POLY_DEG + 1];
    double *deconv_x;
    double *deconv_y;
    double *deconv_z;
    size_t mem_bytes;
} gdft_finufft_plan;

/** Execute a 3D type-1 nonuniform FFT mapping `npt` source strengths `c` at `xyz` to uniform Fourier modes `fk`; returns 0 on success. */
int gdft_finufft_3d_t1(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double *restrict c, double _Complex *restrict fk, int nthreads);

/** Execute a 3D type-2 nonuniform FFT evaluating uniform Fourier modes `fk` at `npt` target points `xyz` into `c_out`; returns 0 on success. */
int gdft_finufft_3d_t2(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double _Complex *restrict fk, double _Complex *restrict c_out, int nthreads);

/** @brief Separable sum-of-exponentials representation of a radial Coulomb kernel. */
typedef struct {
    int kind;
    int nterms;
    double param;
    double r_min;
    double r_max;
    double eps;
    double w[GDFT_MRA_MAX_TERMS];
    double alpha[GDFT_MRA_MAX_TERMS];
} gdft_sep_kernel;

/** Evaluate separable exponential-sum radial kernel `kern` at distance `r` (bohr). */
double gdft_sep_kernel_eval(const gdft_sep_kernel *kern, double r);

/** @brief Configuration for sparse BCSR density-matrix coupled-perturbed SCF. */
typedef struct {
    double tau_blk; /**< Block Frobenius screening threshold (default 1e-9). */
    double tol; /**< Response density residual convergence tolerance (default 1e-10). */
    int max_iter; /**< Maximum fixed-point/Krylov iterations (default 60). */
} gdft_dcpscf_cfg;

/** Solve sparse BCSR density-matrix coupled-perturbed SCF for response density `Dx_out`; returns 0 on success. */
int gdft_dcpscf_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *Fx, const gdft_bcsr *Sx,
    gdft_dcpscf_bcsr_g_fn g_fn, void *g_ctx, const gdft_dcpscf_cfg *cfg,
    gdft_bcsr *Dx_out, int *iters_out, int nthreads);

/** @brief Opaque context for domain-decomposition linearized Poisson-Boltzmann solvation. */
typedef struct gdft_ddlpb_ctx gdft_ddlpb_ctx;

/** Mark `n_dirty` moved atoms with updated centers `new_ctrs` (bohr) for incremental ddLPB cavity updates; returns 0 on success. */
int gdft_ddlpb_mark_dirty(gdft_ddlpb_ctx *ctx, const int64_t *dirty_atoms, int64_t n_dirty,
    const double *restrict new_ctrs);

/** Solve FMM-accelerated ddLPB solvation equations for `nsrc` charges, writing solvation energy `e_solv_out` (Ha) and gradient `grad_solv_out`; returns 0 on success. */
int gdft_fmm_ddlpb_solve(gdft_ddlpb_ctx *ctx, const double *restrict q_src,
    const double *restrict src_xyz, int64_t nsrc, double *e_solv_out,
    double *restrict grad_solv_out, int *iters_out, int nthreads);

/** Return total memory footprint in bytes currently allocated by ddLPB context `ctx`. */
size_t gdft_ddlpb_mem_bytes(const gdft_ddlpb_ctx *ctx);


/** Matrix-free operator callback: applies A to nvec row-major vectors x (nvec, dim) into ax (nvec, dim). */
typedef int (*gdft_matvec_fn)(void *ctx, int64_t nvec, const double *x, double *ax);

/** Explicit configuration for block-Davidson Hermitian eigensolver (no silent defaults). */
typedef struct {
    int64_t nroots;     /* number of lowest eigenpairs requested (> 0) */
    int64_t ntrack;     /* number of tracked Ritz pairs (>= nroots) */
    int64_t maxsub;     /* maximum Krylov subspace dimension (> 0) */
    int maxit;          /* maximum Davidson iterations (> 0) */
    double tol;         /* residual convergence tolerance (> 0) */
    double precond_flr; /* diagonal preconditioner shift floor (> 0) */
    double orth_tol;    /* subspace orthogonalization drop cutoff (> 0) */
    double probe_tol;   /* extra tracked root probe residual threshold (>= 0; 0 disables probing) */
    int use_max_norm;   /* 0: L2 Euclidean residual norm; 1: Linf max-abs residual norm */
    int nthreads;       /* OpenMP thread count */
    void (*on_iter)(void *ctx, int iter, int64_t sub_dim, int64_t nnew, int64_t cap,
        const double *evals, const double *deltas, int done);
    void *on_iter_ctx;
} gdft_dav_cfg;

/** Solve symmetric eigenproblem via matrix-free block Davidson using `matvec` and diagonal `diag` into `evals_out` and `evecs_out`; returns 0 on success. */
int gdft_krylov_davidson(const gdft_blas *blas, int64_t dim, gdft_matvec_fn matvec, void *ctx,
    const double *diag, const double *init_vecs, int64_t ninit, const gdft_dav_cfg *cfg,
    double *evals_out, double *evecs_out, int *iters_out, int *nconv_out);

/** Explicit configuration for block-PCG symmetric positive-definite linear solver. */
typedef struct {
    int maxit;        /* maximum PCG iterations (> 0) */
    double tol;       /* residual convergence tolerance (> 0) */
    double denom_flr; /* breakdown denominator floor (> 0) */
    int use_max_norm; /* 0: L2 norm; 1: Linf max-abs norm */
    int rel_tol;      /* 1: scale tol by (1 + rhs_norm); 0: raw tol */
    int nthreads;     /* OpenMP thread count */
} gdft_bpcg_cfg;

/** Solve symmetric positive-definite linear system A * X = rhs for `nrhs` vectors via block preconditioned conjugate gradient into `sol_out`; returns 0 on success. */
int gdft_krylov_bpcg(const gdft_blas *blas, int64_t dim, int64_t nrhs,
    gdft_matvec_fn matvec, void *ctx, const double *precond, const double *rhs,
    const gdft_bpcg_cfg *cfg, double *sol_out, int *iters_out);

/** Optional persistent subspace recycled across sequential solves on the same linear operator. */
typedef struct {
    int64_t size;
    int64_t cap;
    double *basis; /* (cap, dim) */
    double *prod;  /* (cap, dim) */
    double *red;   /* (cap, cap) packed as (size, size) */
} gdft_krylov_recycle;

/** Explicit configuration for block-Krylov / GMRES linear response solver. */
typedef struct {
    int maxit;       /* maximum Krylov iterations (> 0) */
    int64_t maxsub;  /* maximum Krylov subspace dimension (> 0) */
    double tol;      /* relative residual convergence tolerance (> 0) */
    double res_slop; /* stagnation and acceptance multiplier (>= 1.0) */
    double diag_flr; /* diagonal scaling floor (> 0) */
    double dir_flr;  /* candidate direction drop threshold (> 0) */
    double rank_flr; /* Gram eigendecomposition rank cutoff (> 0) */
    int symmetric;   /* 1: Galerkin V^T A V; 0: GMRES minimal-residual (A V)^T A V */
    int nthreads;    /* OpenMP thread count */
    void (*on_iter)(void *ctx, int iter, double max_rel, double tol, int nconv, int total);
    void *on_iter_ctx;
} gdft_krylov_lin_cfg;

/** Solve general linear system A * X = rhs for `nrhs` vectors via matrix-free Krylov solver with optional subspace recycling `rec`; returns 0 on success. */
int gdft_krylov_lin(const gdft_blas *blas, int64_t dim, int64_t nrhs,
    gdft_matvec_fn matvec, void *ctx, const double *diag, const double *rhs,
    const gdft_krylov_lin_cfg *cfg, gdft_krylov_recycle *rec,
    double *sol_out, double *res_out, int *iters_out);

#ifdef __cplusplus
}
#endif
