/* V4 Track 2 HPC & Sub-Linear Linear Algebra public C11 APIs:
 * F10 H2/HSS matrices, F11 QTT O(log N) tensors, F12 ef-sDFT/sGW/XTrace,
 * F13 FEAST interior-window eigensolver, F14 fused SIMD Rys + 2-step CD,
 * F15 persistent GPU graphs, F16 lock-free NUMA slab pool, F33 O(1) delta-geometry. */
#pragma once
#include "gdft_blas.h"
#include "gdft_gpu.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* F16: Lock-Free NUMA Slab Pool (src/core/runtime.c)                        */
/* ========================================================================= */

typedef struct gdft_slab_pool gdft_slab_pool;

typedef struct {
    size_t slab_bytes;
    int64_t slabs_per_thread;
    int64_t total_allocs;
    int64_t total_releases;
    int64_t active_slabs;
    int64_t peak_slabs;
} gdft_slab_stats;

gdft_slab_pool *gdft_slab_pool_init(size_t slab_bytes, int64_t slabs_per_thread, int nthreads);
void gdft_slab_pool_free(gdft_slab_pool *pool);
void *gdft_slab_alloc(gdft_slab_pool *pool, int tid);
void gdft_slab_release(gdft_slab_pool *pool, int tid, void *ptr);
void gdft_slab_pool_stats(const gdft_slab_pool *pool, gdft_slab_stats *out);

/* ========================================================================= */
/* F14: Fused SIMD Rys-Quadrature & 2-Step CD Enrichment                     */
/* ========================================================================= */

/* Batched SIMD Golub-Welsch Gauss-Rys quadrature roots u_r = t_r^2/(1-t_r^2) and weights w_r
 * for nroots in [1, 8], exact to < 1e-14 against Boys moments F_0..F_{2*nroots-1}. */
int gdft_rys_roots_weights_simd(int nroots, int64_t batch, const double *restrict T,
    double *restrict roots, double *restrict weights, int nthreads);

/* Fused 2D Rys vertical + horizontal recurrence for a batch of primitive 3c2e shells
 * (la, lb | lc) up to l=4 (g), writing Cartesian integral blocks in float64. */
int gdft_rys_vrr_hrr_3c_batch(int la, int lb, int lc, int64_t batch,
    const double *restrict A, const double *restrict B, const double *restrict C,
    const double *restrict alpha, const double *restrict beta, const double *restrict gamma,
    const double *restrict prefac, double *restrict out, int nthreads);


/* Contracted HGP horizontal recurrence outside primitive loop (supports up to l=5 h-shells)
 * and QQR diffuse-tail shell-pair screening for large TZ/QZ/aug-* basis sets. */
int gdft_rys_vrr_hgp_contracted(int la, int lb, int lc, int nprim_a, int nprim_b, int nprim_c,
    const double A[3], const double B[3], const double C[3],
    const double *restrict alpha, const double *restrict ca,
    const double *restrict beta, const double *restrict cb,
    const double *restrict gamma, const double *restrict cc, double *restrict out);

double gdft_qqr_pair_bound(double q_ab, double q_cd, double r_ab_cd, double ext_ab, double ext_cd);

/* 2-step pivoted Cholesky residual enrichment of a DF factor matrix B(nfit, n*n)
 * against exact ERI diagonal/matrix entries until max residual <= tol. */
int gdft_cd_twostep_enrich(const gdft_blas *blas, int64_t n, int64_t nfit, const double *restrict dfb,
    const double *restrict eri_mat, double tol, int64_t max_add,
    double *restrict extra_b_out, int64_t *n_added_out, int nthreads);

/* ========================================================================= */
/* F15: Persistent GPU Graphs & Mixed-Precision Refinement (src/gpu/)        */
/* ========================================================================= */

typedef struct gdft_gpu_graph gdft_gpu_graph;

typedef enum {
    GDFT_GPU_GRAPH_OP_SGEMM = 0,
    GDFT_GPU_GRAPH_OP_AXPY = 1,
    GDFT_GPU_GRAPH_OP_SCALE = 2
} gdft_gpu_graph_op_kind;

typedef struct {
    gdft_gpu_graph_op_kind kind;
    int transa;
    int transb;
    int64_t m;
    int64_t n;
    int64_t k;
    float alpha;
    float beta;
    gdft_gpu_buf *a;
    gdft_gpu_buf *b;
    gdft_gpu_buf *c;
} gdft_gpu_graph_node;

int gdft_gpu_graph_create(gdft_gpu_dev *dev, const gdft_gpu_graph_node *nodes, int nnodes,
    gdft_gpu_graph **out_graph, char *err, size_t err_cap);
int gdft_gpu_graph_replay(gdft_gpu_graph *graph, int n_iters, uint64_t *out_ns, char *err, size_t err_cap);
void gdft_gpu_graph_destroy(gdft_gpu_graph *graph);
uint64_t gdft_gpu_graph_replays(const gdft_gpu_graph *graph);
int gdft_gpu_graph_is_native(const gdft_gpu_graph *graph);

/* Mixed-precision GPU/FP32 GEMM wrapped in outer float64 iterative refinement
 * achieving < 1e-13 relative error in float64 C = A * B. */
int gdft_gpu_dgemm_refined(gdft_gpu_dev *dev, const gdft_blas *blas, int64_t m, int64_t n, int64_t k,
    const double *restrict A, const double *restrict B, double *restrict C,
    double tol, int max_ref_iters, int *iters_out);

/* ========================================================================= */
/* F10: Hierarchical H2 / HSS Matrix Engine (src/core/hmat.c)                */
/* ========================================================================= */

typedef double (*gdft_hmat_kernel_fn)(int64_t i, int64_t j, const void *ctx);

typedef struct gdft_hmat gdft_hmat;

typedef struct {
    int64_t leaf_size;
    int64_t max_rank;
    double eta;
    double tol;
    int nthreads;
} gdft_hmat_opts;

typedef struct {
    int64_t n;
    int64_t n_nodes;
    int64_t n_near_blocks;
    int64_t n_far_blocks;
    int64_t max_rank_used;
    size_t mem_bytes;
} gdft_hmat_stats;

int gdft_hmat_build(int64_t n, const double *restrict coords3, gdft_hmat_kernel_fn kernel,
    const void *ctx, const gdft_hmat_opts *opts, gdft_hmat **out_hmat);
void gdft_hmat_free(gdft_hmat *h);
void gdft_hmat_get_stats(const gdft_hmat *h, gdft_hmat_stats *out);
int gdft_hmat_matvec(const gdft_hmat *h, const double *restrict x, double *restrict y, int nthreads);
int gdft_hmat_solve(const gdft_hmat *h, const double *restrict b, double *restrict x,
    double tol, int max_iter, int nthreads, int *iters_out);
int gdft_hmat_inv_sqrt_apply(const gdft_hmat *h, const double *restrict v, double *restrict y,
    int n_cheb, double tol, int nthreads);

/* ========================================================================= */
/* F11: O(log N) Quantized Tensor Train (QTT) Engine (src/core/qtt.c)        */
/* ========================================================================= */

typedef struct {
    int d;
    int64_t *r;
    double **cores;
    size_t mem_bytes;
} gdft_qtt_vec;

typedef struct {
    int d;
    int64_t *r;
    double **cores;
    size_t mem_bytes;
} gdft_qtt_mpo;

typedef double (*gdft_qtt_1d_fn)(double x, const void *ctx);

/* Construct O(log N) QTT vector of length 2^d from exponential-sum / Chebyshev / analytic function
 * without allocating an O(2^d) dense array. */
int gdft_qtt_from_exp_sum(int d, int n_terms, const double *restrict weights,
    const double *restrict alphas, double xmin, double xmax, double tol, gdft_qtt_vec *out);
int gdft_qtt_from_dense(int d, const double *restrict vec, double tol, int64_t max_rank, gdft_qtt_vec *out);
int gdft_qtt_to_dense(const gdft_qtt_vec *q, double *restrict out);
double gdft_qtt_eval(const gdft_qtt_vec *q, uint64_t idx);
double gdft_qtt_dot(const gdft_qtt_vec *a, const gdft_qtt_vec *b);
int gdft_qtt_round(gdft_qtt_vec *q, double tol, int64_t max_rank);
void gdft_qtt_vec_free(gdft_qtt_vec *q);

/* Exact rank-3 O(log N) QTT-MPO for 1D discrete Laplacian / Helmholtz (-h^-2 d^2/dx^2 + kappa^2). */
int gdft_qtt_mpo_helmholtz(int d, double h, double kappa, gdft_qtt_mpo *out);
/* O(log N) QTT-MPO for 1D/3D Coulomb/Yukawa convolution kernel via exponential sum. */
int gdft_qtt_mpo_exp_kernel(int d, int n_terms, const double *restrict weights,
    const double *restrict decays, gdft_qtt_mpo *out);
int gdft_qtt_mpo_apply(const gdft_qtt_mpo *mpo, const gdft_qtt_vec *x, double tol,
    int64_t max_rank, int nthreads, gdft_qtt_vec *out);
void gdft_qtt_mpo_free(gdft_qtt_mpo *mpo);

/* ========================================================================= */
/* F12: Embedded-Fragment Stochastic ef-sDFT / sGW / XTrace (src/drv/stoch.c)*/
/* ========================================================================= */

typedef int (*gdft_linop_fn)(const void *ctx, const double *restrict x, double *restrict y);

typedef struct {
    int n_samples;
    int n_deflate;
    uint64_t seed;
    int nthreads;
} gdft_xtrace_opts;

typedef struct {
    double trace;
    double std_err;
    int n_matvecs;
} gdft_xtrace_res;

/* Epperly-Tropp-Webber (SIMAX 2024) XTrace and XNysTrace variance-reduced trace estimators. */
int gdft_xtrace(int64_t n, gdft_linop_fn matvec, const void *ctx,
    const gdft_xtrace_opts *opts, gdft_xtrace_res *res);
int gdft_xnystrace(const gdft_blas *blas, int64_t n, gdft_linop_fn matvec, const void *ctx,
    const gdft_xtrace_opts *opts, gdft_xtrace_res *res);

typedef struct {
    int64_t n_orb;
    int64_t band_half;
    int64_t frag_size;
    int64_t frag_pad;
    int64_t target_frag;
    int n_stoch;
    int cheb_deg;
    double mu;
    double beta;
    uint64_t seed;
    int nthreads;
} gdft_efs_opts;

typedef struct {
    double e_local_per_orb;
    double std_err;
    double ne_local;
    double qp_sigma;
    int64_t active_orbs;
} gdft_efs_res;

/* Embedded-Fragment Stochastic DFT (ef-sDFT) and Stochastic GW (sGW) intensive local estimator
 * on a sparse banded/local Hamiltonian H(n_orb, band_half): O(1) sub-linear in n_orb! */
int gdft_ef_sdft_local(const double *restrict h_band, const gdft_efs_opts *opts, gdft_efs_res *res);
int gdft_sgw_local_qp(const double *restrict h_band, const double *restrict v_screen_band,
    double omega, const gdft_efs_opts *opts, gdft_efs_res *res);

/* ========================================================================= */
/* F13: Interior-Window O(1) FEAST Eigensolver (src/scf/feast.c)             */
/* ========================================================================= */

typedef struct {
    double emin;
    double emax;
    int m0;
    int n_contour;
    int max_iter;
    double tol;
    int nthreads;
} gdft_feast_opts;

/* Full-matrix FEAST contour-integral eigensolver for generalized problem H C = S C eps
 * on target spectral window [emin, emax], parallelized across Gauss-Legendre contour nodes. */
int gdft_feast_solve(const gdft_blas *blas, int64_t n, const double *restrict H,
    const double *restrict S, const gdft_feast_opts *opts,
    double *restrict evals_out, double *restrict evecs_out, int *n_found_out, int *iters_out);

/* Banded sparse FEAST solver (O(N * bw^2) per contour node) and O(1) localized interior-window
 * FEAST solver for frontier/defect states around center_orb with active radius r_loc. */
int gdft_feast_solve_banded(const gdft_blas *blas, int64_t n, int64_t bw,
    const double *restrict H_band, const double *restrict S_band,
    const gdft_feast_opts *opts, double *restrict evals_out, double *restrict evecs_out,
    int *n_found_out, int *iters_out);

int gdft_feast_window_local(const gdft_blas *blas, int64_t n, int64_t bw, int64_t center_orb,
    int64_t active_radius, const double *restrict H_band, const double *restrict S_band,
    const gdft_feast_opts *opts, double *restrict evals_out, int *n_found_out, int *iters_out);

/* ========================================================================= */
/* F33: Incremental Delta-Geometry & Active-Region O(1) Engine               */
/* ========================================================================= */

typedef struct gdft_delta_geom gdft_delta_geom;

typedef struct {
    double disp_tol;
    double r_cut;
    int refresh_every;
    int nthreads;
} gdft_delta_opts;

typedef struct {
    int64_t n_dirty_atoms;
    int64_t n_dirty_pairs;
    int64_t n_total_atoms;
    int64_t step_count;
    int full_rebuild;
    double energy;
    double max_disp;
} gdft_delta_stats;

int gdft_delta_geom_init(int64_t natm, const double *restrict xyz, const double *restrict charges,
    const double *restrict exponents, const gdft_delta_opts *opts, gdft_delta_geom **out);
void gdft_delta_geom_free(gdft_delta_geom *dg);

/* O(1) incremental update when a localized subset of atoms moves by > disp_tol.
 * Updates pair overlap/kinetic/Coulomb/Fock energy and nuclear gradient in O(1) time
 * independent of total natm, with exact parity (< 1e-10 Ha) vs full rebuild. */
int gdft_delta_geom_update(gdft_delta_geom *dg, const double *restrict new_xyz,
    double *restrict energy_out, double *restrict grad_out, gdft_delta_stats *stats_out);
int gdft_delta_geom_update_atoms(gdft_delta_geom *dg, int64_t n_moved, const int64_t *restrict moved_idx,
    const double *restrict new_xyz, double *restrict energy_out, double *restrict grad_out,
    gdft_delta_stats *stats_out);

/* Full reference evaluation for exact verification against incremental O(1) update. */
int gdft_delta_geom_eval_full(int64_t natm, const double *restrict xyz, const double *restrict charges,
    const double *restrict exponents, double r_cut, int nthreads,
    double *restrict energy_out, double *restrict grad_out);

#ifdef __cplusplus
}
#endif
