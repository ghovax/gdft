/**
 * @file gdft_la.h
 * @brief Sub-Linear & Linear-Scaling Engine: Integrals, Linear Algebra,
 *        SCF, CPHF/CPKS, Analytic Hessians, NMR/J-Coupling, Solvation & Grids.
 */
#pragma once
#include "gdft_bcsr.h"
#include "gdft_blas.h"
#include "gdft_hmat.h"
#include <complex.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Strict O(N) Pair-Atomic RI Exchange (PARI-K / LDF-RI) */
#define GDFT_PARI_TAU_REG 1e-8
#define GDFT_PARI_TAU_FIT 1e-8

typedef struct {
    int64_t natm;
    int64_t nao;
    int64_t naux;
    int64_t npair_ab;
    int64_t *ao_off;      /* length natm + 1 */
    int64_t *aux_off;     /* length natm + 1 */
    int64_t *ab_ptr;      /* CSR atom-pair offsets, length natm + 1 */
    int64_t *ab_atom;     /* Partner atom B for each pair, length npair_ab */
    int64_t *c_off;       /* Offset into c_data[] per pair, length npair_ab + 1 */
    double *c_data;       /* C_{mu nu}^{P in A U B} float64, O(N) */
    double *j_diag;       /* Pair-atomic 2c metric blocks or diagonal, O(N) */
    double omega;
    double tau_pari;
    double tau_fit;
    size_t mem_bytes;
} gdft_pari_ctx;

typedef double (*gdft_pari_2c_fn)(int64_t P, int64_t Q, double omega, const void *ctx);
typedef double (*gdft_pari_3c_fn)(int64_t P, int64_t mu, int64_t nu, double omega, const void *ctx);

int gdft_pari_init(int64_t natm, const double *restrict atm_xyz, const int64_t *restrict ao_off,
    const int64_t *restrict aux_off, double r_cut_bohr, double omega, double tau_pari, double tau_fit,
    gdft_pari_2c_fn fn2c, gdft_pari_3c_fn fn3c, const void *fn_ctx, gdft_pari_ctx *out, int nthreads);
void gdft_pari_free(gdft_pari_ctx *ctx);
int gdft_pari_k_bcsr(const gdft_blas *blas, const gdft_pari_ctx *ctx, const gdft_bcsr *D,
    gdft_pari_2c_fn fn2c, const void *fn_ctx, double tau_blk, gdft_bcsr *K_out, int nthreads);

/* Fast Gauss Transform (IFGT) & Non-Uniform FFT (FINUFFT ES Kernel) + rVV10 */
#define GDFT_FINUFFT_MAX_W 12
#define GDFT_FINUFFT_POLY_DEG 7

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

int gdft_finufft_plan_init(int64_t nx, int64_t ny, int64_t nz, const double origin[3], const double box[3],
    double eps, gdft_finufft_plan *plan);
void gdft_finufft_plan_free(gdft_finufft_plan *plan);
int gdft_finufft_3d_t1(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double *restrict c, double _Complex *restrict fk, int nthreads);
int gdft_finufft_3d_t2(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double _Complex *restrict fk, double _Complex *restrict c_out, int nthreads);
int gdft_ifgt_eval(int64_t nsrc, const double *restrict src_xyz, const double *restrict q,
    int64_t ntgt, const double *restrict tgt_xyz, double alpha, double eps, double *restrict out, int nthreads);
int gdft_rvv10_nufft(int64_t npt, const double *restrict xyz, const double *restrict wts,
    const double *restrict rho, const double *restrict grad_rho, double b_param, double C_param,
    double *e_nl_out, double *restrict v_rho_out, double *restrict v_sigma_out, int nthreads);

/* Quantics Tensor Cross Interpolation (QTCI / QTT) O(log N_g) Grids & Poisson */
typedef double (*gdft_qtci_fn)(double x, double y, double z, const void *ctx);

typedef struct {
    int nbits;
    int ncores;
    int rmax;
    double tol;
    double origin[3];
    double box[3];
    int *ranks;
    double **cores;
    int64_t n_evals;
    size_t mem_bytes;
} gdft_qtci_qtt;

int gdft_qtci_build(gdft_qtci_fn fn, const void *ctx, const double origin[3], const double box[3],
    const double *restrict nuc_xyz, int64_t natm, int nbits, int rmax, double tol, gdft_qtci_qtt *out);
void gdft_qtci_free(gdft_qtci_qtt *q);
double gdft_qtci_eval(const gdft_qtci_qtt *q, double x, double y, double z);
double gdft_qtci_integrate(const gdft_qtci_qtt *q);
int gdft_qtci_poisson(const gdft_qtci_qtt *rho_qtt, gdft_qtci_qtt *vh_qtt, double tol);
int gdft_becke_qtci_quad(gdft_qtci_fn fn, const void *ctx, const double *restrict atm_xyz, int64_t natm,
    double pad_bohr, int nbits, int rmax, double tol, double *integral_out, int64_t *nevals_out);

/* Multiresolution Separated Representations (MRA Exponential Sums) */
#define GDFT_MRA_MAX_TERMS 256

typedef enum {
    GDFT_KERN_COULOMB = 0,
    GDFT_KERN_ERFC = 1,
    GDFT_KERN_YUKAWA = 2
} gdft_sep_kern_kind;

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

int gdft_sep_kernel_build(int kind, double param, double r_min, double r_max, double eps, gdft_sep_kernel *out);
double gdft_sep_kernel_eval(const gdft_sep_kernel *kern, double r);
int gdft_mra_apply_ns(const gdft_sep_kernel *kern, int64_t nx, int64_t ny, int64_t nz, double h,
    const double *restrict in_grid, double *restrict out_grid, int nthreads);

/* Spatial-Octree Adaptive Schwarz + QQR + MBIE + LinK / sn-LinK */
typedef struct {
    int32_t sh_i;
    int32_t sh_j;
    double q_schwarz;
    double ext_ij;
    double ctr[3];
    double mbie_mom[4];
} gdft_qqr_pair;

int gdft_shells_octree_pairs(int64_t nsh, const double *restrict sh_ctr, const double *restrict sh_alpha_min,
    const int *restrict sh_l, const double *restrict sh_cmax, double tau_ov, double tau_ext,
    gdft_qqr_pair **pairs_out, int64_t *npairs_out, int nthreads);
double gdft_mbie_bound(const gdft_qqr_pair *p1, const gdft_qqr_pair *p2);
int gdft_link_k_bcsr(const gdft_blas *blas, int64_t nsh, const int64_t *restrict sh_off,
    const gdft_qqr_pair *pairs, int64_t npairs, const gdft_bcsr *D, double tau_eri,
    double (*eri_cb)(int32_t i, int32_t j, int32_t k, int32_t l, const void *ctx), const void *eri_ctx,
    gdft_bcsr *K_out, int nthreads);
int gdft_snlink_k_bcsr(const gdft_blas *blas, int64_t nao, int64_t blk_sz, int64_t ngrid,
    const double *restrict ao_val, const double *restrict g_wts, const double *restrict a_pot,
    const gdft_bcsr *D, double tau_screen, gdft_bcsr *K_out, int nthreads);

/* Strict O(N) Analytic Cell-List + FMM-EEQ DFT-D4-ATM & Octree XC fxc */
int gdft_disp_d4_analytic(int64_t natm, const int *restrict z, const double *restrict xyz, double qtot,
    double s6, double s8, double a1, double a2, double s9,
    double *e_out, double *restrict grad_out, double *restrict q_eeq_out, int nthreads);
int gdft_xc_fxc_bcsr(const gdft_blas *blas, int64_t nao, int64_t blk_sz, int64_t ngrid,
    const double *restrict ao_val, const double *restrict fxc_w, const gdft_bcsr *Dx,
    double tau_blk, gdft_bcsr *Fx_out, int nthreads);

/* Embarrassingly Parallel O(N) Submatrix Method (NOLSM) for Matrix Functions */
typedef enum {
    GDFT_SUBMAT_INVSQRT = 0,
    GDFT_SUBMAT_SIGN = 1,
    GDFT_SUBMAT_FERMI = 2
} gdft_submat_op;

typedef struct {
    int hops;
    double tau_sub;
    double tau_blk;
    double mu;
    double beta;
    int polish_steps;
} gdft_submat_cfg;

int gdft_bcsr_submatrix_fn(const gdft_blas *blas, const gdft_bcsr *A, gdft_submat_op op,
    const gdft_submat_cfg *cfg, gdft_bcsr *out, int nthreads);

/* Strong-Admissibility H2-Matrix ULV & Butterfly Factorization O(N log N) */
typedef struct gdft_h2_ulv gdft_h2_ulv;
typedef struct gdft_butterfly gdft_butterfly;

int gdft_h2_ulv_build(int64_t n, const double *restrict coords3, gdft_hmat_kernel_fn kernel,
    const void *ctx, int64_t leaf_sz, double eta, double eps, gdft_h2_ulv **out, int nthreads);
int gdft_h2_ulv_factor(gdft_h2_ulv *H, double reg_tol, int nthreads);
int gdft_h2_ulv_apply_inv(const gdft_h2_ulv *H, int64_t nrhs, const double *restrict X,
    double *restrict Y, int nthreads);
int gdft_h2_ulv_apply_invsqrt(const gdft_h2_ulv *H, int64_t nrhs, const double *restrict X,
    double *restrict Y, double tol, int nthreads);
size_t gdft_h2_ulv_mem_bytes(const gdft_h2_ulv *H);
void gdft_h2_ulv_free(gdft_h2_ulv *H);

typedef double _Complex (*gdft_bf_kernel_fn)(int64_t i, int64_t j, const void *ctx);

int gdft_butterfly_build(int64_t n, const double *restrict coords3, gdft_bf_kernel_fn kernel,
    const void *ctx, int64_t leaf_sz, int64_t max_rank, double eps, gdft_butterfly **out, int nthreads);
int gdft_butterfly_matvec(const gdft_butterfly *B, const double _Complex *restrict x,
    double _Complex *restrict y, int nthreads);
int gdft_butterfly_solve(const gdft_butterfly *B, const double _Complex *restrict b,
    double _Complex *restrict x, double tol, int max_iter, int nthreads, int *iters_out);
size_t gdft_butterfly_mem_bytes(const gdft_butterfly *B);
void gdft_butterfly_free(gdft_butterfly *B);

/* RandNLA Engine (SRHT, CountSketch, Shifted Nystrom PSD, Block-Krylov SVD) */
typedef int (*gdft_matvec_fn)(int64_t n, int64_t nrhs, const double *X, double *Y, const void *ctx);

int gdft_srht_apply(int64_t n, int64_t ell, uint64_t seed, const double *restrict X,
    double *restrict Y, int nthreads);
int gdft_countsketch_apply(int64_t n, int64_t ell, uint64_t seed, const double *restrict X,
    double *restrict Y, int nthreads);
int gdft_nystrom_psd(const gdft_blas *blas, gdft_matvec_fn av, const void *ctx, int64_t n,
    int64_t rank, int oversamp, uint64_t seed, double *restrict U, double *restrict lam, int nthreads);
int gdft_nystrom_pcg_solve(const gdft_blas *blas, gdft_matvec_fn av, const void *ctx, int64_t n,
    int64_t rank, const double *restrict U, const double *restrict lam, double mu_reg,
    const double *restrict b, double *restrict x, double tol, int max_iter, int *iters_out, int nthreads);
int gdft_block_krylov_svd(const gdft_blas *blas, gdft_matvec_fn av, gdft_matvec_fn atv, const void *ctx,
    int64_t m, int64_t n, int64_t rank, int oversamp, int q_steps, uint64_t seed,
    double *restrict U, double *restrict S, double *restrict Vt, int nthreads);

/* ChASE (Chebyshev Accelerated Subspace Iteration) with SCF Warm-Start */
typedef struct {
    int64_t n;
    int64_t nev;
    int64_t nex;
    int deg_min;
    int deg_max;
    double tol;
    int warm_start;
    int has_prev;
    double *V_prev;
    double *eps_prev;
} gdft_chase_ctx;

int gdft_chase_init(int64_t n, int64_t nev, int64_t nex, double tol, gdft_chase_ctx *ctx);
void gdft_chase_free(gdft_chase_ctx *ctx);
int gdft_chase_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F_orth, gdft_chase_ctx *ctx,
    double *restrict eps_out, double *restrict C_out, int *n_mv_out, int nthreads);
int gdft_chase_solve_dense(const gdft_blas *blas, const double *restrict F_orth, gdft_chase_ctx *ctx,
    double *restrict eps_out, double *restrict C_out, int *n_mv_out, int nthreads);

/* PEXSI 2.0 Pole Expansion + Sparse Supernodal LDL^T + SelInv */
typedef struct {
    int64_t n;
    int64_t nsup;
    int64_t nnz_L;
    int64_t *perm;
    int64_t *iperm;
    int64_t *etree;
    int64_t *col_ptr;
    int64_t *row_idx;
    size_t mem_bytes;
} gdft_selinv_sym;

int gdft_selinv_symbolic(const gdft_bcsr *pattern, gdft_selinv_sym *sym);
void gdft_selinv_sym_free(gdft_selinv_sym *sym);
int gdft_selinv_complex_pole(const gdft_selinv_sym *sym, const gdft_bcsr *F, const gdft_bcsr *S,
    double _Complex z_pole, double _Complex weight, double *restrict P_accum_data);
int gdft_pexsi_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *S,
    int64_t nocc, double beta, int npoles, double tol_ne,
    gdft_bcsr *P_out, double *mu_out, int nthreads);

/* Dual-Basis DB-SCF & DB-CPHF Projection */
typedef struct {
    int64_t n_s;
    int64_t n_L;
    int polish_steps;
    const double *S_ss;
    const double *S_LL;
    const double *S_Ls;
} gdft_dual_bas_ctx;

int gdft_db_scf_project(const gdft_blas *blas, const gdft_dual_bas_ctx *db, int64_t nocc,
    const double *restrict C_s_occ, double *restrict C_L_occ, double *restrict P_L0, int nthreads);
int gdft_db_scf_energy(const gdft_blas *blas, int64_t n_L, int64_t nocc, const double *restrict S_LL,
    const double *restrict H_L, const double *restrict F_L0, const double *restrict P_L0,
    double e_L0, double *e_db_out, double *restrict P_L1_out, int nthreads);
int gdft_db_cphf_solve(const gdft_blas *blas, const gdft_dual_bas_ctx *db, int64_t npert,
    const double *restrict resp_s, double *restrict resp_L, int nthreads);

/* Strict O(N) AO D-CPSCF Analytic Hessians & O(1) Local Modes */
typedef int (*gdft_dcpscf_bcsr_g_fn)(const gdft_bcsr *X, gdft_bcsr *GX, void *ctx, int nthreads);

typedef struct {
    double tau_blk;
    double tol;
    int max_iter;
    int active_o1_mode;
    double r_act_bohr;
    int64_t center_blk;
} gdft_dcpscf_cfg;

int gdft_dcpscf_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *Fx, const gdft_bcsr *Sx,
    gdft_dcpscf_bcsr_g_fn g_fn, void *g_ctx, const gdft_dcpscf_cfg *cfg,
    gdft_bcsr *Dx_out, int *iters_out, int nthreads);

/* Strict O(N) & Sub-Linear O(1) Nuclei-Selected LinK-GIAO NMR & J-Coupling */
int gdft_nmr_giao_dcpscf_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *h_B[3], const gdft_bcsr *h_mA[3],
    const gdft_bcsr *h_Bm[9], gdft_dcpscf_bcsr_g_fn k_anti_fn, void *k_ctx,
    int active_o1_mode, int64_t target_blk, double tau_blk, double tol,
    double sigma_out[9], int nthreads);
int gdft_nmr_jcoup_o1_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *h_fc_A, const gdft_bcsr *h_fc_B,
    gdft_dcpscf_bcsr_g_fn g_trip_fn, void *g_ctx, int64_t blk_A, double tau_blk, double tol,
    double *j_fc_out, int nthreads);

/* Strict O(N) FMM-ddCOSMO & FMM-ddLPB + H2 Preconditioning + O(1) Delta-Cavity */
typedef struct gdft_ddlpb_ctx gdft_ddlpb_ctx;

int gdft_ddlpb_init(int64_t natm, const double *restrict ctrs, const double *restrict rad,
    int lmax, int ngrid, double eta, double eps_solv, double kappa, gdft_ddlpb_ctx **ctx_out, int nthreads);
void gdft_ddlpb_free(gdft_ddlpb_ctx *ctx);
int gdft_ddlpb_mark_dirty(gdft_ddlpb_ctx *ctx, const int64_t *dirty_atoms, int64_t n_dirty,
    const double *restrict new_ctrs);
int gdft_fmm_ddlpb_solve(gdft_ddlpb_ctx *ctx, const double *restrict q_src,
    const double *restrict src_xyz, int64_t nsrc, double *e_solv_out,
    double *restrict grad_solv_out, int *iters_out, int nthreads);
size_t gdft_ddlpb_mem_bytes(const gdft_ddlpb_ctx *ctx);

#ifdef __cplusplus
}
#endif
