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

#define GDFT_FINUFFT_MAX_W 12
#define GDFT_FINUFFT_POLY_DEG 7
#define GDFT_MRA_MAX_TERMS 256
typedef int (*gdft_dcpscf_bcsr_g_fn)(const gdft_bcsr *X, gdft_bcsr *GX, void *ctx, int nthreads);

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

int gdft_finufft_3d_t1(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double *restrict c, double _Complex *restrict fk, int nthreads);

int gdft_finufft_3d_t2(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double _Complex *restrict fk, double _Complex *restrict c_out, int nthreads);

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

double gdft_sep_kernel_eval(const gdft_sep_kernel *kern, double r);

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

typedef struct gdft_ddlpb_ctx gdft_ddlpb_ctx;

int gdft_ddlpb_mark_dirty(gdft_ddlpb_ctx *ctx, const int64_t *dirty_atoms, int64_t n_dirty,
    const double *restrict new_ctrs);

int gdft_fmm_ddlpb_solve(gdft_ddlpb_ctx *ctx, const double *restrict q_src,
    const double *restrict src_xyz, int64_t nsrc, double *e_solv_out,
    double *restrict grad_solv_out, int *iters_out, int nthreads);

size_t gdft_ddlpb_mem_bytes(const gdft_ddlpb_ctx *ctx);

#ifdef __cplusplus
}
#endif
