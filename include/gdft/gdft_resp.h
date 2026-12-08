#pragma once
/* Excited-state response, spin-orbit X2C, and ddCOSMO/CLR solvation entry points. */
#include "../gdft_drv.h"
#include "gdft_pcm.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int gdft_td_hess_analytic(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    gdft_freq *freq);
int gdft_td_nacv(const gdft_job *job, int state_i, int state_j, int paired, double *nac_vec, double *de_ij);
int gdft_x2c_so_amfi(const gdft_job *job, double *h_sf, double *h_so_xyz);
int gdft_ddcosmo_fmm_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y);
int gdft_ddcosmo_fmm_pot(const double *ctrs, const double *chgs, int64_t natm, const double *pts, int64_t npt, int nthreads, double *out);

typedef struct {
    double e_lr; /* linear-response solvated excitation energy in Ha */
    double de_clr; /* cLR non-equilibrium correction in Ha */
    double de_ptss; /* ptSS perturbative state-specific correction in Ha */
    double e_clr; /* e_lr + de_clr */
    double e_ptss; /* e_lr + de_ptss */
} gdft_solv_ex_res;
int gdft_solv_clr_ptss_run(const gdft_job *job, int root, int paired, gdft_solv_ex_res *out);

#ifdef __cplusplus
}
#endif
