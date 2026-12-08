#pragma once
/* Excited-state response, spin-orbit X2C, and ddCOSMO/CLR solvation entry points. */
#include "../gdft_drv.h"
#include "gdft_pcm.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compute the analytical excited-state TD-DFT nuclear Hessian and harmonic frequencies into `freq`; returns 0 on success. */
int gdft_td_hess_analytic(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    gdft_freq *freq);
/* Compute the nonadiabatic coupling vector `nac_vec` (1/bohr) and energy gap `de_ij` (Ha) between excited states `state_i` and `state_j`; returns 0 on success. */
int gdft_td_nacv(const gdft_job *job, int state_i, int state_j, int paired, double *nac_vec, double *de_ij);
/* Build the X2C spin-free one-electron Hamiltonian `h_sf` and AMFI spin-orbit matrices `h_so_xyz` (Ha); returns 0 on success. */
int gdft_x2c_so_amfi(const gdft_job *job, double *h_sf, double *h_so_xyz);
/* Apply the FMM-accelerated ddCOSMO operator L (or L^T when `trans` is non-zero) to `x`, writing `y`; returns 0 on success. */
int gdft_ddcosmo_fmm_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y);
/* Evaluate the electrostatic potential `out` (Ha/e) of `natm` charges at `npt` target points using FMM across `nthreads` threads; returns 0 on success. */
int gdft_ddcosmo_fmm_pot(const double *ctrs, const double *chgs, int64_t natm, const double *pts, int64_t npt, int nthreads, double *out);

typedef struct {
    double e_lr; /* linear-response solvated excitation energy in Ha */
    double de_clr; /* cLR non-equilibrium correction in Ha */
    double de_ptss; /* ptSS perturbative state-specific correction in Ha */
    double e_clr; /* e_lr + de_clr */
    double e_ptss; /* e_lr + de_ptss */
} gdft_solv_ex_res;
/* Compute cLR/ptSS state-specific solvation corrections for excited state `root` into `out`; returns 0 on success. */
int gdft_solv_clr_ptss_run(const gdft_job *job, int root, int paired, gdft_solv_ex_res *out);

#ifdef __cplusplus
}
#endif
