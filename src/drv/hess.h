/* Shared state of the analytic Hessian. */
#pragma once
#include "td.h"

/* second derivatives at fixed wave function and the skeleton derivatives the coupled-perturbed equations start from */
typedef struct {
    int64_t n, nx;   /* basis functions and nuclear coordinates */
    double *hess;    /* (natm, natm, 3, 3) */
    float *fock;     /* (nspin, nx, n, n) */
    float *ovlp;     /* (nx, n, n) */
    int64_t *fn_atm; /* atom of every basis function */
} gdft_skel;

int gdft_skel_make(gdft_skel *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid);
void gdft_skel_free(gdft_skel *s);
/* kernels at the ground state and their map (nin nc, nin nc, np); nin 1 couples beta = sign * alpha */
int td_xc_ground(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, float *rho,
                 float *grad, td_kern *k);
