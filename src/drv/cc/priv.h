#pragma once
/* Closed-shell spatial CCSD and CCSD(T) from DF 3-index MO integrals in float32.
 * Iteration cap and residual tolerance: job->cc_maxcyc overrides CC_MAXIT and job->cc_tol overrides CC_TOL below
 * (non-positive keeps each default); the fixed-count MP3/MP4SDQ legs (kinds 5-7) stop after their non-iterative
 * update count instead. An iterative kind that leaves the loop above the resolved tolerance returns -1 so the
 * driver fails loudly like Gaussian instead of reporting an unconverged correlation energy. EOM-CCSD and SAC-CI
 * reuse this ground-state solve through their own job->eom_maxcyc/job->eom_conv caps (0 keeps the same defaults);
 * Brueckner (BD) orbitals have no engine and stay rejected upstream. */
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <stdio.h>

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
#define CC_VEC_REDUCE _Pragma("clang loop vectorize(enable)")
#else
#define CC_VEC_REDUCE
#endif

enum { CC_MAXIT = 150,
    CC_DIIS = 8 };
#define CC_TOL 1e-7

void cc_diis(int cnt, int64_t n, double *const *restrict xs, double *const *restrict es, double *restrict x_out);
int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    double tol, double *e_corr, double **out_t1, double **out_t2, double **out_eri);
int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, const double *eri, double *grad);
