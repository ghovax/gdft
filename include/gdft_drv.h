#pragma once
/* Molecular drivers: basis setup, grid, SCF, gradients, excited states and optimization.
 * libgdft links neither libcint nor libxc, so integrals arrive through gdft_cint and functionals through gdft_func.
 * Included by gdft.h. */
#include "gdft/gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float *ctrs;       /* (nshell, 3) */
    const int64_t *atoms;        /* (nshell,) */
    const int64_t *momenta;      /* (nshell,) */
    const int64_t *prim0, *nprim, *c0, *nctr;
    const float *exps, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const float *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nfunction, nmonomial;
    float exp_cut;
} gdft_xcbas;

typedef struct {
    int64_t nblocks;
    const int64_t *blks;  /* (nblocks + 1,) point boundaries */
    const float *points;   /* (npoint, 3) */
    const float *wts;  /* (npoint,) */
    const int64_t *act;  /* (nblocks,) function count, from gdft_xc_select */
    const int64_t *fns; /* function lists of all blocks, block b at starts[b] */
    const int64_t *starts;    /* (nblocks,) */
    const int64_t *offs; /* (nblocks,) offset into cache, or -1 */
    float *cache;
    int64_t cache_ord;
} gdft_xcgrid;

typedef struct {
    int64_t cnt;
    const int64_t *kind; /* XC_* */
    const float *wt;
    void *const *handle;
    void *const *fn; /* exc_vxc entry (libxc) or callback (custom) */
} gdft_xcfun;

typedef struct {
    int l, nprim, nctr;
    const double *exps, *coeffs; /* libcint env data (double) */
} gdft_shell;

typedef struct {
    int z;
    const char *basis;
    int nshell;
    const gdft_shell *shells;
} gdft_elem;

/* libcint entry points; integrals are passed as integer addresses like the kernels take them */
typedef void (*gdft_optfn)(void **opt, int *atm, int natm, int *bas, int nbas, double *env);

typedef struct {
    int64_t ovlp, kin, nuc, ipovlp, ipkin, ipnuc, iprinv;
    int64_t eri, iperi, eri2c, eri3c, iperi2c, iperi3c;
    gdft_optfn opt_eri, opt_iperi, opt_eri3c, opt_iperi3c;
    void (*opt_del)(void **opt);
} gdft_cint;

typedef struct {
    int is_dft;
    int level; /* 0 = LDA, 1 = GGA */
    double hyb_x;
    gdft_xcfun xc;
} gdft_func;

/* molecule tables a caller-supplied backend sees */
typedef struct {
    int natm, nbas;
    int64_t n; /* orbitals */
    int *atm, *bas;
    double *env;
    const int64_t *ao_offs, *sh_atm;
} gdft_tabs;

/* Two-electron backend that replaces fitting; the library ships none (benchmarks/exact is one). `open` keeps the
 * tables and bounds it is given. Matrices are (n, n); fock writes J then K; resp writes J(sym), K(tr), K(trT) as
 * (3 nv, n, n); grad adds into (natm, 3). */
typedef struct {
    void *(*open)(const gdft_tabs *t, const gdft_cint *ci, const double *schwarz, int is_dft, int nthreads);
    void (*fock)(void *state, int it, int with_k, const double *dens, double *jk);
    void (*resp)(void *state, const double *sym, const double *tr, const double *trt, int64_t nv, int with_k,
                 double *jk);
    void (*grad)(void *state, const double *dens, double hyb_x, int tight, double *grad);
    void (*close)(void *state);
} gdft_ref;

typedef struct {
    const gdft_blas *bl;
    const gdft_cint *ci;
    const gdft_func *func;
    int natm;
    const int *z;
    const double *xyz; /* bohr, (natm, 3) */
    int charge;
    const char *basis;
    const gdft_elem *elems;
    int nelem;
    const gdft_elem *aux; /* fitting basis */
    int naux;
    const gdft_ref *ref; /* J, K and their gradient come from here instead of fitting */
    const gdft_ref *chk; /* compare the fitted two-electron gradient with this one */
    double scf_err; /* largest DIIS error element at convergence; 0 means 2e-4 */
    int nthreads;
} gdft_job;

typedef enum { GDFT_SP = 0, GDFT_FORCE, GDFT_TDA, GDFT_RPA } gdft_work;

enum {
    GDFT_ST_GRID,
    GDFT_ST_SETUP,
    GDFT_ST_JK,
    GDFT_ST_XC,
    GDFT_ST_LINALG,
    GDFT_ST_GRAD1,
    GDFT_ST_GRAD2,
    GDFT_ST_GRADXC,
    GDFT_ST_TD,
    GDFT_ST_COUNT
};

#define GDFT_NROOT 5

/* Density carried from one geometry to the next as the SCF starting guess; zero-initialize, free dens. */
typedef struct {
    double *dens;
    int64_t size;
} gdft_warm;

typedef struct {
    double energy;
    double grad_max;
    double *grad; /* optional caller buffer (natm, 3), filled by GDFT_FORCE and gdft_opt_run */
    double ex_ha[GDFT_NROOT];
    int n_ex;
    int iters;                 /* SCF iterations, summed over steps by gdft_opt_run */
    int steps, converged;      /* gdft_opt_run */
    double gradchk_err;        /* max |fitted - exact| when job->gradchk is set */
    double stage_ms[GDFT_ST_COUNT]; /* accumulated; zeroed by gdft_job_run and gdft_opt_run */
} gdft_res;

typedef void (*gdft_opt_trace)(void *ctx, int step, double energy, double fmax, double dmax, int iters);

/* Single point, forces or excited states; returns 0 on success. */
int gdft_job_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res);
/* BFGS minimization from job->xyz; the final structure goes to xyz_out (bohr). */
int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res);

#ifdef __cplusplus
}
#endif
