/* Shared state of the excited-state drivers. */
#pragma once
#include "../../../include/gdft/gdft_pg.h"
#include "../priv.h"

typedef struct {
    int nirr;
    int64_t dim[GDFT_PG_ABEL];
    int64_t *idx[GDFT_PG_ABEL];
} td_sym_blk;

/* spin-resolved first and second XC derivatives on the grid, array-major */
typedef struct {
    int64_t np;
    double *h0, *rr, *rs, *ss; /* (3, np), (3, np), (6, np), (6, np) */
    double *v0; /* (2, np) density potential */
    double *t0, *rt, *st, *tt; /* (2, np), (4, np), (6, np), (3, np) meta-GGA terms */
} td_kern;

/* the response operator of one closed-shell wave function; buffers hold cap vectors */
typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    int64_t n, o, v, np, nc, cap;
    int64_t core; /* lowest orbitals of occ without amplitudes, set for a frozen-core gradient */
    int static_resp;
    int noneq;
    int use_cosx;
    int is_ris;
    int nthreads;
    double hyb, hyb_lr;
    int64_t ris_nfit;
    double *ris_boo, *ris_bov, *ris_bvv;
    double *occ, *virt, *gaps;
    td_kern kern;
    gdft_grid cosx_grid;
    gdft_cosx cosx;
    double *rho, *ground, *tau; /* (2, np), (2, 3, np), (2, np) */
    double *map[2]; /* singlet and triplet kernel maps (nc, nc, np) */
    double *left, *right, *xcout, *tmp, *mo;
    double *b_oo, *b_ov; /* precomputed MO-basis DF factors (nfit, o, o) and (nfit, o, v) */
    double *sym, *coul, *ex;
    td_sym_blk sym_blk;
} td_op;

int td_kern_make(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, int nthreads, td_kern *k);
int td_kern_make_mgga(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, const double *tau, int nthreads, td_kern *k);
void td_kern_free(td_kern *k);
/* change dk of the LDA or GGA kernel k along (drho, dgrad); libxc components with kxc only */
int td_kern_dir(const gdft_xcfxc *f, int64_t np, const double *rho, const double *grad, const double *drho,
    const double *dgrad, int nthreads, const td_kern *k, td_kern *dk);
int td_kern_map(const td_kern *k, const double *ground, int64_t np, int64_t nc, int nin, double sign, int nthreads,
    double *map);
/* the lowest nfrozen occupied orbitals are left out of the excitations */
int td_op_init(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t cap, int64_t nfrozen);
int td_op_init_ris(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t cap, int64_t nfrozen);
void td_op_free(td_op *op);
int td_sym_setup(td_op *op, int64_t core, int allow_rot, td_sym_blk *sb);
void td_sym_free(td_sym_blk *sb);
/* diff may be null for the paired problem when only A + B is wanted */
int td_apply(td_op *op, int64_t cnt, const double *vecs, int triplet, int paired, double *sum, double *diff);
int td_grad(td_op *op, const double *x, const double *y, int triplet, int paired, double *grad);
int gdft_cosx_td_grad(const td_op *op, const double *d0, const double *p_diff, const double *t_sym, const double *t_asym, int paired, double *grad);
int gdft_td_ris_wfn(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int paired, gdft_res *res);
int td_solve_roots(td_op *op, int64_t want, int triplet, int paired, double *energy, double *x_out, double *y_out);
