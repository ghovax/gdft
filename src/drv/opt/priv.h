#pragma once
/* Quasi-Newton minimization and saddle-point search on analytic gradients in TRIC / redundant internal coordinates.
 * Exact RFO and Partitioned-RFO with mode following under a trust radius, congruence H0 preconditioning,
 * Powell-damped BFGS / Bofill updates, hybrid GEDIIS / GDIIS, 1D cubic Hermite overshoot recovery, and iterative
 * back-transformation. Cartesians with rigid motions projected out replace internals when those do not span every mode. */
#include "../../../include/gdft/gdft_contract.h"
#include "../../../include/gdft/gdft_geom.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_hint.h"
#include "ic.h"

enum { BXF_ITERS = 30,
    OPT_DIIS_MAX = 6,
    OPT_LBFGS_M = 12 };

typedef struct {
    const gdft_blas *bl;
    int natm, dof, nq, hess_upd; /* nq counts the coordinates of the model: internals/TRIC, or 3 natm Cartesians */
    gdft_ic *ic; /* null in Cartesian mode */
    gdft_tric tric; /* fragment definitions and reference frame for TRIC */
    double *hess; /* (nq, nq), NULL in sparse TRIC L-BFGS mode */
    double *h_diag; /* (nq,) diagonal preconditioner in sparse TRIC mode */
    double *lbfgs_s, *lbfgs_y, *lbfgs_rho; /* O(OPT_LBFGS_M * nq) L-BFGS history */
    int sparse_tric, lbfgs_n, lbfgs_head;
    double *q, *q_prev, *g, *g_prev, *pg;
    /* what the last step was taken from, kept for the caller */
    gdft_coord *crd;
    double *dq, *eig;
    double bx_cart[BXF_ITERS], bx_int[BXF_ITERS];
    int neig, nbx;
    double lambda, scale, pred;
    double *diis_q, *diis_g, *diis_e;
    int diis_n, n_bfgs;
    double *ts_mode; /* (nq,) previous TS mode eigenvector for P-RFO mode following */
    int has_ts_mode;
} mdl_t;

int bmat_pinv(const mdl_t *m, const double *x, double *q, double *b, double *gi);
void mdl_set_cart_hess(mdl_t *m, const double *x, const double *h_cart);
void mdl_seed_ts_tangent(mdl_t *m, const double *x, const double *tang_cart);
double rms_of(const double *v, int n);
double mdl_step(mdl_t *m, const double *x, const double *gx, double e_cur, int update, double w_upd, int ts, double trust,
    double gdiis_gmax, double *next, int *clamped);
void opt_matmul(int m, int k, int p, const double *restrict a, const double *restrict b, double *restrict c);
int opt_rigid_proj(int natm, const double *x, double *proj);
