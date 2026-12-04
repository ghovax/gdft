#pragma once
/* Quasi-Newton minimization on analytic gradients in redundant internal coordinates, with state and algebra in
 * single precision. Rational-function steps under a trust radius, congruence H0 preconditioning, Powell-damped BFGS /
 * Bofill updates, Farkas-Schlegel GDIIS, 1D cubic Hermite overshoot recovery, and iterative back-transformation.
 * Cartesians with the rigid motions projected out replace the internals when those do not span every vibration. */
#include "../../../include/gdft/gdft_contract.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_hint.h"
#include "ic.h"

enum { BXF_ITERS = 30,
    OPT_DIIS_MAX = 6 };

/* Pseudo-inverse of the symmetric (n, n) matrix a, which is destroyed; returns its rank, negative on failure. */

typedef struct {
    const gdft_blas *bl;
    int natm, dof, nq, hess_upd; /* nq counts the coordinates of the model: internals, or 3 natm Cartesians */
    gdft_ic *ic; /* null in Cartesian mode */
    double *hess; /* (nq, nq) */
    double *q, *q_prev, *g, *g_prev, *pg;
    /* what the last step was taken from, kept for the caller */
    gdft_coord *crd;
    double *dq, *eig;
    double bx_cart[BXF_ITERS], bx_int[BXF_ITERS];
    int neig, nbx;
    double lambda, scale, pred;
    double *diis_q, *diis_g;
    int diis_n, n_bfgs;
} mdl_t;

int bmat_pinv(const mdl_t *m, const double *x, double *q, double *b, double *gi);
void mdl_set_cart_hess(mdl_t *m, const double *x, const double *h_cart);
double rms_of(const double *v, int n);
double mdl_step(mdl_t *m, const double *x, const double *gx, int update, double w_upd, int ts, double trust,
    double gdiis_gmax, double *next, int *clamped);
void opt_matmul(int m, int k, int p, const double *restrict a, const double *restrict b, double *restrict c);
int opt_rigid_proj(int natm, const double *x, double *proj);
