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
    float *hess; /* (nq, nq) */
    float *q, *q_prev, *g, *g_prev, *pg;
    /* what the last step was taken from, kept for the caller */
    gdft_coord *crd;
    float *dq, *eig;
    float bx_cart[BXF_ITERS], bx_int[BXF_ITERS];
    int neig, nbx;
    float lambda, scale, pred;
    float *diis_q, *diis_g;
    int diis_n, n_bfgs;
} mdl_t;

int bmat_pinv(const mdl_t *m, const float *x, float *q, float *b, float *gi);
void mdl_set_cart_hess(mdl_t *m, const float *x, const double *h_cart);
float rms_of(const float *v, int n);
float mdl_step(mdl_t *m, const float *x, const float *gx, int update, float w_upd, int ts, float trust,
    float gdiis_gmax, float *next, int *clamped);
void opt_matmul(int m, int k, int p, const float *restrict a, const float *restrict b, float *restrict c);
int opt_rigid_proj(int natm, const float *x, float *proj);
