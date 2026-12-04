/* Redundant internal coordinates in single precision for the optimizer: bonds, angles, linear bends and torsions. */
#pragma once
#include "../../../include/gdft_drv.h"

typedef struct {
    int kind; /* GDFT_IC_* */
    int at[4]; /* atoms, unused trailing entries are zero */
    int weak; /* spans two fragments, so the model force constant is small */
    double e[3]; /* fixed direction of a linear bend */
} gdft_ic;

/* Coordinates of a geometry (natm, 3) in bohr; returns their number, 0 when allocation fails. Free *out. */
int gdft_ic_init(int natm, const int *z, const double *x, gdft_ic **out);
/* Values q (nq) and, when b is not null, the Wilson matrix b (nq, 3 natm). */
void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const double *x, double *q, double *b);
/* d = qa - qb with torsions wrapped into (-pi, pi]. */
void gdft_ic_dq(const gdft_ic *ic, int nq, const double *qa, const double *qb, double *d);
/* Non-zero when an angle turned linear or a linear bend opened, so the set must be rebuilt. */
int gdft_ic_stale(const gdft_ic *ic, int nq, const double *x);
/* Diagonal model force constants. */
double gdft_ic_fc(const gdft_ic *c);
