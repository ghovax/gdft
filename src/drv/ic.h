/* Redundant internal coordinates in single precision for the optimizer: bonds, angles, linear bends and torsions. */
#pragma once

typedef struct {
    int kind;    /* IC_* */
    int at[4];   /* atoms, unused trailing entries are zero */
    int weak;    /* spans two fragments, so the model force constant is small */
    float e[3]; /* fixed direction of a linear bend */
} gdft_ic;

enum { IC_BOND, IC_ANGLE, IC_LIN, IC_TORS };

/* Coordinates of a geometry (natm, 3) in bohr; returns their number, 0 when allocation fails. Free *out. */
int gdft_ic_init(int natm, const int *z, const float *x, gdft_ic **out);
/* Values q (nq) and, when b is not null, the Wilson matrix b (nq, 3 natm). */
void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const float *x, float *q, float *b);
/* d = qa - qb with torsions wrapped into (-pi, pi]. */
void gdft_ic_dq(const gdft_ic *ic, int nq, const float *qa, const float *qb, float *d);
/* Non-zero when an angle turned linear or a linear bend opened, so the set must be rebuilt. */
int gdft_ic_stale(const gdft_ic *ic, int nq, const float *x);
/* Diagonal model force constants. */
float gdft_ic_fc(const gdft_ic *c);
