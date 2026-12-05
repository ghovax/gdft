#pragma once
#include "pgauss/pg_la.h"
#include "pgauss/pg_sym.h"
#include <math.h>
#include <string.h>

enum { SYM_MAXOPS = 121 };
static inline double sdot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void scross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}
static inline double snorm(const double *a) { return sqrt(sdot(a, a)); }
static inline void mul33(const double *a, const double *b, double *c) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
}
static inline void tr33(const double *a, double *t) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) t[3 * i + j] = a[3 * j + i]; }
static inline double det33(const double *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}
static inline int order_of(double angle) { return angle > 1e-6 ? (int)lrint(2 * M_PI / angle) : 1; }

typedef struct { int kind; int has_axis; double axis[3]; double angle; int rotation; } sdesc; /* rotation: proper operation */
sdesc pg_sym_desc(const double *op);
/* distinct unit directions of the nonzero vectors, opposite ones counted once, in first-seen order */
int pg_sym_units(const double *v, int n, double *out);
int pg_sym_powers(int degree, int (*powers)[3]);
/* U[q][p]: coefficient of monomial q in monomial p evaluated at R^T u */
void pg_sym_rotated(const double *R, int degree, double *U);
int pg_sym_irreps(pg_arena *a, const double *local, int order, pg_irrep **out);
int pg_sym_name(pg_arena *a, pg_irrep *irreps, int n, const double *local, int order, int linear);
const char *pg_sym_schoenflies(pg_arena *a, const double *local, int order, int linear);
