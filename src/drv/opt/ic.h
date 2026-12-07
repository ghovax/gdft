/* Redundant internal and TRIC (Translation-Rotation-Internal) coordinates for the optimizer. */
#pragma once
#include "../../../include/gdft_drv.h"

enum {
    OPT_IC_TRANS = 100,
    OPT_IC_ROT = 101
};

typedef struct {
    int kind; /* GDFT_IC_* or OPT_IC_TRANS / OPT_IC_ROT */
    int at[4]; /* atoms, or { frag_id, comp, 0, 0 } for TRIC translation/rotation */
    int weak; /* spans two fragments, so the model force constant is small */
    double e[3]; /* fixed direction of a linear bend */
} gdft_ic;

typedef struct {
    int nfrag;
    int natm;
    int *frag_of;    /* (natm,) fragment id 0..nfrag-1 */
    int *frag_size;  /* (nfrag,) atoms per fragment */
    int *frag_off;   /* (nfrag+1,) offsets into frag_atoms */
    int *frag_atoms; /* (natm,) atom indices grouped by fragment */
    double *x_ref;   /* (3*natm,) reference geometry in bohr for quaternion alignment */
} gdft_tric;

void gdft_tric_free(gdft_tric *tr);
int gdft_tric_init_ref(gdft_tric *tr, int natm, const int *z, const double *x);
/* Coordinates of a geometry (natm, 3) in bohr; when tr is non-null and nfrag > 1, uses TRIC. */
int gdft_ic_init_tric(int natm, const int *z, const double *x, gdft_ic **out, gdft_tric *tr);
int gdft_ic_init(int natm, const int *z, const double *x, gdft_ic **out);
/* Values q (nq) and, when b is not null, the Wilson matrix b (nq, 3 natm). */
void gdft_ic_bmat_tric(const gdft_ic *ic, const gdft_tric *tr, int nq, int natm, const double *x, double *q, double *b);
void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const double *x, double *q, double *b);
#include "../../../include/gdft/gdft_geom.h"
int gdft_ic_bmat_tric_csr(const gdft_ic *ic, const gdft_tric *tr, int nq, int natm, const double *x, double *q, gdft_csr *B_csr);
/* d = qa - qb with torsions wrapped into (-pi, pi]. */
void gdft_ic_dq(const gdft_ic *ic, int nq, const double *qa, const double *qb, double *d);
/* Non-zero when an angle turned linear, a linear bend opened, or a TRIC fragment rotated > ~60 deg. */
int gdft_ic_stale_tric(const gdft_ic *ic, const gdft_tric *tr, int nq, const double *x);
int gdft_ic_stale(const gdft_ic *ic, int nq, const double *x);
/* Diagonal model force constants (element-and-distance Fischer-Almlof when z, x are provided). */
double gdft_ic_fc(const gdft_ic *c);
double gdft_ic_fc_geom(const gdft_ic *c, const int *z, const double *x);
