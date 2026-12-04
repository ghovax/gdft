/* The two frames of a molecule: Gaussian computes in the standard orientation and reports geometries in both, forces in
 * the input orientation. */
#include "g16.h"
#include <math.h>
#include <string.h>

int g16_frame_set(g16_frame *f, gjf_job *in, const gdft_blas *bl) {
    memset(f, 0, sizeof(*f));
    double xyz[3 * GJF_MAXATM];
    for (int i = 0; i < 3 * in->natm; i++)
        xyz[i] = (double)in->xyz[i];
    if (gdft_pg_find(in->natm, in->z, xyz, bl, GDFT_PG_TOL, &f->pg))
        return -1;
    for (int k = 0; k < 3; k++)
        f->rot[4 * k] = 1.0;
    /* a geometry from the checkpoint is already oriented, and NoSymm keeps the input */
    if (in->nosymm || in->geom != GJF_GEOM_INPUT)
        return 0;
    double total = 0.0;
    for (int a = 0; a < in->natm; a++) {
        total += in->z[a];
        for (int k = 0; k < 3; k++)
            f->ctr[k] += in->z[a] * in->xyz[3 * a + k];
    }
    for (int k = 0; k < 3; k++)
        f->ctr[k] /= total;
    for (int e = 0; e < 9; e++)
        f->rot[e] = f->pg.rot[e];
    for (int a = 0; a < in->natm; a++) {
        double r[3];
        for (int k = 0; k < 3; k++)
            r[k] = in->xyz[3 * a + k] - f->ctr[k];
        for (int i = 0; i < 3; i++)
            in->xyz[3 * a + i] = f->rot[3 * i] * r[0] + f->rot[3 * i + 1] * r[1] + f->rot[3 * i + 2] * r[2];
    }
    return 0;
}

void g16_frame_back(const g16_frame *f, int natm, const double *std, int shft, double *out) {
    for (int a = 0; a < natm; a++) {
        const double *v = std + 3 * a;
        for (int k = 0; k < 3; k++)
            out[3 * a + k] = f->rot[k] * v[0] + f->rot[3 + k] * v[1] + f->rot[6 + k] * v[2] + (shft ? f->ctr[k] : 0.0);
    }
}
