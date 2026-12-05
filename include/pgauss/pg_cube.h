#pragma once
/* Gaussian cube files. Lengths are bohr when the grid counts are positive in the file, as Gaussian writes them. */
#include "pgauss/pg_val.h"

typedef struct {
    const char *comment[2];
    int natom, nval;          /* values per grid point */
    int angstrom;             /* the file gave negative counts */
    double origin[3], axis[3][3];
    int n[3];
    const int *z;
    const double *charge, *xyz; /* natom, 3 natom */
    int nid;
    const int *ids;           /* orbital numbers of an MO cube */
    size_t ndata;             /* n[0] n[1] n[2] nval */
    double *data;             /* x slowest, z fastest */
} pg_cube;

pg_cube *pg_cube_read(pg_arena *a, const char *path); /* NULL when unreadable, incomplete or malformed */
pg_cube *pg_cube_parse(pg_arena *a, const char *text, size_t n);
int pg_cube_write(const pg_cube *c, const char *path); /* 0, or -1 */

typedef struct {
    double minimum, maximum, sum;
    double integral;      /* sum times the voxel volume */
    double boundary_max;  /* largest value on the six faces */
    int finite;
} pg_cube_stats;
void pg_cube_measure(const pg_cube *c, pg_cube_stats *s);
/* largest distance in angstrom between the cube's atoms and positions given in angstrom */
double pg_cube_registration(const pg_cube *c, const double *xyz_angstrom, int natom);
int pg_cube_same_grid(const pg_cube *a, const pg_cube *b); /* identical header geometry */
pg_val *pg_cube_value(pg_arena *a, const pg_cube *c);      /* header and statistics */
