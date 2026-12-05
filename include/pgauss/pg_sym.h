#pragma once
/* Point groups of molecular geometries, their classes and elements, and the symmetry of orbitals and excited states.
 * Operations are row-major 3x3 matrices in the input frame; labels are LaTeX Mulliken and Schoenflies names. */
#include "pgauss/pg_ckpt.h"

typedef struct {
    const char *label;
    int dimension;
    const double *characters; /* one per operation */
    const char *dipole;       /* "x,y,z" axes transforming like it, or NULL */
} pg_irrep;
typedef struct {
    const char *name;
    int order, natom, nirrep, linear, planar;
    const double *operations;  /* order x 9 */
    const int *permutations;   /* order x natom: atom each atom moves to */
    double frame[9];           /* rows are the conventional x, y, z */
    double normal[3];          /* of the molecular plane when planar */
    pg_irrep *irreps;
} pg_group;

/* coordinates in bohr, tolerance in bohr (0.02 by default when <= 0); NULL when no finite group closes */
pg_group *pg_point_group(pg_arena *a, const int64_t *numbers, const double *xyz, int natom, double tolerance);
void pg_group_reduce(const pg_group *g, const double *characters, double *multiplicities);
/* the irrep of these characters and dimension within tolerance (0.2 when <= 0), or -1 */
int pg_group_assign(const pg_group *g, const double *characters, int dimension, double tolerance);
const char *pg_orbital_label(pg_arena *a, const char *irrep_label); /* lower-case form for orbitals */
/* 0 identity, 1 proper rotation, 2 inversion, 3 reflection, 4 other improper; axis and angle of the operation */
int pg_describe(const double op[9], double axis[3], double *angle);

typedef struct { const char *label, *symbol; int count; const int *operations; } pg_class;
typedef struct { pg_class *v; int n; } pg_classes;
pg_classes pg_symmetry_classes(pg_arena *a, const pg_group *g); /* n = 0 when the operations do not close */

typedef struct { int kind; double direction[3]; int order, operation, symmetry_class; } pg_element; /* 0 axis, 1 plane, 2 centre */
int pg_symmetry_elements(pg_arena *a, const pg_group *g, const pg_classes *c, pg_element **out);

typedef struct {
    const char *kind, *relation, *coordinate;
    int count, lines, both, order, nwithin, ncontaining;
    double angle;
    const int *within;     /* mirror classes holding one of the axes */
    const int *containing; /* (class, count) pairs */
} pg_class_geom;
pg_class_geom *pg_class_geometry(pg_arena *a, const pg_group *g, const pg_classes *c);

/* canonical orbitals of one spin channel */
typedef struct {
    int first, count;          /* consecutive zero-based orbital indices */
    double energy;
    int occupied, homo, irrep; /* irrep -1 when unassigned */
    int number;
    const char *character;     /* "sigma", "pi" or NULL */
    const double *matrices;    /* order x count x count, or NULL */
    const char *const *components; /* count LaTeX Cartesian functions, or NULL */
    const double *rotation;    /* count x count combining the orbitals into the components */
} pg_orbset;
typedef struct { pg_group *group; pg_orbset *sets; int nset; } pg_orbsym;
/* tolerance and degeneracy default to 0.02 bohr and 1e-4 hartree when <= 0; NULL on missing records */
pg_orbsym *pg_orbital_symmetry(pg_arena *a, const pg_fchk *f, double tolerance, double degeneracy, int beta);
const char *pg_orbset_label(pg_arena *a, const pg_orbsym *s, int set);
const char *pg_orbset_character(pg_arena *a, const pg_orbset *set);
const char *pg_frontier_label(pg_arena *a, int index, int homo);
/* one function per operation moving coefficient columns (nbasis x ncol, row-major); 0 when unsupported */
int pg_basis_move(const pg_fchk *f, const pg_group *g, int op, const double *columns, int ncol, double *out);
/* components of a degenerate irrep: LaTeX functions and per-operation matrices (order x d x d); 0 when none */
int pg_partners(pg_arena *a, const pg_group *g, int irrep, const char ***names, double **matrices);
typedef struct { int occupied, virtual_; double amplitude; } pg_config; /* one-based orbital indices */
/* irrep of a set of degenerate excited states from their configurations, or -1 */
int pg_state_symmetry(const pg_orbsym *s, const pg_config *const *states, const int *counts, int nstate, double tolerance);
pg_val *pg_group_value(pg_arena *a, const pg_group *g);       /* irreps, classes and elements */
pg_val *pg_symmetry_value(pg_arena *a, const pg_fchk *f, double tolerance); /* group, classes, elements, orbital sets */
