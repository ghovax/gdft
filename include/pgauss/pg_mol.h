#pragma once
/* Elements, internal coordinates, XYZ and SDF files. Coordinates are x, y, z triples per atom. */
#include "pgauss/pg_val.h"

enum { PG_NELEM = 118 };
const char *pg_symbol(int z);                 /* "H" .. "Og"; NULL outside */
int pg_atomic_number(const char *s, size_t n); /* case-insensitive symbol; 0 when unknown */
#define PG_BOHR_ANGSTROM 0.5291772105438828 /* angstrom per bohr: CODATA 2022 as Pint derives it, runflow's value */

/* R, A, D, X, Y, Z, XCntr, YCntr, ZCntr, DotDiff with one-based atoms; angles in radians. NaN when unsupported. */
double pg_measure(const char *function, const int *atoms, int natoms, const double *xyz, int total);
double pg_dihedral(const double *xyz, int total, const int atoms[4]); /* degrees; NaN unless four distinct atoms */
double pg_plane_angle(const double *xyz, const int *first, int nfirst, const int *second, int nsecond); /* degrees */

/* XYZ text of nframes geometries in angstrom; charge and multiplicity are written when not NULL; NULL on bad input */
const char *pg_xyz_frames(pg_arena *a, const int *numbers, int natom, const double *geometries, int nframes,
                          const int *charge, const int *multiplicity);
/* the first frame of an XYZ file or text: atomic numbers and coordinates; returns the atom count or -1 */
int pg_parse_xyz(pg_arena *a, const char *text, size_t n, int **numbers, double **xyz);
int pg_read_xyz(pg_arena *a, const char *path, int **numbers, double **xyz);
/* records of an SDF or Molfile; NULL when unreadable or malformed */
pg_val *pg_read_sdf(pg_arena *a, const char *path);
pg_val *pg_parse_sdf(pg_arena *a, const char *text, size_t n);
int pg_atom_values(const char *text, double *values, int atoms); /* 0 when written another way */
