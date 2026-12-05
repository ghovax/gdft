#pragma once
/* Gaussian formatted checkpoints: every record, and the geometry, harmonic modes and reaction path they hold.
 * Arrays are in the file's own order and units (bohr, hartree). */
#include "pgauss/pg_val.h"

typedef struct {
    const char *name;
    char type;      /* 'I' or 'R'; character and logical records are skipped */
    int array;
    size_t n;       /* 1 for a scalar */
    const int64_t *i;
    const double *r;
} pg_frec;
typedef struct {
    const char *title, *type, *method, *basis; /* the first two lines */
    pg_frec *rec;
    size_t nrec;
    int *hash;
    int nhash;
} pg_fchk;

pg_fchk *pg_fchk_read(pg_arena *a, const char *path);                 /* NULL when unreadable or malformed */
pg_fchk *pg_fchk_parse(pg_arena *a, const char *text, size_t n);
const pg_frec *pg_fchk_find(const pg_fchk *f, const char *name);
const int64_t *pg_fchk_ints(const pg_fchk *f, const char *name, size_t *n);  /* NULL when absent or not 'I' */
const double *pg_fchk_reals(const pg_fchk *f, const char *name, size_t *n);  /* NULL when absent or not 'R' */
int64_t pg_fchk_int(const pg_fchk *f, const char *name, int64_t fallback);
double pg_fchk_real(const pg_fchk *f, const char *name, double fallback);
pg_val *pg_fchk_value(pg_arena *a, const pg_fchk *f);                  /* {Type, Method, Basis, name: value} */

typedef struct {
    int natom;
    const int64_t *numbers;
    const double *xyz; /* bohr, 3 natom */
} pg_geom;
int pg_fchk_geometry(const pg_fchk *f, pg_geom *g);                    /* 0, or -1 when fields are missing */

typedef struct {
    pg_geom geom;
    int nmode;
    const double *frequency, *mass, *constant, *intensity; /* cm^-1, amu, mdyne/angstrom, km/mol */
    const double *modes;                                    /* nmode x natom x 3 */
} pg_vib;
/* 1 filled, 0 no frequency records, -1 inconsistent (not a complete nonlinear analysis) */
int pg_fchk_vibrations(const pg_fchk *f, pg_vib *v);
/* XYZ frames of a one-based mode with the given largest atomic excursion in angstrom; NULL on a bad request */
const char *pg_vib_trajectory(pg_arena *a, const pg_vib *v, int mode, double amplitude, int steps);

typedef struct {
    int natom, npoint;
    const int64_t *numbers;
    const double *xyz;       /* npoint x natom x 3, bohr */
    const double *coordinate; /* bohr sqrt(amu) */
    const double *energy;     /* hartree */
    const double *gradient;   /* npoint x natom x 3, hartree/bohr */
    const double *rms;        /* per point */
} pg_irc;
int pg_fchk_irc(pg_arena *a, const pg_fchk *f, pg_irc *irc);          /* 1, 0 absent, -1 inconsistent */
const char *pg_irc_frames(pg_arena *a, const pg_irc *irc);

int pg_fchk_is_nto(const pg_fchk *f);  /* orbitals are natural transition orbitals */
int pg_fchk_nspin(const pg_fchk *f);   /* 2 for an unrestricted wavefunction */
/* a spin channel's record ("MO coefficients", "Orbital Energies"); restricted beta is alpha */
const double *pg_fchk_spin(const pg_fchk *f, int beta, const char *suffix, size_t *n);
