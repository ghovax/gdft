#pragma once
/* Point group of a nuclear frame and its standard orientation. */
#include "gdft_blas.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { GDFT_PG_ABEL = 8 };
/* default distance (bohr) below which an atom and its image coincide */
#define GDFT_PG_TOL 2e-4
/* looser distance tolerance (bohr) for thermochemistry rotational symmetry number */
#define GDFT_PG_THERMO_TOL 5e-3

typedef struct {
    char name[8], abel[8], conc[8]; /* full group, largest abelian subgroup, smallest one with the same atom orbits */
    int nop, nabel, nconc;
    int linear, dof; /* dof counts the totally symmetric vibrations */
    char frame[160]; /* framework group: the atoms on each symmetry element */
    double ctr[3], rot[9]; /* standard coordinates are rot (x - ctr), with ctr the center of nuclear charge */
    /* operations of the abelian subgroup in the standard frame, as the signs they give x, y and z; [0] is E */
    int aop[GDFT_PG_ABEL][3];
} gdft_pg;

/* group and orientation of atoms z at xyz (natm, 3) in bohr; atoms within tol bohr of their image are equivalent */
int gdft_pg_find(int natm, const int *z, const double *xyz, const gdft_blas *bl, double tol, gdft_pg *pg);

/* names and characters over aop of the irreps of the abelian subgroup, in Gaussian order; returns their number */
int gdft_pg_irreps(const gdft_pg *pg, char name[GDFT_PG_ABEL][4], int chi[GDFT_PG_ABEL][GDFT_PG_ABEL]);

/* symmetry adapted functions per irrep from shells (atom, l, contractions) on atoms at std (natm, 3), the standard
 * frame; spherical functions unless cart */
int gdft_pg_adapt(const gdft_pg *pg, int natm, const int *z, const double *std, double tol, int nsh, const int *sh_atom,
    const int *sh_l, const int *sh_nctr, int cart, int cnt[GDFT_PG_ABEL]);

/* rotational constants in GHz, ascending moments of inertia, for the most abundant isotopes; 0 for a vanishing moment */
int gdft_pg_rotc(int natm, const int *z, const double *xyz, const gdft_blas *bl, double *ghz);

/* symbol of atomic number z up to xenon, "" outside the table */
const char *gdft_pg_symbol(int z);

/* mass of the most abundant isotope in daltons, 0 for an unknown element */
double gdft_pg_mass(int z);

typedef struct {
    int natm, nabel;
    int64_t nu, nx_u;
    int *u_map, *rep_atm, *atm_orbit, *atm_g, *perm;
    double *r_mat;
} gdft_pg_orb;

/* build atom orbits and Cartesian rotation matrices for the Abelian subgroup; falls back to C1 on mismatch */
int gdft_pg_orbits(int natm, const int *z, const double *xyz, const gdft_blas *bl, double tol, gdft_pg_orb *orb);
void gdft_pg_orbits_free(gdft_pg_orb *orb);

#ifdef __cplusplus
}
#endif
