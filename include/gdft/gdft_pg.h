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
#define GDFT_PG_THERMO_TOL 2e-3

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
/* Release atom-orbit index buffers owned by point-group orbit structure `orb`. */
void gdft_pg_orbits_free(gdft_pg_orb *orb);


/* Abelian point-group Symmetry-Adapted Atomic Orbital (SOAO) descriptor. */
typedef struct gdft_soao {
    int nirr;                         /* number of Abelian irreps (1, 2, 4, or 8) */
    int64_t nao;                      /* number of atomic orbitals */
    int64_t blk_off[GDFT_PG_ABEL + 1];/* column offset of each irrep block in U_so */
    int64_t blk_n[GDFT_PG_ABEL];      /* number of SOAOs in each irrep block */
    int64_t mo_off[GDFT_PG_ABEL + 1]; /* orthogonalized MO offset per irrep block */
    int64_t mo_n[GDFT_PG_ABEL];       /* orthogonalized MOs kept per irrep block */
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL]; /* character table */
    double *U_so;                     /* (nao, nao) orthogonal AO->SOAO matrix, column-blocked by irrep */
    int64_t *ao_perm;                 /* (nirr, nao) AO permutation under Abelian op g */
    signed char *ao_sign;             /* (nirr, nao) AO parity (+1/-1) under Abelian op g */
    int *atm_orbit;                   /* (natm,) orbit index per atom */
    int *rep_atm;                     /* (nu,) representative atom index per orbit */
    int *orb_mult;                    /* (nu,) multiplicity of each atom orbit */
    int natm, nu;
} gdft_soao;

/* Build the symmetry-adapted orthogonal AO transformation `so` from geometry, basis, and overlap `S_d`; returns 0 on success. */
int gdft_pg_soao_build(int natm, const int *z, const double *xyz, int nsh, const int *bas,
    const int64_t *ao_offs, int64_t nao, int cart, const double *S_d, const gdft_blas *bl,
    double tol, gdft_soao *so);
/* Release transformation matrices and irrep metadata owned by `so`. */
void gdft_pg_soao_free(gdft_soao *so);
/* Symmetrize an AO matrix `in` under the point-group operators in `so`, writing the result to `out`. */
void gdft_pg_sym_mat(const gdft_soao *so, const double *in, double *out);
/* Assign dominant Abelian irrep index and projection weight fraction per MO column via S-metric projection. */
int gdft_pg_label_mo(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, int *best_out, double *frac_out);
/* Project each MO column onto its target Abelian irrep SOAO subspace and S-normalize. */
int gdft_pg_symmetrize_mo(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, const int *irrep_idx, double *mo_out);
/* Symmetrize an orbital space into symmetry-adapted Abelian irreps and match original ordering. */
int gdft_pg_symmetrize_space(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, int check_orth, double tol, int proj_soao,
    double *mo_out, int64_t *nmo_out);


/* Direct-Product Decomposition (DPD) Abelian XOR symmetry block engine (Stanton et al. 1991). */
typedef struct {
    int nirr;               /* Abelian group order in {1, 2, 4, 8} */
    int64_t nmo;            /* Total MOs */
    int64_t nocc;           /* Occupied MOs */
    int64_t nvirt;          /* Virtual MOs */
    int *mo_irrep;          /* (nmo,) irrep label in [0, nirr) */
    int64_t *mo_loc;        /* (nmo,) local index within its irrep */
    int64_t occ_n[8];       /* Occupied count per irrep */
    int64_t vir_n[8];       /* Virtual count per irrep */
    int64_t occ_off[9];     /* Prefix sum of occ_n */
    int64_t vir_off[9];     /* Prefix sum of vir_n */
    int64_t ov_cnt[8];      /* Number of (i, a) pairs with Gamma_i ^ Gamma_a == G */
    int64_t oo_cnt[8];      /* Number of (i, j) pairs with Gamma_i ^ Gamma_j == G */
    int64_t vv_cnt[8];      /* Number of (a, b) pairs with Gamma_a ^ Gamma_b == G */
} gdft_dpd_table;

/* Initialize a direct-product decomposition table `dpd` for `nirr` irreps and `nmo` orbitals (`nocc` occupied); returns 0 on success. */
int gdft_dpd_init(gdft_dpd_table *dpd, int nirr, int64_t nmo, int64_t nocc, const int *mo_irrep);
/* Release index tables owned by direct-product decomposition descriptor `dpd`. */
void gdft_dpd_free(gdft_dpd_table *dpd);
/* Populate per-orbital irrep labels `mo_irrep_out` from SOAO block offsets `mo_off` and counts `mo_n`; returns 0 on success. */
int gdft_dpd_irrep_from_soao(int nirr, const int64_t *mo_off, const int64_t *mo_n, int64_t nmo, int *mo_irrep_out);
/* Extract symmetry block `target_g` of 3-index DF tensor `B_full` into `B_blk_out` with dimensions `nrows_out` and `ncols_out`; returns 0 on success. */
int gdft_dpd_block_3c(const gdft_dpd_table *dpd, int64_t naux, const int *aux_irrep, const double *B_full,
    int target_g, double *B_blk_out, int64_t *nrows_out, int64_t *ncols_out);
/* Contract symmetry-blocked occupied-virtual tensors `A_ov` and `B_ov` into `C_out` using `dpd` and `blas`; returns 0 on success. */
int gdft_dpd_contract_ov(const gdft_dpd_table *dpd, const void *blas, const double *A_ov, const double *B_ov,
    double *C_out);

#ifdef __cplusplus
}
#endif
