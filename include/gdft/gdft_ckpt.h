/* Checkpoint of a molecular calculation: wave function, basis and optimizer state in gdft's own versioned binary
 * format, and the Gaussian formatted checkpoint (.fchk) written from it. Matrices are float32; geometry stays in the
 * double of the job interface, shell exponents and coefficients in the double of the libcint environment. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { GDFT_CK_VERSION = 1,
    GDFT_CK_NAME = 32,
    GDFT_CK_TITLE = 256 };

typedef enum {
    GDFT_CK_OK = 0,
    GDFT_CK_EOPEN, /* cannot open */
    GDFT_CK_EMAGIC, /* not a gdft checkpoint */
    GDFT_CK_EVERSION, /* written by another format version or byte order */
    GDFT_CK_ECORRUPT, /* truncated, altered or inconsistent */
    GDFT_CK_EWRITE,
    GDFT_CK_ENOMEM
} gdft_ckerr;

/* optimizer state "about to start step nstep + 1"; empty while nq is zero */
typedef struct {
    int32_t nstep, converged, nq, internals, update, clamped, icsize;
    double trust, pred, fmax;
    double e_last;
    double *hess; /* (nq, nq) */
    double *q_prev, *g_prev; /* nq */
    void *ic; /* nq internal coordinates of icsize bytes, when internals */
    double *at; /* (natm, 3) geometry of the next step, bohr */
} gdft_ckopt;

/* Zero-initialize; every pointer is owned and released by gdft_ckpt_free. */
typedef struct {
    int32_t natm, charge, mult;
    char basis[GDFT_CK_NAME]; /* library basis name */
    char label[GDFT_CK_NAME]; /* basis as the input spelled it */
    char method[GDFT_CK_NAME]; /* such as RB3LYP */
    char jobtype[GDFT_CK_NAME];
    char title[GDFT_CK_TITLE];
    int32_t *z;
    int32_t *ncore; /* per atom, core electrons replaced by a potential; null when none */
    double *xyz; /* (natm, 3) bohr */
    int32_t *cartd; /* one set flag when d shells are Cartesian; else null */
    double energy;
    int32_t nao, nmo;
    double *mo; /* (nao, nmo), orbitals as columns */
    double *eps; /* nmo */
    double *dens; /* (nao, nao) total density */
    /* the next three are present only for an unrestricted wave function, whose mo and eps above are the alpha ones */
    double *mo_b; /* (nao, nmo) */
    double *eps_b; /* nmo */
    double *spin_dens; /* (nao, nao) alpha less beta density */
    double *grad; /* (natm, 3) or null */
    int32_t nshell, nprim;
    int32_t *sh_atom, *sh_l, *sh_nprim;
    double *expn, *coeffs; /* nprim, coefficients of radially normalized primitives */
    gdft_ckopt opt;
} gdft_ckpt;

/* Releases a checkpoint and any buffers it owns. */
void gdft_ckpt_free(gdft_ckpt *ck);
/* Releases a checkpoint option block. */
void gdft_ckopt_free(gdft_ckopt *opt);
/* Writes a temporary file next to path and renames it over path, so a killed process leaves the old file or the new
 * one. The data is not forced to disk. */
int gdft_ckpt_save(const gdft_ckpt *ck, const char *path);
/* ck must be zeroed or previously loaded; it is left empty on failure. */
int gdft_ckpt_load(gdft_ckpt *ck, const char *path);
/* Return a human-readable error message string for a checkpoint status `code`. */
const char *gdft_ckpt_strerror(int code);
/* Gaussian formatted checkpoint; needs the wave function and shells. */
/* radial normalization of one primitive of angular momentum l, the factor stored coefficients carry */
double gdft_prim_norm(int l, double expn);
/* Serialize checkpoint `ck` to a Gaussian formatted checkpoint (`.fchk`) file at `path`; returns 0 on success. */
int gdft_fchk_save(const gdft_ckpt *ck, const char *path);

#ifdef __cplusplus
}
#endif
