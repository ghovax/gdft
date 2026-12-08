#pragma once
/* Basis sets in Gaussian's general basis input format (.gbs files and Gen sections). Coefficients come out as the
 * integral tables take them, for radially normalized primitives of a contraction of unit norm. */
#include "../gdft_drv.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { GDFT_GBS_MAXCTR = 128,
    GDFT_GBS_MAXPRIM = 64 };

/* one block: its centers, followed by shells or by the name of a basis set */
typedef struct {
    int nctr, ctr[GDFT_GBS_MAXCTR]; /* atomic numbers, or atom numbers negated */
    char set[64]; /* empty when the block lists shells */
    int nshell;
    gdft_sh *shs; /* S and P of an SP shell one after the other; free with gdft_gbs_free */
} gdft_gbs_block;

/* Reads the block at *cur and moves past it. Returns 1 for a block, 0 at a blank line or the end of the text, which
 * close a section, and -1 with a message in err. Lines of "!" comments and leading "****" are skipped. */
int gdft_gbs_next(const char **cur, gdft_gbs_block *blk, char *err, size_t cap);
/* Release all shell and exponent buffers owned by a parsed Gaussian basis block `blk`. */
void gdft_gbs_free(gdft_gbs_block *blk);

enum { GDFT_GBS_MAXTERM = 128,
    GDFT_GBS_MAXECPL = 6 };

/* one effective core potential block: its centers and the potential in Gaussian's input form */
typedef struct {
    int nctr, ctr[GDFT_GBS_MAXCTR]; /* as in gdft_gbs_block */
    gdft_ecp ecp; /* free with gdft_gbs_efree */
} gdft_gbs_eblock;

/* Reads the potential block at *cur and moves past it; returns as gdft_gbs_next does. */
int gdft_gbs_enext(const char **cur, gdft_gbs_eblock *blk, char *err, size_t cap);
/* Release all shell and ECP buffers owned by a parsed Gaussian ECP block `blk`. */
void gdft_gbs_efree(gdft_gbs_eblock *blk);

/* Stoychev-Auer-Neese (JCTC 13, 554, 2017) AutoAux even-tempered auxiliary basis generator. */
int gdft_autoaux_build(const gdft_elem *orb, gdft_elem *aux);
/* Release an automatically generated AutoAux element basis descriptor `aux`. */
void gdft_autoaux_free(gdft_elem *aux);

#ifdef __cplusplus
}
#endif
