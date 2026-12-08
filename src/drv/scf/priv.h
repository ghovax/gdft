#pragma once
#include "../priv.h"
#include "gdft_arena.h"

enum { SCF_DIIS_MAX = 12 };

typedef struct {
    int cap;
    int cnt;
    int64_t nf;
    int64_t ne;
    double *f[SCF_DIIS_MAX];
    double *e[SCF_DIIS_MAX];
    double *d[SCF_DIIS_MAX];
    double etot[SCF_DIIS_MAX];
    double gram[SCF_DIIS_MAX][SCF_DIIS_MAX];
    double dfmat[SCF_DIIS_MAX][SCF_DIIS_MAX];
} scf_diis_t;

void scf_diis_init(scf_diis_t *st, int cap, int64_t nf, int64_t ne, double *slab);
void scf_diis_reset(scf_diis_t *st);
void scf_diis_trim(scf_diis_t *st, int keep);
void scf_diis_push(scf_diis_t *st, const double *F, const double *E, const double *D, double etot);
int scf_diis_pulay(const scf_diis_t *st, double *F_out);
void scf_diis_adiis(const scf_diis_t *st, double *F_out);
int scf_diis_extrap(const scf_diis_t *st, int diis_mode, double max_err, int e_up, double *F_out);
