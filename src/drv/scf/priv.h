#pragma once
#include "../priv.h"
#include "gdft_arena.h"

enum { SCF_DIIS_MAX = 8 };
#define SCF_LBFGS_M 6

typedef struct {
    double *s[SCF_LBFGS_M];
    double *y[SCF_LBFGS_M];
    double *g_prev;
    double *s_prev;
    double rho[SCF_LBFGS_M];
    double gp_prev;
    int prev_clipped;
    int cnt;
    int head;
    int has_prev;
    int64_t nov;
    double tr_rad;
} scf_lbfgs_t;

int scf_diis_d(int cnt, int64_t nf, int64_t ne, double *const *fs, double *const *es, double *F_out,
    int allow_cap);
void scf_adiis_d(int cnt, int64_t nf, double *const *fs, double *const *ds, double *F_out);
void scf_ediis_d(int cnt, int64_t nf, double *const *fs, double *const *ds, const double *es, double *F_out);
int scf_skew_exp_d(gdft_blas bl, int64_t n, const double *K, double *R);
void scf_lbfgs_free(scf_lbfgs_t *lb);
void scf_lbfgs_reset(scf_lbfgs_t *lb);
void scf_lbfgs_transport(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nv, const double *Foo,
    const double *Fvv, double *tmp);
int gdft_sap_guess(const gdft_mol *m, const gdft_job *job, const double *T_d, const double *X_d,
    int64_t nmo, double *D_d);
void scf_trah_step_d(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, double *p_out);
void scf_lbfgs_step_d(scf_lbfgs_t *lb, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, double *p_out);
void scf_lbfgs_transport_mat(gdft_blas bl, int64_t no, int64_t nv, const double *Foo, const double *Fvv, double *M, double *tmp);

typedef void (*scf_trah_sigma_fn)(void *ctx, const double *v, double *hv);
void scf_trah_step_exact_d(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, scf_trah_sigma_fn sigma_fn, void *sigma_ctx,
    double *p_out);
int scf_diis_err_bcsr(const gdft_blas *bl, int64_t n, const double *F, const double *D, const double *S,
    double tau_blk, double *E_out, int nthreads);
