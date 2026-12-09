#ifndef GDFT_DRV_CC_PRIV_H
#define GDFT_DRV_CC_PRIV_H

#include "../priv.h"
#include "../mp2/priv.h"
#include "../../../include/gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_corr.h"
#include "../../../include/gdft/gdft_corr_qed.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_posthf.h"
#include "../../../include/gdft/gdft_scratch.h"

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
#define CC_VEC_REDUCE _Pragma("clang loop vectorize(enable)")
#else
#define CC_VEC_REDUCE
#endif

enum { CC_MAXIT = 150, CC_DIIS = 8, CC_DIIS_CAP = 32 };
#define CC_TOL 1e-7

typedef struct {
    double tcut_pno;
    double tcut_pairs;
    double tcut_tno;
    double tcut_do;
} gdft_dlpno_opts;

typedef struct {
    int64_t n_pairs_total;
    int64_t n_pairs_strong;
    int64_t n_pairs_weak;
    double avg_pno;
    double e_mp2_weak;
    double e_pno_corr;
    double e_ccsd_pno;
    double e_t0;
} gdft_dlpno_stats;

void cc_diis(int cnt, int64_t n, double *const *restrict xs, double *const *restrict es, double *restrict out);
int cc_eri_build_packed(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *eri_pk);
int cc_eri_ao2mo_sym(const gdft_blas *bl, int64_t n, int64_t m, const double *eri_pk, const double *cmo,
    double *mo_pk, int nth);
int cc_eri_ao2mo_cross(const gdft_blas *bl, int64_t n, int64_t ma, int64_t mb, const double *eri_pk,
    const double *ca, const double *cb, double *mo_ab, int nth);
int cc_rhf_solve(const gdft_blas *bl, const gdft_job *job, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv,
    const double *ex_oooo, const double *ex_ooov, const double *ex_ovov,
    const double *ex_oovv, const double *ex_vvov, const double *ex_vvvv,
    const double *eps_o, const double *eps_v, int kind, int maxit, int diis_max, double tol,
    double *e_corr, double **out_t1, double **out_t2);
int cc_uhf_df_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr);
int cc_uhf_exact_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    int maxit, double tol, double *e_corr);
int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    double tol, double *e_corr, double **out_t1, double **out_t2, double **out_eri);
int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, const double *eri, double *grad);
int gdft_cc_dlpno_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples,
    const gdft_dlpno_opts *opts, double *e_corr, gdft_dlpno_stats *stats);

#endif
