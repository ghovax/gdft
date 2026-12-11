/* Shared state of the molecular drivers. */
#pragma once
#include "../../include/gdft.h"
#include "../../include/gdft/gdft_common.h"
#include "../../include/gdft/gdft_trc.h"
#include "../integrals/df_pk.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* libcint table layout (cint.h), which the library does not include */
#ifndef ATM_SLOTS
enum { ATM_SLOTS = 6,
    BAS_SLOTS = 8,
    PTR_ENV_START = 20 };
enum { CHARGE_OF = 0,
    PTR_COORD = 1 };
enum { ATOM_OF = 0,
    ANG_OF = 1,
    NPRIM_OF = 2,
    NCTR_OF = 3,
    PTR_EXP = 5,
    PTR_COEFF = 6 };
#endif

#define BOHR_ANG (1.0 / GDFT_BOHR_ANG)

typedef struct {
    int natm, nbas, nao, nelec, nocc; /* nocc: occupied orbitals of the first spin */
    int nspin, nel[2]; /* orbital sets, 1 when restricted, and the occupied orbitals of each */
    int *atm, *bas, *z;
    double *env, *xyz_d;
    double *xyz_f;
    int env_len;
    int64_t *ao_offs, *ao_sh, *sh_atm;
    /* gdft_xcbas storage */
    double *ctrs, *expn, *coeffs, *min_exp;
    int *zval;  /* nuclear charges less the core electrons of the potentials; 0 for ghosts */
    int *sym_z; /* symmetry species key (+z for real atoms, -z for ghost atoms) */
    const gdft_ecp **ecp; /* per atom, null for all electrons */
    int necp; /* atoms with a potential */
    int64_t *atoms, *lmom, *prim0, *nprim, *c0, *nctr, *fn0, *nfn;
    gdft_xcbas xc_basis;
} gdft_mol;

typedef struct {
    int64_t npt, nblk;
    double *pts, *wts, *cache;
    int64_t *blks, *act, *fns, *starts, *offs;
    gdft_xcgrid xc_grid;
} gdft_grid;

/* fitting data the gradient needs after the SCF */
typedef struct {
    gdft_df_store *store;
    int pack;
    gdft_metfac mf;
    double *env;
    int *bas;
    int64_t *offs, naux, nfit, nsh;
    void *store_rc;
} gdft_dfit;

/* converged wave function and the integral data later stages reuse: C (nspin, n, nmo), eps (nspin, nmo), the total
 * density D (n, n) and the densities Ds (nspin, n, n) of the orbital sets */
typedef struct {
    int64_t n, nmo;
    double *C, *eps, *D, *schwarz;
    double *C_f, *D_f, *C_occ;
    gdft_df_store *dfb;
    double *Ds;
    double *Ds_f;
    void *ref; /* backend state, when the job carries one */
    struct gdft_solv *solv; /* continuum of the job, null in the gas phase */
    gdft_tbls tbls;
    gdft_dfit df, df_lr, df_ri;
    gdft_grid *cosx_grid;
    void *cosx; /* cached gdft_cosx* from SCF, freed in gdft_wfn_free */
} gdft_wfn;

static inline double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross3(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static inline double gdft_enuc(int natm, const int *zval, const double *xyz) {
    double enuc = 0.0;
    for (int a = 0; a < natm; a++)
        for (int b = a + 1; b < natm; b++) {
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            enuc += (double)(zval[a] * zval[b]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    return enuc;
}

static inline void gdft_bfgs_step(int dof, int first, double *x, double *xp, const double *g, double *gp,
    double *hinv, double max_step) {
    double *s = malloc((size_t)dof * sizeof(double));
    double *y = malloc((size_t)dof * sizeof(double));
    if (!s || !y) {
        free(s), free(y);
        return;
    }
    if (!first) {
        double sy = 0.0, yhy = 0.0;
        for (int i = 0; i < dof; i++)
            s[i] = x[i] - xp[i], y[i] = g[i] - gp[i], sy += s[i] * y[i];
        if (sy > 1e-10) {
            for (int i = 0; i < dof; i++) {
                double hy = 0.0;
                for (int j = 0; j < dof; j++)
                    hy += hinv[i * dof + j] * y[j];
                yhy += y[i] * hy;
            }
            const double f1 = (sy + yhy) / (sy * sy);
            for (int i = 0; i < dof; i++) {
                double hi = 0.0;
                for (int j = 0; j < dof; j++)
                    hi += hinv[i * dof + j] * y[j];
                for (int j = 0; j < dof; j++) {
                    double hj = 0.0;
                    for (int k = 0; k < dof; k++)
                        hj += hinv[j * dof + k] * y[k];
                    hinv[i * dof + j] += f1 * s[i] * s[j] - (hi * s[j] + s[i] * hj) / sy;
                }
            }
        }
    }
    memcpy(xp, x, (size_t)dof * sizeof(double));
    memcpy(gp, g, (size_t)dof * sizeof(double));
    double slen = 0.0;
    for (int i = 0; i < dof; i++) {
        double d = 0.0;
        for (int j = 0; j < dof; j++)
            d -= hinv[i * dof + j] * g[j];
        s[i] = d;
        slen += d * d;
    }
    slen = sqrt(slen);
    const double sc = slen > max_step ? (max_step / slen) : 1.0;
    for (int i = 0; i < dof; i++)
        x[i] += sc * s[i];
    free(s), free(y);
}

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline void lap_stage(double *ms, int stage, double *mark) {
    double now = now_sec();
    GDFT_INTERVAL("drv", gdft_stage_name(stage), *mark, now);
    ms[stage] += (now - *mark) * 1e3;
    *mark = now;
}

int gdft_mol_init(gdft_mol *m, const gdft_job *job);
void gdft_mol_free(gdft_mol *m);
void gdft_grid_init(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads);
void gdft_grid_init_lvl(gdft_grid *g, const gdft_mol *m, int lvl, int cache_ord, int nthreads);
/* An explicit Int=/Grid= level wins; 0 (unset) keeps the default fine grid. */
static inline void gdft_grid_init_job(gdft_grid *g, const gdft_mol *m, const gdft_job *job, int cache_ord,
    int nthreads) {
    if (job->grid_lvl > 0)
        gdft_grid_init_lvl(g, m, job->grid_lvl, cache_ord, nthreads);
    else if (job->func && job->func->level >= 2)
        gdft_grid_init_lvl(g, m, 4, cache_ord, nthreads);
    else
        gdft_grid_init(g, m, cache_ord, nthreads);
}
/* smaller quadrature (35 radial, 110 angular) for the iterations far from convergence */
void gdft_grid_cinit(gdft_grid *g, const gdft_mol *m, int cache_ord, int nthreads);
void gdft_grid_cosx_init(gdft_grid *g, const gdft_mol *m, int nthreads);
void gdft_grid_free(gdft_grid *g);
/* add the potentials of the atoms of m to the core Hamiltonian mat (nao, nao), and their derivative contracted with
 * the total density to grad (natm, 3); 0, or -1 when out of memory */
int gdft_ecp_add(const gdft_mol *m, const gdft_blas *bl, int nthreads, double *mat, double screen);
int gdft_ecp_force(const gdft_mol *m, const gdft_blas *bl, const double *dens, int nthreads, double *grad);
int gdft_ecp_hess(const gdft_mol *m, const gdft_blas *bl, const double *dens, int nthreads, double *hess, double *core_derivs);
int gdft_sad_guess(const gdft_mol *m, const gdft_job *job, double *D_d);
typedef enum gdft_dfit_mode {
    GDFT_DFIT_AUTO = 0,
    GDFT_DFIT_PACK,
    GDFT_DFIT_LAZY_RI
} gdft_dfit_mode;

typedef struct gdft_dfit_opts {
    double omega;
    gdft_dfit_mode mode;
    const gdft_elem *aux;
    int naux;
} gdft_dfit_opts;

gdft_df_store *gdft_dfit_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const gdft_dfit_opts *opts);

int64_t gdft_df_make_store(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t opt3, int64_t w3,
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol, int *atm,
    int64_t natm, int *bas, int64_t nbas, double *env, gdft_df_store_kind req_kind, int pack_dense,
    gdft_metfac *mf, gdft_df_store *out, int64_t nthreads);
int64_t gdft_df_make_lazy_store(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t w3,
    void (*opt_new)(void **, int *, int, int *, int, double *), void (*opt_del)(void **),
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol,
    int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t env_len,
    gdft_metfac *mf, gdft_df_store *out, int64_t nthreads);
int gdft_df_grad_store(const void *blas, int64_t fn3, int64_t opt3, int64_t w3, int64_t fn2, int64_t w2,
    const gdft_df_store *store, const gdft_metfac *mf, int64_t pack, const int64_t *offs, int64_t norb,
    const double *schwarz, const double *dens, const double *const *occ, const int64_t *no, int64_t nset,
    double hyb_x, double tol, int *atm, int64_t natm, int *bas, int64_t nbas, double *env, double *grad,
    int64_t nthreads);
void gdft_df_coul_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, int64_t pack, const double *dens, int64_t cnt, double *coeffs_out, double *coul, int64_t nthreads);
int gdft_df_tk_store(const gdft_blas *restrict blas, const gdft_df_store *store, int64_t nfit, int64_t n,
    const double *left, int64_t k, const double *right, int64_t cnt, int64_t blk, double *out, int64_t nthreads);
int gdft_df_gwts_store(const gdft_blas *restrict blas, const gdft_df_store *store, const gdft_metfac *restrict mf,
    int64_t n, const double *dens, const double *const *occ, const int64_t *restrict no, int64_t nset,
    double hyb_x, double *coeff, double *wts, double *metric, int64_t nthreads);
int gdft_df_ex_f_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const gdft_df_store *store,
    const double *c, int64_t chunk, int nthreads, double *ex);
int gdft_df_ex_pair_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o0, int64_t o1,
    const gdft_df_store *store, const double *c0, const double *c1, int64_t chunk, int nthreads,
    double *ex0, double *ex1);
int gdft_df_occ_rik_d_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const gdft_df_store *store,
    const double *c, const double *ovlp, double occ_scale, int64_t chunk, int nthreads, double *ex);
int gdft_exg_dfjw_store(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
    const gdft_df_store *facs, const double *inv_root, const double *dens, const double *diff,
    const double *sym_trans, double *three_ctr, double *metric);
int gdft_exg_dfk_store(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v,
    int nthreads, double xfrac, const gdft_df_store *facs, const double *inv_root, const double *occ,
    const double *virt, const double *diff, const double *exc, const double *deexc, int has_deexc,
    double *three_ctr, double *metric);
int gdft_exg_sfdf_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt,
    int nthreads, double xfrac, const gdft_df_store *store, const double *alpha_occ, const double *beta_virt,
    const double *alpha_e, const double *beta_e, double *out_e, double *out_amps);
int gdft_dfit_grad_lr(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *const *occ, const int64_t *no, int nset, double hyb_lr, double *grad);
int gdft_dfit_grad(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int nset, double *grad);
/* <S**2> of the determinant of ca and cb (n, nmo) with na >= nb occupied orbitals under the overlap ovlp (n, n),
 * before and after annihilation of the next higher spin; 0 or -1 */
int gdft_spin_sqr(const gdft_blas *bl, const double *ovlp, int64_t n, int64_t nmo, const double *ca, const double *cb,
    int64_t na, int64_t nb, double *s2, double *s2a);
void gdft_dfit_free(gdft_dfit *d);
/* polarizable continuum of job->eps: the surface response of a total density, its Fock matrix (n, n) overwritten, its
 * energy and, after that, the gradient (natm, 3) added to grad */
struct gdft_solv *gdft_solv_open(const gdft_job *job, const gdft_mol *m);
int gdft_solv_fock(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *fock, double *energy);
int gdft_solv_resp(struct gdft_solv *s, const gdft_mol *m, int64_t cnt, const double *dens, double *pot, int noneq);
int gdft_cphf_polar(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, double *polar);
int gdft_solv_grad(struct gdft_solv *s, const gdft_mol *m, const double *dens, double *grad);
int gdft_solv_hess(const gdft_job *job, const gdft_mol *m, const double *dens, int ns, double *hess, double *fock);
int gdft_solv_grad_resp(struct gdft_solv *s, const gdft_mol *m, const double *d0, const double *diff, const double *sym, int triplet, double *grad);
void gdft_solv_close(struct gdft_solv *s);
double gdft_smd_radius(int z, double alpha);
int gdft_smd_cds(const gdft_job *job, const gdft_mol *m, double *energy, double *grad);
int gdft_smd_cds_hess(const gdft_job *job, const gdft_mol *m, double *hess);

/* Return 1 when molecular point-group symmetry is enabled and unbroken by external charges or e-fields.
 * Ghost atoms are handled natively via sym_z (+Z real vs -Z ghost), preserving subgroup symmetry. */
static inline int gdft_job_sym_ok(const gdft_job *job, int natm) {
    if (!job || job->nosymm || natm <= 1 || job->nchg > 0)
        return 0;
    if (job->efield[0] != 0.0 || job->efield[1] != 0.0 || job->efield[2] != 0.0)
        return 0;
    return 1;
}

static inline void gdft_job_sym_z(const gdft_job *job, int natm, int *out_z) {
    for (int a = 0; a < natm; a++) {
        const int z = job && job->z ? job->z[a] : 0;
        const int is_ghost = job && job->ghost && job->ghost[a] != 0;
        out_z[a] = is_ghost ? (z > 0 ? -z : -1) : z;
    }
}

int gdft_scf_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_scf_state *state,
    int allow_cosx, gdft_res *res, double *mark);
void gdft_wfn_free(gdft_wfn *w, const gdft_job *job);
/* derivatives of the one-electron energy of a density and of the overlap weighted by wdens, added into grad
 * (natm, 3) */
int gdft_grad_1e(const gdft_job *job, const gdft_mol *m, const double *dens, const double *wdens, int nthreads,
    double *grad);
int gdft_grad_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_res *res,
    double *mark);
/* checkpoint contents from a converged or interrupted SCF, its gradient, and the save after them */
int gdft_ck_fill(gdft_ckpt *ck, const gdft_job *job, const gdft_mol *m, const gdft_wfn *w, double energy);
int gdft_ck_grad(gdft_ckpt *ck, const double *grad);
void gdft_ck_write(const gdft_job *job, gdft_res *res);
/* irrep labels (cnt, 8) of the transition densities with amplitudes (cnt, o v) */
/* AO integrals of an operator with comp components in float32; env is the libcint environment */
double *gdft_vec_ints(int64_t fn, const gdft_mol *m, double *env, int comp, int nthreads);
int gdft_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_prop *p);
int gdft_stab_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int opt, gdft_res *res, double *mark);
int gdft_nddo_run(const gdft_job *job, gdft_work work, gdft_scf_state *state, gdft_res *res);
int gdft_disp_d3(const gdft_job *job, const gdft_mol *m, double *energy, double *grad);
int gdft_disp_d3_hess(const gdft_job *job, const gdft_mol *m, double *hess);

int gdft_df_bpq(const gdft_blas *bl, const gdft_job *job, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t m,
    const gdft_df_store *store, const double *C, double *bpq);
int gdft_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_corr);
int gdft_df_grad_2e_raw(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *wts_fit,
    const double *m_fit, double scale_m, double *grad);
int gdft_posthf_grad_rdm(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core, int64_t oo,
    int64_t vv, const double *p_oo, const double *p_vv, const double *p_ov, const double *gamma_mo, double *grad);
int gdft_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double wt, double *grad);
int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr);
int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr);
int gdft_posthf_cc_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr,
    double *grad);
int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res);
int gdft_nmr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec);
int gdft_epr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec);
int gdft_vcd_roa_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_freq *freq, gdft_spec *spec);
int gdft_nbo_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec);
int gdft_pop_ext_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec);
int gdft_diel_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_spec *spec);
int gdft_boys_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec);
int gdft_cas_run_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int mrci, double *e_tot, double *e_corr,
    double *grad);
/* irreps of the first cnt orbitals of c (nao, nmo) into prop */
int gdft_sym_orbs(const gdft_mol *m, const gdft_blas *bl, const double *c, int64_t nmo, int64_t cnt, int nthreads,
    gdft_prop *prop);
int gdft_sym_lbls(const gdft_mol *m, const gdft_blas *bl, const double *occ, const double *virt, int64_t o, int64_t v,
    int64_t cnt, const double *amps, int nthreads, char (*labels)[8]);
typedef struct {
    int64_t nx, n, nmo;
    int ns;
    double *u_mo;
    double *eps_d;
    double *fock_d;
    double *ovlp_d;
    int64_t *fn_atm;
} gdft_cphf_nuc;

void gdft_cphf_nuc_free(gdft_cphf_nuc *nuc);
int gdft_hess_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out);
int gdft_hess_run_nuc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out,
    gdft_cphf_nuc *nuc_out);
int gdft_cphf_zvec_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nrhs, const double *rhs, double *sol);
int gdft_mp2_hess(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, double wt, double *hess, double *dipd);
int gdft_mp2_hess_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, double wt, double *hess, double *dipd, double *grad);
int gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
    gdft_res *res);

typedef struct {
    int64_t n, npair;
    int has_high_l;
    double *qmat;
    void *pairs;
} gdft_cosx;

double gdft_cosx_pair_tol(const gdft_job *job);
int gdft_sosc_accept(int sosc, int last_sosc, double e_tot, double base, int fails);
int gdft_cosx_init(gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *atm, int natm, const int *bas, int nbas, const double *env,
    const int64_t *ao_offs, const double *schwarz, const double *S_d, int nthreads, double pair_tol);
void gdft_cosx_free(gdft_cosx *cx);
void gdft_pin_threads(int nthreads);
int gdft_cosx_ex(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcgrid *grid,
    const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const double *D_f, int nthreads, double *ex);
int gdft_cosx_ex_omega(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcgrid *grid,
    const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const double *D_f, double omega, int nthreads, double *ex);
int gdft_cosx_tk_batch(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci,
    const gdft_xcgrid *restrict grid, const int *restrict atm, int natm, const int *restrict bas, int nbas,
    const double *env, int env_len, const double *P_batch, int64_t cnt, int sym, int nthreads, double *K_batch);
/* Analytic RIJCOSX nuclear gradient (dQ/dR, dG/dR, dX/dR, dW/dR) and Hessian skeleton. */
int gdft_cosx_grad(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const int64_t *ao_atm, const int64_t *grid_own, const double *rad_wts, const double *inv_dist, const double *adj,
    const double *S_d, const double *D_s, int nspin, double hyb_x, int nthreads, double *grad_out);
int gdft_cosx_hess_skel(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const int64_t *ao_atm, const int64_t *grid_own, const double *rad_wts, const double *inv_dist, const double *adj,
    const double *S_d, const double *D_s, int nspin, double hyb_x, int nthreads, double *hess_out);

/* Mixed Cartesian orbital / spherical fitting libcint bridges (src/drv/mixed.c). */
typedef int gdft_intg_fn(double *out, int *dims, int *shls, int *atm, int natm, int *bas, int nbas, double *env,
    void *opt, double *cache);
gdft_intg_fn gdft_eri2c_mixed, gdft_eri3c_mixed, gdft_iperi2c_mixed, gdft_iperi3c_mixed;
gdft_intg_fn gdft_eri3c_ipip_mixed, gdft_eri3c_ipvip_mixed, gdft_eri2c_ipip_mixed, gdft_eri2c_ipvip_mixed;
