/* Persistent compiled Fock and effective-potential operator (J, K, K_lr, V_xc). */
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_parallel.h"
#include "gdft/gdft_shells.h"
#include "gdft/gdft_xc.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern int gdft_xc_vpot_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid,
    const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin, int level, const double *dens,
    const double *const *occ_ptrs, const int64_t *restrict nocc, double dens_cut, int nthreads, double *vpot,
    double *tot);

extern int gdft_cosx_ex_tol(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcgrid *grid,
    const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len, const double *D_f,
    double omega, double screen_tol, int nthreads, double *ex);

typedef int (*fock_cint_eri_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static const double _FOCK_SYM_TOL = 1e-13;
static const double _FOCK_CHOL_PIV_TOL = 1e-14;
static const double _FOCK_CHOL_NEG_TOL = 1e-11;
static const double _FOCK_CHOL_RES_TOL = 1e-10;
static const double _FOCK_ERI_SCREEN = 1e-12;
static const int64_t _FOCK_DF_CHUNK = 32;
static const int _CINT_PTR_RANGE_OMEGA = 8;

struct gdft_fock_op {
    gdft_func_handle *func;
    int *ncore;
    gdft_job job;
    gdft_mol m;
    int mol_ready;
    double *schwarz;
    gdft_dfit df;
    gdft_df_store *dfb;
    gdft_dfit df_k;
    gdft_df_store *dfb_k;
    gdft_dfit df_lr;
    gdft_df_store *dfb_lr;
    gdft_grid *cosx_grid;
    gdft_cosx *cosx;
    gdft_grid grid;
    int grid_ready;
    int use_df;
    int use_cosx;
    int is_dft;
    int xc_level;
    double hyb_x;
    double hyb_lr;
    double omega;
};

static int fock_op_schwarz(const gdft_job *job, const gdft_mol *m, double *schwarz) {
    if (!job || !job->ci || !job->ci->eri || !m || !schwarz)
        return -1;
    const int nbas = m->nbas;
    const int64_t npairs = (int64_t)nbas * (nbas + 1) / 2;
    const gdft_mark am = gdft_arena_mark();
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    if (!sh0 || !sh1) {
        gdft_arena_free(am);
        return -1;
    }
    int64_t idx = 0;
    for (int i = 0; i < nbas; i++)
        for (int j = 0; j <= i; j++, idx++) {
            sh0[idx] = i;
            sh1[idx] = j;
        }
    const int64_t w2 = gdft_query_work(job->ci->eri, 4, (int *)m->atm, m->natm, (int *)m->bas, nbas, (double *)m->env);
    gdft_schwarz(job->ci->eri, 0, w2, schwarz, m->ao_offs, sh0, sh1, npairs, nbas, (int *)m->atm, m->natm,
        (int *)m->bas, nbas, (double *)m->env, job->nthreads);
    gdft_arena_free(am);
    return 0;
}

static int fock_op_is_sym(int64_t n, const double *dm, double *dmax_out) {
    double dmax = 0.0;
    for (int64_t i = 0; i < n * n; i++) {
        const double a = fabs(dm[i]);
        if (a > dmax)
            dmax = a;
    }
    if (dmax_out)
        *dmax_out = dmax;
    const double tol = _FOCK_SYM_TOL * (dmax > 1.0 ? dmax : 1.0);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            if (fabs(dm[i * n + j] - dm[j * n + i]) > tol)
                return 0;
    return 1;
}

/* Attempt exact pivoted Cholesky factorization D = L * L^T (row-major n x no).
 * Returns 1 if D is symmetric positive-semidefinite to tolerance, 0 otherwise. */
static int fock_op_chol_factor(const gdft_blas *bl, int64_t n, const double *dm, double *out, int64_t *no_out) {
    *no_out = 0;
    if (n <= 0)
        return 1;
    double dmax = 0.0;
    if (!fock_op_is_sym(n, dm, &dmax))
        return 0;
    if (dmax == 0.0)
        return 1;

    const double neg_tol = -_FOCK_CHOL_NEG_TOL * (dmax > 1.0 ? dmax : 1.0);
    const gdft_mark mark = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *lcol = gdft_take((size_t)(n * n) * sizeof(double));
    unsigned char *used = gdft_take_zeros((size_t)n * sizeof(unsigned char));
    int64_t *pivs = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *ord = gdft_take((size_t)n * sizeof(int64_t));
    if (!diag || !lcol || !used || !pivs || !ord) {
        gdft_arena_free(mark);
        return 0;
    }

    double diag_max = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double di = dm[i * n + i];
        if (di < neg_tol) {
            gdft_arena_free(mark);
            return 0;
        }
        diag[i] = di;
        if (di > diag_max)
            diag_max = di;
    }
    if (diag_max <= 0.0) {
        gdft_arena_free(mark);
        return 0;
    }

    const double piv_tol = _FOCK_CHOL_PIV_TOL * diag_max;
    int64_t no = 0;
    for (int64_t k = 0; k < n; k++) {
        int64_t piv = -1;
        double pval = piv_tol;
        for (int64_t i = 0; i < n; i++) {
            if (!used[i] && diag[i] > pval) {
                pval = diag[i];
                piv = i;
            }
        }
        if (piv < 0)
            break;
        used[piv] = 1;
        pivs[no] = piv;
        ord[no] = no;
        double *restrict lk = lcol + k * n;
        memcpy(lk, dm + piv * n, (size_t)n * sizeof(double));
        for (int64_t j = 0; j < k; j++) {
            const double *restrict lj = lcol + j * n;
            const double lpj = lj[piv];
            if (lpj != 0.0) {
#pragma omp simd
                for (int64_t i = 0; i < n; i++)
                    lk[i] -= lpj * lj[i];
            }
        }
        const double inv_s = 1.0 / sqrt(pval);
#pragma omp simd
        for (int64_t i = 0; i < n; i++)
            lk[i] *= inv_s;
        diag[piv] = 0.0;
        for (int64_t i = 0; i < n; i++) {
            if (!used[i]) {
                diag[i] -= lk[i] * lk[i];
                if (diag[i] < neg_tol) {
                    gdft_arena_free(mark);
                    return 0;
                }
            }
        }
        no++;
    }

    for (int64_t i = 1; i < no; i++) {
        const int64_t oi = ord[i], pi = pivs[oi];
        int64_t j = i - 1;
        while (j >= 0 && pivs[ord[j]] > pi) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = oi;
    }
    for (int64_t r = 0; r < n; r++) {
        double *restrict dst = out + r * no;
        for (int64_t k = 0; k < no; k++)
            dst[k] = lcol[ord[k] * n + r];
    }

    /* Verify reconstruction D == L * L^T to guard against indefinite matrices with positive diagonals. */
    double *rec = gdft_take((size_t)(n * n) * sizeof(double));
    if (!rec) {
        gdft_arena_free(mark);
        return 0;
    }
    bl->dsyrk(101, 121, 111, n, no, 1.0, out, no, 0.0, rec, n);
    const double res_tol = _FOCK_CHOL_RES_TOL * (dmax > 1.0 ? dmax : 1.0);
    int ok = 1;
    for (int64_t i = 0; i < n && ok; i++)
        for (int64_t j = i; j < n; j++)
            if (fabs(rec[i * n + j] - dm[i * n + j]) > res_tol) {
                ok = 0;
                break;
            }
    gdft_arena_free(mark);
    if (!ok)
        return 0;
    *no_out = no;
    return 1;
}

static int fock_op_df_k_general(const gdft_blas *bl, const gdft_df_store *dfb, int64_t nfit, int64_t n, int ndm,
    const double *dm, int nth, double *vk_out) {
    const int64_t nn = n * n;
    memset(vk_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
    int pthr = nth < (int)nfit ? nth : (int)nfit;
    if (!bl->set_threads && !gdft_blas_single_thr())
        pthr = 1;
    if (pthr < 1)
        pthr = 1;

    const gdft_mark am = gdft_arena_mark();
    double *k_parts = (pthr > 1) ? gdft_take_zeros((size_t)pthr * (size_t)ndm * (size_t)nn * sizeof(double)) : vk_out;
    if (!k_parts) {
        gdft_arena_free(am);
        return -1;
    }

    int status = 0;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(pthr > 1 ? 1 : nth);
#pragma omp parallel num_threads(pthr)
    {
#ifdef _OPENMP
        const int tid = (pthr > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *bfull = gdft_take((size_t)nn * sizeof(double));
        double *tmp = gdft_take((size_t)nn * sizeof(double));
        double *kloc = k_parts + (size_t)tid * (size_t)ndm * (size_t)nn;
        const int ok = (bfull != NULL && tmp != NULL);
        if (!ok) {
#pragma omp atomic write
            status = -1;
        }
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            if (!ok)
                continue;
            const double *bq = gdft_df_slice_ptr(dfb, q, n, bfull);
            if (!bq)
                continue;
            for (int d = 0; d < ndm; d++) {
                const double *dd = dm + (size_t)d * (size_t)nn;
                bl->dgemm(101, 111, 111, n, n, n, 1.0, bq, n, dd, n, 0.0, tmp, n);
                bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, bq, n, 1.0, kloc + (size_t)d * (size_t)nn, n);
            }
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    if (pthr > 1 && !status) {
        const size_t tot = (size_t)ndm * (size_t)nn;
        for (int t = 0; t < pthr; t++) {
            const double *src = k_parts + (size_t)t * tot;
            for (size_t e = 0; e < tot; e++)
                vk_out[e] += src[e];
        }
    }
    gdft_arena_free(am);
    return status;
}

static int fock_op_df_k_eval(const gdft_blas *bl, const gdft_df_store *dfb, int64_t nfit, int64_t n, int ndm,
    const double *dm, int nth, const double *const *occ_l, const int64_t *occ_no, const int *is_psd, double *vk_out) {
    const int64_t nn = n * n;
    if (ndm == 2 && is_psd && is_psd[0] && is_psd[1] && occ_no[0] > 0 && occ_no[1] > 0) {
        return gdft_df_ex_pair_store(bl, nfit, n, occ_no[0], occ_no[1], dfb, occ_l[0], occ_l[1], _FOCK_DF_CHUNK, nth,
            vk_out, vk_out + nn);
    }
    int status = 0;
    for (int d = 0; d < ndm && !status; d++) {
        double *kd = vk_out + (size_t)d * (size_t)nn;
        if (is_psd && is_psd[d]) {
            if (occ_no[d] == 0)
                memset(kd, 0, (size_t)nn * sizeof(double));
            else
                status |= gdft_df_ex_f_store(bl, nfit, n, occ_no[d], dfb, occ_l[d], _FOCK_DF_CHUNK, nth, kd);
        } else {
            status |= fock_op_df_k_general(bl, dfb, nfit, n, 1, dm + (size_t)d * (size_t)nn, nth, kd);
        }
    }
    return status;
}

static int fock_op_direct_jk(const gdft_job *job, const gdft_mol *m, const double *schwarz, int ndm, const double *dm,
    int with_j, int with_k, double omega, double *vj_out, double *vk_out) {
    if (!job->ci || !job->ci->eri)
        return -1;
    const fock_cint_eri_fn fn_eri = (fock_cint_eri_fn)(intptr_t)job->ci->eri;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = m->nao, nn = n * n;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;

    if (with_j)
        memset(vj_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
    if (with_k)
        memset(vk_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));

    const gdft_mark am = gdft_arena_mark();
    double *env_use = (double *)m->env;
    if (omega > 0.0) {
        env_use = gdft_take((size_t)m->env_len * sizeof(double));
        if (!env_use) {
            gdft_arena_free(am);
            return -1;
        }
        memcpy(env_use, m->env, (size_t)m->env_len * sizeof(double));
        env_use[_CINT_PTR_RANGE_OMEGA] = omega;
    }

    int max_d = 1;
    for (int s = 0; s < nbas; s++) {
        const int di = (int)(m->ao_offs[s + 1] - m->ao_offs[s]);
        if (di > max_d)
            max_d = di;
    }
    const size_t buf_n = (size_t)max_d * (size_t)max_d * (size_t)max_d * (size_t)max_d;
    const int64_t w_eri = gdft_query_work(job->ci->eri, 4, (int *)m->atm, natm, (int *)m->bas, nbas, env_use);
    const size_t cache_n = (size_t)(w_eri > 0 ? w_eri : 256);

    double *j_parts = (with_j && nth > 1) ? gdft_take_zeros((size_t)nth * (size_t)ndm * (size_t)nn * sizeof(double))
                                          : vj_out;
    double *k_parts = (with_k && nth > 1) ? gdft_take_zeros((size_t)nth * (size_t)ndm * (size_t)nn * sizeof(double))
                                          : vk_out;
    if ((with_j && !j_parts) || (with_k && !k_parts)) {
        gdft_arena_free(am);
        return -1;
    }

    const int64_t npairs = (int64_t)nbas * (nbas + 1) / 2;
    int *p_i = gdft_take((size_t)npairs * sizeof(int));
    int *p_j = gdft_take((size_t)npairs * sizeof(int));
    if (!p_i || !p_j) {
        gdft_arena_free(am);
        return -1;
    }
    int64_t pidx = 0;
    for (int i = 0; i < nbas; i++)
        for (int j = 0; j <= i; j++, pidx++) {
            p_i[pidx] = i;
            p_j[pidx] = j;
        }

    int status = 0;
#pragma omp parallel num_threads(nth)
    {
#ifdef _OPENMP
        const int tid = (nth > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *buf = gdft_take(buf_n * sizeof(double));
        double *cache = gdft_take(cache_n * sizeof(double));
        double *jloc = with_j ? (j_parts + (size_t)tid * (size_t)ndm * (size_t)nn) : NULL;
        double *kloc = with_k ? (k_parts + (size_t)tid * (size_t)ndm * (size_t)nn) : NULL;
        const int ok = (buf != NULL && cache != NULL);
        if (!ok) {
#pragma omp atomic write
            status = -1;
        }
#pragma omp for schedule(dynamic, 4)
        for (int64_t ab = 0; ab < npairs; ab++) {
            if (!ok)
                continue;
            const int si = p_i[ab], sj = p_j[ab];
            const double qij = schwarz[si * nbas + sj];
            if (qij < _FOCK_ERI_SCREEN)
                continue;
            const int64_t oi = m->ao_offs[si], oj = m->ao_offs[sj];
            const int di = (int)(m->ao_offs[si + 1] - oi);
            const int dj = (int)(m->ao_offs[sj + 1] - oj);
            for (int64_t cd = 0; cd <= ab; cd++) {
                const int sk = p_i[cd], sl = p_j[cd];
                if (qij * schwarz[sk * nbas + sl] < _FOCK_ERI_SCREEN)
                    continue;
                int shls[4] = { si, sj, sk, sl };
                if (!fn_eri(buf, NULL, shls, (int *)m->atm, natm, (int *)m->bas, nbas, env_use, NULL, cache))
                    continue;
                const int64_t ok0 = m->ao_offs[sk], ol0 = m->ao_offs[sl];
                const int dk = (int)(m->ao_offs[sk + 1] - ok0);
                const int dl = (int)(m->ao_offs[sl + 1] - ol0);
                const double sym_ij = (si == sj) ? 0.5 : 1.0;
                const double sym_kl = (sk == sl) ? 0.5 : 1.0;
                const double sym_br = (ab == cd) ? 0.5 : 1.0;
                const double w = sym_ij * sym_kl * sym_br;

                for (int d = 0; d < ndm; d++) {
                    const double *dd = dm + (size_t)d * (size_t)nn;
                    double *jd = with_j ? (jloc + (size_t)d * (size_t)nn) : NULL;
                    double *kd = with_k ? (kloc + (size_t)d * (size_t)nn) : NULL;
                    for (int l = 0; l < dl; l++) {
                        const int64_t al = ol0 + l;
                        for (int k = 0; k < dk; k++) {
                            const int64_t ak = ok0 + k;
                            const double dkl_sym = dd[ak * n + al] + dd[al * n + ak];
                            for (int j = 0; j < dj; j++) {
                                const int64_t aj = oj + j;
                                const size_t base = (((size_t)l * (size_t)dk + (size_t)k) * (size_t)dj + (size_t)j)
                                    * (size_t)di;
                                for (int i = 0; i < di; i++) {
                                    const double val = w * buf[base + (size_t)i];
                                    if (val == 0.0)
                                        continue;
                                    const int64_t ai = oi + i;
                                    if (with_j) {
                                        const double dij_sym = dd[ai * n + aj] + dd[aj * n + ai];
                                        jd[ai * n + aj] += val * dkl_sym;
                                        jd[aj * n + ai] += val * dkl_sym;
                                        jd[ak * n + al] += val * dij_sym;
                                        jd[al * n + ak] += val * dij_sym;
                                    }
                                    if (with_k) {
                                        kd[ai * n + al] += val * dd[aj * n + ak];
                                        kd[aj * n + al] += val * dd[ai * n + ak];
                                        kd[ai * n + ak] += val * dd[aj * n + al];
                                        kd[aj * n + ak] += val * dd[ai * n + al];
                                        kd[ak * n + aj] += val * dd[al * n + ai];
                                        kd[al * n + aj] += val * dd[ak * n + ai];
                                        kd[ak * n + ai] += val * dd[al * n + aj];
                                        kd[al * n + ai] += val * dd[ak * n + aj];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }

    if (nth > 1 && !status) {
        const size_t tot = (size_t)ndm * (size_t)nn;
        for (int t = 0; t < nth; t++) {
            if (with_j) {
                const double *src = j_parts + (size_t)t * tot;
                for (size_t e = 0; e < tot; e++)
                    vj_out[e] += src[e];
            }
            if (with_k) {
                const double *src = k_parts + (size_t)t * tot;
                for (size_t e = 0; e < tot; e++)
                    vk_out[e] += src[e];
            }
        }
    }
    gdft_arena_free(am);
    return status;
}

static int fock_op_cosx_k(const gdft_fock_op *op, const double *dm, int ndm, double omega, double *vk_out) {
    const int64_t n = op->m.nao, nn = n * n;
    const double tol = op->job.int_acc2e > 0.0
        ? op->job.int_acc2e
        : (op->job.cosx_screen_tol > 0.0 ? op->job.cosx_screen_tol : gdft_cosx_pair_tol(&op->job));
    for (int d = 0; d < ndm; d++) {
        if (gdft_cosx_ex_tol(op->cosx, op->job.bl, op->job.ci, &op->cosx_grid->xc_grid, op->m.atm, op->m.natm,
                op->m.bas, op->m.nbas, op->m.env, op->m.env_len, dm + (size_t)d * (size_t)nn, omega, tol,
                op->job.nthreads, vk_out + (size_t)d * (size_t)nn)
            != 0)
            return -1;
    }
    return 0;
}

static int fock_op_init_cosx(gdft_fock_op *op) {
    const int64_t n = op->m.nao, nn = n * n;
    op->cosx_grid = calloc(1, sizeof(gdft_grid));
    op->cosx = calloc(1, sizeof(gdft_cosx));
    if (!op->cosx_grid || !op->cosx)
        return -1;
    const gdft_mark am = gdft_arena_mark();
    double *ovlp = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!ovlp) {
        gdft_arena_free(am);
        return -1;
    }
    const int64_t w1 = gdft_query_work(op->job.ci->ovlp, 2, op->m.atm, op->m.natm, op->m.bas, op->m.nbas, op->m.env);
    const int64_t sh_rng[2] = { 0, op->m.nbas };
    gdft_int_mat(op->job.ci->ovlp, 0, w1, ovlp, op->m.ao_offs, sh_rng, sh_rng, 1, 1, n, n, op->m.atm, op->m.natm,
        op->m.bas, op->m.nbas, op->m.env, op->job.nthreads);
    const double tol = op->job.int_acc2e > 0.0
        ? op->job.int_acc2e
        : (op->job.cosx_screen_tol > 0.0 ? op->job.cosx_screen_tol : gdft_cosx_pair_tol(&op->job));
    gdft_grid_cosx_init(op->cosx_grid, &op->m, op->job.nthreads);
    const int rc = gdft_cosx_init(op->cosx, op->job.bl, op->job.ci, &op->m.xc_basis, &op->cosx_grid->xc_grid,
        op->m.atm, op->m.natm, op->m.bas, op->m.nbas, op->m.env, op->m.ao_offs, op->schwarz, ovlp, op->job.nthreads,
        tol);
    gdft_arena_free(am);
    return rc;
}

void gdft_fock_op_free(gdft_fock_op *op) {
    if (!op)
        return;
    if (op->cosx) {
        gdft_cosx_free(op->cosx);
        free(op->cosx);
    }
    if (op->cosx_grid) {
        gdft_grid_free(op->cosx_grid);
        free(op->cosx_grid);
    }
    if (op->dfb_lr)
        gdft_dfit_free(&op->df_lr);
    if (op->dfb_k)
        gdft_dfit_free(&op->df_k);
    if (op->dfb)
        gdft_dfit_free(&op->df);
    if (op->grid_ready)
        gdft_grid_free(&op->grid);
    free(op->schwarz);
    if (op->mol_ready)
        gdft_mol_free(&op->m);
    if (op->func)
        gdft_func_close(op->func);
    free(op->ncore);
    free(op);
}

int gdft_fock_op_new(const gdft_mol_spec *mol, const gdft_scf_cfg *cfg, gdft_fock_op **out) {
    if (!mol || !cfg || !out)
        return GDFT_ERR_NULL;
    *out = NULL;
    gdft_diag diag = { 0 };
    int rc = gdft_validate_scf(mol, cfg, &diag);
    if (rc != GDFT_OK)
        return rc;

    gdft_fock_op *op = calloc(1, sizeof(gdft_fock_op));
    if (!op)
        return GDFT_ERR_ALLOC;

    gdft_func_id fid = GDFT_FUNC_HF;
    if (cfg->method == GDFT_METHOD_RKS || cfg->method == GDFT_METHOD_UKS || cfg->method == GDFT_METHOD_ROKS) {
        if (!gdft_func_resolve(cfg->xc, &fid) || fid == GDFT_FUNC_HF) {
            gdft_fock_op_free(op);
            return GDFT_ERR_FUNC;
        }
    }
    op->func = gdft_func_open(fid);
    if (!op->func) {
        gdft_fock_op_free(op);
        return GDFT_ERR_FUNC;
    }
    op->ncore = calloc((size_t)(mol->natm > 0 ? mol->natm : 1), sizeof(int));
    if (!op->ncore) {
        gdft_fock_op_free(op);
        return GDFT_ERR_ALLOC;
    }

    char ebuf[256] = "";
    const int nthr = cfg->nthreads > 0 ? cfg->nthreads : 4;
    gdft_scf_cfg setup_cfg = *cfg;
    setup_cfg.density_fit = (cfg->density_fit == 1) ? 1 : 0;
    if (gdft_job_setup(&op->job, mol, &setup_cfg, op->func, nthr, op->ncore, ebuf, sizeof(ebuf)) != 0) {
        gdft_fock_op_free(op);
        return GDFT_ERR_BASIS;
    }

    const gdft_func *fs = op->job.func;
    op->is_dft = fs->is_dft ? 1 : 0;
    op->xc_level = fs->level;
    op->hyb_x = op->is_dft ? fs->hyb_x : 1.0;
    op->hyb_lr = op->is_dft ? fs->hyb_lr : 0.0;
    op->omega = op->is_dft ? fs->omega : 0.0;
    op->use_df = (cfg->density_fit != 0) ? 1 : 0;
    op->use_cosx = (op->use_df && op->job.cosx > 0 && (op->hyb_x != 0.0 || op->hyb_lr != 0.0)) ? 1 : 0;

    const gdft_blas *bl_s = op->job.bl;
    gdft_blas_clamp_enter(bl_s);
    gdft_pin_threads(op->job.nthreads);

    if (gdft_mol_init(&op->m, &op->job) != 0) {
        gdft_blas_clamp_leave(bl_s);
        gdft_fock_op_free(op);
        return GDFT_ERR_BASIS;
    }
    op->mol_ready = 1;

    op->schwarz = calloc((size_t)((int64_t)op->m.nbas * op->m.nbas), sizeof(double));
    if (!op->schwarz || fock_op_schwarz(&op->job, &op->m, op->schwarz) != 0) {
        gdft_blas_clamp_leave(bl_s);
        gdft_fock_op_free(op);
        return GDFT_ERR_RUNTIME;
    }

    if (op->use_cosx && fock_op_init_cosx(op) != 0) {
        gdft_blas_clamp_leave(bl_s);
        gdft_fock_op_free(op);
        return GDFT_ERR_RUNTIME;
    }

    if (op->use_df) {
        const gdft_dfit_opts pack_opts = { .mode = GDFT_DFIT_PACK };
        op->dfb = gdft_dfit_init(&op->df, &op->job, &op->m, op->schwarz, op->use_cosx ? &pack_opts : NULL);
        if (!op->dfb) {
            gdft_blas_clamp_leave(bl_s);
            gdft_fock_op_free(op);
            return GDFT_ERR_RUNTIME;
        }
        if (!op->use_cosx && op->hyb_lr != 0.0 && op->omega > 0.0) {
            const gdft_dfit_opts lr_opts = { .omega = op->omega };
            op->dfb_lr = gdft_dfit_init(&op->df_lr, &op->job, &op->m, op->schwarz, &lr_opts);
            if (!op->dfb_lr) {
                gdft_blas_clamp_leave(bl_s);
                gdft_fock_op_free(op);
                return GDFT_ERR_RUNTIME;
            }
        }
    }

    if (op->is_dft) {
        const int cache_ord = (op->xc_level > 0) ? 1 : 0;
        gdft_grid_init_job(&op->grid, &op->m, &op->job, cache_ord, op->job.nthreads);
        op->grid_ready = 1;
    }

    /* Clear borrowed pointers from caller's gdft_mol_spec now that op->m owns its copies. */
    op->job.z = NULL;
    op->job.xyz = NULL;
    op->job.ghost = NULL;
    op->job.chg_xyz = NULL;
    op->job.chg_q = NULL;

    gdft_blas_clamp_leave(bl_s);
    *out = op;
    return GDFT_OK;
}

static int fock_op_ensure_df_k(gdft_fock_op *op) {
    if (!op || !op->job.func)
        return -1;
    if (op->dfb && op->dfb->kind != GDFT_DF_STORE_STREAM)
        return 0;
    if (op->dfb_k)
        return 0;
    gdft_job kjob = op->job;
    gdft_func kfunc = *op->job.func;
    kfunc.hyb_x = 1.0;
    kjob.func = &kfunc;
    op->dfb_k = gdft_dfit_init(&op->df_k, &kjob, &op->m, op->schwarz, NULL);
    return (op->dfb_k && op->dfb_k->kind != GDFT_DF_STORE_STREAM) ? 0 : -1;
}

static int fock_op_jk_store(gdft_fock_op *op, const gdft_dfit *dctx, const gdft_df_store *dfb, const double *dm,
    int ndm, int with_j, int with_k, double omega, const double *const *occ_l, const int64_t *occ_no,
    const int *is_psd, double *vj_out, double *vk_out) {
    if (!op || !dctx || !dfb)
        return -1;
    const int64_t n = op->m.nao, nn = n * n;
    const int nth = op->job.nthreads > 1 ? op->job.nthreads : 1;
    const gdft_blas *bl = op->job.bl;
    int status = 0;

    if (with_j) {
        const gdft_mark am = gdft_arena_mark();
        int all_sym = 1;
        for (int d = 0; d < ndm && all_sym; d++)
            all_sym = fock_op_is_sym(n, dm + (size_t)d * (size_t)nn, NULL);
        const double *d_use = dm;
        if (!all_sym) {
            double *dsym = gdft_take((size_t)ndm * (size_t)nn * sizeof(double));
            if (!dsym) {
                gdft_arena_free(am);
                return -1;
            }
            for (int d = 0; d < ndm; d++) {
                const double *src = dm + (size_t)d * (size_t)nn;
                double *dst = dsym + (size_t)d * (size_t)nn;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        dst[i * n + j] = 0.5 * (src[i * n + j] + src[j * n + i]);
            }
            d_use = dsym;
        }
        gdft_df_coul_store(bl, dfb, &dctx->mf, n, dctx->pack, d_use, ndm, NULL, vj_out, nth);
        gdft_arena_free(am);
    }

    if (with_k) {
        if (op->use_cosx && op->cosx) {
            int all_sym = 1;
            for (int d = 0; d < ndm && all_sym; d++)
                all_sym = fock_op_is_sym(n, dm + (size_t)d * (size_t)nn, NULL);
            if (all_sym)
                return fock_op_cosx_k(op, dm, ndm, omega, vk_out);
            /* COSX requires symmetric density; evaluate non-symmetric K via direct 4-center ERI. */
            return fock_op_direct_jk(&op->job, &op->m, op->schwarz, ndm, dm, 0, 1, omega, NULL, vk_out);
        }
        const gdft_df_store *k_dfb = dfb;
        int64_t k_nfit = dctx->nfit;
        if (k_dfb->kind == GDFT_DF_STORE_STREAM) {
            if (omega != 0.0 || fock_op_ensure_df_k(op) != 0)
                return -1;
            k_dfb = op->dfb_k;
            k_nfit = op->df_k.nfit;
        }
        if (occ_l && occ_no && is_psd) {
            status = fock_op_df_k_eval(bl, k_dfb, k_nfit, n, ndm, dm, nth, occ_l, occ_no, is_psd, vk_out);
        } else {
            const gdft_mark am = gdft_arena_mark();
            double *l_buf = gdft_take((size_t)ndm * (size_t)nn * sizeof(double));
            const double **l_ptrs = gdft_take((size_t)ndm * sizeof(double *));
            int64_t *l_no = gdft_take((size_t)ndm * sizeof(int64_t));
            int *l_psd = gdft_take((size_t)ndm * sizeof(int));
            if (!l_buf || !l_ptrs || !l_no || !l_psd) {
                gdft_arena_free(am);
                return -1;
            }
            for (int d = 0; d < ndm; d++) {
                l_ptrs[d] = l_buf + (size_t)d * (size_t)nn;
                l_psd[d] = fock_op_chol_factor(bl, n, dm + (size_t)d * (size_t)nn, l_buf + (size_t)d * (size_t)nn,
                    &l_no[d]);
            }
            status = fock_op_df_k_eval(bl, k_dfb, k_nfit, n, ndm, dm, nth, l_ptrs, l_no, l_psd, vk_out);
            gdft_arena_free(am);
        }
    }
    return status;
}

int gdft_fock_op_jk_omega(gdft_fock_op *op, const double *dm, int ndm, gdft_jk_flags flags, double omega,
    double *vj_out, double *vk_out) {
    if (!op || !dm)
        return GDFT_ERR_NULL;
    if (ndm <= 0 || omega < 0.0)
        return GDFT_ERR_PARAM;
    const int with_j = (flags & GDFT_JK_J) ? 1 : 0;
    const int with_k = (flags & GDFT_JK_K) ? 1 : 0;
    if (with_j && !vj_out)
        return GDFT_ERR_NULL;
    if (with_k && !vk_out)
        return GDFT_ERR_NULL;
    if (!with_j && !with_k)
        return GDFT_OK;

    const gdft_blas *bl_s = op->job.bl;
    gdft_blas_clamp_enter(bl_s);
    gdft_pin_threads(op->job.nthreads);

    int rc = 0;
    if (!op->use_df) {
        rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, ndm, dm, with_j, with_k, omega, vj_out, vk_out);
    } else if (omega == 0.0) {
        rc = fock_op_jk_store(op, &op->df, op->dfb, dm, ndm, with_j, with_k, 0.0, NULL, NULL, NULL, vj_out,
            vk_out);
    } else if (op->dfb_lr && fabs(omega - op->omega) < 1e-12) {
        rc = fock_op_jk_store(op, &op->df_lr, op->dfb_lr, dm, ndm, with_j, with_k, omega, NULL, NULL, NULL,
            vj_out, vk_out);
    } else if (op->use_cosx && op->cosx && !with_j && with_k) {
        const int64_t n = op->m.nao, nn = n * n;
        int all_sym = 1;
        for (int d = 0; d < ndm && all_sym; d++)
            all_sym = fock_op_is_sym(n, dm + (size_t)d * (size_t)nn, NULL);
        if (all_sym)
            rc = fock_op_cosx_k(op, dm, ndm, omega, vk_out);
        else
            rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, ndm, dm, 0, 1, omega, NULL, vk_out);
    } else {
        gdft_dfit df_tmp = { 0 };
        const gdft_dfit_opts lr_opts = { .omega = omega };
        gdft_df_store *dfb_tmp = gdft_dfit_init(&df_tmp, &op->job, &op->m, op->schwarz, &lr_opts);
        if (!dfb_tmp) {
            rc = -1;
        } else {
            rc = fock_op_jk_store(op, &df_tmp, dfb_tmp, dm, ndm, with_j, with_k, omega, NULL, NULL, NULL, vj_out,
                vk_out);
            gdft_dfit_free(&df_tmp);
        }
    }

    gdft_blas_clamp_leave(bl_s);
    return rc == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

int gdft_fock_op_jk(gdft_fock_op *op, const double *dm, int ndm, gdft_jk_flags flags, double *vj_out, double *vk_out) {
    return gdft_fock_op_jk_omega(op, dm, ndm, flags, 0.0, vj_out, vk_out);
}

static int fock_op_veff_jk_parts(gdft_fock_op *op, const double *dm, int ndm, const double *const *occ_l,
    const int64_t *occ_no, const int *is_psd, double *j_tot, double *vj_out, double *k_sr, double *k_lr) {
    const int64_t n = op->m.nao, nn = n * n;
    const int need_k = (op->hyb_x != 0.0);
    const int need_klr = (op->hyb_lr != 0.0 && op->omega > 0.0);
    int rc = 0;

    if (ndm == 1) {
        if (!op->use_df) {
            rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 1, dm, 1, need_k, 0.0, j_tot, k_sr);
            if (!rc && need_klr)
                rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 1, dm, 0, 1, op->omega, NULL, k_lr);
        } else {
            rc = fock_op_jk_store(op, &op->df, op->dfb, dm, 1, 1, need_k, 0.0, occ_l, occ_no, is_psd, j_tot, k_sr);
            if (!rc && need_klr) {
                if (op->use_cosx && op->cosx)
                    rc = fock_op_cosx_k(op, dm, 1, op->omega, k_lr);
                else if (op->dfb_lr)
                    rc = fock_op_jk_store(op, &op->df_lr, op->dfb_lr, dm, 1, 0, 1, op->omega, occ_l, occ_no,
                        is_psd, NULL, k_lr);
                else
                    rc = -1;
            }
        }
        if (!rc && vj_out)
            memcpy(vj_out, j_tot, (size_t)nn * sizeof(double));
        return rc;
    }

    /* Unrestricted (ndm == 2): build J_tot (and per-spin vj_out if requested) plus spin-resolved K / K_lr. */
    const gdft_mark am = gdft_arena_mark();
    double *dtot = NULL;
    if (!vj_out) {
        dtot = gdft_take((size_t)nn * sizeof(double));
        if (!dtot) {
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t i = 0; i < nn; i++)
            dtot[i] = dm[i] + dm[nn + i];
    }

    if (!op->use_df) {
        if (vj_out) {
            rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 2, dm, 1, need_k, 0.0, vj_out, k_sr);
            if (!rc) {
                for (int64_t i = 0; i < nn; i++)
                    j_tot[i] = vj_out[i] + vj_out[nn + i];
            }
        } else {
            rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 1, dtot, 1, 0, 0.0, j_tot, NULL);
            if (!rc && need_k)
                rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 2, dm, 0, 1, 0.0, NULL, k_sr);
        }
        if (!rc && need_klr)
            rc = fock_op_direct_jk(&op->job, &op->m, op->schwarz, 2, dm, 0, 1, op->omega, NULL, k_lr);
    } else {
        if (vj_out) {
            rc = fock_op_jk_store(op, &op->df, op->dfb, dm, 2, 1, need_k, 0.0, occ_l, occ_no, is_psd, vj_out,
                k_sr);
            if (!rc) {
                for (int64_t i = 0; i < nn; i++)
                    j_tot[i] = vj_out[i] + vj_out[nn + i];
            }
        } else {
            rc = fock_op_jk_store(op, &op->df, op->dfb, dtot, 1, 1, 0, 0.0, NULL, NULL, NULL, j_tot, NULL);
            if (!rc && need_k)
                rc = fock_op_jk_store(op, &op->df, op->dfb, dm, 2, 0, 1, 0.0, occ_l, occ_no, is_psd, NULL, k_sr);
        }
        if (!rc && need_klr) {
            if (op->use_cosx && op->cosx)
                rc = fock_op_cosx_k(op, dm, 2, op->omega, k_lr);
            else if (op->dfb_lr)
                rc = fock_op_jk_store(op, &op->df_lr, op->dfb_lr, dm, 2, 0, 1, op->omega, occ_l, occ_no, is_psd,
                    NULL, k_lr);
            else
                rc = -1;
        }
    }
    gdft_arena_free(am);
    return rc;
}

int gdft_fock_op_veff(gdft_fock_op *op, const double *dm, int ndm, double *veff_out, double *vj_out, double *vk_out,
    double *vxc_out, double *ecoul_out, double *exc_out, double *nelec_out) {
    if (!op || !dm || !veff_out)
        return GDFT_ERR_NULL;
    if (ndm != 1 && ndm != 2)
        return GDFT_ERR_PARAM;

    const int64_t n = op->m.nao, nn = n * n;
    const int need_k = (op->hyb_x != 0.0);
    const int need_klr = (op->hyb_lr != 0.0 && op->omega > 0.0);
    const gdft_blas *bl = op->job.bl;

    gdft_blas_clamp_enter(bl);
    gdft_pin_threads(op->job.nthreads);

    const gdft_mark am = gdft_arena_mark();
    double *j_tot = gdft_take((size_t)nn * sizeof(double));
    double *k_sr = need_k ? gdft_take((size_t)ndm * (size_t)nn * sizeof(double)) : NULL;
    double *k_lr = need_klr ? gdft_take((size_t)ndm * (size_t)nn * sizeof(double)) : NULL;
    double *vxc = op->is_dft ? (vxc_out ? vxc_out : gdft_take((size_t)ndm * (size_t)nn * sizeof(double))) : NULL;
    double *l_buf = gdft_take((size_t)ndm * (size_t)nn * sizeof(double));
    if (!j_tot || (need_k && !k_sr) || (need_klr && !k_lr) || (op->is_dft && !vxc) || !l_buf) {
        gdft_arena_free(am);
        gdft_blas_clamp_leave(bl);
        return GDFT_ERR_ALLOC;
    }

    const double *occ_l[2] = { NULL, NULL };
    int64_t occ_no[2] = { 0, 0 };
    int is_psd[2] = { 0, 0 };
    for (int s = 0; s < ndm; s++) {
        occ_l[s] = l_buf + (size_t)s * (size_t)nn;
        is_psd[s] = fock_op_chol_factor(bl, n, dm + (size_t)s * (size_t)nn, l_buf + (size_t)s * (size_t)nn, &occ_no[s]);
    }

    int rc = fock_op_veff_jk_parts(op, dm, ndm, occ_l, occ_no, is_psd, j_tot, vj_out, k_sr, k_lr);

    double exc_val = 0.0, nelec_val = 0.0;
    if (!rc && op->is_dft) {
        const gdft_func *fs = gdft_func_get(op->func, ndm == 2 ? 1 : 0);
        if (!fs) {
            rc = -1;
        } else {
            const int all_psd = (ndm == 1) ? (is_psd[0] && occ_no[0] > 0)
                                           : (is_psd[0] && is_psd[1] && occ_no[0] > 0 && occ_no[1] > 0);
            double tot[2] = { 0.0, 0.0 };
            rc = gdft_xc_vpot_cut(&op->m.xc_basis, &op->grid.xc_grid, &fs->xc, bl, ndm, fs->level, dm,
                all_psd ? occ_l : NULL, occ_no, op->job.xc_dens_cut, op->job.nthreads, vxc, tot);
            exc_val = tot[0];
            nelec_val = tot[1];
        }
    } else if (!rc && vxc_out) {
        memset(vxc_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
    }

    if (!rc) {
        const double kfac = (ndm == 1) ? 0.5 : 1.0;
        const double hx = op->hyb_x, hlr = op->hyb_lr;
        double tr_j = 0.0, tr_keff = 0.0;
        for (int s = 0; s < ndm; s++) {
            const double *restrict ds = dm + (size_t)s * (size_t)nn;
            const double *restrict ksr_s = need_k ? (k_sr + (size_t)s * (size_t)nn) : NULL;
            const double *restrict klr_s = need_klr ? (k_lr + (size_t)s * (size_t)nn) : NULL;
            const double *restrict vxc_s = op->is_dft ? (vxc + (size_t)s * (size_t)nn) : NULL;
            double *restrict veff_s = veff_out + (size_t)s * (size_t)nn;
            double *restrict vk_s = vk_out ? (vk_out + (size_t)s * (size_t)nn) : NULL;
            for (int64_t i = 0; i < nn; i++) {
                const double jv = j_tot[i];
                const double keff = (ksr_s ? hx * ksr_s[i] : 0.0) + (klr_s ? hlr * klr_s[i] : 0.0);
                const double vv = vxc_s ? vxc_s[i] : 0.0;
                veff_s[i] = jv - kfac * keff + vv;
                if (vk_s)
                    vk_s[i] = keff;
                tr_j += ds[i] * jv;
                tr_keff += ds[i] * keff;
            }
        }
        if (op->is_dft) {
            if (ecoul_out)
                *ecoul_out = 0.5 * tr_j;
            if (exc_out)
                *exc_out = exc_val - 0.5 * kfac * tr_keff;
        } else {
            if (ecoul_out)
                *ecoul_out = 0.5 * tr_j - 0.5 * kfac * tr_keff;
            if (exc_out)
                *exc_out = 0.0;
        }
        if (nelec_out)
            *nelec_out = nelec_val;
    }

    gdft_arena_free(am);
    gdft_blas_clamp_leave(bl);
    return rc == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}
