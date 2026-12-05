#define _GNU_SOURCE
/* Coupled GIAO nuclear magnetic shielding tensors (NMR=GIAO) in float64. */
#include "../priv.h"
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* 1e6 / c^2 in a.u. -> ppm */
static const double _NMR_PPM = 53.2513545;
/* Response-gap floor and magnetic CPHF tolerance. */
static const double _NMR_GAP_CUT = 1e-4;
static const double _NMR_CPHF_TOL = 1e-9;
enum { _NMR_MAXATM = 512,
    _NMR_CPHF_MAXIT = 40,
    _NMR_TK_BLK = 32,
    _NMR_COSX_NAO = 128,
    _NMR_COSX_BLK_NP = 32 };

typedef int (*_cint_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static int64_t nmr_sym(const char *name) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
    return (int64_t)(uintptr_t)dlsym(RTLD_DEFAULT, name);
#else
    (void)name;
    return 0;
#endif
}

/* Compute DF 2e GIAO Fock derivative G^(1),b[D] = J^(1),b[D] - hyb_x K^(1),b[D] (3, n, n) using int3c2e_ig1. */
static int nmr_df_g1(const gdft_blas *bl, const gdft_wfn *w, const gdft_mol *m, const double *env,
    const double *occ, int64_t o, double hyb_x, int64_t fn_3c_ig1, int nthreads, double *g1_out) {
    if (!fn_3c_ig1 || !w->dfb || !w->df.bas || !w->df.env || w->df.naux <= 0 || w->df.nfit <= 0)
        return 0;
    const int64_t n = w->n, nn = n * n, naux = w->df.naux, nfit = w->df.nfit;
    const int norb = m->nbas, nsh = (int)w->df.nsh;
    double *df_env = malloc((size_t)(m->env_len + 4096) * sizeof(double));
    /* Copy df.env safely: df.env holds orbital + aux exponents/coeffs; gauge origin is env[1..3] = 0. */
    /* Determine df.env length conservatively from max ptr in df.bas (offset 5,6 + nprim*nctr). */
    int64_t df_env_len = m->env_len;
    for (int sh = 0; sh < nsh; sh++) {
        const int np = w->df.bas[sh * 8 + 2], nc = w->df.bas[sh * 8 + 3];
        const int pe = w->df.bas[sh * 8 + 5] + np;
        const int pc = w->df.bas[sh * 8 + 6] + np * nc;
        if (pe > df_env_len)
            df_env_len = pe;
        if (pc > df_env_len)
            df_env_len = pc;
    }
    free(df_env);
    df_env = malloc((size_t)df_env_len * sizeof(double));
    if (!df_env)
        return -1;
    memcpy(df_env, w->df.env, (size_t)df_env_len * sizeof(double));
    df_env[1] = env[1];
    df_env[2] = env[2];
    df_env[3] = env[3];

    /* Compute raw 3-center GIAO integrals: raw[b, p, mu, nu] = (ig1_b mu nu | p), shape (3, naux, nn). */
    double *raw = calloc((size_t)(3 * naux * nn), sizeof(double));
    if (!raw) {
        free(df_env);
        return -1;
    }
    const _cint_fn fn3 = (_cint_fn)(uintptr_t)fn_3c_ig1;
    const int64_t *offs = w->df.offs;
    int64_t max_sh = 1;
    for (int sh = 0; sh < nsh; sh++) {
        const int64_t d = offs[sh + 1] - offs[sh];
        if (d > max_sh)
            max_sh = d;
    }
    const size_t buf_cnt = (size_t)(3 * max_sh * max_sh * max_sh);

#pragma omp parallel num_threads(nthreads)
    {
        double *buf = malloc(buf_cnt * sizeof(double));
        if (buf) {
#pragma omp for schedule(dynamic, 1)
            for (int ksh = norb; ksh < nsh; ksh++) {
                const int64_t k0 = offs[ksh] - n, dk = offs[ksh + 1] - offs[ksh];
                for (int ish = 0; ish < norb; ish++) {
                    const int64_t i0 = offs[ish], di = offs[ish + 1] - offs[ish];
                    for (int jsh = 0; jsh < norb; jsh++) {
                        const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
                        int shls[3] = { ish, jsh, ksh };
                        if (!fn3(buf, NULL, shls, m->atm, m->natm, w->df.bas, nsh, df_env, NULL, NULL))
                            continue;
                        const int64_t ijk = di * dj * dk;
                        for (int b = 0; b < 3; b++) {
                            const double *src = buf + (size_t)b * (size_t)ijk;
                            double *dst_b = raw + (size_t)b * (size_t)(naux * nn);
                            for (int64_t kk = 0; kk < dk; kk++) {
                                double *dst_p = dst_b + (size_t)(k0 + kk) * (size_t)nn;
                                for (int64_t jj = 0; jj < dj; jj++)
                                    for (int64_t ii = 0; ii < di; ii++)
                                        dst_p[(i0 + ii) * n + (j0 + jj)] = (double)src[(kk * dj + jj) * di + ii];
                            }
                        }
                    }
                }
            }
            free(buf);
        }
    }
    free(df_env);

    /* 1) Coulomb J^(1),b[D]: c_J = J2c^-1 rho, where t_P = sum_{kl} B^P_{kl} D_{kl} and c_J = D L^-T t_P. */
    double *cj = calloc((size_t)naux, sizeof(double));
    if (!cj) {
        free(raw);
        return -1;
    }
    if (!w->df.pack) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, nn, 1.0, w->dfb, nn, w->D_f, 1, 0.0, cj, 1);
        gdft_metfac_coeff(bl, &w->df.mf, cj, 1);
    } else {
        /* Packed raw (naux, n*(n+1)/2): contract with symmetric D_f, then solve metric. */
        double *rho = calloc((size_t)naux, sizeof(double));
        if (rho) {
            const int64_t npair = n * (n + 1) / 2;
            for (int64_t p = 0; p < naux; p++) {
                const double *rp = w->dfb + p * npair;
                double s = 0.0;
                int64_t idx = 0;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j <= i; j++)
                        s += (i == j ? 1.0 : 2.0) * (double)rp[idx++] * (double)w->D_f[i * n + j];
                rho[p] = s;
            }
            gdft_metfac_solve(bl, &w->df.mf, rho, 1);
            for (int64_t p = 0; p < naux; p++)
                cj[p] = (double)rho[p];
            free(rho);
        }
    }
    for (int b = 0; b < 3; b++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nn, 1, naux, 1.0, raw + (size_t)b * (size_t)(naux * nn), nn, cj, 1, 1.0,
            g1_out + (size_t)b * (size_t)nn, 1);
    free(cj);

    /* 2) Exact exchange K^(1),b[D] (when hyb_x != 0 and unpacked B^P is available). */
    if (hyb_x != 0.0 && !w->df.pack && o > 0) {
        double *b1 = malloc((size_t)(nfit * nn) * sizeof(double));
        double *bo = malloc((size_t)(nfit * n * o) * sizeof(double));
        double *b1o = malloc((size_t)(nfit * n * o) * sizeof(double));
        double *kraw = malloc((size_t)nn * sizeof(double));
        if (b1 && bo && b1o && kraw) {
            /* Precompute Bo[p, mu, i] = sum_nu B[p, mu, nu] * occ[nu, i]. */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, o, n, 1.0, w->dfb, n, occ, o, 0.0, bo, o);
            const gdft_metfac *mf = &w->df.mf;
            for (int b = 0; b < 3; b++) {
                double *rb = raw + (size_t)b * (size_t)(naux * nn);
                if (mf->lowf && nfit == naux) {
                    for (int64_t p = 0; p < naux; p++) {
                        const double sc = (double)mf->scl[p];
                        double *rp = rb + p * nn, *bp = b1 + p * nn;
                        for (int64_t k = 0; k < nn; k++)
                            bp[k] = sc * rp[k];
                    }
                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, nn, 1.0, mf->lowf, naux, b1, nn);
                } else if (mf->rm12) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nn, naux, 1.0, mf->rm12, naux, rb, nn, 0.0, b1, nn);
                } else {
                    break;
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, o, n, 1.0, b1, n, occ, o, 0.0, b1o, o);
                memset(kraw, 0, (size_t)nn * sizeof(double));
                for (int64_t p = 0; p < nfit; p++)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 2.0, b1o + p * n * o, o, bo + p * n * o, o, 1.0,
                        kraw, n);
                double *dst = g1_out + (size_t)b * (size_t)nn;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        dst[i * n + j] -= hyb_x * 0.5 * (kraw[i * n + j] - kraw[j * n + i]);
            }
        }
        free(b1), free(bo), free(b1o), free(kraw);
    }
    free(raw);
    return 0;
}

typedef struct {
    int sh_a, sh_b;
    int64_t a0, b0;
    int nsa, nsb;
} _nmr_pair_t;

typedef struct {
    gdft_grid grid;
    gdft_cosx cx;
    _nmr_pair_t *pairs;
    int64_t npair;
    int ready;
} _nmr_cosx_t;

static void nmr_cosx_free(_nmr_cosx_t *nc) {
    if (!nc)
        return;
    if (nc->ready) {
        gdft_cosx_free(&nc->cx);
        gdft_grid_free(&nc->grid);
    }
    free(nc->pairs);
    memset(nc, 0, sizeof(*nc));
}

static int nmr_cosx_init(_nmr_cosx_t *nc, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int nth) {
    memset(nc, 0, sizeof(*nc));
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci || !ci->ovlp || !ci->rinv || !bl || !w->schwarz)
        return -1;
    double *ovlp = gdft_vec_ints(ci->ovlp, m, m->env, 1, nth);
    if (!ovlp)
        return -1;
    gdft_grid_init_lvl(&nc->grid, m, 1, 0, nth);
    const double ptol = gdft_cosx_pair_tol(job);
    const int st = gdft_cosx_init(&nc->cx, bl, ci, &m->xc_basis, &nc->grid.xc_grid, m->atm, m->natm, m->bas, m->nbas,
        m->env, m->ao_offs, w->schwarz, ovlp, nth, ptol);
    free(ovlp);
    if (st != 0) {
        gdft_grid_free(&nc->grid);
        return -1;
    }
    const int nbas = m->nbas;
    const int64_t maxp = (int64_t)nbas * (int64_t)(nbas + 1) / 2;
    nc->pairs = malloc((size_t)(maxp > 0 ? maxp : 1) * sizeof(_nmr_pair_t));
    if (!nc->pairs) {
        gdft_cosx_free(&nc->cx);
        gdft_grid_free(&nc->grid);
        return -1;
    }
    int64_t np = 0;
    const double sq_tol = ptol * 1e-2;
    for (int i = 0; i < nbas; i++) {
        const int64_t a0 = m->ao_offs[i];
        const int nsa = (int)(m->ao_offs[i + 1] - a0);
        for (int j = i; j < nbas; j++) {
            if (w->schwarz[(int64_t)i * nbas + j] < sq_tol)
                continue;
            const int64_t b0 = m->ao_offs[j];
            const int nsb = (int)(m->ao_offs[j + 1] - b0);
            nc->pairs[np++] = (_nmr_pair_t) { i, j, a0, b0, nsa, nsb };
        }
    }
    nc->npair = np;
    nc->ready = 1;
    return 0;
}

/* Batched COSX exchange for symmetric (via gdft_cosx_tk_batch) or antisymmetric (magnetic CPHF) densities. */
static int nmr_cosx_tk_batch(const _nmr_cosx_t *nc, const gdft_blas *bl, const gdft_cint *ci, const gdft_mol *m,
    const double *P_batch, int64_t cnt, int sym, int nthreads, double *K_batch) {
    if (!nc || !nc->ready || !bl || !ci || !P_batch || !K_batch || cnt <= 0)
        return -1;
    if (sym)
        return gdft_cosx_tk_batch(&nc->cx, bl, ci, &nc->grid.xc_grid, m->atm, m->natm, m->bas, m->nbas, m->env,
            m->env_len, P_batch, cnt, 1, nthreads, K_batch);
    const int64_t n = nc->cx.n, nn = n * n;
    const gdft_xcgrid *grid = &nc->grid.xc_grid;
    const int par_thr = (bl->set_threads || nthreads <= 1) ? (nthreads > 0 ? nthreads : 1) : 1;
    const int saved_thr = (bl->get_threads && par_thr > 1) ? bl->get_threads() : 0;
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
    const size_t cnn = (size_t)(cnt * nn);
    double *K_parts = gdft_scr(3, (size_t)par_thr * cnn * sizeof(double));
    if (!K_parts) {
        if (bl->set_threads && saved_thr > 0 && par_thr > 1)
            bl->set_threads(saved_thr);
        return -1;
    }
    memset(K_parts, 0, (size_t)par_thr * cnn * sizeof(double));
    const int64_t rinv_w = gdft_query_work(ci->rinv, 2, (int *)m->atm, m->natm, (int *)m->bas, m->nbas, (double *)m->env);
    int failed = 0;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(par_thr * 16) * sizeof(int));
#pragma omp parallel num_threads(par_thr)
    {
        int loc_fail = 0;
        const gdft_mark tmark = gdft_arena_mark();
#ifdef _OPENMP
        const int thr = omp_get_thread_num();
#else
        const int thr = 0;
#endif
        double *K_mine = K_parts + (size_t)thr * cnn;
        double *F_blk = gdft_take((size_t)(256 * n) * sizeof(double));
        double *D_sub = gdft_take((size_t)(cnt * n * n) * sizeof(double));
        double *K_sub = gdft_take((size_t)(cnt * n * n) * sizeof(double));
        double *X = gdft_take((size_t)(cnt * n * _NMR_COSX_BLK_NP) * sizeof(double));
        double *Y = gdft_take((size_t)(cnt * n * _NMR_COSX_BLK_NP) * sizeof(double));
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cbuf = gdft_take(256 * sizeof(double));
        double *ccache = rinv_w > 0 ? gdft_take((size_t)rinv_w * sizeof(double)) : NULL;
        if (!F_blk || !D_sub || !K_sub || !X || !Y || !cenv || !cbuf || (rinv_w > 0 && !ccache))
            loc_fail = 1;
        if (cenv)
            memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (loc_fail)
                continue;
            const int64_t na = grid->act[blk], np_tot = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np_tot)
                continue;
            const int64_t h0 = grid->blks[blk];
            const double *phi = grid->cache + grid->offs[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            for (int64_t mu = 0; mu < na; mu++) {
                const double *pm = phi + mu * np_tot;
                double *fm = F_blk + mu * np_tot;
                for (int64_t p = 0; p < np_tot; p++)
                    fm[p] = sqrt(grid->wts[h0 + p]) * pm[p];
            }
            for (int64_t c = 0; c < cnt; c++) {
                const double *Pc = P_batch + c * nn;
                double *Dc = D_sub + c * nn;
                for (int64_t mu = 0; mu < na; mu++)
                    memcpy(Dc + mu * n, Pc + fns[mu] * n, (size_t)n * sizeof(double));
            }
            for (int64_t p0 = 0; p0 < np_tot; p0 += _NMR_COSX_BLK_NP) {
                const int64_t np = np_tot - p0 < _NMR_COSX_BLK_NP ? np_tot - p0 : _NMR_COSX_BLK_NP;
                for (int64_t c = 0; c < cnt; c++) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, np, na, 1.0, D_sub + c * nn, n, F_blk + p0, np_tot,
                        0.0, X + c * n * np, np);
                    memset(Y + c * n * np, 0, (size_t)(n * np) * sizeof(double));
                }
                const double *pts = grid->pts + 3 * (h0 + p0);
                for (int64_t g = 0; g < np; g++) {
                    cenv[4] = pts[3 * g + 0];
                    cenv[5] = pts[3 * g + 1];
                    cenv[6] = pts[3 * g + 2];
                    for (int64_t pi = 0; pi < nc->npair; pi++) {
                        const _nmr_pair_t *pr = &nc->pairs[pi];
                        int shls[2] = { pr->sh_a, pr->sh_b };
                        if (!((_cint_fn)(uintptr_t)ci->rinv)(cbuf, NULL, shls, (int *)m->atm, m->natm, (int *)m->bas,
                                m->nbas, cenv, NULL, ccache))
                            continue;
                        const int same = (pr->sh_a == pr->sh_b);
                        for (int64_t c = 0; c < cnt; c++) {
                            const double *Xc = X + c * n * np;
                            double *Yc = Y + c * n * np;
                            for (int i = 0; i < pr->nsa; i++) {
                                const double xi = Xc[(pr->a0 + i) * np + g];
                                double yi = 0.0;
                                for (int j = 0; j < pr->nsb; j++) {
                                    const double aij = cbuf[j * pr->nsa + i];
                                    Yc[(pr->b0 + j) * np + g] += xi * aij;
                                    if (!same)
                                        yi += Xc[(pr->b0 + j) * np + g] * aij;
                                }
                                if (!same)
                                    Yc[(pr->a0 + i) * np + g] += yi;
                            }
                        }
                    }
                }
                for (int64_t c = 0; c < cnt; c++)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, n, np, 1.0, F_blk + p0, np_tot, Y + c * n * np, np,
                        p0 == 0 ? 0.0 : 1.0, K_sub + c * nn, n);
            }
            for (int64_t c = 0; c < cnt; c++) {
                double *Kmc = K_mine + c * nn;
                const double *Ksc = K_sub + c * nn;
                for (int64_t mu = 0; mu < na; mu++) {
                    double *km = Kmc + fns[mu] * n;
                    const double *ks = Ksc + mu * n;
                    for (int64_t nu = 0; nu < n; nu++)
                        km[nu] += ks[nu];
                }
            }
        }
        gdft_arena_free(tmark);
        fail_pad[thr * 16] = loc_fail;
    }
    for (int t = 0; t < par_thr; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    if (failed)
        return -1;
    const gdft_mark rmark = gdft_arena_mark();
    double *K_raw = gdft_take((size_t)nn * sizeof(double));
    double *K_fit = gdft_take((size_t)nn * sizeof(double));
    if (!K_raw || !K_fit) {
        gdft_arena_free(rmark);
        return -1;
    }
    for (int64_t c = 0; c < cnt; c++) {
        memset(K_raw, 0, (size_t)nn * sizeof(double));
        for (int t = 0; t < par_thr; t++) {
            const double *kp = K_parts + (size_t)t * cnn + c * nn;
            for (int64_t e = 0; e < nn; e++)
                K_raw[e] += kp[e];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, nc->cx.qmat, n, K_raw, n, 0.0, K_fit, n);
        double *out_c = K_batch + c * nn;
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                out_c[i * n + j] = 0.5 * (K_fit[i * n + j] - K_fit[j * n + i]);
    }
    gdft_arena_free(rmark);
    return 0;
}

/* Solve GIAO magnetic-field CPHF equations for U^(B_b) (3, v, o) and S1_oo (3, o, o).
 * Reusable by both GIAO-NMR and GIAO-VCD/ROA. When force_cosx != 0 or COSX is active/above AO crossover,
 * uses seminumerical COSX exchange while preserving exact DF-K fallback. */
int gdft_nmr_cphf(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int force_cosx,
    double *u_vo_out, double *s1_oo_out, double *s1_ao_out) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->giao_irjxp || !ci->igovlp || !ci->igkin || !ci->ignuc || m->nspin != 1)
        return -1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_func fs = *job->func;
    const double hyb_x = (double)fs.hyb_x;
    const double hyb_lr = (double)fs.hyb_lr;

    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    double *s1 = gdft_vec_ints(ci->igovlp, m, env, 3, nth);
    double *l1 = gdft_vec_ints(ci->giao_irjxp, m, env, 3, nth);
    double *t1 = gdft_vec_ints(ci->igkin, m, env, 3, nth);
    double *v1 = gdft_vec_ints(ci->ignuc, m, env, 3, nth);
    if (!s1 || !l1 || !t1 || !v1) {
        free(env), free(s1), free(l1), free(t1), free(v1);
        return -1;
    }
    if (s1_ao_out)
        memcpy(s1_ao_out, s1, (size_t)(3 * nn) * sizeof(double));

    const int64_t fn_3c_ig1 = nmr_sym(job->cartd ? "int3c2e_ig1_cart" : "int3c2e_ig1_sph");

    const gdft_mark amark = gdft_arena_mark();
    double *occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *f1 = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *s1_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *s1_ov = gdft_take((size_t)(3 * o * v) * sizeof(double));
    double *rhs = gdft_take((size_t)(3 * v * o) * sizeof(double));
    double *u_vo = gdft_take((size_t)(3 * v * o) * sizeof(double));
    if (!occ || !virt || !f1 || !tmp || !s1_oo || !s1_ov || !rhs || !u_vo) {
        gdft_arena_free(amark);
        free(env), free(s1), free(l1), free(t1), free(v1);
        return -1;
    }

    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }

    /* 1e magnetic perturbation H^(1),b = 0.5 * giao_irjxp + igkin + ignuc (antisymmetric). */
    for (int64_t k = 0; k < 3 * nn; k++)
        f1[k] = 0.5 * l1[k] + t1[k] + v1[k];
    free(l1), free(t1), free(v1);

    /* Add DF 2e GIAO Fock derivative G^(1),b[D] = J^(1),b[D] - hyb_x K^(1),b[D]. */
    nmr_df_g1(bl, w, m, env, occ, o, hyb_x, fn_3c_ig1, nth, f1);

    /* Transform S1_oo, S1_ov, and F1_vo = Cv^T F1 Co. */
    for (int b = 0; b < 3; b++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, s1 + b * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, s1_oo + b * o * o, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, s1 + b * nn, n, virt, v, 0.0, tmp, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, tmp, v, 0.0, s1_ov + b * o * v, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, f1 + b * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, rhs + b * v * o, o);
        for (int64_t a = 0; a < v; a++)
            for (int64_t i = 0; i < o; i++)
                rhs[b * v * o + a * o + i] += (double)w->eps[i] * s1_ov[b * o * v + i * v + a];
    }

    const int has_dfk = (w->dfb != NULL && !w->df.pack);
    const int want_cosx = (hyb_x != 0.0) && (force_cosx || w->df.pack || !has_dfk || n >= _NMR_COSX_NAO);
    _nmr_cosx_t ncosx = { 0 };
    int use_cosx = 0;
    if (want_cosx && o > 0 && v > 0) {
        if (nmr_cosx_init(&ncosx, w, job, m, nth) == 0)
            use_cosx = 1;
    }

    /* Coupled magnetic CPHF for hybrids/HF (hyb_x != 0 or hyb_lr != 0); exact 1-shot for pure DFT. */
    const int do_coupled = (hyb_x != 0.0 || hyb_lr != 0.0) && (has_dfk || use_cosx) && o > 0 && v > 0;
    if (do_coupled) {
        const gdft_mark cmark = gdft_arena_mark();
        double *right = gdft_take((size_t)(3 * n * o) * sizeof(double));
        double *p_asym = use_cosx ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
        double *ex_d = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *ex_lr = (hyb_lr != 0.0 && w->df_lr.store) ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
        double *k_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *k_mo = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *precond = gdft_take((size_t)(v * o) * sizeof(double));
        double *resid = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *dirn = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *mdir = gdft_take((size_t)(3 * v * o) * sizeof(double));
        if (right && ex_d && k_ao && k_mo && precond && resid && dirn && mdir && (!use_cosx || p_asym)) {
            /* Add -0.5 * K[D1_oo] to RHS, where D1_oo = -2 Co S1_oo Co^T => K[D1_oo] = 2 * K[Co (Co S1_oo)^T]. */
            for (int b = 0; b < 3; b++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, s1_oo + b * o * o, o, 0.0,
                    right + b * n * o, o);
            memset(ex_d, 0, (size_t)(3 * nn) * sizeof(double));
            if (hyb_x != 0.0) {
                if (use_cosx) {
                    for (int b = 0; b < 3; b++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, occ, o, right + b * n * o, o, 0.0, tmp, n);
                        double *pb = p_asym + b * nn;
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                pb[i * n + j] = 0.5 * (tmp[i * n + j] - tmp[j * n + i]);
                    }
                    nmr_cosx_tk_batch(&ncosx, bl, ci, m, p_asym, 3, 0, nth, ex_d);
                } else {
                    gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_d, nth);
                }
            }
            if (ex_lr) {
                memset(ex_lr, 0, (size_t)(3 * nn) * sizeof(double));
                gdft_df_tk(bl, w->df_lr.store, w->df_lr.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_lr, nth);
            }
            for (int b = 0; b < 3; b++) {
                for (int64_t k = 0; k < nn; k++) {
                    double kv = hyb_x * ex_d[b * nn + k] + (ex_lr ? hyb_lr * ex_lr[b * nn + k] : 0.0);
                    k_ao[b * nn + k] = 2.0 * kv;
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, k_ao + b * nn, n, occ, o, 0.0, tmp, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, -0.5, virt, v, tmp, o, 1.0, rhs + b * v * o, o);
            }

            /* Preconditioned CG for (A - B)_imag U = -rhs, where A_imag(U) = gap*U - 0.5 * K_vo[D1_ov(U)]. */
            const int64_t vo = v * o;
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++) {
                    const double g = (double)(w->eps[o + a] - w->eps[i]);
                    precond[a * o + i] = g > _NMR_GAP_CUT ? 1.0 / g : 0.0;
                }
            memset(u_vo, 0, (size_t)(3 * vo) * sizeof(double));
            double gamma[3] = { 0.0, 0.0, 0.0 }, rhs_max = 0.0;
            for (int b = 0; b < 3; b++) {
                double g0 = 0.0;
                for (int64_t k = 0; k < vo; k++) {
                    const double r0 = -rhs[b * vo + k];
                    const double ar = fabs(r0);
                    if (ar > rhs_max)
                        rhs_max = ar;
                    resid[b * vo + k] = r0;
                    dirn[b * vo + k] = r0 * precond[k];
                    g0 += r0 * dirn[b * vo + k];
                }
                gamma[b] = g0;
            }
            const double nmr_tol = _NMR_CPHF_TOL * (1.0 + rhs_max);
            for (int it = 0; it < _NMR_CPHF_MAXIT; it++) {
                double rmax = 0.0;
                for (int64_t k = 0; k < 3 * vo; k++) {
                    const double ar = fabs(resid[k]);
                    if (ar > rmax)
                        rmax = ar;
                }
                if (rmax <= nmr_tol)
                    break;
                for (int b = 0; b < 3; b++)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, virt, v, dirn + b * vo, o, 0.0,
                        right + b * n * o, o);
                memset(ex_d, 0, (size_t)(3 * nn) * sizeof(double));
                if (hyb_x != 0.0) {
                    if (use_cosx) {
                        for (int b = 0; b < 3; b++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, right + b * n * o, o, occ, o, 0.0, tmp, n);
                            double *pb = p_asym + b * nn;
                            for (int64_t i = 0; i < n; i++)
                                for (int64_t j = 0; j < n; j++)
                                    pb[i * n + j] = tmp[i * n + j] - tmp[j * n + i];
                        }
                        nmr_cosx_tk_batch(&ncosx, bl, ci, m, p_asym, 3, 0, nth, ex_d);
                    } else {
                        gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_d, nth);
                    }
                }
                if (ex_lr) {
                    memset(ex_lr, 0, (size_t)(3 * nn) * sizeof(double));
                    gdft_df_tk(bl, w->df_lr.store, w->df_lr.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_lr, nth);
                }
                for (int b = 0; b < 3; b++) {
                    if (use_cosx) {
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++) {
                                const double kv = hyb_x * ex_d[b * nn + i * n + j]
                                    + (ex_lr ? hyb_lr * (ex_lr[b * nn + j * n + i] - ex_lr[b * nn + i * n + j]) : 0.0);
                                k_ao[b * nn + i * n + j] = 2.0 * kv;
                            }
                    } else {
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++) {
                                const double mij = hyb_x * ex_d[b * nn + i * n + j]
                                    + (ex_lr ? hyb_lr * ex_lr[b * nn + i * n + j] : 0.0);
                                const double mji = hyb_x * ex_d[b * nn + j * n + i]
                                    + (ex_lr ? hyb_lr * ex_lr[b * nn + j * n + i] : 0.0);
                                /* K[D1_ov] = 2 * (M^T - M) */
                                k_ao[b * nn + i * n + j] = 2.0 * (mji - mij);
                            }
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, k_ao + b * nn, n, occ, o, 0.0, tmp, o);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, k_mo + b * vo, o);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t i = 0; i < o; i++) {
                            const double g = (double)(w->eps[o + a] - w->eps[i]);
                            const int64_t idx = b * vo + a * o + i;
                            mdir[idx] = g * dirn[idx] - 0.5 * k_mo[idx];
                        }
                }
                gdft_bpcg_step(vo, precond, mdir, 1e-30, u_vo, resid, dirn, gamma);
            }
        }
        gdft_arena_free(cmark);
    } else {
        for (int b = 0; b < 3; b++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++) {
                    const double gap = (double)(w->eps[o + a] - w->eps[i]);
                    u_vo[b * v * o + a * o + i] = gap > _NMR_GAP_CUT ? -rhs[b * v * o + a * o + i] / gap : 0.0;
                }
    }
    nmr_cosx_free(&ncosx);

    if (u_vo_out)
        memcpy(u_vo_out, u_vo, (size_t)(3 * v * o) * sizeof(double));
    if (s1_oo_out)
        memcpy(s1_oo_out, s1_oo, (size_t)(3 * o * o) * sizeof(double));

    gdft_arena_free(amark);
    free(s1);
    free(env);
    return 0;
}

int gdft_nmr_run_ext(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int force_cosx, gdft_spec *spec) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->giao_irjxp || !ci->prinvxp || !ci->igovlp || !ci->igkin || !ci->ignuc || m->nspin != 1)
        return -1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    const gdft_mark amark = gdft_arena_mark();
    double *occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *s1_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *u_vo = gdft_take((size_t)(3 * v * o) * sizeof(double));
    double *d1_ao = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *d1_2x = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *d_ov = gdft_take((size_t)nn * sizeof(double));
    double *d_oo = gdft_take((size_t)nn * sizeof(double));
    double *dia_int = gdft_take((size_t)(9 * nn) * sizeof(double));
    if (!occ || !virt || !tmp || !s1_oo || !u_vo || !d1_ao || !d1_2x || !d_ov || !d_oo || !dia_int) {
        gdft_arena_free(amark);
        free(env);
        return -1;
    }

    if (gdft_nmr_cphf(w, job, m, force_cosx, u_vo, s1_oo, NULL) != 0) {
        gdft_arena_free(amark);
        free(env);
        return -1;
    }

    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }

    /* Form antisymmetric perturbed density D1^b = 2*(Cv U_vo Co^T - Co U_vo^T Cv^T) - 2*Co S1_oo Co^T. */
    for (int b = 0; b < 3; b++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, virt, v, u_vo + b * v * o, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp, o, occ, o, 0.0, d_ov, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, s1_oo + b * o * o, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp, o, occ, o, 0.0, d_oo, n);
        double *dst = d1_ao + b * nn;
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                dst[i * n + j] = 2.0 * (d_ov[i * n + j] - d_ov[j * n + i] - d_oo[i * n + j]);
    }
    for (int64_t k = 0; k < 3 * nn; k++)
        d1_2x[k] = 2.0 * d1_ao[k];

    const int64_t fn_a01gp = nmr_sym(job->cartd ? "int1e_a01gp_cart" : "int1e_a01gp_sph");

    /* Per-atom shielding tensor: diamagnetic (-2*giao_a11 + a01gp) + paramagnetic (prinvxp) via gdft_nmr_contract. */
    for (int a = 0; a < m->natm && a < _NMR_MAXATM; a++) {
        env[4] = m->xyz_d[3 * a + 0]; /* PTR_RINV_ORIG = 4..6 in libcint */
        env[5] = m->xyz_d[3 * a + 1];
        env[6] = m->xyz_d[3 * a + 2];
        double *a11 = ci->giao_a11 ? gdft_vec_ints(ci->giao_a11, m, env, 9, nth) : NULL;
        double *a01 = fn_a01gp ? gdft_vec_ints(fn_a01gp, m, env, 9, nth) : NULL;
        double *pso = gdft_vec_ints(ci->prinvxp, m, env, 3, nth);
        if (pso) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const int64_t src_off = (int64_t)(j * 3 + i) * nn;
                    const int64_t dst_off = (int64_t)(i * 3 + j) * nn;
                    for (int64_t k = 0; k < nn; k++)
                        dia_int[dst_off + k] = (a11 ? -2.0 * a11[src_off + k] : 0.0) + (a01 ? a01[src_off + k] : 0.0);
                }
            double tensor[9], iso_f = 0.0, aniso_f = 0.0;
            /* gdft_nmr_contract computes ppm * (Tr(dia_int[i,j]*D) - 0.5*Tr(pso[i]*d1_2x[j]^T)) = ppm*(dia - para). */
            gdft_nmr_contract(n, _NMR_PPM, dia_int, w->D_f, pso, d1_2x, tensor);
            if (gdft_tensor_inv(bl, tensor, &iso_f, &aniso_f, 1) == 0) {
                spec->nmr_iso[a] = iso_f;
                spec->nmr_aniso[a] = aniso_f;
            }
        }
        free(a11), free(a01), free(pso);
    }
    gdft_arena_free(amark);
    free(env);
    return 0;
}

int gdft_nmr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    return gdft_nmr_run_ext(w, job, m, 0, spec);
}
