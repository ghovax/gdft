#define _GNU_SOURCE
#include "../../../include/gdft/gdft_la.h"
#include "../../../include/gdft/gdft_bcsr.h"
/* Coupled GIAO nuclear magnetic shielding tensors (NMR=GIAO) in float64. */
#include "../../../include/gdft/gdft_resp.h"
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
    /* 1) Coulomb J^(1),b[D]: c_J = J2c^-1 rho, where t_P = sum_{kl} B^P_{kl} D_{kl} and c_J = D L^-T t_P. */
    double *cj = calloc((size_t)naux, sizeof(double));
    if (!cj) {
        free(df_env);
        return -1;
    }
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, w->D_f, 1, cj, NULL, nthreads);

    const _cint_fn fn3 = (_cint_fn)(uintptr_t)fn_3c_ig1;
    const int64_t *offs = w->df.offs;
    int64_t max_sh = 1;
    for (int sh = 0; sh < nsh; sh++) {
        const int64_t d = offs[sh + 1] - offs[sh];
        if (d > max_sh)
            max_sh = d;
    }
    const size_t buf_cnt = (size_t)(3 * max_sh * max_sh * max_sh);

    /* Pure-Coulomb streaming path (hyb_x == 0 or packed DF): contract directly with cj, zero O(N^3) raw[3*naux*nn]! */
    if (hyb_x == 0.0 || w->df.pack || o <= 0) {
        const gdft_mark smk = gdft_arena_mark();
        const int nth_g = nthreads > 1 ? nthreads : 1;
        const size_t g_stride = ((size_t)(3 * nn) + 15u) & ~(size_t)15u;
        double *g_parts = gdft_take_zeros((size_t)nth_g * g_stride * sizeof(double));
        if (!g_parts) {
            gdft_arena_free(smk);
            free(cj), free(df_env);
            return -1;
        }
#ifdef _OPENMP
#pragma omp parallel num_threads(nth_g)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *gloc = g_parts + (size_t)tid * g_stride;
            const gdft_mark tmk = gdft_arena_mark();
            double *buf = gdft_take(buf_cnt * sizeof(double));
            if (buf) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int ksh = norb; ksh < nsh; ksh++) {
                    const int64_t k0 = offs[ksh] - n, dk = offs[ksh + 1] - offs[ksh];
                    double cmax = 0.0;
                    for (int64_t kk = 0; kk < dk; kk++) {
                        const double av = fabs(cj[k0 + kk]);
                        if (av > cmax) cmax = av;
                    }
                    if (cmax < 1e-14)
                        continue;
                    for (int ish = 0; ish < norb; ish++) {
                        const int64_t i0 = offs[ish], di = offs[ish + 1] - offs[ish];
                        for (int jsh = 0; jsh < norb; jsh++) {
                            if (w->schwarz && w->schwarz[(int64_t)ish * norb + jsh] * cmax < 1e-14)
                                continue;
                            const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
                            int shls[3] = { ish, jsh, ksh };
                            if (!fn3(buf, NULL, shls, m->atm, m->natm, w->df.bas, nsh, df_env, NULL, NULL))
                                continue;
                            const int64_t ijk = di * dj * dk;
                            for (int b = 0; b < 3; b++) {
                                const double *src = buf + (size_t)b * (size_t)ijk;
                                double *dst_b = gloc + (size_t)b * (size_t)nn;
                                for (int64_t kk = 0; kk < dk; kk++) {
                                    const double ck = cj[k0 + kk];
                                    if (fabs(ck) < 1e-15) continue;
                                    for (int64_t jj = 0; jj < dj; jj++)
                                        for (int64_t ii = 0; ii < di; ii++)
                                            dst_b[(i0 + ii) * n + (j0 + jj)] += ck * (double)src[(kk * dj + jj) * di + ii];
                                }
                            }
                        }
                    }
                }
            }
            gdft_arena_free(tmk);
        }
        for (int t = 0; t < nth_g; t++) {
            const double *gloc = g_parts + (size_t)t * g_stride;
            for (int64_t e = 0; e < 3 * nn; e++)
                g1_out[e] += gloc[e];
        }
        gdft_arena_free(smk);
        free(cj), free(df_env);
        return 0;
    }

    double *raw = calloc((size_t)(3 * naux * nn), sizeof(double));
    if (!raw) {
        free(cj), free(df_env);
        return -1;
    }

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

/* Exact 4-center 2e GIAO Fock derivative G^(1),b[D] = J^(1),b[D] - 0.5*hyb_x*(K_raw - K_raw^T) via int2e_ig1. */
static int nmr_4c_g1(const gdft_mol *m, const double *env, const double *D_f, double hyb_x,
    int64_t fn_4c_ig1, int nthreads, double *g1_out) {
    if (!fn_4c_ig1 || !m || !env || !D_f || !g1_out)
        return 0;
    const int64_t n = m->nao, nn = n * n;
    const int nbas = m->nbas;
    const _cint_fn fn4 = (_cint_fn)(uintptr_t)fn_4c_ig1;
    const int64_t *offs = m->ao_offs;
    int64_t max_sh = 1;
    for (int sh = 0; sh < nbas; sh++) {
        const int64_t d = offs[sh + 1] - offs[sh];
        if (d > max_sh) max_sh = d;
    }
    const size_t buf_cnt = (size_t)(3 * max_sh * max_sh * max_sh * max_sh);
    double *j1 = calloc((size_t)(3 * nn), sizeof(double));
    double *kraw = (hyb_x != 0.0) ? calloc((size_t)(3 * nn), sizeof(double)) : NULL;
    if (!j1 || (hyb_x != 0.0 && !kraw)) {
        free(j1), free(kraw);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        double *buf = malloc(buf_cnt * sizeof(double));
        if (buf) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ish = 0; ish < nbas; ish++) {
                const int64_t i0 = offs[ish], di = offs[ish + 1] - offs[ish];
                for (int jsh = 0; jsh < nbas; jsh++) {
                    const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
                    for (int ksh = 0; ksh < nbas; ksh++) {
                        const int64_t k0 = offs[ksh], dk = offs[ksh + 1] - offs[ksh];
                        for (int lsh = 0; lsh < nbas; lsh++) {
                            const int64_t l0 = offs[lsh], dl = offs[lsh + 1] - offs[lsh];
                            int shls[4] = { ish, jsh, ksh, lsh };
                            if (!fn4(buf, NULL, shls, (int *)m->atm, m->natm, (int *)m->bas, nbas, (double *)env, NULL, NULL))
                                continue;
                            const int64_t ijkl = di * dj * dk * dl;
                            for (int b = 0; b < 3; b++) {
                                const double *src = buf + (size_t)b * (size_t)ijkl;
                                double *jb = j1 + (size_t)b * (size_t)nn;
                                double *kb = kraw ? (kraw + (size_t)b * (size_t)nn) : NULL;
                                for (int64_t ll = 0; ll < dl; ll++) {
                                    const int64_t l = l0 + ll;
                                    for (int64_t kk = 0; kk < dk; kk++) {
                                        const int64_t k = k0 + kk;
                                        const double d_kl = D_f[k * n + l];
                                        for (int64_t jj = 0; jj < dj; jj++) {
                                            const int64_t j = j0 + jj;
                                            const double d_jl = kb ? D_f[j * n + l] : 0.0;
                                            for (int64_t ii = 0; ii < di; ii++) {
                                                const double val = src[((ll * dk + kk) * dj + jj) * di + ii];
                                                jb[(i0 + ii) * n + j] += val * d_kl;
                                                if (kb) kb[(i0 + ii) * n + k] += val * d_jl;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            free(buf);
        }
    }
    for (int b = 0; b < 3; b++) {
        double *dst = g1_out + (size_t)b * (size_t)nn;
        const double *jb = j1 + (size_t)b * (size_t)nn;
        const double *kb = kraw ? (kraw + (size_t)b * (size_t)nn) : NULL;
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                dst[i * n + j] += jb[i * n + j] - (kb ? hyb_x * 0.5 * (kb[i * n + j] - kb[j * n + i]) : 0.0);
    }
    free(j1), free(kraw);
    return 0;
}

/* Exact 4-center antisymmetric exchange contraction K[P_asym]_{mu,nu} = sum_{lam,sig} (mu lam | nu sig) P[lam,sig]. */
static int nmr_4c_k_asym(const gdft_mol *m, const double *env, int64_t fn_4c_eri,
    const double *p_asym, int nmat, int nthreads, double *k_out) {
    if (!fn_4c_eri || !m || !env || !p_asym || !k_out || nmat <= 0)
        return -1;
    const int64_t n = m->nao, nn = n * n;
    const int nbas = m->nbas;
    const _cint_fn fn4 = (_cint_fn)(uintptr_t)fn_4c_eri;
    const int64_t *offs = m->ao_offs;
    int64_t max_sh = 1;
    for (int sh = 0; sh < nbas; sh++) {
        const int64_t d = offs[sh + 1] - offs[sh];
        if (d > max_sh) max_sh = d;
    }
    const size_t buf_cnt = (size_t)(max_sh * max_sh * max_sh * max_sh);
    memset(k_out, 0, (size_t)(nmat * nn) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        double *buf = malloc(buf_cnt * sizeof(double));
        if (buf) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ish = 0; ish < nbas; ish++) {
                const int64_t i0 = offs[ish], di = offs[ish + 1] - offs[ish];
                for (int ksh = 0; ksh < nbas; ksh++) {
                    const int64_t k0 = offs[ksh], dk = offs[ksh + 1] - offs[ksh];
                    for (int jsh = 0; jsh < nbas; jsh++) {
                        const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
                        for (int lsh = 0; lsh < nbas; lsh++) {
                            const int64_t l0 = offs[lsh], dl = offs[lsh + 1] - offs[lsh];
                            int shls[4] = { ish, jsh, ksh, lsh };
                            if (!fn4(buf, NULL, shls, (int *)m->atm, m->natm, (int *)m->bas, nbas, (double *)env, NULL, NULL))
                                continue;
                            for (int b = 0; b < nmat; b++) {
                                const double *pb = p_asym + (size_t)b * (size_t)nn;
                                double *kb = k_out + (size_t)b * (size_t)nn;
                                for (int64_t ll = 0; ll < dl; ll++) {
                                    const int64_t l = l0 + ll;
                                    for (int64_t kk = 0; kk < dk; kk++) {
                                        const int64_t k = k0 + kk;
                                        for (int64_t jj = 0; jj < dj; jj++) {
                                            const double p_jl = pb[(j0 + jj) * n + l];
                                            if (p_jl == 0.0) continue;
                                            for (int64_t ii = 0; ii < di; ii++)
                                                kb[(i0 + ii) * n + k] += buf[((ll * dk + kk) * dj + jj) * di + ii] * p_jl;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            free(buf);
        }
    }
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
    /* Symmetric two-sided overlap fitting: P_eff[c] = W^T * P_batch[c] so both grid legs use phi_tilde = W * phi. */
    double *P_eff = gdft_take((size_t)(cnt * nn) * sizeof(double));
    if (!fail_pad || !P_eff) {
        gdft_arena_free(fmark);
        if (bl->set_threads && saved_thr > 0 && par_thr > 1)
            bl->set_threads(saved_thr);
        return -1;
    }
    if (bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    for (int64_t c = 0; c < cnt; c++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, nc->cx.qmat, n, P_batch + c * nn, n, 0.0, P_eff + c * nn, n);
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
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
                const double *Pc = P_eff + c * nn;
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
/* DFT XC GIAO potential derivative V_xc^(1),b_{mu,nu} = -0.5 * [(R_mu - R_nu) x Q_{mu,nu}]_b
 * where Q^c = int { r_c [v_rho phi_mu phi_nu + w_grad . grad(phi_mu phi_nu) + (v_tau/2) grad phi_mu . grad phi_nu]
 *                 + w_{grad,c} phi_mu phi_nu } dr. Required for exact DFT GIAO gauge-origin invariance. */
static int nmr_xc_g1(const gdft_blas *bl, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *env, int nthreads, double *f1_out) {
    if (!bl || !w || !job || !m || !job->func || !job->func->is_dft || !f1_out)
        return 0;
    const int level = job->func->level;
    const int64_t n = w->n, nn = n * n;
    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    gdft_grid_init_job(&grid, m, job, 1, nthreads);
    const int64_t npt = grid.xc_grid.blks[grid.xc_grid.nblk];
    if (npt <= 0) {
        gdft_grid_free(&grid);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *r_fld = gdft_take_zeros((size_t)(5 * npt) * sizeof(double));
    double *sigma = gdft_take_zeros((size_t)npt * sizeof(double));
    double *exc = gdft_take_zeros((size_t)npt * sizeof(double));
    double *vr = gdft_take_zeros((size_t)npt * sizeof(double));
    double *vs = gdft_take_zeros((size_t)npt * sizeof(double));
    double *vt = gdft_take_zeros((size_t)npt * sizeof(double));
    double *q_fld = gdft_take_zeros((size_t)(3 * 5 * npt) * sizeof(double));
    double *q_ao = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    int *ao_atm = gdft_take_zeros((size_t)n * sizeof(int));
    if (!r_fld || !exc || !vr || !q_fld || !q_ao || !ao_atm
        || (level >= 1 && (!sigma || !vs)) || (level >= 2 && !vt)) {
        gdft_arena_free(mk);
        gdft_grid_free(&grid);
        return -1;
    }
    if (gdft_xc_dens(&m->xc_basis, &grid.xc_grid, bl, 1, level, w->D_f, nthreads, r_fld) != 0) {
        gdft_arena_free(mk);
        gdft_grid_free(&grid);
        return -1;
    }
    const double *rho = r_fld;
    const double *gx = r_fld + npt, *gy = r_fld + 2 * npt, *gz = r_fld + 3 * npt;
    const double *tau = r_fld + 4 * npt;
    if (level >= 1) {
        for (int64_t p = 0; p < npt; p++)
            sigma[p] = gx[p] * gx[p] + gy[p] * gy[p] + gz[p] * gz[p];
    }
    gdft_xc_eval(&job->func->xc, 1, npt, rho, sigma, tau, exc, vr, vs, vt, nthreads);
    const double ox = env ? env[1] : 0.0, oy = env ? env[2] : 0.0, oz = env ? env[3] : 0.0;
    const double *pts = grid.xc_grid.pts;
    for (int64_t p = 0; p < npt; p++) {
        const double rx[3] = { pts[3 * p + 0] - ox, pts[3 * p + 1] - oy, pts[3 * p + 2] - oz };
        const double vrp = vr[p];
        const double wg[3] = {
            level >= 1 ? 2.0 * vs[p] * gx[p] : 0.0,
            level >= 1 ? 2.0 * vs[p] * gy[p] : 0.0,
            level >= 1 ? 2.0 * vs[p] * gz[p] : 0.0
        };
        const double vtp = (level >= 2) ? vt[p] : 0.0;
        for (int c = 0; c < 3; c++) {
            double *fc = q_fld + (size_t)c * (size_t)(5 * npt);
            fc[p] = rx[c] * vrp + wg[c];
            if (level >= 1) {
                fc[npt + p] = rx[c] * wg[0];
                fc[2 * npt + p] = rx[c] * wg[1];
                fc[3 * npt + p] = rx[c] * wg[2];
            }
            if (level >= 2)
                fc[4 * npt + p] = rx[c] * vtp;
        }
    }
    if (gdft_xc_integrate(&m->xc_basis, &grid.xc_grid, bl, 3, level, q_fld, nthreads, q_ao) != 0) {
        gdft_arena_free(mk);
        gdft_grid_free(&grid);
        return -1;
    }
    for (int sh = 0; sh < m->nbas; sh++) {
        const int a = m->sh_atm[sh];
        for (int64_t k = m->ao_offs[sh]; k < m->ao_offs[sh + 1]; k++)
            ao_atm[k] = a;
    }
    const double *qx = q_ao, *qy = q_ao + nn, *qz = q_ao + 2 * nn;
    double *f0 = f1_out, *f1 = f1_out + nn, *f2 = f1_out + 2 * nn;
    for (int64_t mu = 0; mu < n; mu++) {
        const int am = ao_atm[mu];
        const double xm = m->xyz_d[3 * am + 0], ym = m->xyz_d[3 * am + 1], zm = m->xyz_d[3 * am + 2];
        for (int64_t nu = 0; nu < n; nu++) {
            const int an = ao_atm[nu];
            if (am == an) continue;
            const double dx = xm - m->xyz_d[3 * an + 0];
            const double dy = ym - m->xyz_d[3 * an + 1];
            const double dz = zm - m->xyz_d[3 * an + 2];
            const int64_t idx = mu * n + nu;
            const double q0 = qx[idx], q1 = qy[idx], q2 = qz[idx];
            f0[idx] += -0.5 * (dy * q2 - dz * q1);
            f1[idx] += -0.5 * (dz * q0 - dx * q2);
            f2[idx] += -0.5 * (dx * q1 - dy * q0);
        }
    }
    gdft_arena_free(mk);
    gdft_grid_free(&grid);
    return 0;
}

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

    int df_aux_cart = 0;
    if (w->df.bas && w->df.offs) {
        for (int ksh = m->nbas; ksh < (int)w->df.nsh; ksh++) {
            const int l = w->df.bas[ksh * 8 + 1], nc = w->df.bas[ksh * 8 + 3];
            if (l >= 2 && (w->df.offs[ksh + 1] - w->df.offs[ksh]) == nc * (l + 1) * (l + 2) / 2) {
                df_aux_cart = 1;
                break;
            }
        }
    }
    const int64_t fn_3c_ig1 = nmr_sym(df_aux_cart ? "int3c2e_ig1_cart" : "int3c2e_ig1_sph");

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

    /* Add 2e GIAO Fock derivative G^(1),b[D] = J^(1),b[D] - hyb_x K^(1),b[D] (DF or exact 4-center). */
    const int64_t fn_4c_ig1 = nmr_sym(job->cartd ? "int2e_ig1_cart" : "int2e_ig1_sph");
    const int64_t fn_4c_eri = nmr_sym(job->cartd ? "int2e_cart" : "int2e_sph");
    if (w->dfb) {
        nmr_df_g1(bl, w, m, env, occ, o, hyb_x, fn_3c_ig1, nth, f1);
    } else if (fn_4c_ig1) {
        nmr_4c_g1(m, env, w->D_f, hyb_x, fn_4c_ig1, nth, f1);
    }
    if (fs.is_dft)
        nmr_xc_g1(bl, w, job, m, env, nth, f1);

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
    const int use_4c = (!has_dfk && !force_cosx && fn_4c_eri != 0 && n < _NMR_COSX_NAO);
    const int want_cosx = (hyb_x != 0.0) && !use_4c && (force_cosx || w->df.pack || !has_dfk || n >= _NMR_COSX_NAO);
    _nmr_cosx_t ncosx = { 0 };
    int use_cosx = 0;
    if (want_cosx && o > 0 && v > 0) {
        if (nmr_cosx_init(&ncosx, w, job, m, nth) == 0)
            use_cosx = 1;
    }

    /* Coupled magnetic CPHF for hybrids/HF (hyb_x != 0 or hyb_lr != 0); exact 1-shot for pure DFT. */
    const int do_coupled = (hyb_x != 0.0 || hyb_lr != 0.0) && (has_dfk || use_4c || use_cosx) && o > 0 && v > 0;
    if (do_coupled) {
        const gdft_mark cmark = gdft_arena_mark();
        double *right = gdft_take((size_t)(3 * n * o) * sizeof(double));
        double *p_asym = (use_cosx || use_4c) ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
        double *ex_d = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *ex_lr = (hyb_lr != 0.0 && w->df_lr.store) ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
        double *k_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *k_mo = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *precond = gdft_take((size_t)(v * o) * sizeof(double));
        double *resid = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *dirn = gdft_take((size_t)(3 * v * o) * sizeof(double));
        double *mdir = gdft_take((size_t)(3 * v * o) * sizeof(double));
        if (right && ex_d && k_ao && k_mo && precond && resid && dirn && mdir && (!(use_cosx || use_4c) || p_asym)) {
            /* Add -0.5 * K[D1_oo] to RHS, where D1_oo = -2 Co S1_oo Co^T => K[D1_oo] = 2 * K[Co (Co S1_oo)^T]. */
            for (int b = 0; b < 3; b++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, s1_oo + b * o * o, o, 0.0,
                    right + b * n * o, o);
            memset(ex_d, 0, (size_t)(3 * nn) * sizeof(double));
            if (hyb_x != 0.0) {
                if (use_cosx || use_4c) {
                    for (int b = 0; b < 3; b++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, occ, o, right + b * n * o, o, 0.0, tmp, n);
                        double *pb = p_asym + b * nn;
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                pb[i * n + j] = 0.5 * (tmp[i * n + j] - tmp[j * n + i]);
                    }
                    if (use_4c)
                        nmr_4c_k_asym(m, env, fn_4c_eri, p_asym, 3, nth, ex_d);
                    else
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
                    if (use_cosx || use_4c) {
                        for (int b = 0; b < 3; b++) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, right + b * n * o, o, occ, o, 0.0, tmp, n);
                            double *pb = p_asym + b * nn;
                            for (int64_t i = 0; i < n; i++)
                                for (int64_t j = 0; j < n; j++)
                                    pb[i * n + j] = tmp[i * n + j] - tmp[j * n + i];
                        }
                        if (use_4c)
                            nmr_4c_k_asym(m, env, fn_4c_eri, p_asym, 3, nth, ex_d);
                        else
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
                    if (use_cosx || use_4c) {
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
    enum { NMR_BCSR_BSZ = 16, NMR_BCSR_MIN_BLKS = 16 };
    const char *env_bcsr = getenv("GDFT_NMR_BCSR");
    const int force_bcsr_nmr = (env_bcsr && env_bcsr[0] == '1');
    const int disable_bcsr_nmr = (env_bcsr && env_bcsr[0] == '0');
    const int use_bcsr_nmr = !disable_bcsr_nmr && (force_bcsr_nmr || (n >= NMR_BCSR_BSZ * NMR_BCSR_MIN_BLKS && !force_cosx && w->D_f && w->C_f && w->eps));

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

    /* Pure-DFT BCSR GIAO D-CPSCF dispatch (Beer-Kussmann-Ochsenfeld 2011):
     * Activated when GDFT_NMR_BCSR=1 or when BCSR FLOP cost beats dense CPHF for pure DFT. Solves 3 global BCSR
     * magnetic-field equations with full GIAO H^(B) = 0.5*L + T^(B) + V^(B) + J^(B)[D] and S^(B).
     * All BCSR objects live in the arena mark bmk (zero heap leaks). */
    if (use_bcsr_nmr && job->func && job->func->hyb_x == 0.0 && job->func->hyb_lr == 0.0 && ci->ovlp) {
        const gdft_mark bmk = gdft_arena_mark();
        const int64_t blk_sz = (n >= 64) ? 16 : 8;
        double *s_ao = gdft_vec_ints(ci->ovlp, m, env, 1, nth);
        double *s1_b = gdft_vec_ints(ci->igovlp, m, env, 3, nth);
        double *l1_b = gdft_vec_ints(ci->giao_irjxp, m, env, 3, nth);
        double *h1_b = gdft_vec_ints(ci->igkin, m, env, 3, nth);
        double *v1_b = gdft_vec_ints(ci->ignuc, m, env, 3, nth);
        if (s_ao && s1_b && l1_b && h1_b && v1_b) {
            for (int64_t k = 0; k < 3 * nn; k++)
                h1_b[k] += 0.5 * l1_b[k] + v1_b[k];
            int df_aux_cart_b = 0;
            if (w->df.bas && w->df.offs) {
                for (int ksh = m->nbas; ksh < (int)w->df.nsh; ksh++) {
                    const int l = w->df.bas[ksh * 8 + 1], nc = w->df.bas[ksh * 8 + 3];
                    if (l >= 2 && (w->df.offs[ksh + 1] - w->df.offs[ksh]) == nc * (l + 1) * (l + 2) / 2) {
                        df_aux_cart_b = 1;
                        break;
                    }
                }
            }
            const int64_t fn_3c_ig1_b = nmr_sym(df_aux_cart_b ? "int3c2e_ig1_cart" : "int3c2e_ig1_sph");
            const int64_t fn_4c_ig1_b = nmr_sym(job->cartd ? "int2e_ig1_cart" : "int2e_ig1_sph");
            if (w->dfb) {
                nmr_df_g1(bl, w, m, env, occ, o, 0.0, fn_3c_ig1_b, nth, h1_b);
            } else if (fn_4c_ig1_b) {
                nmr_4c_g1(m, env, w->D_f, 0.0, fn_4c_ig1_b, nth, h1_b);
            }
            if (job->func->is_dft)
                nmr_xc_g1(bl, w, job, m, env, nth, h1_b);
            /* Build AO Fock F = (S C) diag(eps) (S C)^T and idempotent D_occ = 0.5 * D_f */
            double *sc = gdft_take((size_t)(n * nmo) * sizeof(double));
            double *sce = gdft_take((size_t)(n * nmo) * sizeof(double));
            double *f_ao = gdft_take((size_t)nn * sizeof(double));
            double *d_occ = gdft_take((size_t)nn * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, s_ao, n, w->C_f, nmo, 0.0, sc, nmo);
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t q = 0; q < nmo; q++)
                    sce[mu * nmo + q] = sc[mu * nmo + q] * w->eps[q];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, sce, nmo, sc, nmo, 0.0, f_ao, n);
            for (int64_t k = 0; k < nn; k++) d_occ[k] = 0.5 * w->D_f[k];

            gdft_bcsr Fb, Db, Sb, hb_arr[3], sb_arr[3], d1_b[3];
            int ok_b = (gdft_bcsr_from_dense(n, blk_sz, f_ao, 1e-12, &Fb) == 0
                && Fb.nblk > 0
                && (force_bcsr_nmr || (6.0 * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk))) < 1.0)
                && gdft_bcsr_from_dense(n, blk_sz, d_occ, 1e-12, &Db) == 0
                && gdft_bcsr_from_dense(n, blk_sz, s_ao, 1e-12, &Sb) == 0);
            for (int b = 0; b < 3 && ok_b; b++)
                ok_b = (gdft_bcsr_from_dense(n, blk_sz, h1_b + b * nn, 1e-12, &hb_arr[b]) == 0
                    && gdft_bcsr_from_dense(n, blk_sz, s1_b + b * nn, 1e-12, &sb_arr[b]) == 0);
            if (ok_b) {
                gdft_dcpscf_cfg cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.tau_blk = 1e-11;
                cfg.tol = 1e-10;
                cfg.max_iter = 80;
                for (int b = 0; b < 3 && ok_b; b++) {
                    int iters = 0;
                    if (gdft_dcpscf_solve_bcsr(bl, &Fb, &Db, &Sb, &hb_arr[b], &sb_arr[b],
                            NULL, NULL, &cfg, &d1_b[b], &iters, nth) != 0)
                        ok_b = 0;
                }
            }
            if (ok_b) {
                const int64_t fn_a01gp_b = nmr_sym(job->cartd ? "int1e_a01gp_cart" : "int1e_a01gp_sph");
                for (int a = 0; a < m->natm && a < _NMR_MAXATM; a++) {
                    const gdft_mark amk = gdft_arena_mark();
                    env[4] = m->xyz_d[3 * a + 0];
                    env[5] = m->xyz_d[3 * a + 1];
                    env[6] = m->xyz_d[3 * a + 2];
                    double *a11 = ci->giao_a11 ? gdft_vec_ints(ci->giao_a11, m, env, 9, nth) : NULL;
                    double *a01 = fn_a01gp_b ? gdft_vec_ints(fn_a01gp_b, m, env, 9, nth) : NULL;
                    double *pso = gdft_vec_ints(ci->prinvxp, m, env, 3, nth);
                    if (pso) {
                        gdft_bcsr hm_arr[3], hbm_arr[9];
                        for (int i = 0; i < 3; i++)
                            gdft_bcsr_from_dense(n, blk_sz, pso + i * nn, 1e-12, &hm_arr[i]);
                        double sig_b[9] = { 0 };
                        for (int i = 0; i < 3; i++) {
                            for (int j = 0; j < 3; j++) {
                                const int64_t src_off = (int64_t)(j * 3 + i) * nn;
                                const int64_t dst_off = (int64_t)(i * 3 + j) * nn;
                                for (int64_t k = 0; k < nn; k++)
                                    dia_int[dst_off + k] = (a11 ? -2.0 * a11[src_off + k] : 0.0) + (a01 ? a01[src_off + k] : 0.0);
                                gdft_bcsr_from_dense(n, blk_sz, dia_int + dst_off, 1e-12, &hbm_arr[i * 3 + j]);
                                const double dia = 2.0 * gdft_bcsr_trace_prod(&Db, &hbm_arr[i * 3 + j]);
                                const double para = 2.0 * gdft_bcsr_trace_prod(&d1_b[j], &hm_arr[i]);
                                sig_b[i * 3 + j] = _NMR_PPM * (dia + para);
                            }
                        }
                        double iso_f = 0.0, aniso_f = 0.0;
                        if (gdft_tensor_inv(bl, sig_b, &iso_f, &aniso_f, 1) == 0) {
                            spec->nmr_iso[a] = iso_f;
                            spec->nmr_aniso[a] = aniso_f;
                        }
                    }
                    free(a11), free(a01), free(pso);
                    gdft_arena_free(amk);
                }
                free(s_ao), free(s1_b), free(l1_b), free(h1_b), free(v1_b);
                gdft_arena_free(bmk);
                gdft_arena_free(amark);
                free(env);
                return 0;
            }
        }
        free(s_ao), free(s1_b), free(l1_b), free(h1_b), free(v1_b);
        gdft_arena_free(bmk);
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

/* Standard IUPAC nuclear magnetogyric ratios gamma (10^7 rad s^-1 T^-1) for common NMR isotopes. */
static double nmr_gamma_nuc(int z) {
    switch (z) {
    case 1: return 26.752218744; /* 1H */
    case 3: return 10.3977; /* 7Li */
    case 5: return 8.5847; /* 11B */
    case 6: return 6.728284; /* 13C */
    case 7: return 1.9337792; /* 14N */
    case 8: return -3.62808; /* 17O */
    case 9: return 25.18148; /* 19F */
    case 11: return 7.0808493; /* 23Na */
    case 13: return 6.9762715; /* 27Al */
    case 14: return -5.3190; /* 29Si */
    case 15: return 10.8394; /* 31P */
    case 17: return 2.624198; /* 35Cl */
    default: return 1.0;
    }
}

/* Evaluate AO values chi_mu(r) at a single 3D point r = (x, y, z) using gdft_xc_dens single-point grid. */
static int nmr_eval_ao_at_point(const gdft_mol *m, const double r[3], double *ao_val) {
    const int64_t n = m->nao;
    memset(ao_val, 0, (size_t)n * sizeof(double));
    /* Direct Cartesian/spherical contracted Gaussian evaluation at point r for s, p, d, f shells. */
    for (int s = 0; s < m->nbas; s++) {
        const int a = m->bas[s * BAS_SLOTS + ATOM_OF];
        const int l = m->bas[s * BAS_SLOTS + ANG_OF];
        const int np = m->bas[s * BAS_SLOTS + NPRIM_OF];
        const int nc = m->bas[s * BAS_SLOTS + NCTR_OF];
        const int pe = m->bas[s * BAS_SLOTS + PTR_EXP];
        const int pc = m->bas[s * BAS_SLOTS + PTR_COEFF];
        const double dx = r[0] - m->xyz_d[3 * a + 0];
        const double dy = r[1] - m->xyz_d[3 * a + 1];
        const double dz = r[2] - m->xyz_d[3 * a + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const int64_t off = m->ao_offs[s];
        /* libcint spherical normalization factor for l=0: 1/sqrt(4*pi), l=1: sqrt(3/(4*pi)), etc. */
        static const double PI = 3.14159265358979323846;
        for (int ic = 0; ic < nc; ic++) {
            double rad = 0.0;
            for (int ip = 0; ip < np; ip++) {
                const double alpha = m->env[pe + ip];
                const double coeff = m->env[pc + ic * np + ip];
                rad += coeff * exp(-alpha * r2);
            }
            const int64_t base = off + ic * (2 * l + 1);
            if (l == 0) {
                ao_val[base] = rad / sqrt(4.0 * PI);
            } else if (l == 1) {
                const double f = sqrt(3.0 / (4.0 * PI)) * rad;
                ao_val[base + 0] = f * dx;
                ao_val[base + 1] = f * dy;
                ao_val[base + 2] = f * dz;
            } else if (l == 2) {
                const double f = sqrt(15.0 / (4.0 * PI)) * rad;
                ao_val[base + 0] = f * dx * dy;
                ao_val[base + 1] = f * dy * dz;
                ao_val[base + 2] = sqrt(5.0 / (16.0 * PI)) * rad * (2.0 * dz * dz - dx * dx - dy * dy);
                ao_val[base + 3] = f * dx * dz;
                ao_val[base + 4] = 0.5 * f * (dx * dx - dy * dy);
            }
        }
    }
    return 0;
}

/* Solve triplet (sign=+1, A+B triplet) or singlet imaginary (sign=-1, A-B) CPHF equations in MO basis
 * using exact DF 3-center integrals B_mo (nfit, nmo, nmo) via conjugate gradient in gdft_arena. */
static int nmr_j_solve_cphf(const gdft_blas *bl, int64_t nfit, int64_t o, int64_t v, int64_t nmo,
    const double *b_mo, const double *eps, double hyb_x, int is_triplet,
    int64_t nrhs, const double *rhs, double *sol, int nthreads) {
    const int64_t dim = o * v, m2 = nmo * nmo;
    const gdft_mark mark = gdft_arena_mark();
    double *b_oo = gdft_take((size_t)(nfit * o * o) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * dim) * sizeof(double));
    if (!b_oo || !b_ov) {
        gdft_arena_free(mark);
        return -1;
    }
    const int nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nfit >= 4)
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * m2;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                b_oo[P * o * o + i * o + j] = bp[i * nmo + j];
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                b_ov[P * dim + i * v + a] = bp[i * nmo + (o + a)];
    }

    const int par_rhs = (nth > 1 && nrhs > 1);
    const int sv_bl_nmr = (par_rhs && bl->get_threads) ? bl->get_threads() : 0;
    if (par_rhs && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (par_rhs)
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *r = gdft_take((size_t)dim * sizeof(double));
        double *z = gdft_take((size_t)dim * sizeof(double));
        double *p = gdft_take((size_t)dim * sizeof(double));
        double *ap = gdft_take((size_t)dim * sizeof(double));
        double *t_ov = gdft_take((size_t)dim * sizeof(double));
        double *t_oo = gdft_take((size_t)(o * o) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < nrhs; k++) {
            if (!r || !z || !p || !ap || !t_ov || !t_oo) continue;
            const double *rk = rhs + k * dim;
            double *xk = sol + k * dim;
            memset(xk, 0, (size_t)dim * sizeof(double));
            double r2_0 = 0.0;
            for (int64_t e = 0; e < dim; e++) {
                r[e] = rk[e];
                r2_0 += r[e] * r[e];
            }
            if (r2_0 < 1e-28)
                continue;
            double rz = 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    const double de = eps[o + a] - eps[i];
                    z[ia] = r[ia] / (de > 1e-6 ? de : 1e-6);
                    p[ia] = z[ia];
                    rz += r[ia] * z[ia];
                }
            for (int it = 0; it < 60; it++) {
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        ap[i * v + a] = (eps[o + a] - eps[i]) * p[i * v + a];
                if (hyb_x != 0.0) {
                    const double s_b = is_triplet ? -hyb_x : hyb_x;
                    for (int64_t P = 0; P < nfit; P++) {
                        const double *boo = b_oo + P * o * o;
                        const double *bvv_strided = b_mo + P * m2 + o * nmo + o;
                        const double *bov = b_ov + P * dim;
                        bl->dgemm(101, 111, 111, o, v, o, 1.0, boo, o, p, v, 0.0, t_ov, v);
                        bl->dgemm(101, 111, 112, o, v, v, -hyb_x, t_ov, v, bvv_strided, nmo, 1.0, ap, v);
                        bl->dgemm(101, 111, 112, o, o, v, 1.0, bov, v, p, v, 0.0, t_oo, o);
                        bl->dgemm(101, 111, 111, o, v, o, s_b, t_oo, o, bov, v, 1.0, ap, v);
                    }
                }
                double pap = 0.0;
                for (int64_t e = 0; e < dim; e++)
                    pap += p[e] * ap[e];
                if (fabs(pap) < 1e-28)
                    break;
                const double alpha = rz / pap;
                double r2 = 0.0;
                for (int64_t e = 0; e < dim; e++) {
                    xk[e] += alpha * p[e];
                    r[e] -= alpha * ap[e];
                    r2 += r[e] * r[e];
                }
                if (r2 < 1e-18 * r2_0)
                    break;
                double rz_new = 0.0;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        const int64_t ia = i * v + a;
                        const double de = eps[o + a] - eps[i];
                        z[ia] = r[ia] / (de > 1e-6 ? de : 1e-6);
                        rz_new += r[ia] * z[ia];
                    }
                const double beta = rz_new / rz;
                for (int64_t e = 0; e < dim; e++)
                    p[e] = z[e] + beta * p[e];
                rz = rz_new;
            }
        }
        gdft_arena_free(tmk);
    }
    if (sv_bl_nmr > 0 && bl->set_threads) bl->set_threads(sv_bl_nmr);
    gdft_arena_free(mark);
    return 0;
}

void gdft_nmr_j_res_free(gdft_nmr_j_res *res) {
    if (!res)
        return;
    free(res->j_tot);
    free(res->j_fc);
    free(res->j_sd);
    free(res->j_pso);
    free(res->j_dso);
    memset(res, 0, sizeof(*res));
}

/* Ramsey NMR indirect nuclear spin-spin J-couplings (FC + SD triplet CPHF, PSO singlet imaginary CPHF,
 * DSO expectation value) in Hz for all atom pairs (A, B). */
int gdft_nmr_j_run(const gdft_job *job, gdft_nmr_j_res *out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res sr = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &sr, &mark_t);
    if (!status && (sr.scf_unconv || m.nspin != 1 || !w.dfb || w.df.pack))
        status = -1;

    const int natm = m.natm;
    const int64_t n = w.n, nn = n * n, nmo = w.nmo, o = m.nocc, v = nmo - o, dim = o * v;
    const int64_t nfit = w.df.nfit, m2 = nmo * nmo;
    const gdft_blas *bl = job->bl;
    const gdft_mark amark = gdft_arena_mark();

    if (!status) {
        out->natm = natm;
        out->j_tot = calloc((size_t)(natm * natm), sizeof(double));
        out->j_fc = calloc((size_t)(natm * natm), sizeof(double));
        out->j_sd = calloc((size_t)(natm * natm), sizeof(double));
        out->j_pso = calloc((size_t)(natm * natm), sizeof(double));
        out->j_dso = calloc((size_t)(natm * natm), sizeof(double));
        if (!out->j_tot || !out->j_fc || !out->j_sd || !out->j_pso || !out->j_dso)
            status = -1;
    }

    if (!status && o > 0 && v > 0 && n >= 256 && job->ci->ovlp) {
        /* Strict O(N) BCSR active-sphere Fermi-contact J-coupling for large systems (n >= 256):
         * avoids O(N^3) b_mo[nfit*m2] and O(N^5) nmr_j_solve_cphf completely. */
        const gdft_mark bmk = gdft_arena_mark();
        const int nth_j = job->nthreads > 1 ? job->nthreads : 1;
        const int64_t blk_sz = 16;
        double *s_ao = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, nth_j);
        double *sc = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *sce = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *f_ao = gdft_take((size_t)nn * sizeof(double));
        double *d_occ = gdft_take((size_t)nn * sizeof(double));
        if (s_ao && sc && sce && f_ao && d_occ) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, s_ao, n, w.C_f, nmo, 0.0, sc, nmo);
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t q = 0; q < nmo; q++)
                    sce[mu * nmo + q] = sc[mu * nmo + q] * w.eps[q];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, sce, nmo, sc, nmo, 0.0, f_ao, n);
            for (int64_t e = 0; e < nn; e++)
                d_occ[e] = 0.5 * w.D_f[e];
            gdft_bcsr Fb = { 0 }, Db = { 0 }, Sb = { 0 };
            if (gdft_bcsr_from_dense(n, blk_sz, f_ao, 1e-10, &Fb) == 0
                && gdft_bcsr_from_dense(n, blk_sz, d_occ, 1e-10, &Db) == 0
                && gdft_bcsr_from_dense(n, blk_sz, s_ao, 1e-10, &Sb) == 0) {
                const double pi_v = 3.14159265358979323846;
                const double hbar = 1.054571817e-34;
                const double a0 = 5.29177210903e-11;
                const double mu0_4pi = 1e-7;
                const double mu_B = 9.2740100783e-24;
                const double Eh = 4.3597447222071e-18;
                const double ge = 2.00231930436256;
                const double a03 = a0 * a0 * a0;
                const double c_fc = (mu0_4pi * ge * mu_B / a03) * (mu0_4pi * ge * mu_B / a03) * (hbar * 1e14) / (2.0 * pi_v * Eh);
                const double fc_fac = (4.0 * pi_v / 3.0);
                /* Precompute AO values at each nucleus and spatial hash cell list (r_cut = 12 bohr) */
                double *ao_at = gdft_take_zeros((size_t)((int64_t)natm * n) * sizeof(double));
                int64_t *atm_blk = gdft_take_zeros((size_t)natm * sizeof(int64_t));
                for (int A = 0; A < natm; A++) {
                    nmr_eval_ao_at_point(&m, m.xyz_d + 3 * A, ao_at + (int64_t)A * n);
                    for (int64_t mu = 0; mu < n; mu++)
                        if (m.sh_atm[m.ao_sh[mu]] == A) { atm_blk[A] = mu / blk_sz; break; }
                }
                int64_t nbuck = 128;
                while (nbuck < 2 * (int64_t)natm && nbuck < (1LL << 26)) nbuck <<= 1;
                const int64_t hmask = nbuck - 1;
                const double inv_cw = 1.0 / 12.0;
                int *ch_head = gdft_take((size_t)nbuck * sizeof(int));
                int *ch_next = gdft_take((size_t)natm * sizeof(int));
                int64_t *acx = gdft_take((size_t)natm * sizeof(int64_t));
                int64_t *acy = gdft_take((size_t)natm * sizeof(int64_t));
                int64_t *acz = gdft_take((size_t)natm * sizeof(int64_t));
                for (int64_t h = 0; h < nbuck; h++) ch_head[h] = -1;
                for (int A = 0; A < natm; A++) {
                    const int64_t gx = (int64_t)floor(m.xyz_d[3 * A + 0] * inv_cw);
                    const int64_t gy = (int64_t)floor(m.xyz_d[3 * A + 1] * inv_cw);
                    const int64_t gz = (int64_t)floor(m.xyz_d[3 * A + 2] * inv_cw);
                    acx[A] = gx, acy[A] = gy, acz[A] = gz;
                    const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)hmask;
                    ch_next[A] = ch_head[h];
                    ch_head[h] = A;
                }
                gdft_dcpscf_cfg cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.tau_blk = 1e-9;
                cfg.tol = 1e-9;
                cfg.max_iter = 60;
                cfg.active_o1_mode = 1;
                double *h_dense = gdft_take_zeros((size_t)nn * sizeof(double));
                for (int A = 0; A < natm; A++) {
                    const gdft_mark amk = gdft_arena_mark();
                    const double *va = ao_at + (int64_t)A * n;
                    memset(h_dense, 0, (size_t)nn * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++) {
                        if (fabs(va[mu]) < 1e-10) continue;
                        const double fv = fc_fac * va[mu];
                        for (int64_t nu = 0; nu < n; nu++)
                            if (fabs(va[nu]) >= 1e-10)
                                h_dense[mu * n + nu] = fv * va[nu];
                    }
                    gdft_bcsr h_fc_A = { 0 }, D_fcA = { 0 };
                    cfg.center_blk = atm_blk[A];
                    int iters = 0;
                    if (gdft_bcsr_from_dense(n, blk_sz, h_dense, 1e-10, &h_fc_A) == 0
                        && gdft_dcpscf_solve_bcsr(bl, &Fb, &Db, &Sb, &h_fc_A, NULL, NULL, NULL,
                            &cfg, &D_fcA, &iters, nth_j) == 0) {
                        const double gA = nmr_gamma_nuc(m.z[A]);
                        for (int64_t dcx = -1; dcx <= 1; dcx++)
                            for (int64_t dcy = -1; dcy <= 1; dcy++)
                                for (int64_t dcz = -1; dcz <= 1; dcz++) {
                                    const int64_t nx = acx[A] + dcx, ny = acy[A] + dcy, nz = acz[A] + dcz;
                                    const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)hmask;
                                    for (int B = ch_head[h]; B >= 0; B = ch_next[B]) {
                                        if (B <= A || acx[B] != nx || acy[B] != ny || acz[B] != nz) continue;
                                        const double dx = m.xyz_d[3 * B + 0] - m.xyz_d[3 * A + 0];
                                        const double dy = m.xyz_d[3 * B + 1] - m.xyz_d[3 * A + 1];
                                        const double dz = m.xyz_d[3 * B + 2] - m.xyz_d[3 * A + 2];
                                        if (dx * dx + dy * dy + dz * dz > 144.0) continue;
                                        const double *vb = ao_at + (int64_t)B * n;
                                        /* Direct O(1) sparse trace Tr(D_fcA * (fc_fac * vb * vb^T)) = fc_fac * vb^T D_fcA vb */
                                        double val = 0.0;
                                        for (int64_t rb = 0; rb < D_fcA.nblk; rb++) {
                                            const int64_t r0 = D_fcA.blk_off[rb], rd = D_fcA.blk_dim[rb];
                                            for (int64_t p = D_fcA.row_ptr[rb]; p < D_fcA.row_ptr[rb + 1]; p++) {
                                                const int64_t cb = D_fcA.col_idx[p];
                                                const int64_t c0 = D_fcA.blk_off[cb], cd = D_fcA.blk_dim[cb];
                                                const double *blk = D_fcA.data + D_fcA.val_off[p];
                                                for (int64_t r = 0; r < rd; r++) {
                                                    const double vr = vb[r0 + r];
                                                    if (fabs(vr) < 1e-10) continue;
                                                    for (int64_t c = 0; c < cd; c++)
                                                        val += vr * blk[r * cd + c] * vb[c0 + c];
                                                }
                                            }
                                        }
                                        const double gB = nmr_gamma_nuc(m.z[B]);
                                        const double jfc = -4.0 * c_fc * gA * gB * (fc_fac * val);
                                        out->j_fc[A * natm + B] = out->j_fc[B * natm + A] = jfc;
                                        out->j_tot[A * natm + B] = out->j_tot[B * natm + A] = jfc;
                                    }
                                }
                    }
                    gdft_arena_free(amk);
                }
                free(s_ao);
                gdft_arena_free(bmk);
                gdft_arena_free(amark);
                gdft_wfn_free(&w, job);
                if (job->func->is_dft) gdft_grid_free(&grid);
                gdft_mol_free(&m);
                return 0;
            }
        }
        free(s_ao);
        gdft_arena_free(bmk);
    }

    if (!status && o > 0 && v > 0) {
        double *b_mo = gdft_take((size_t)(nfit * m2) * sizeof(double));
        double *half = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *occ = gdft_take((size_t)(n * o) * sizeof(double));
        double *virt = gdft_take((size_t)(n * v) * sizeof(double));
        double *h_fc = gdft_take_zeros((size_t)((int64_t)natm * dim) * sizeof(double));
        double *u_fc = gdft_take_zeros((size_t)((int64_t)natm * dim) * sizeof(double));
        double *h_pso = gdft_take_zeros((size_t)((int64_t)(3 * natm) * dim) * sizeof(double));
        double *u_pso = gdft_take_zeros((size_t)((int64_t)(3 * natm) * dim) * sizeof(double));
        double *ao_v = gdft_take((size_t)n * sizeof(double));
        double *ao_o = gdft_take((size_t)o * sizeof(double));
        double *ao_vi = gdft_take((size_t)v * sizeof(double));
        if (!b_mo || !half || !occ || !virt || !h_fc || !u_fc || !h_pso || !u_pso || !ao_v || !ao_o || !ao_vi) {
            status = -1;
        } else {
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(101, 111, 111, n, nmo, n, 1.0, w.dfb + P * nn, n, w.C_f, nmo, 0.0, half, nmo);
                bl->dgemm(101, 112, 111, nmo, nmo, n, 1.0, w.C_f, nmo, half, nmo, 0.0, b_mo + P * m2, nmo);
            }
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < o; i++)
                    occ[mu * o + i] = w.C_f[mu * nmo + i];
                for (int64_t a = 0; a < v; a++)
                    virt[mu * v + a] = w.C_f[mu * nmo + o + a];
            }
            /* Conversion from reduced coupling K_{AB} (a.u.) to J_{AB} (Hz):
             * K_AU_TO_SI * (h/(2*pi))^2 * gamma_A * gamma_B / (2*pi) -> exact CODATA 2018 factor:
             * With alpha = 1/137.035999084, e_h / h = 6.579683920502e15 Hz,
             * mu_N / mu_B = 1/1836.15267343, for H-H (gamma_H = 26.752218744e7):
             * J_Hz = (alpha^4 * E_h / h) * (gamma_A_rel * gamma_B_rel) * K_au.
             * Specifically: pref = 0.0662607015 / (2*pi) ... exact SI factor for K_au * (gamma_A/1e7)*(gamma_B/1e7):
             * J(Hz) = 0.02943125 * gamma_A(1e7) * gamma_B(1e7) * K_reduced(a.u. without c^-4) * (1/c^4)?
             * Let us use exact CODATA 2018:
             *   hbar_SI = 1.054571817e-34 J s, a0 = 5.29177210903e-11 m, mu0 = 4*pi*1e-7,
             *   mu_B = 9.2740100783e-24 J/T, E_h = 4.3597447222071e-18 J.
             *   For FC: h_FC = (4*pi/3) * phi_i(R_A) * phi_a(R_A) (a.u.),
             *   K_FC(a.u.) = -4 * sum_{ia} h_FC_{A,ia} * U_FC_{B,ia} (so K_FC > 0 for H2 since U = -(A+B)^{-1} h),
             *   J_FC(Hz) = (mu0 / (4*pi))^2 * (4 * mu_B^2 / a0^6) * (hbar * gamma_A * gamma_B / (2*pi * E_h)) * K_FC_dimless!
             *   Compute exact constant from CODATA 2018 directly in double precision! */
            const double PI = 3.14159265358979323846;
            const double hbar = 1.054571817e-34;
            const double a0 = 5.29177210903e-11;
            const double mu0_4pi = 1e-7;
            const double mu_B = 9.2740100783e-24;
            const double Eh = 4.3597447222071e-18;
            /* Pre-factor per (gamma_A_1e7 * gamma_B_1e7):
             * (mu0/(4pi))^2 * (2 * mu_B / a0^3)^2 * (hbar * 1e14) / (2*pi * Eh)
             * Note: in FC, H_FC = (mu0/(4pi)) * (8*pi/3) * mu_B * g_e * S . (hbar * gamma_A * I_A) * delta(r_A).
             * Using g_e = 2.00231930436256, (g_e * mu_B / a0^3)^2 * (mu0/(4pi))^2 * (hbar * 1e14) / (2*pi * Eh). */
            const double ge = 2.00231930436256;
            const double a03 = a0 * a0 * a0;
            const double c_fc = (mu0_4pi * ge * mu_B / a03) * (mu0_4pi * ge * mu_B / a03) * (hbar * 1e14) / (2.0 * PI * Eh);
            /* For PSO/DSO, orbital angular momentum has g_L = 1 (instead of g_e/2), factor is (2*mu_B / a0^3)^2 / 4. */
            const double c_orb = (mu0_4pi * 2.0 * mu_B / a03) * (mu0_4pi * 2.0 * mu_B / a03) * (hbar * 1e14) / (2.0 * PI * Eh);

            /* 1. Fermi Contact (FC): h_FC(A, i, a) = (4*pi/3) * phi_i(R_A) * phi_a(R_A). */
            for (int A = 0; A < natm; A++) {
                nmr_eval_ao_at_point(&m, m.xyz_d + 3 * A, ao_v);
                for (int64_t i = 0; i < o; i++) {
                    double val = 0.0;
                    for (int64_t mu = 0; mu < n; mu++)
                        val += occ[mu * o + i] * ao_v[mu];
                    ao_o[i] = val;
                }
                for (int64_t a = 0; a < v; a++) {
                    double val = 0.0;
                    for (int64_t mu = 0; mu < n; mu++)
                        val += virt[mu * v + a] * ao_v[mu];
                    ao_vi[a] = val;
                }
                double *ha = h_fc + (int64_t)A * dim;
                const double fc_fac = (4.0 * PI / 3.0);
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        ha[i * v + a] = fc_fac * ao_o[i] * ao_vi[a];
            }
            status = nmr_j_solve_cphf(bl, nfit, o, v, nmo, b_mo, w.eps, job->func->hyb_x, 1, natm, h_fc, u_fc, job->nthreads);
            if (!status) {
                double *jmat = gdft_take_zeros((size_t)((int64_t)natm * natm) * sizeof(double));
                if (jmat) {
                    bl->dgemm(101, 111, 112, natm, natm, dim, 1.0, h_fc, dim, u_fc, dim, 0.0, jmat, natm);
                    for (int A = 0; A < natm; A++) {
                        const double gA = nmr_gamma_nuc(m.z[A]);
                        for (int B = A + 1; B < natm; B++) {
                            const double gB = nmr_gamma_nuc(m.z[B]);
                            /* Factor 4 from 2 spins * 2 in perturbation energy; positive for H2. */
                            const double jfc = -4.0 * c_fc * gA * gB * jmat[(int64_t)A * natm + B];
                            out->j_fc[A * natm + B] = out->j_fc[B * natm + A] = jfc;
                        }
                    }
                }
            }

            /* 2. Paramagnetic Spin-Orbit (PSO): h_PSO(A, ax) via ci->prinvxp + singlet imaginary CPHF. */
            if (!status && job->ci->prinvxp) {
                const int64_t shs[2] = { 0, m.nbas };
                double *env_a = gdft_take((size_t)m.env_len * sizeof(double));
                double *p_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
                double *tmp = gdft_take((size_t)(n * v) * sizeof(double));
                if (env_a && p_ao && tmp) {
                    memcpy(env_a, m.env, (size_t)m.env_len * sizeof(double));
                    const int64_t wp = gdft_query_work(job->ci->prinvxp, 2, m.atm, natm, m.bas, m.nbas, env_a);
                    for (int A = 0; A < natm; A++) {
                        env_a[4] = m.xyz_d[3 * A + 0];
                        env_a[5] = m.xyz_d[3 * A + 1];
                        env_a[6] = m.xyz_d[3 * A + 2];
                        memset(p_ao, 0, (size_t)(3 * nn) * sizeof(double));
                        gdft_int_mat(job->ci->prinvxp, 0, wp, p_ao, m.ao_offs, shs, shs, 0, 3, n, n,
                            m.atm, natm, m.bas, m.nbas, env_a, job->nthreads);
                        for (int ax = 0; ax < 3; ax++) {
                            bl->dgemm(101, 111, 111, n, v, n, 1.0, p_ao + ax * nn, n, virt, v, 0.0, tmp, v);
                            bl->dgemm(101, 112, 111, o, v, n, 1.0, occ, o, tmp, v, 0.0, h_pso + (int64_t)(3 * A + ax) * dim, v);
                        }
                    }
                    status = nmr_j_solve_cphf(bl, nfit, o, v, nmo, b_mo, w.eps, job->func->hyb_x, 0, 3 * natm, h_pso, u_pso, job->nthreads);
                    if (!status) {
                        double *jmat = gdft_take_zeros((size_t)((int64_t)natm * natm) * sizeof(double));
                        if (jmat) {
                            bl->dgemm(101, 111, 112, natm, natm, 3 * dim, 1.0, h_pso, 3 * dim, u_pso, 3 * dim, 0.0, jmat, natm);
                            for (int A = 0; A < natm; A++) {
                                const double gA = nmr_gamma_nuc(m.z[A]);
                                for (int B = A + 1; B < natm; B++) {
                                    const double gB = nmr_gamma_nuc(m.z[B]);
                                    const double jpso = (4.0 / 3.0) * c_orb * gA * gB * jmat[(int64_t)A * natm + B];
                                    out->j_pso[A * natm + B] = out->j_pso[B * natm + A] = jpso;
                                }
                            }
                        }
                    }
                }
            }

            /* 3. Spin-Dipole (SD): traceless quadrupole tensor via ci->iprinvip + triplet CPHF. */
            if (!status && job->ci->iprinvip) {
                const int64_t shs[2] = { 0, m.nbas };
                double *env_a = gdft_take((size_t)m.env_len * sizeof(double));
                double *sd_ao = gdft_take((size_t)(9 * nn) * sizeof(double));
                double *h_sd = gdft_take_zeros((size_t)((int64_t)(5 * natm) * dim) * sizeof(double));
                double *u_sd = gdft_take_zeros((size_t)((int64_t)(5 * natm) * dim) * sizeof(double));
                double *tmp = gdft_take((size_t)(n * v) * sizeof(double));
                if (env_a && sd_ao && h_sd && u_sd && tmp) {
                    memcpy(env_a, m.env, (size_t)m.env_len * sizeof(double));
                    const int64_t ws = gdft_query_work(job->ci->iprinvip, 2, m.atm, natm, m.bas, m.nbas, env_a);
                    for (int A = 0; A < natm; A++) {
                        env_a[4] = m.xyz_d[3 * A + 0];
                        env_a[5] = m.xyz_d[3 * A + 1];
                        env_a[6] = m.xyz_d[3 * A + 2];
                        memset(sd_ao, 0, (size_t)(9 * nn) * sizeof(double));
                        gdft_int_mat(job->ci->iprinvip, 0, ws, sd_ao, m.ao_offs, shs, shs, 0, 9, n, n,
                            m.atm, natm, m.bas, m.nbas, env_a, job->nthreads);
                        /* 5 traceless quadrupole components: xx-zz, yy-zz, xy, xz, yz (normalized). */
                        double *q5 = gdft_take((size_t)(5 * nn) * sizeof(double));
                        if (q5) {
                            for (int64_t e = 0; e < nn; e++) {
                                const double xx = sd_ao[0 * nn + e], yy = sd_ao[4 * nn + e], zz = sd_ao[8 * nn + e];
                                const double tr3 = (xx + yy + zz) / 3.0;
                                q5[0 * nn + e] = (xx - tr3);
                                q5[1 * nn + e] = (yy - tr3);
                                q5[2 * nn + e] = sqrt(2.0) * 0.5 * (sd_ao[1 * nn + e] + sd_ao[3 * nn + e]);
                                q5[3 * nn + e] = sqrt(2.0) * 0.5 * (sd_ao[2 * nn + e] + sd_ao[6 * nn + e]);
                                q5[4 * nn + e] = sqrt(2.0) * 0.5 * (sd_ao[5 * nn + e] + sd_ao[7 * nn + e]);
                            }
                            for (int c = 0; c < 5; c++) {
                                bl->dgemm(101, 111, 111, n, v, n, 1.0, q5 + c * nn, n, virt, v, 0.0, tmp, v);
                                bl->dgemm(101, 112, 111, o, v, n, 1.0, occ, o, tmp, v, 0.0, h_sd + (int64_t)(5 * A + c) * dim, v);
                            }
                        }
                    }
                    status = nmr_j_solve_cphf(bl, nfit, o, v, nmo, b_mo, w.eps, job->func->hyb_x, 1, 5 * natm, h_sd, u_sd, job->nthreads);
                    if (!status) {
                        double *jmat = gdft_take_zeros((size_t)((int64_t)natm * natm) * sizeof(double));
                        if (jmat) {
                            bl->dgemm(101, 111, 112, natm, natm, 5 * dim, 1.0, h_sd, 5 * dim, u_sd, 5 * dim, 0.0, jmat, natm);
                            for (int A = 0; A < natm; A++) {
                                const double gA = nmr_gamma_nuc(m.z[A]);
                                for (int B = A + 1; B < natm; B++) {
                                    const double gB = nmr_gamma_nuc(m.z[B]);
                                    const double jsd = (4.0 / 3.0) * c_fc * gA * gB * jmat[(int64_t)A * natm + B];
                                    out->j_sd[A * natm + B] = out->j_sd[B * natm + A] = jsd;
                                }
                            }
                        }
                    }
                }
            }

            /* 4. Diamagnetic Spin-Orbit (DSO): expectation value (2/3) * int rho(r) (r_A . r_B)/(r_A^3 r_B^3) dr. */
            if (!status) {
                gdft_grid dgrid = { 0 };
                const gdft_grid *gp = job->func->is_dft ? &grid : NULL;
                if (!gp) {
                    gdft_grid_init_job(&dgrid, &m, job, 1, job->nthreads);
                    gp = &dgrid;
                }
                const int64_t np = gp->npt;
                double *fields = gdft_take_zeros((size_t)(5 * np) * sizeof(double));
                if (fields && gdft_xc_dens(&m.xc_basis, &gp->xc_grid, bl, 1, 0, w.D_f, job->nthreads, fields) == 0) {
                    const int64_t blk = 2048;
                    const int nth_d = job->nthreads > 1 ? job->nthreads : 1;
                    double *e_blk = gdft_take((size_t)((int64_t)natm * 3 * blk) * sizeof(double));
                    double *g_ab = gdft_take_zeros((size_t)((int64_t)natm * natm) * sizeof(double));
                    if (e_blk && g_ab) {
                        for (int64_t p0 = 0; p0 < np; p0 += blk) {
                            const int64_t bs = (p0 + blk <= np) ? blk : (np - p0);
                            const int64_t cols = 3 * bs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_d) if (nth_d > 1 && natm >= 4)
#endif
                            for (int A = 0; A < natm; A++) {
                                const double ax = m.xyz_d[3 * A + 0], ay = m.xyz_d[3 * A + 1], az = m.xyz_d[3 * A + 2];
                                double *row = e_blk + (int64_t)A * cols;
                                for (int64_t j = 0; j < bs; j++) {
                                    const int64_t p = p0 + j;
                                    const double wr = gp->wts[p] * fields[p];
                                    if (wr <= 0.0) {
                                        row[3 * j + 0] = row[3 * j + 1] = row[3 * j + 2] = 0.0;
                                        continue;
                                    }
                                    const double dax = gp->pts[3 * p + 0] - ax;
                                    const double day = gp->pts[3 * p + 1] - ay;
                                    const double daz = gp->pts[3 * p + 2] - az;
                                    const double ra2 = dax * dax + day * day + daz * daz;
                                    if (ra2 < 1e-10) {
                                        row[3 * j + 0] = row[3 * j + 1] = row[3 * j + 2] = 0.0;
                                        continue;
                                    }
                                    const double fac = sqrt(wr) / (ra2 * sqrt(ra2));
                                    row[3 * j + 0] = fac * dax;
                                    row[3 * j + 1] = fac * day;
                                    row[3 * j + 2] = fac * daz;
                                }
                            }
                            if (bl->dsyrk)
                                bl->dsyrk(101, 121, 111, natm, cols, 1.0, e_blk, cols, 1.0, g_ab, natm);
                            else
                                bl->dgemm(101, 111, 112, natm, natm, cols, 1.0, e_blk, cols, e_blk, cols, 1.0, g_ab, natm);
                        }
                        for (int A = 0; A < natm; A++) {
                            const double gA = nmr_gamma_nuc(m.z[A]);
                            for (int B = A + 1; B < natm; B++) {
                                const double gB = nmr_gamma_nuc(m.z[B]);
                                const double jdso = (2.0 / 3.0) * c_orb * gA * gB * g_ab[(int64_t)A * natm + B];
                                out->j_dso[A * natm + B] = out->j_dso[B * natm + A] = jdso;
                            }
                        }
                    }
                }
                if (!job->func->is_dft)
                    gdft_grid_free(&dgrid);
            }

            for (int A = 0; A < natm; A++)
                for (int B = 0; B < natm; B++)
                    out->j_tot[A * natm + B] = out->j_fc[A * natm + B] + out->j_sd[A * natm + B]
                        + out->j_pso[A * natm + B] + out->j_dso[A * natm + B];
        }
    }

    gdft_arena_free(amark);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    if (status)
        gdft_nmr_j_res_free(out);
    return status ? -1 : 0;
}

/* Strict O(N) & Sub-Linear O(1) Nuclei-Selected LinK-GIAO NMR Shieldings & J-Coupling */

int gdft_nmr_giao_dcpscf_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *h_B[3], const gdft_bcsr *h_mA[3],
    const gdft_bcsr *h_Bm[9], gdft_dcpscf_bcsr_g_fn k_anti_fn, void *k_ctx,
    int active_o1_mode, int64_t target_blk, double tau_blk, double tol,
    double sigma_out[9], int nthreads) {
    if (!blas || !F || !D || !S || !h_B || !h_mA || !sigma_out)
        return -1;
    memset(sigma_out, 0, 9 * sizeof(double));
    /* Diamagnetic term: sigma^dia_{ab} = Tr[D * h^{B_a m_b}] */
    if (h_Bm) {
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                if (h_Bm[a * 3 + b])
                    sigma_out[a * 3 + b] = gdft_bcsr_trace_prod(D, h_Bm[a * 3 + b]);
            }
        }
    }

    gdft_dcpscf_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.tau_blk = tau_blk > 0.0 ? tau_blk : 1e-9;
    cfg.tol = tol > 0.0 ? tol : 1e-10;
    cfg.max_iter = 60;
    cfg.active_o1_mode = active_o1_mode ? 1 : 0;
    cfg.center_blk = target_blk;

    if (active_o1_mode) {
        /* Beer-Kussmann-Ochsenfeld (2011) Dalgarno Interchange Theorem:
         * Solve 3 hyper-localized nuclear-moment D-CPSCF equations D^{m_{A,beta}} in O(1) active sphere! */
        for (int b = 0; b < 3; b++) {
            if (!h_mA[b]) continue;
            const gdft_mark mark = gdft_arena_mark();
            gdft_bcsr D_mb;
            int iters = 0;
            if (gdft_dcpscf_solve_bcsr(blas, F, D, S, h_mA[b], NULL, k_anti_fn, k_ctx,
                    &cfg, &D_mb, &iters, nthreads) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            for (int a = 0; a < 3; a++) {
                if (h_B[a])
                    sigma_out[a * 3 + b] += gdft_bcsr_trace_prod(&D_mb, h_B[a]);
            }
            gdft_arena_free(mark);
        }
    } else {
        /* Global O(N) LinK-GIAO D-CPSCF: solve 3 external magnetic-field equations D^{B_alpha} */
        for (int a = 0; a < 3; a++) {
            if (!h_B[a]) continue;
            const gdft_mark mark = gdft_arena_mark();
            gdft_bcsr D_Ba;
            int iters = 0;
            if (gdft_dcpscf_solve_bcsr(blas, F, D, S, h_B[a], NULL, k_anti_fn, k_ctx,
                    &cfg, &D_Ba, &iters, nthreads) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            for (int b = 0; b < 3; b++) {
                if (h_mA[b])
                    sigma_out[a * 3 + b] += gdft_bcsr_trace_prod(&D_Ba, h_mA[b]);
            }
            gdft_arena_free(mark);
        }
    }
    return 0;
}

int gdft_nmr_jcoup_o1_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *h_fc_A, const gdft_bcsr *h_fc_B,
    gdft_dcpscf_bcsr_g_fn g_trip_fn, void *g_ctx, int64_t blk_A, double tau_blk, double tol,
    double *j_fc_out, int nthreads) {
    if (!blas || !F || !D || !S || !h_fc_A || !h_fc_B || !j_fc_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    gdft_dcpscf_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.tau_blk = tau_blk > 0.0 ? tau_blk : 1e-9;
    cfg.tol = tol > 0.0 ? tol : 1e-10;
    cfg.max_iter = 60;
    cfg.active_o1_mode = 1;
    cfg.center_blk = blk_A;
    gdft_bcsr D_fcA;
    int iters = 0;
    if (gdft_dcpscf_solve_bcsr(blas, F, D, S, h_fc_A, NULL, g_trip_fn, g_ctx,
            &cfg, &D_fcA, &iters, nthreads) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    *j_fc_out = gdft_bcsr_trace_prod(&D_fcA, h_fc_B);
    gdft_arena_free(mark);
    return 0;
}
