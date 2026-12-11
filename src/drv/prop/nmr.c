/* Coupled GIAO nuclear magnetic shielding tensors (NMR=GIAO) in float64. */
#define _GNU_SOURCE
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft_analysis.h"
#include "../../../include/gdft/gdft_la.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include "gdft/gdft_parallel.h"
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* 1e6 / c^2 in atomic units -> ppm */
static const double _NMR_PPM = 53.2513545;
/* Response-gap floor, magnetic CPHF tolerance, and Schwarz screening cutoff. */
static const double _NMR_GAP_CUT = 1e-4;
static const double _NMR_CPHF_TOL = 1e-9;
static const double _NMR_SCHWARZ_CUT = 1e-14;
enum {
    _NMR_CPHF_MAXIT = 64,
    _NMR_TK_BLK = 32,
    _NMR_K_AUX_BLK = 64
};

typedef int (*_cint_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
typedef void (*_cint_opt_fn)(void **, int *, int, int *, int, double *);
typedef void (*_cint_del_fn)(void **);

static int64_t nmr_sym(const char *name) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
    return (int64_t)(uintptr_t)dlsym(RTLD_DEFAULT, name);
#else
    (void)name;
    return 0;
#endif
}

/* Precompute Schwarz-screened off-atom AO shell-pair CSR lists for GIAO int3c2e_ig1. */
static int64_t nmr_build_pairs(const gdft_wfn *w, const gdft_mol *m, int norb,
    int64_t *pair_off, int *pair_jsh) {
    int64_t np = 0;
    for (int ish = 0; ish < norb; ish++) {
        pair_off[ish] = np;
        const int ai = m->sh_atm[ish];
        for (int jsh = ish + 1; jsh < norb; jsh++) {
            if (m->sh_atm[jsh] == ai)
                continue;
            if (w->schwarz && w->schwarz[(int64_t)ish * norb + jsh] < _NMR_SCHWARZ_CUT)
                continue;
            pair_jsh[np++] = jsh;
        }
    }
    pair_off[norb] = np;
    return np;
}

typedef struct {
    const gdft_blas *bl;
    const gdft_wfn *w;
    const gdft_mol *m;
    double *df_env;
    void *cint_opt;
    _cint_fn fn3;
    const double *cj;
    const double *occ;
    const int64_t *pair_off;
    const int *pair_jsh;
    int64_t n, nn, o, k0_base, ko;
    int norb, nsh, do_k;
    double *r_blk;
} nmr_g1_ctx;

/* Contract one auxiliary shell ksh against all Schwarz-screened (ish, jsh) pairs via BLAS-3 dgemm. */
static void nmr_df_g1_ksh(const nmr_g1_ctx *ctx, int ksh, double *gloc, double *buf, double *jblk,
    double *a_ish, double *b_ish, double *occ_act, int *act_jsh, double *rmu_out, double *rnu_out) {
    const int64_t *offs = ctx->w->df.offs;
    const int64_t n = ctx->n, nn = ctx->nn, o = ctx->o, ko = ctx->ko;
    const int64_t k0 = offs[ksh] - n, dk = offs[ksh + 1] - offs[ksh];
    const int64_t kloc = k0 - ctx->k0_base;
    const int64_t n_bk = 3 * dk;

    for (int ish = 0; ish < ctx->norb; ish++) {
        const int64_t p0 = ctx->pair_off[ish], p1 = ctx->pair_off[ish + 1];
        if (p0 == p1)
            continue;
        const int64_t i0 = offs[ish], di = offs[ish + 1] - offs[ish];
        int64_t nj = 0;
        int n_act = 0;

        for (int64_t pidx = p0; pidx < p1; pidx++) {
            const int jsh = ctx->pair_jsh[pidx];
            const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
            int shls[3] = { ish, jsh, ksh };
            if (!ctx->fn3(buf, NULL, shls, ctx->m->atm, ctx->m->natm, ctx->w->df.bas, ctx->nsh,
                    ctx->df_env, ctx->cint_opt, NULL))
                continue;
            const int64_t dji = dj * di;
            const int64_t ijk = dji * dk;
            for (int b = 0; b < 3; b++) {
                const double *src = buf + (size_t)b * (size_t)ijk;
                double *dst_b = gloc + (size_t)b * (size_t)nn;
                memset(jblk, 0, (size_t)dji * sizeof(double));
                for (int64_t kk = 0; kk < dk; kk++) {
                    const double ck = ctx->cj[k0 + kk];
                    const double *sk = src + kk * dji;
                    for (int64_t e = 0; e < dji; e++)
                        jblk[e] += ck * sk[e];
                }
                for (int64_t jj = 0; jj < dj; jj++) {
                    const int64_t j_idx = j0 + jj;
                    for (int64_t ii = 0; ii < di; ii++) {
                        const int64_t i_idx = i0 + ii;
                        const double cv = jblk[jj * di + ii];
                        dst_b[i_idx * n + j_idx] += cv;
                        dst_b[j_idx * n + i_idx] -= cv;
                    }
                }
            }
            if (ctx->do_k) {
                act_jsh[n_act++] = jsh;
                memcpy(occ_act + nj * o, ctx->occ + j0 * o, (size_t)(dj * o) * sizeof(double));
                memcpy(b_ish + nj * n_bk * di, buf, (size_t)(n_bk * dji) * sizeof(double));
                for (int64_t bk = 0; bk < n_bk; bk++) {
                    const double *sk = buf + bk * dji;
                    double *ak = a_ish + bk * di * n + nj;
                    for (int64_t jj = 0; jj < dj; jj++) {
                        for (int64_t ii = 0; ii < di; ii++)
                            ak[ii * n + jj] = sk[jj * di + ii];
                    }
                }
                nj += dj;
            }
        }

        if (ctx->do_k && nj > 0) {
            ctx->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_bk * di, o, nj,
                1.0, a_ish, n, occ_act, o, 0.0, rmu_out, o);
            for (int b = 0; b < 3; b++) {
                double *rb_b = ctx->r_blk + (size_t)b * (size_t)(n * ko);
                for (int64_t kk = 0; kk < dk; kk++) {
                    const int64_t bk = (int64_t)b * dk + kk;
                    const int64_t koff = (kloc + kk) * o;
                    for (int64_t ii = 0; ii < di; ii++) {
                        double *rmu = rb_b + (i0 + ii) * ko + koff;
                        const double *src_r = rmu_out + (bk * di + ii) * o;
                        for (int64_t i = 0; i < o; i++)
                            rmu[i] += src_r[i];
                    }
                }
            }
            ctx->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_bk * nj, o, di,
                1.0, b_ish, di, ctx->occ + i0 * o, o, 0.0, rnu_out, o);
            int64_t row_off = 0;
            for (int m_sh = 0; m_sh < n_act; m_sh++) {
                const int jsh = act_jsh[m_sh];
                const int64_t j0 = offs[jsh], dj = offs[jsh + 1] - offs[jsh];
                for (int b = 0; b < 3; b++) {
                    double *rb_b = ctx->r_blk + (size_t)b * (size_t)(n * ko);
                    for (int64_t kk = 0; kk < dk; kk++) {
                        const int64_t koff = (kloc + kk) * o;
                        for (int64_t jj = 0; jj < dj; jj++) {
                            double *rnu = rb_b + (j0 + jj) * ko + koff;
                            const double *src_r = rnu_out + row_off * o;
                            for (int64_t i = 0; i < o; i++)
                                rnu[i] -= src_r[i];
                            row_off++;
                        }
                    }
                }
            }
        }
    }
}

/* Batched DF 2e GIAO Fock derivative G^(1),b[D] = J^(1),b[D] - 0.5*hyb_x*(K_raw - K_raw^T) via int3c2e_ig1. */
static int nmr_df_g1(const gdft_blas *bl, const gdft_wfn *w, const gdft_mol *m, const double *env,
    const double *occ, int64_t o, double hyb_x, int64_t fn_3c_ig1, int nthreads, double *g1_out) {
    if (!fn_3c_ig1 || !w->dfb || !w->df.bas || !w->df.env || w->df.naux <= 0 || w->df.nfit <= 0)
        return 0;
    GDFT_SPAN_STAGE(sp_g1, "nmr", "df_g1");
    const int64_t n = w->n, nn = n * n, naux = w->df.naux, nfit = w->df.nfit;
    const int norb = m->nbas, nsh = (int)w->df.nsh, naux_sh = nsh - norb;
    const gdft_mark smk = gdft_arena_mark();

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
    double *df_env = gdft_take((size_t)df_env_len * sizeof(double));
    double *cj = gdft_take_zeros((size_t)naux * sizeof(double));
    int64_t *pair_off = gdft_take((size_t)(norb + 1) * sizeof(int64_t));
    int *pair_jsh = gdft_take((size_t)((int64_t)norb * norb / 2 + 1) * sizeof(int));
    double *aux_cmax = gdft_take_zeros((size_t)(naux_sh > 0 ? naux_sh : 1) * sizeof(double));
    double *aux_tmax = gdft_take_zeros((size_t)(naux_sh > 0 ? naux_sh : 1) * sizeof(double));
    if (!df_env || !cj || !pair_off || !pair_jsh || !aux_cmax || !aux_tmax) {
        gdft_arena_free(smk);
        return -1;
    }
    memcpy(df_env, w->df.env, (size_t)df_env_len * sizeof(double));
    df_env[1] = env[1];
    df_env[2] = env[2];
    df_env[3] = env[3];

    gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, w->D_f, 1, cj, NULL, nthreads);
    const int64_t npairs = nmr_build_pairs(w, m, norb, pair_off, pair_jsh);
    if (npairs == 0) {
        gdft_arena_free(smk);
        return 0;
    }

    const _cint_fn fn3 = (_cint_fn)(uintptr_t)fn_3c_ig1;
    void *cint_opt = NULL;
    const _cint_opt_fn fn3_opt = (_cint_opt_fn)(uintptr_t)nmr_sym(
        (fn_3c_ig1 == nmr_sym("int3c2e_ig1_cart")) ? "int3c2e_ig1_cart_optimizer" : "int3c2e_ig1_sph_optimizer");
    const _cint_del_fn fn_del = (_cint_del_fn)(uintptr_t)nmr_sym("CINTdel_optimizer");
    if (fn3_opt && fn_del)
        fn3_opt(&cint_opt, m->atm, m->natm, w->df.bas, nsh, df_env);
    const int64_t *offs = w->df.offs;
    int64_t max_sh = 1;
    for (int sh = 0; sh < nsh; sh++) {
        const int64_t d = offs[sh + 1] - offs[sh];
        if (d > max_sh)
            max_sh = d;
    }
    const size_t buf_cnt = (size_t)(3 * max_sh * max_sh * max_sh);
    const int nth_g = nthreads > 1 ? nthreads : 1;
    const gdft_metfac *mf = &w->df.mf;
    const int do_k = (hyb_x != 0.0 && !w->df.pack && o > 0 && ((mf->lowf && nfit == naux) || mf->rm12 != NULL));

    double *t_mat = NULL, *kraw = NULL, *r_blk = NULL, *t_blk = NULL;
    const int64_t kblk_cap = (int64_t)_NMR_K_AUX_BLK + max_sh;
    const size_t g_stride = ((size_t)(3 * nn) + 15u) & ~(size_t)15u;
    double *g_parts = gdft_take_zeros((size_t)nth_g * g_stride * sizeof(double));
    if (!g_parts) {
        if (cint_opt && fn_del)
            fn_del(&cint_opt);
        gdft_arena_free(smk);
        return -1;
    }
    if (do_k) {
        double *bo = gdft_take((size_t)(nfit * n * o) * sizeof(double));
        t_mat = gdft_take((size_t)(naux * n * o) * sizeof(double));
        kraw = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        r_blk = gdft_take((size_t)(3 * n * kblk_cap * o) * sizeof(double));
        t_blk = gdft_take((size_t)(n * kblk_cap * o) * sizeof(double));
        if (!bo || !t_mat || !kraw || !r_blk || !t_blk) {
            if (cint_opt && fn_del)
                fn_del(&cint_opt);
            gdft_arena_free(smk);
            return -1;
        }
        gdft_df_half_mat(bl, w->dfb, nfit, n, o, occ, bo, nthreads);
        if (mf->lowf && nfit == naux) {
            memcpy(t_mat, bo, (size_t)(naux * n * o) * sizeof(double));
            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, naux, n * o, 1.0, mf->lowf, naux, t_mat, n * o);
            for (int64_t q = 0; q < naux; q++) {
                const double sc = (double)mf->scl[q];
                double *tq = t_mat + q * n * o;
                for (int64_t e = 0; e < n * o; e++)
                    tq[e] *= sc;
            }
        } else {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, n * o, nfit, 1.0, mf->rm12, naux, bo, n * o, 0.0, t_mat, n * o);
        }
    }

    for (int ksh = norb; ksh < nsh; ksh++) {
        const int64_t k0 = offs[ksh] - n, dk = offs[ksh + 1] - offs[ksh];
        double cm = 0.0, tm = 0.0;
        for (int64_t kk = 0; kk < dk; kk++) {
            const double av = fabs(cj[k0 + kk]);
            if (av > cm)
                cm = av;
            if (do_k) {
                const double *tq = t_mat + (k0 + kk) * n * o;
                for (int64_t e = 0; e < n * o; e++) {
                    const double tv = fabs(tq[e]);
                    if (tv > tm)
                        tm = tv;
                }
            }
        }
        aux_cmax[ksh - norb] = cm;
        aux_tmax[ksh - norb] = tm;
    }

    nmr_g1_ctx gctx = {
        bl, w, m, df_env, cint_opt, fn3, cj, occ, pair_off, pair_jsh,
        n, nn, o, 0, 0, norb, nsh, do_k, r_blk
    };

    int ks0 = norb;
    while (ks0 < nsh) {
        int ks1 = ks0;
        int64_t kcnt = 0;
        while (ks1 < nsh && (kcnt == 0 || kcnt + (offs[ks1 + 1] - offs[ks1]) <= kblk_cap)) {
            kcnt += offs[ks1 + 1] - offs[ks1];
            ks1++;
        }
        gctx.k0_base = offs[ks0] - n;
        gctx.ko = kcnt * o;
        if (do_k)
            memset(r_blk, 0, (size_t)(3 * n * gctx.ko) * sizeof(double));

        if (do_k)
            gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth_g)
#endif
        {
            const int tid = gdft_tid();
            double *gloc = g_parts + (size_t)tid * g_stride;
            const gdft_mark tmk = gdft_arena_mark();
            double *buf = gdft_take(buf_cnt * sizeof(double));
            double *jblk = gdft_take((size_t)(max_sh * max_sh) * sizeof(double));
            double *a_ish = do_k ? gdft_take((size_t)(3 * max_sh * max_sh * n) * sizeof(double)) : NULL;
            double *b_ish = do_k ? gdft_take((size_t)(3 * max_sh * max_sh * n) * sizeof(double)) : NULL;
            double *occ_act = do_k ? gdft_take((size_t)(n * o) * sizeof(double)) : NULL;
            int *act_jsh = do_k ? gdft_take((size_t)norb * sizeof(int)) : NULL;
            double *rmu_out = do_k ? gdft_take((size_t)(3 * max_sh * max_sh * o) * sizeof(double)) : NULL;
            double *rnu_out = do_k ? gdft_take((size_t)(3 * max_sh * n * o) * sizeof(double)) : NULL;
            const int ok_mem = buf && jblk && (!do_k || (a_ish && b_ish && occ_act && act_jsh && rmu_out && rnu_out));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ksh = ks0; ksh < ks1; ksh++) {
                if (!ok_mem)
                    continue;
                if (aux_cmax[ksh - norb] < _NMR_SCHWARZ_CUT && (!do_k || aux_tmax[ksh - norb] < _NMR_SCHWARZ_CUT))
                    continue;
                nmr_df_g1_ksh(&gctx, ksh, gloc, buf, jblk, a_ish, b_ish, occ_act, act_jsh, rmu_out, rnu_out);
            }
            gdft_arena_free(tmk);
        }
        if (do_k)
            gdft_blas_clamp_leave(bl);

        if (do_k) {
            const int64_t ko = gctx.ko;
            const int64_t k0_base = gctx.k0_base;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_g)
#endif
            for (int64_t nu = 0; nu < n; nu++) {
                double *dst_nu = t_blk + nu * ko;
                for (int64_t kk = 0; kk < kcnt; kk++)
                    memcpy(dst_nu + kk * o, t_mat + ((k0_base + kk) * n + nu) * o, (size_t)o * sizeof(double));
            }
            for (int b = 0; b < 3; b++) {
                const double *rb_b = r_blk + (size_t)b * (size_t)(n * ko);
                double *kb = kraw + (size_t)b * (size_t)nn;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ko, 2.0, rb_b, ko, t_blk, ko, 1.0, kb, n);
            }
        }
        ks0 = ks1;
    }

    for (int t = 0; t < nth_g; t++) {
        const double *gloc = g_parts + (size_t)t * g_stride;
        for (int64_t e = 0; e < 3 * nn; e++)
            g1_out[e] += gloc[e];
    }

    if (do_k) {
        for (int b = 0; b < 3; b++) {
            const double *kb = kraw + (size_t)b * (size_t)nn;
            double *dst = g1_out + (size_t)b * (size_t)nn;
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    dst[i * n + j] -= hyb_x * 0.5 * (kb[i * n + j] - kb[j * n + i]);
        }
    }
    if (cint_opt && fn_del)
        fn_del(&cint_opt);
    gdft_arena_free(smk);
    return 0;
}

static int nmr_xc_g1(const gdft_blas *bl, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_grid *pre_grid, const double *env, int nthreads, double *f1_out) {
    if (!bl || !w || !job || !m || !job->func || !job->func->is_dft || !f1_out)
        return 0;
    const int level = job->func->level;
    const int64_t n = w->n, nn = n * n;
    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int own_grid = (pre_grid == NULL);
    if (own_grid)
        gdft_grid_init_job(&grid, m, job, 1, nthreads);
    else
        grid = *pre_grid;
    const int64_t npt = grid.xc_grid.blks[grid.xc_grid.nblk];
    if (npt <= 0) {
        if (own_grid) gdft_grid_free(&grid);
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
        if (own_grid) gdft_grid_free(&grid);
        return -1;
    }
    if (gdft_xc_dens(&m->xc_basis, &grid.xc_grid, bl, 1, level, w->D_f, nthreads, r_fld) != 0) {
        gdft_arena_free(mk);
        if (own_grid) gdft_grid_free(&grid);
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
        if (own_grid) gdft_grid_free(&grid);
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
    if (own_grid) gdft_grid_free(&grid);
    return 0;
}

/* Assemble GIAO 1e + 2e DF + XC magnetic RHS, S1_oo, and S1_ov in the MO basis. */
static int nmr_build_rhs(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *pre_grid,
    const double *env, const double *occ, const double *virt, int nth, double *s1_ao_out, double *s1_oo, double *rhs) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const gdft_func fs = *job->func;
    const double hyb_x = (double)fs.hyb_x;

    double *s1 = gdft_vec_ints(ci->igovlp, m, (double *)env, 3, nth);
    double *l1 = gdft_vec_ints(ci->giao_irjxp, m, (double *)env, 3, nth);
    double *t1 = gdft_vec_ints(ci->igkin, m, (double *)env, 3, nth);
    double *v1 = gdft_vec_ints(ci->ignuc, m, (double *)env, 3, nth);
    if (!s1 || !l1 || !t1 || !v1) {
        free(s1), free(l1), free(t1), free(v1);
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

    const gdft_mark mk = gdft_arena_mark();
    double *f1 = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *s1_ov = gdft_take((size_t)(3 * o * v) * sizeof(double));
    if (!f1 || !tmp || !s1_ov) {
        gdft_arena_free(mk);
        free(s1), free(l1), free(t1), free(v1);
        return -1;
    }

    for (int64_t k = 0; k < 3 * nn; k++)
        f1[k] = 0.5 * l1[k] + t1[k] + v1[k];
    free(l1), free(t1), free(v1);

    if (w->dfb && nmr_df_g1(bl, w, m, env, occ, o, hyb_x, fn_3c_ig1, nth, f1) != 0) {
        gdft_arena_free(mk);
        free(s1);
        return -1;
    }
    if (fs.is_dft)
        nmr_xc_g1(bl, w, job, m, pre_grid, env, nth, f1);

    for (int b = 0; b < 3; b++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, s1 + b * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, s1_oo + b * o * o, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, s1 + b * nn, n, virt, v, 0.0, tmp, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, tmp, v, 0.0, s1_ov + b * o * v, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, f1 + b * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, rhs + b * v * o, o);
        for (int64_t a = 0; a < v; a++)
            for (int64_t i = 0; i < o; i++)
                rhs[b * v * o + a * o + i] += w->eps[i] * s1_ov[b * o * v + i * v + a];
    }
    gdft_arena_free(mk);
    free(s1);
    return 0;
}

/* Preconditioned conjugate-gradient magnetic CPHF solver using unified BLAS-3 DF exchange. */
typedef struct {
    const gdft_wfn *w;
    const gdft_blas *bl;
    const double *occ, *virt;
    int64_t n, o, v, vo, nn;
    double hyb_x, hyb_lr;
    int nth;
    double *tmp, *right, *ex_d, *ex_lr, *k_ao, *k_mo;
} nmr_cphf_ctx;

static int nmr_cphf_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    nmr_cphf_ctx *ctx = vctx;
    const gdft_wfn *w = ctx->w;
    const gdft_blas *bl = ctx->bl;
    const int64_t n = ctx->n, o = ctx->o, v = ctx->v, vo = ctx->vo, nn = ctx->nn;
    for (int64_t b = 0; b < nvec; b++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, v, 1.0, ctx->virt, v, x + b * vo, o, 0.0,
            ctx->right + b * n * o, o);
    memset(ctx->ex_d, 0, (size_t)(nvec * nn) * sizeof(double));
    if (ctx->hyb_x != 0.0 && w->dfb && !w->df.pack)
        gdft_df_tk_store(bl, w->dfb, w->df.mf.nfit, n, ctx->occ, o, ctx->right, nvec, _NMR_TK_BLK, ctx->ex_d, ctx->nth);
    if (ctx->ex_lr) {
        memset(ctx->ex_lr, 0, (size_t)(nvec * nn) * sizeof(double));
        gdft_df_tk_store(bl, w->df_lr.store, w->df_lr.mf.nfit, n, ctx->occ, o, ctx->right, nvec, _NMR_TK_BLK, ctx->ex_lr, ctx->nth);
    }
    for (int64_t b = 0; b < nvec; b++) {
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                const double mij = ctx->hyb_x * ctx->ex_d[b * nn + i * n + j]
                    + (ctx->ex_lr ? ctx->hyb_lr * ctx->ex_lr[b * nn + i * n + j] : 0.0);
                const double mji = ctx->hyb_x * ctx->ex_d[b * nn + j * n + i]
                    + (ctx->ex_lr ? ctx->hyb_lr * ctx->ex_lr[b * nn + j * n + i] : 0.0);
                ctx->k_ao[b * nn + i * n + j] = 2.0 * (mji - mij);
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ctx->k_ao + b * nn, n, ctx->occ, o, 0.0, ctx->tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, ctx->virt, v, ctx->tmp, o, 0.0, ctx->k_mo + b * vo, o);
        for (int64_t a = 0; a < v; a++)
            for (int64_t i = 0; i < o; i++) {
                const double g = w->eps[o + a] - w->eps[i];
                const int64_t idx = b * vo + a * o + i;
                ax[idx] = g * x[idx] - 0.5 * ctx->k_mo[idx];
            }
    }
    return 0;
}

static int nmr_solve_bpcg(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *occ,
    const double *virt, const double *s1_oo, double *rhs, int nth, double *u_vo) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    GDFT_SPAN_STAGE(sp_cg, "nmr", "bpcg");
    const int64_t o = m->nel[0], v = nmo - o, vo = v * o;
    const gdft_func fs = *job->func;
    const double hyb_x = (double)fs.hyb_x;
    const double hyb_lr = (double)fs.hyb_lr;
    const int has_dfk = (w->dfb && !w->df.pack) || (hyb_lr != 0.0 && w->df_lr.store != NULL);

    if (!((hyb_x != 0.0 || hyb_lr != 0.0) && has_dfk && o > 0 && v > 0)) {
        for (int b = 0; b < 3; b++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++) {
                    const double gap = w->eps[o + a] - w->eps[i];
                    u_vo[b * vo + a * o + i] = gap > _NMR_GAP_CUT ? -rhs[b * vo + a * o + i] / gap : 0.0;
                }
        return 0;
    }

    const gdft_mark cmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * o) * sizeof(double));
    double *right = gdft_take((size_t)(3 * n * o) * sizeof(double));
    double *ex_d = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *ex_lr = (hyb_lr != 0.0 && w->df_lr.store) ? gdft_take((size_t)(3 * nn) * sizeof(double)) : NULL;
    double *k_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *k_mo = gdft_take((size_t)(3 * vo) * sizeof(double));
    double *precond = gdft_take((size_t)vo * sizeof(double));
    double *neg_rhs = gdft_take((size_t)(3 * vo) * sizeof(double));
    if (!tmp || !right || !ex_d || !k_ao || !k_mo || !precond || !neg_rhs) {
        gdft_arena_free(cmark);
        return -1;
    }

    /* Add -0.5 * K[D1_oo] to RHS, where D1_oo = -2 Co S1_oo Co^T. */
    for (int b = 0; b < 3; b++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, s1_oo + b * o * o, o, 0.0,
            right + b * n * o, o);
    memset(ex_d, 0, (size_t)(3 * nn) * sizeof(double));
    if (hyb_x != 0.0 && w->dfb && !w->df.pack)
        gdft_df_tk_store(bl, w->dfb, w->df.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_d, nth);
    if (ex_lr) {
        memset(ex_lr, 0, (size_t)(3 * nn) * sizeof(double));
        gdft_df_tk_store(bl, w->df_lr.store, w->df_lr.mf.nfit, n, occ, o, right, 3, _NMR_TK_BLK, ex_lr, nth);
    }
    for (int b = 0; b < 3; b++) {
        for (int64_t k = 0; k < nn; k++) {
            const double kv = hyb_x * ex_d[b * nn + k] + (ex_lr ? hyb_lr * ex_lr[b * nn + k] : 0.0);
            k_ao[b * nn + k] = 2.0 * kv;
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, k_ao + b * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, -0.5, virt, v, tmp, o, 1.0, rhs + b * vo, o);
    }

    for (int64_t a = 0; a < v; a++)
        for (int64_t i = 0; i < o; i++) {
            const double g = w->eps[o + a] - w->eps[i];
            precond[a * o + i] = g > _NMR_GAP_CUT ? 1.0 / g : 0.0;
        }
    for (int64_t k = 0; k < 3 * vo; k++)
        neg_rhs[k] = -rhs[k];

    nmr_cphf_ctx mctx = {
        .w = w, .bl = bl, .occ = occ, .virt = virt,
        .n = n, .o = o, .v = v, .vo = vo, .nn = nn,
        .hyb_x = hyb_x, .hyb_lr = hyb_lr, .nth = nth,
        .tmp = tmp, .right = right, .ex_d = ex_d, .ex_lr = ex_lr, .k_ao = k_ao, .k_mo = k_mo,
    };
    const gdft_bpcg_cfg cfg = {
        .maxit = _NMR_CPHF_MAXIT,
        .tol = job->nmr_tol > 0.0 ? job->nmr_tol : _NMR_CPHF_TOL,
        .denom_flr = 1e-30,
        .use_max_norm = 1,
        .rel_tol = 1,
        .nthreads = nth,
    };
    const int status = gdft_krylov_bpcg(bl, vo, 3, nmr_cphf_matvec, &mctx, precond, neg_rhs, &cfg, u_vo, NULL);
    gdft_arena_free(cmark);
    return status;
}

/* Coupled magnetic-field GIAO CPHF solver: computes U^(1),b_{vo} (3, v, o), S^(1),b_{oo} (3, o, o),
 * and optionally S^(1),b_{ao} (3, n, n) for GIAO-NMR and GIAO-VCD/ROA. */
int gdft_nmr_cphf_grid(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *pre_grid,
    int force_cosx, double *u_vo_out, double *s1_oo_out, double *s1_ao_out) {
    (void)force_cosx;
    const gdft_cint *ci = job->ci;
    if (!ci->giao_irjxp || !ci->igovlp || !ci->igkin || !ci->ignuc || m->nspin != 1)
        return -1;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t o = m->nel[0], v = nmo - o;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    const gdft_mark amark = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    double *occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *s1_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *rhs = gdft_take((size_t)(3 * v * o) * sizeof(double));
    double *u_vo = gdft_take((size_t)(3 * v * o) * sizeof(double));
    if (!env || !occ || !virt || !s1_oo || !rhs || !u_vo) {
        gdft_arena_free(amark);
        return -1;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }

    int st = nmr_build_rhs(w, job, m, pre_grid, env, occ, virt, nth, s1_ao_out, s1_oo, rhs);
    if (!st)
        st = nmr_solve_bpcg(w, job, m, occ, virt, s1_oo, rhs, nth, u_vo);
    if (!st) {
        if (u_vo_out)
            memcpy(u_vo_out, u_vo, (size_t)(3 * v * o) * sizeof(double));
        if (s1_oo_out)
            memcpy(s1_oo_out, s1_oo, (size_t)(3 * o * o) * sizeof(double));
    }
    gdft_arena_free(amark);
    return st;
}

int gdft_nmr_cphf(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int force_cosx,
    double *u_vo_out, double *s1_oo_out, double *s1_ao_out) {
    return gdft_nmr_cphf_grid(w, job, m, NULL, force_cosx, u_vo_out, s1_oo_out, s1_ao_out);
}

int gdft_nmr_run_grid(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *pre_grid,
    gdft_spec *spec) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->prinvxp || !ci->giao_irjxp || !ci->igovlp || !ci->igkin || !ci->ignuc || m->nspin != 1)
        return -1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    const gdft_mark amark = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    double *occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *s1_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *u_vo = gdft_take((size_t)(3 * v * o) * sizeof(double));
    double *d_ov = gdft_take((size_t)nn * sizeof(double));
    double *d_oo = gdft_take((size_t)nn * sizeof(double));
    double *d1_ao = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *d1_2x = gdft_take((size_t)(3 * nn) * sizeof(double));
    double *dia_int = gdft_take((size_t)(9 * nn) * sizeof(double));
    if (!env || !occ || !virt || !tmp || !s1_oo || !u_vo || !d_ov || !d_oo || !d1_ao || !d1_2x || !dia_int) {
        gdft_arena_free(amark);
        return -1;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    if (gdft_nmr_cphf_grid(w, job, m, pre_grid, 0, u_vo, s1_oo, NULL) != 0) {
        gdft_arena_free(amark);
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

    GDFT_SPAN_STAGE(sp_sh, "nmr", "shield");
    const int64_t fn_a01gp = nmr_sym(job->cartd ? "int1e_a01gp_cart" : "int1e_a01gp_sph");
    for (int a = 0; a < m->natm; a++) {
        env[4] = m->xyz_d[3 * a + 0];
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
            gdft_nmr_contract(n, _NMR_PPM, dia_int, w->D_f, pso, d1_2x, tensor);
            if (gdft_tensor_inv(bl, tensor, &iso_f, &aniso_f, 1) == 0) {
                spec->nmr_iso[a] = iso_f;
                spec->nmr_aniso[a] = aniso_f;
            }
        }
        free(a11), free(a01), free(pso);
    }
    gdft_arena_free(amark);
    return 0;
}

int gdft_nmr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    return gdft_nmr_run_grid(w, job, m, NULL, spec);
}
