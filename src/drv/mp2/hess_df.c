#include "priv.h"
#include "gdft/gdft_posthf.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

static int mp2_hess_df_resp_c(const mp2_hess_ctx *restrict ctx, const gdft_dfit *d, const double *v2_d,
    const int64_t *aux_atm, const double *first_t_cache, double *c_out) {
    const gdft_mark fn_mark = gdft_arena_mark();
    GDFT_SPAN_FN("mp2h");
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    double *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const double *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const double *h_d = ctx->h_d;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const double *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    double *m_fit_x_all = ctx->m_fit_x_all;
    const double *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const double *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const double *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    (void)gamma;
    (void)gamma_x_all;
    (void)p_oo_full;
    (void)p_vv;
    (void)y_pi;
    (void)y_pa;
    (void)p_tot;
    (void)v_tot;
    (void)m_fit;
    (void)z_sol;
    (void)p_tot_sum;
    (void)xc_map;
    (void)c_mp2;
    (void)c_scf;
    (void)h_mp2;
    (void)h_d;
    (void)v2_d;
    (void)aux_atm;
    (void)o_max;
    (void)v_max;
    (void)oa_max;
    (void)z_d;
    (void)cx_all;
    (void)p_tot_x_sum;
    (void)p_tot_x_s;
    (void)w_mp2_x;
    (void)m_fit_x_all;
    (void)d_scf_x_all;
    (void)p_unrel_x_all;
    (void)p_oo_full_x_all;
    (void)p_vv_x_all;
    (void)y_pi_x_all;
    (void)y_pa_x_all;
    double *dens_in = gdft_take((size_t)(2 * nxu * nn) * sizeof(double));
    if (!dens_in)
        return gdft_arena_free(fn_mark), -1;
    for (int64_t e = 0; e < nxu * nn; e++)
        dens_in[e] = (double)p_tot_x_sum[e], dens_in[nxu * nn + e] = (double)d_scf_x_all[e];
    gdft_df_coul_store(bl, d->store, &d->mf, n, d->pack, dens_in, 2 * nxu, c_out, NULL, nthreads);
    (void)0;
    /* Complete c_mp2_x and c_scf_x with explicit integral derivatives: V^-1 ( (P|D)^(x) - V^(x) c ) */
    {
        const int64_t ibytes_c = (int64_t)(nthreads > 8 ? 512 : 64) << 20;
    const int64_t limit_c = ibytes_c / (3 * nn * (int64_t)sizeof(double));
        const int64_t blk_c = limit_c > 0 ? limit_c : 1;
        int64_t *cut_c = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut_c = 0, widest_c = 0;
        cut_c[0] = m->nbas;
        for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
            if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut_c[ncut_c]] > blk_c)
                cut_c[++ncut_c] = sh;
        for (int64_t b = 0; b < ncut_c; b++) {
            const int64_t nb = d->offs[cut_c[b + 1]] - d->offs[cut_c[b]];
            if (nb > widest_c)
                widest_c = nb;
        }
        double *first_c = gdft_take((size_t)(3 * nn * widest_c) * sizeof(double));
        double *keep_c = gdft_take((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
        double *rhs_c = gdft_take_zeros(((size_t)(2 * nxu * naux)) * (sizeof(double)));
        void *opt_c = NULL;
        if (d->mf.low && rhs_c) {
            typedef int (*cint_fn_t)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
            cint_fn_t fn3 = (cint_fn_t)(intptr_t)ci->iperi3c;
            ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
            int64_t max_ao = 1, max_ax = 1;
            for (int64_t sh = 0; sh < m->nbas; sh++)
                if (d->offs[sh + 1] - d->offs[sh] > max_ao)
                    max_ao = d->offs[sh + 1] - d->offs[sh];
            for (int64_t sh = m->nbas; sh < d->nsh; sh++)
                if (d->offs[sh + 1] - d->offs[sh] > max_ax)
                    max_ax = d->offs[sh + 1] - d->offs[sh];
            const int64_t blk_len = 3 * max_ao * max_ao * max_ax;
            const int nth_r = nthreads > 1 ? nthreads : 1;
            const size_t r_stride = ((size_t)(2 * nxu * naux) + 7u) & ~(size_t)7u;
            const gdft_mark rmark = gdft_arena_mark();
            double *r_parts = gdft_take_zeros((size_t)nth_r * r_stride * sizeof(double));
#pragma omp parallel num_threads(nth_r) if (nth_r > 1)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *blk = gdft_take((size_t)blk_len * sizeof(double));
                double *work = gdft_take((size_t)(w1 > 0 ? w1 : 1) * sizeof(double));
                double *loc_r = r_parts + (size_t)gdft_tid() * r_stride;
                const int thr_ok = (blk != NULL && work != NULL && loc_r != NULL);
#pragma omp for schedule(guided)
                for (int64_t ksh = m->nbas; ksh < d->nsh; ksh++) {
                    if (!thr_ok) { continue; }
                    const int64_t k0 = d->offs[ksh] - n, nk = d->offs[ksh + 1] - d->offs[ksh];
                        const int64_t Ak = d->bas[ksh * BAS_SLOTS + ATOM_OF];
                        const int uk = ctx->atm_orbit[Ak];
                        const int is_uk = (ctx->rep_atm[uk] == Ak);
                        for (int64_t ish = 0; ish < m->nbas; ish++) {
                            const int64_t i0 = d->offs[ish], ni = d->offs[ish + 1] - i0;
                            const int64_t Ai = d->bas[ish * BAS_SLOTS + ATOM_OF];
                            for (int64_t jsh = 0; jsh < m->nbas; jsh++) {
                                if (w->schwarz && w->schwarz[ish * m->nbas + jsh] < 1e-12)
                                    continue;
                                const int64_t j0 = d->offs[jsh], nj = d->offs[jsh + 1] - j0;
                                const int64_t Aj = d->bas[jsh * BAS_SLOTS + ATOM_OF];
                                if (Ai == Aj && Ai == Ak)
                                    continue;
                                const int ui = ctx->atm_orbit[Ai];
                                const int is_ui = (ctx->rep_atm[ui] == Ai);
                                if (!is_ui && !is_uk)
                                    continue;
                                int shs[3] = { (int)ish, (int)jsh, (int)ksh };
                                if (!fn3(blk, NULL, shs, m->atm, m->natm, d->bas, (int)d->nsh, d->env, opt_c, work))
                                    continue;
                                const int64_t nji = nj * ni;
                                for (int k = 0; k < 3; k++) {
                                    for (int64_t z = 0; z < nk; z++) {
                                        const double *cb = blk + (k * nk + z) * nji;
                                        double acc_p = 0.0, acc_d = 0.0;
                                        for (int64_t a = 0; a < ni; a++)
                                            for (int64_t b = 0; b < nj; b++) {
                                                const double v = cb[b * ni + a];
                                                acc_p += v * (double)p_tot_sum[(i0 + a) * n + (j0 + b)];
                                                acc_d += v * w->D[(i0 + a) * n + (j0 + b)];
                                            }
                                        const int64_t gp = k0 + z;
                                        if (is_ui) {
                                            loc_r[(3 * ui + k) * naux + gp] -= 2.0 * acc_p;
                                            loc_r[(nxu + 3 * ui + k) * naux + gp] -= 2.0 * acc_d;
                                        }
                                        if (is_uk) {
                                            loc_r[(3 * uk + k) * naux + gp] += 2.0 * acc_p;
                                            loc_r[(nxu + 3 * uk + k) * naux + gp] += 2.0 * acc_d;
                                        }
                                    }
                                }
                            }
                        }
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_r; t++) {
                const double *loc_r = r_parts + (size_t)t * r_stride;
                for (int64_t e = 0; e < 2 * nxu * naux; e++)
                    rhs_c[e] += loc_r[e];
            }
            gdft_arena_free(rmark);
            if (opt_c) {
                ci->opt_del(&opt_c);
                opt_c = NULL;
            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                mp2_v2d_axpy_mv(v2_d, aux_atm, naux, ctx->u_map[x], -1.0, c_mp2, rhs_c + x * naux);
                mp2_v2d_axpy_mv(v2_d, aux_atm, naux, ctx->u_map[x], -1.0, c_scf, rhs_c + (nxu + x) * naux);
            }
            (void)0;
            gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
            for (int64_t e = 0; e < 2 * nxu * naux; e++)
                c_out[e] += rhs_c[e];
        } else if (first_t_cache && rhs_c) {
            /* Fast O(N^2 * Naux) unit-stride SIMD contraction using cached first_t (3, naux, n, n) + translational invariance! */
            int *atm_to_u = gdft_take((size_t)natm * sizeof(int));
            if (atm_to_u) {
                for (int A = 0; A < natm; A++)
                    atm_to_u[A] = -1;
                for (int64_t u = 0; u < ctx->nu; u++)
                    atm_to_u[ctx->rep_atm[u]] = (int)u;
                int tuse_c = nthreads > 1 ? nthreads : 1;
                (void)tuse_c;
#pragma omp parallel for num_threads(tuse_c) schedule(static) if (tuse_c > 1)
                for (int64_t gp = 0; gp < naux; gp++) {
                    const int A_p = (int)aux_atm[gp];
                    const int u_p = atm_to_u[A_p];
                    for (int k = 0; k < 3; k++) {
                        const double *restrict hkp = first_t_cache + (k * naux + gp) * nn;
                        double sum_mp2 = 0.0, sum_scf = 0.0;
                        for (int64_t mu = 0; mu < n; mu++) {
                            const int A_mu = (int)nuc->fn_atm[mu];
                            const int u_mu = atm_to_u[A_mu];
                            const double *restrict hrow = hkp + mu * n;
                            const double *restrict prow = p_tot_sum + mu * n;
                            const double *restrict drow = w->D + mu * n;
                            double sm = 0.0, sd = 0.0;
#pragma omp simd reduction(+ : sm, sd)
                            for (int64_t nu = 0; nu < n; nu++) {
                                const double hv = hrow[nu];
                                sm += hv * prow[nu];
                                sd += hv * drow[nu];
                            }
                            const double sm2 = 2.0 * sm, sd2 = 2.0 * sd;
                            if (u_mu >= 0) {
                                const int64_t x = 3 * (int64_t)u_mu + k;
                                rhs_c[x * naux + gp] -= sm2;
                                rhs_c[(nxu + x) * naux + gp] -= sd2;
                            }
                            sum_mp2 += sm2;
                            sum_scf += sd2;
                        }
                        if (u_p >= 0) {
                            const int64_t x = 3 * (int64_t)u_p + k;
                            rhs_c[x * naux + gp] += sum_mp2;
                            rhs_c[(nxu + x) * naux + gp] += sum_scf;
                        }
                    }
                }
            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
            for (int64_t x = 0; x < nxu; x++) {
                const double *vx = v2_d + ctx->u_map[x] * naux * naux;
                for (int64_t p = 0; p < naux; p++) {
                    double a1 = 0.0, a2 = 0.0;
                    for (int64_t q = 0; q < naux; q++) {
                        a1 += (double)vx[p * naux + q] * c_mp2[q];
                        a2 += (double)vx[p * naux + q] * c_scf[q];
                    }
                    rhs_c[x * naux + p] -= a1;
                    rhs_c[(nxu + x) * naux + p] -= a2;
                }
            }
            gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
            for (int64_t e = 0; e < 2 * nxu * naux; e++)
                c_out[e] += rhs_c[e];
        } else if (first_c && keep_c && rhs_c) {
            const int64_t n2s_c = (int64_t)m->nbas * m->nbas;
            for (int64_t e = 0; e < n2s_c; e++)
                keep_c[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
            for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
                double qk = 1.0;
                if (d->mf.scl) {
                    qk = 0.0;
                    const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                    for (int64_t p = p0; p < p1; p++) {
                        const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                        if (vp > qk)
                            qk = vp;
                    }
                }
                keep_c[n2s_c + (sh - m->nbas)] = qk;
            }
            const double tol3c_c = w->schwarz ? 1e-11 : 0.0;
            const double *qaux_c = keep_c + n2s_c;
            ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
            for (int64_t b = 0; b < ncut_c; b++) {
                const int64_t k0 = cut_c[b], k1 = cut_c[b + 1];
                const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                const int64_t *own = aux_atm + b0;
                const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                memset(first_c, 0, (size_t)(3 * nn * nb) * sizeof(double));
                gdft_3c_deriv(ci->iperi3c, (int64_t)opt_c, w1, first_c, d->offs, ao, aux, 3, n, nb, 0,
                    keep_c, qaux_c + (k0 - m->nbas), tol3c_c, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nb > 1)
                for (int64_t p = 0; p < nb; p++) {
                    const int64_t gp = b0 + p, A_p = own[p];
                    for (int k = 0; k < 3; k++) {
                        const double *h0k = first_c + k * nn * nb;
                        for (int64_t u = 0; u < ctx->nu; u++) {
                            const int A = ctx->rep_atm[u];
                            double s_mp2 = 0.0, s_scf = 0.0;
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++) {
                                    const double val = h0k[(mu * n + nu) * nb + p];
                                    const double val_t = h0k[(nu * n + mu) * nb + p];
                                    double acc = 0.0;
                                    if (nuc->fn_atm[mu] == A)
                                        acc -= val;
                                    if (nuc->fn_atm[nu] == A)
                                        acc -= val_t;
                                    if (A_p == A)
                                        acc += val + val_t;
                                    if (acc != 0.0) {
                                        s_mp2 += (double)acc * (double)p_tot_sum[mu * n + nu];
                                        s_scf += (double)acc * w->D[mu * n + nu];
                                    }
                                }
                            const int64_t x = 3 * u + k;
                            rhs_c[x * naux + gp] += s_mp2;
                            rhs_c[(nxu + x) * naux + gp] += s_scf;
                        }
                    }
                }
            }
            if (opt_c)
                ci->opt_del(&opt_c);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nx > 1)
            for (int64_t x = 0; x < nxu; x++) {
                mp2_v2d_axpy_mv(v2_d, aux_atm, naux, ctx->u_map[x], -1.0, c_mp2, rhs_c + x * naux);
                mp2_v2d_axpy_mv(v2_d, aux_atm, naux, ctx->u_map[x], -1.0, c_scf, rhs_c + (nxu + x) * naux);
            }
            if (d->mf.low)
                gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
            else {
                double *vi_f = gdft_take((size_t)(naux * naux) * sizeof(double));
                double *vi_d = gdft_take((size_t)(naux * naux) * sizeof(double));
                double *tmp_r = gdft_take((size_t)(2 * nxu * naux) * sizeof(double));
                if (vi_f && vi_d && tmp_r) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0, d->mf.rm12, nfit,
                        d->mf.rm12, nfit, 0.0, vi_f, naux);
                    for (int64_t e = 0; e < naux * naux; e++)
                        vi_d[e] = (double)vi_f[e];
                    memcpy(tmp_r, rhs_c, (size_t)(2 * nxu * naux) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 2 * nxu, naux, naux, 1.0, tmp_r, naux, vi_d,
                        naux, 0.0, rhs_c, naux);
                }
                (void)0;
            }
            for (int64_t e = 0; e < 2 * nxu * naux; e++)
                c_out[e] += rhs_c[e];
        }
        (void)0;
    }

    gdft_arena_free(fn_mark);
    return 0;
}

static void mp2_hess_wts0_fit(const mp2_hess_ctx *restrict ctx, const gdft_dfit *d, const double *v2_d,
    const int64_t *aux_atm, int do_ri, int do_jk, double *wts_0_fit, double *wts_0_aux) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t nx = ctx->nx, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    double *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const double *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const double *h_d = ctx->h_d;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const double *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    double *m_fit_x_all = ctx->m_fit_x_all;
    const double *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const double *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const double *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    (void)gamma;
    (void)gamma_x_all;
    (void)p_oo_full;
    (void)p_vv;
    (void)y_pi;
    (void)y_pa;
    (void)p_tot;
    (void)v_tot;
    (void)m_fit;
    (void)z_sol;
    (void)p_tot_sum;
    (void)xc_map;
    (void)c_mp2;
    (void)c_scf;
    (void)h_mp2;
    (void)h_d;
    (void)v2_d;
    (void)aux_atm;
    (void)o_max;
    (void)v_max;
    (void)oa_max;
    (void)z_d;
    (void)cx_all;
    (void)p_tot_x_sum;
    (void)p_tot_x_s;
    (void)w_mp2_x;
    (void)m_fit_x_all;
    (void)d_scf_x_all;
    (void)p_unrel_x_all;
    (void)p_oo_full_x_all;
    (void)p_vv_x_all;
    (void)y_pi_x_all;
    (void)y_pa_x_all;
    /* Build wts_0_fit = 4 * gamma * C_o C_v^T (sym) for R^x contribution */
    memset(wts_0_fit, 0, (size_t)(nfit * nn) * sizeof(double));
    if (do_ri) for (int s = 0; s < ns; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const double *Cs = w->C_f + s * n * nmo;
        const gdft_mark am = gdft_arena_mark();
        double *co = gdft_take((size_t)(n * os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < os; i++)
                co[mu * os + i] = Cs[mu * nmo + core + i];
            for (int64_t a = 0; a < vs; a++)
                cv[mu * vs + a] = Cs[mu * nmo + Os + a];
        }
        const int par_w0 = (nthreads > 1 && nfit > 1);
        const int saved_w0 = (par_w0 && bl->get_threads) ? bl->get_threads() : 0;
        if (par_w0 && bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (par_w0)
        for (int64_t p = 0; p < nfit; p++) {
            const gdft_mark pam = gdft_arena_mark();
            double *gv = gdft_take((size_t)(os * vs) * sizeof(double));
            double *gn = gdft_take((size_t)(os * n) * sizeof(double));
            double *ao = gdft_take((size_t)nn * sizeof(double));
            for (int64_t i = 0; i < os; i++)
                memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn, n, 0.0, ao, n);
            double *dst = wts_0_fit + p * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] += 2.0 * (ao[a * n + b] + ao[b * n + a]);
            gdft_arena_free(pam);
        }
        if (par_w0 && bl->set_threads && saved_w0 > 0)
            bl->set_threads(saved_w0);
        gdft_arena_free(am);
    }
    if (do_jk && (double)job->func->hyb_x != 0.0) {
        const double hyb0 = (double)job->func->hyb_x;
        for (int s = 0; s < ns; s++) {
            const int64_t Os = O[s];
            if (Os <= 0)
                continue;
            const double *Cs = w->C_f + s * n * nmo;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *xp = gdft_take((size_t)(n * Os) * sizeof(double));
            double *yp = gdft_take((size_t)(n * Os) * sizeof(double)), *ao = gdft_take((size_t)nn * sizeof(double));
            double *bfull = gdft_df_store_is_pk(d->store) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
            for (int64_t p = 0; p < nfit; p++) {
                const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bp, n, co, Os, 0.0, xp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xp, Os, 0.0, yp, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, yp, Os, co, Os, 0.0, ao, n);
                double *dst = wts_0_fit + p * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= hyb0 * (ao[a * n + b] + ao[b * n + a]);
            }
            gdft_arena_free(am);
        }
    }
    if (!d->mf.low)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, wts_0_fit, nn, 0.0,
            wts_0_aux, nn);
    else if (wts_0_aux) {
        if (wts_0_aux != wts_0_fit)
            memcpy(wts_0_aux, wts_0_fit, (size_t)(naux * nn) * sizeof(double));
        gdft_metfac_rx(bl, &d->mf, nn, wts_0_aux, nthreads);
    }
}

typedef struct {
    const mp2_hess_ctx *ctx;
    const gdft_dfit *d;
    const double *v2_d, *first_t_cache, *c_out, *wts_0_fit, *wts_0_aux;
    const int64_t *aux_atm, *cut, *atm_ao_off, *atm_ao_idx;
    double *m_fit_x_buf, *wts_x_fit, *wts_x_aux, *wts_x_all, *first, *keep, *h_resp;
    const double *qaux_keep;
    void *opt;
    int do_ri, do_jk;
    int64_t ncut, max_na, npair;
    double hyb_f, tol3c;
    double *gn0_all[2], *xk0_pre[2], *yk0_pre[2], *xk_exp[2];
    double *vm_d, *v_inv_3c, *wts_0_tri, *wts_x_tri;
    double *gn_x_t_buf, *xkx_buf, *ykx_buf;
    int64_t *atm_p0, *atm_p1;
    uint8_t *atm_contig;
} mp2_df3c_st;

#define MP2_DF3C_UNPACK(st) \
    const mp2_hess_ctx *ctx = (st)->ctx; \
    const gdft_dfit *d = (st)->d; \
    const gdft_wfn *w = ctx->w; \
    const gdft_job *job = ctx->job; \
    const gdft_mol *m = ctx->m; \
    const gdft_cphf_nuc *nuc = ctx->nuc; \
    const gdft_blas *bl = ctx->bl; \
    const gdft_cint *ci = ctx->ci; \
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm; \
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux; \
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim; \
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off; \
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all; \
    double *const *p_tot = ctx->p_tot; \
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf, *p_tot_sum = ctx->p_tot_sum; \
    const double *cx_all = ctx->cx_all, *d_scf_x_all = ctx->d_scf_x_all; \
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s; \
    const double *v2_d = (st)->v2_d, *first_t_cache = (st)->first_t_cache, *c_out = (st)->c_out; \
    const double *wts_0_fit = (st)->wts_0_fit, *wts_0_aux = (st)->wts_0_aux; \
    const int64_t *aux_atm = (st)->aux_atm, *cut = (st)->cut; \
    const int64_t *atm_ao_off = (st)->atm_ao_off, *atm_ao_idx = (st)->atm_ao_idx; \
    double *m_fit_x_buf = (st)->m_fit_x_buf, *wts_x_fit = (st)->wts_x_fit, *wts_x_aux = (st)->wts_x_aux; \
    double *wts_x_all = (st)->wts_x_all, *first = (st)->first, *keep = (st)->keep, *h_resp = (st)->h_resp; \
    const double *qaux_keep = (st)->qaux_keep; \
    void *opt = (st)->opt; \
    const int do_ri = (st)->do_ri, do_jk = (st)->do_jk; \
    const int64_t ncut = (st)->ncut, max_na = (st)->max_na, npair = (st)->npair; \
    const double hyb_f = (st)->hyb_f, tol3c = (st)->tol3c; \
    double **gn0_all = (st)->gn0_all, **xk0_pre = (st)->xk0_pre, **yk0_pre = (st)->yk0_pre, **xk_exp = (st)->xk_exp; \
    double *vm_d = (st)->vm_d, *v_inv_3c = (st)->v_inv_3c; \
    double *wts_0_tri = (st)->wts_0_tri, *wts_x_tri = (st)->wts_x_tri; \
    double *gn_x_t_buf = (st)->gn_x_t_buf, *xkx_buf = (st)->xkx_buf, *ykx_buf = (st)->ykx_buf; \
    int64_t *atm_p0 = (st)->atm_p0, *atm_p1 = (st)->atm_p1; \
    uint8_t *atm_contig = (st)->atm_contig; \
    (void)w; (void)job; (void)m; (void)nuc; (void)bl; (void)ci; (void)nthreads; (void)ns; (void)natm; \
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)nxu; (void)core; (void)dim; \
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all; (void)p_tot; \
    (void)c_mp2; (void)c_scf; (void)p_tot_sum; (void)cx_all; (void)d_scf_x_all; \
    (void)p_tot_x_sum; (void)p_tot_x_s; (void)v2_d; (void)first_t_cache; (void)c_out; \
    (void)wts_0_fit; (void)wts_0_aux; (void)aux_atm; (void)cut; (void)atm_ao_off; (void)atm_ao_idx; \
    (void)m_fit_x_buf; (void)wts_x_fit; (void)wts_x_aux; (void)wts_x_all; (void)first; (void)keep; (void)h_resp; \
    (void)qaux_keep; (void)opt; (void)do_ri; (void)do_jk; (void)ncut; (void)max_na; (void)npair; \
    (void)hyb_f; (void)tol3c; (void)gn0_all; (void)xk0_pre; (void)yk0_pre; (void)xk_exp; \
    (void)vm_d; (void)v_inv_3c; (void)wts_0_tri; (void)wts_x_tri; \
    (void)gn_x_t_buf; (void)xkx_buf; (void)ykx_buf; (void)atm_p0; (void)atm_p1; (void)atm_contig

static void mp2_hess_df_3c_precomp(mp2_df3c_st *st) {
    const mp2_hess_ctx *ctx = st->ctx;
    const gdft_dfit *d = st->d;
    const gdft_wfn *w = ctx->w;
    const gdft_blas *bl = ctx->bl;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    (void)nthreads;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v;
    double *const *gamma = ctx->gamma, *const *p_tot = ctx->p_tot;
    const double *wts_0_fit = st->wts_0_fit;
    const int64_t *aux_atm = st->aux_atm;
    const int do_ri = st->do_ri;
    const double hyb_f = st->hyb_f;
        /* Precompute gn0[s] (nfit, os, n) = gamma0[s] * C_v^T once before the x loop */
        double *gn0_all[2] = { NULL, NULL };
        if (do_ri) for (int s = 0; s < ns; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const double *Cs = w->C_f + s * n * nmo;
            gn0_all[s] = gdft_big_alloc((size_t)(nfit * os * n) * sizeof(double));
            if (gn0_all[s]) {
                double *cv0 = gdft_take((size_t)(n * vs) * sizeof(double));
                double *gn0_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(double));
                if (cv0 && gn0_t) {
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t a = 0; a < vs; a++)
                            cv0[mu * vs + a] = Cs[mu * nmo + Os + a];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os * nfit, n, vs, 1.0, gamma[s], vs, cv0, vs, 0.0, gn0_t, n);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                    for (int64_t p = 0; p < nfit; p++) {
                        double *dst_p = gn0_all[s] + p * os * n;
                        for (int64_t i = 0; i < os; i++)
                            memcpy(dst_p + i * n, gn0_t + (i * nfit + p) * n, (size_t)n * sizeof(double));
                    }
                }
                gdft_big_free(gn0_t);
                (void)0;
            }
        }
        /* Assemble wts_x_all (nx, naux, nn) */
        double *vm_d = gdft_take_zeros(((size_t)(naux * nn)) * (sizeof(double)));
        double *v_inv_3c = NULL;
        int64_t *atm_p0 = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *atm_p1 = gdft_take((size_t)natm * sizeof(int64_t));
        uint8_t *atm_contig = gdft_take((size_t)natm * sizeof(uint8_t));
        if (atm_p0 && atm_p1 && atm_contig) {
            for (int64_t A = 0; A < natm; A++)
                atm_p0[A] = naux, atm_p1[A] = 0, atm_contig[A] = 1;
            for (int64_t p = 0; p < naux; p++) {
                const int64_t A = aux_atm[p];
                if (A >= 0 && A < natm) {
                    if (p < atm_p0[A]) atm_p0[A] = p;
                    if (p + 1 > atm_p1[A]) atm_p1[A] = p + 1;
                }
            }
            for (int64_t p = 0; p < naux; p++) {
                const int64_t A = aux_atm[p];
                if (A >= 0 && A < natm)
                    for (int64_t B = 0; B < natm; B++)
                        if (B != A && p >= atm_p0[B] && p < atm_p1[B])
                            atm_contig[B] = 0;
            }
        } else {
            (void)0;
            atm_p0 = atm_p1 = NULL, atm_contig = NULL;
        }
        /* Pre-pack symmetric upper triangle (mu <= nu) of wts_0_fit for 3.6x faster G^T * wts_0_fit */
        const int64_t npair = n * (n + 1) / 2;
        double *wts_0_tri = d->mf.low ? gdft_big_alloc((size_t)(nfit * npair) * sizeof(double)) : NULL;
        double *wts_x_tri = d->mf.low ? gdft_big_alloc((size_t)(naux * npair) * sizeof(double)) : NULL;
        if (wts_0_tri) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
            for (int64_t p = 0; p < nfit; p++) {
                const double *src = wts_0_fit + p * nn;
                double *dst = wts_0_tri + p * npair;
                int64_t idx = 0;
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(dst + idx, src + mu * n + mu, (size_t)(n - mu) * sizeof(double));
                    idx += n - mu;
                }
            }
        }
        if (!d->mf.low && vm_d && atm_p0) {
            v_inv_3c = gdft_take((size_t)(naux * naux) * sizeof(double));
            if (v_inv_3c) {
                if (bl->dsyrk) {
                    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, naux, nfit, 1.0, d->mf.rm12, nfit, 0.0, v_inv_3c, naux);
                    for (int64_t i = 0; i < naux; i++)
                        for (int64_t j = 0; j < i; j++)
                            v_inv_3c[i * naux + j] = v_inv_3c[j * naux + i];
                } else {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0, d->mf.rm12, nfit, d->mf.rm12, nfit,
                        0.0, v_inv_3c, naux);
                }
            }
        }
        /* Hoist unperturbed xk0[s] = dfb * C_o and yk0[s] = P_tot * xk0[s] once outside the x loop */
        double *xk0_pre[2] = { NULL, NULL }, *yk0_pre[2] = { NULL, NULL };
        if (hyb_f != 0.0) {
            const int sv_pre = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
            for (int s = 0; s < ns; s++) {
                const int64_t Os = O[s];
                if (Os <= 0)
                    continue;
                xk0_pre[s] = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                yk0_pre[s] = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                if (xk0_pre[s] && yk0_pre[s]) {
                    const double *Cs = w->C_f + s * n * nmo;
                    const gdft_mark pam = gdft_arena_mark();
                    double *co = gdft_take((size_t)(n * Os) * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++)
                        memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                    const int is_pk = gdft_df_store_is_pk(d->store);
#pragma omp parallel num_threads(nthreads)
                    {
                        const gdft_mark tm = gdft_arena_mark();
                        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
                        for (int64_t p = 0; p < nfit; p++) {
                            const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull);
                            double *xp0 = xk0_pre[s] + p * n * Os, *yp0 = yk0_pre[s] + p * n * Os;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bp, n, co, Os, 0.0, xp0, Os);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xp0, Os, 0.0, yp0, Os);
                        }
                        gdft_arena_free(tm);
                    }
                    gdft_arena_free(pam);
                }
            }
            if (bl->set_threads && sv_pre > 0)
                bl->set_threads(sv_pre);
        }
        int64_t max_os = 0, max_Os = 0;
        for (int s = 0; s < ns; s++) {
            if (o[s] > max_os) max_os = o[s];
            if (O[s] > max_Os) max_Os = O[s];
        }
        double *gn_x_t_buf = (do_ri && max_os > 0) ? gdft_big_alloc((size_t)(max_os * nfit * n) * sizeof(double)) : NULL;
        double *xkx_buf = (hyb_f != 0.0 && max_Os > 0) ? gdft_big_alloc((size_t)(nfit * n * max_Os) * sizeof(double)) : NULL;
        double *ykx_buf = (hyb_f != 0.0 && max_Os > 0) ? gdft_big_alloc((size_t)(nfit * n * max_Os) * sizeof(double)) : NULL;
    st->npair = npair; st->vm_d = vm_d; st->v_inv_3c = v_inv_3c;
    st->atm_p0 = atm_p0; st->atm_p1 = atm_p1; st->atm_contig = atm_contig;
    st->wts_0_tri = wts_0_tri; st->wts_x_tri = wts_x_tri;
    st->gn_x_t_buf = gn_x_t_buf; st->xkx_buf = xkx_buf; st->ykx_buf = ykx_buf;
    for (int s = 0; s < 2; s++) {
        st->gn0_all[s] = gn0_all[s]; st->xk0_pre[s] = xk0_pre[s]; st->yk0_pre[s] = yk0_pre[s];
    }
}

static void mp2_hess_df_3c_batch_xk(mp2_df3c_st *st, int64_t x0, int64_t xw) {
    MP2_DF3C_UNPACK(st);
            if (hyb_f != 0.0) {
                double *xk_aux[2] = { NULL, NULL };
                for (int s = 0; s < ns; s++)
                    if (O[s] > 0) {
                        xk_aux[s] = gdft_big_alloc((size_t)(xw * naux * n * O[s]) * sizeof(double));
                        xk_exp[s] = (naux == nfit) ? xk_aux[s] : gdft_big_alloc((size_t)(xw * nfit * n * O[s]) * sizeof(double));
                        if (xk_aux[s]) {
                            const int64_t xk_rows = xw * naux;
                            const size_t xk_row_bytes = (size_t)(n * O[s]) * sizeof(double);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && xk_rows > 1)
                            for (int64_t r = 0; r < xk_rows; r++) {
                                memset(xk_aux[s] + r * n * O[s], 0, xk_row_bytes);
                            }
                        }
                    }
                for (int64_t b = 0; b < ncut; b++) {
                    const int64_t k0 = cut[b], k1 = cut[b + 1];
                    const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                    const int64_t *own = aux_atm + b0;
                    if (!first_t_cache) {
                        const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        memset(first, 0, (size_t)(3 * nn * nb) * sizeof(double));
                        gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep,
                            qaux_keep + (k0 - m->nbas), tol3c, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
                    }
                    for (int s = 0; s < ns; s++) {
                        if (O[s] <= 0 || !xk_aux[s])
                            continue;
                        const int64_t Os = O[s];
                        const double *Cs = w->C_f + s * n * nmo;
                        const gdft_mark am = gdft_arena_mark();
                        double *co = gdft_take((size_t)(n * Os) * sizeof(double));
                        for (int64_t mu = 0; mu < n; mu++)
                            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                        const int saved_xk = bl->get_threads ? bl->get_threads() : 0;
                        if (bl->set_threads)
                            bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
                        {
                            const gdft_mark tam = gdft_arena_mark();
                            double *mat = gdft_take((size_t)nn * sizeof(double));
                            double *ha = gdft_take((size_t)(max_na * n) * sizeof(double));
                            double *co_a = gdft_take((size_t)(max_na * Os) * sizeof(double));
                            double *h_co = gdft_take((size_t)(max_na * Os) * sizeof(double));
#pragma omp for schedule(static)
                            for (int64_t p = 0; p < nb; p++) {
                                const int64_t gp = b0 + p, A_p = own[p];
                                for (int64_t xl = 0; xl < xw; xl++) {
                                    const int64_t x = x0 + xl;
                                    const int64_t u = x / 3, k = x % 3;
                                    const int A = ctx->rep_atm[u];
                                    const double *h0k = first + k * nn * nb;
                                    double *dst_x = xk_aux[s] + ((xl * naux + gp) * n * Os);
                                    const int64_t a0 = atm_ao_off[A], na = atm_ao_off[A + 1] - a0;
                                    if (A != A_p) {
                                        if (na <= 0)
                                            continue;
                                        const int64_t *rows = atm_ao_idx + a0;
                                        for (int64_t r = 0; r < na; r++) {
                                            const int64_t mu = rows[r];
                                            double *har = ha + r * n;
                                            if (first_t_cache)
                                                memcpy(har, first_t_cache + (k * naux + gp) * nn + mu * n, (size_t)n * sizeof(double));
                                            else
                                                for (int64_t nu = 0; nu < n; nu++)
                                                    har[nu] = h0k[(mu * n + nu) * nb + p];
                                            memcpy(co_a + r * Os, co + mu * Os, (size_t)Os * sizeof(double));
                                        }
                                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, Os, na, -1.0, ha, n, co_a, Os, 0.0, dst_x, Os);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, Os, n, -1.0, ha, n, co, Os, 0.0, h_co, Os);
                                        for (int64_t r = 0; r < na; r++) {
                                            double *dr = dst_x + rows[r] * Os;
                                            const double *sr = h_co + r * Os;
                                            for (int64_t i = 0; i < Os; i++)
                                                dr[i] += sr[i];
                                        }
                                    } else {
                                        const double *restrict hkp_c = first_t_cache ? (first_t_cache + (k * naux + gp) * nn) : NULL;
                                        for (int64_t mu = 0; mu < n; mu++) {
                                            const int am_f = nuc->fn_atm[mu] == A;
                                            for (int64_t nu = 0; nu < n; nu++) {
                                                const double val = hkp_c ? hkp_c[mu * n + nu] : h0k[(mu * n + nu) * nb + p];
                                                const double val_t = hkp_c ? hkp_c[nu * n + mu] : h0k[(nu * n + mu) * nb + p];
                                                double acc = val + val_t;
                                                if (am_f)
                                                    acc -= val;
                                                if (nuc->fn_atm[nu] == A)
                                                    acc -= val_t;
                                                mat[mu * n + nu] = acc;
                                            }
                                        }
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, mat, n, co, Os, 0.0, dst_x, Os);
                                    }
                                }
                            }
                            gdft_arena_free(tam);
                        }
                        if (bl->set_threads && saved_xk > 0)
                            bl->set_threads(saved_xk);
                        gdft_arena_free(am);
                    }
                }
                const gdft_mark xkm = gdft_arena_mark();
                double *mx_b = gdft_take((size_t)(xw * nfit * naux + 1) * sizeof(double));
                const int sv_3c = mp2_blas_single(bl, nthreads > 1 && xw > 1);
                if (mx_b) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && xw > 1)
                    for (int64_t xl = 0; xl < xw; xl++) {
                        const int64_t x = x0 + xl;
                        const gdft_mark xam = gdft_arena_mark();
                        double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                        mp2_v2d_fill(v2_d, aux_atm, naux, ctx->u_map[x], vx);
                        double *mx = mx_b + xl * nfit * naux;
                        if (!d->mf.low) {
                            double *tm = gdft_take((size_t)(naux * nfit) * sizeof(double));
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0, d->mf.rm12, nfit,
                                vx, naux, 0.0, tm, naux);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5, tm, naux,
                                d->mf.rm12, nfit, 0.0, mx, nfit);
                        } else {
                            double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                            const int64_t A_g = ctx->u_map[x] / 3;
                            int64_t gp0 = naux, gp1 = 0;
                            int gctg = 1;
                            for (int64_t p = 0; p < naux; p++) {
                                if (aux_atm[p] == A_g) {
                                    if (p < gp0) gp0 = p;
                                    if (p + 1 > gp1) gp1 = p + 1;
                                }
                            }
                            for (int64_t p = gp0; p < gp1; p++)
                                if (aux_atm[p] != A_g) gctg = 0;
                            if (gctg && gp1 > gp0)
                                mp2_chol_gauge_atm(bl, &d->mf, vx, gp0, gp1, dmx, mx);
                            else
                                mp2_chol_gauge(bl, &d->mf, vx, dmx, mx);
                        }
                        gdft_arena_free(xam);
                    }
                    for (int s = 0; s < ns; s++) {
                        if (O[s] <= 0 || !xk_aux[s] || !xk_exp[s] || !xk0_pre[s])
                            continue;
                        const int64_t Os = O[s], nOs = n * Os;
                        const double *xk0 = xk0_pre[s];
                        const int64_t nb_col = nOs < 512 ? nOs : 512;
                        const int64_t nblk_col = (nOs + nb_col - 1) / nb_col;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && xw * nblk_col > 1)
                        for (int64_t xl = 0; xl < xw; xl++) {
                            for (int64_t hb = 0; hb < nblk_col; hb++) {
                                const int64_t h0 = hb * nb_col;
                                const int64_t wid = nOs - h0 < nb_col ? nOs - h0 : nb_col;
                                const double *mx = mx_b + xl * nfit * naux;
                                const double *src = xk_aux[s] + xl * naux * nOs + h0;
                                double *dst = xk_exp[s] + xl * nfit * nOs + h0;
                                if (!d->mf.low) {
                                    const gdft_mark xam = gdft_arena_mark();
                                    double *s_blk = gdft_take((size_t)(naux * wid) * sizeof(double));
                                    double *k_blk = gdft_take((size_t)(nfit * wid) * sizeof(double));
                                    double *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(double));
                                    for (int64_t p = 0; p < naux; p++)
                                        memcpy(s_blk + p * wid, src + p * nOs, (size_t)wid * sizeof(double));
                                    for (int64_t p = 0; p < nfit; p++)
                                        memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(double));
                                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, wid, naux, 1.0, d->mf.rm12, nfit,
                                        s_blk, wid, 0.0, d_blk, wid);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, nfit, 1.0, mx, nfit,
                                        k_blk, wid, 1.0, d_blk, wid);
                                    for (int64_t p = 0; p < nfit; p++)
                                        memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(double));
                                    gdft_arena_free(xam);
                                } else {
                                    const gdft_mark xam = gdft_arena_mark();
                                    double *dblk = gdft_take((size_t)(naux * wid) * sizeof(double));
                                    double *k_blk = gdft_take((size_t)(naux * wid) * sizeof(double));
                                    double *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(double));
                                    for (int64_t p = 0; p < naux; p++) {
                                        const double sc = d->mf.scl[p];
                                        const double *restrict sp = src + p * nOs;
                                        double *restrict bp = dblk + p * wid;
                                        for (int64_t e = 0; e < wid; e++)
                                            bp[e] = sc * (double)sp[e];
                                    }
                                    bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, wid, 1.0,
                                        d->mf.low, naux, dblk, wid);
                                    for (int64_t p = 0; p < nfit; p++) {
                                        double *restrict dp = d_blk + p * wid;
                                        const double *restrict bp = dblk + p * wid;
                                        for (int64_t e = 0; e < wid; e++)
                                            dp[e] = (double)bp[e];
                                    }
                                    for (int64_t p = 0; p < naux; p++)
                                        memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(double));
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, naux, 1.0, mx, naux,
                                        k_blk, wid, 1.0, d_blk, wid);
                                    for (int64_t p = 0; p < nfit; p++)
                                        memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(double));
                                    gdft_arena_free(xam);
                                }
                            }
                        }
                    }
                }
                mp2_blas_restore(bl, sv_3c);
                gdft_arena_free(xkm);
                for (int s = 0; s < 2; s++)
                    if (xk_aux[s] && xk_aux[s] != xk_exp[s])
                        gdft_big_free(xk_aux[s]);
            }
}

static void mp2_hess_df_wtsx_hyb(const gdft_blas *bl, const gdft_df_store *store, const double *co, const double *cxo,
    const double *p_tot, const double *pxs, const double *xk0, const double *yk0, const double *xk_exp_s,
    int64_t n, int64_t Os, int64_t nfit, int64_t xl, int nthreads, double hyb_s,
    double *xkx, double *ykx, double *wts_x_fit, double *m_x_d) {
    (void)nthreads;
    const int64_t nn = n * n;
    const int is_pk = gdft_df_store_is_pk(store);
    const int saved_hyb = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark pam = gdft_arena_mark();
        double *ao = gdft_take((size_t)nn * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = gdft_df_slice_ptr(store, p, n, bfull);
            const double *xp0 = xk0 + p * n * Os, *yp0 = yk0 + p * n * Os;
            double *xpx = xkx + p * n * Os, *ypx = ykx + p * n * Os;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bp, n, cxo, Os, 0.0, xpx, Os);
            if (xk_exp_s) {
                const double *xke = xk_exp_s + (xl * nfit + p) * n * Os;
                for (int64_t e = 0; e < n * Os; e++)
                    xpx[e] += xke[e];
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, pxs, n, xp0, Os, 0.0, ypx, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot, n, xpx, Os, 1.0, ypx, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, ypx, Os, co, Os, 0.0, ao, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, yp0, Os, cxo, Os, 1.0, ao, n);
            double *dst = wts_x_fit + p * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] -= hyb_s * (ao[a * n + b] + ao[b * n + a]);
        }
        gdft_arena_free(pam);
    }
    const int64_t mf_tile = 128;
    const int64_t mf_nblk = (nfit + mf_tile - 1) / mf_tile;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static)
    for (int64_t bp = 0; bp < mf_nblk; bp++) {
        for (int64_t bq = 0; bq < mf_nblk; bq++) {
            const int64_t p0 = bp * mf_tile, q0 = bq * mf_tile;
            const int64_t np_b = nfit - p0 < mf_tile ? nfit - p0 : mf_tile;
            const int64_t nq_b = nfit - q0 < mf_tile ? nfit - q0 : mf_tile;
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0,
                xkx + p0 * n * Os, n * Os, yk0 + q0 * n * Os, n * Os, 1.0,
                m_x_d + p0 * nfit + q0, nfit);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0,
                xk0 + p0 * n * Os, n * Os, ykx + q0 * n * Os, n * Os, 1.0,
                m_x_d + p0 * nfit + q0, nfit);
        }
    }
    if (bl->set_threads && saved_hyb > 0)
        bl->set_threads(saved_hyb);
}

static void mp2_hess_df_wtsx_rm12(const gdft_blas *bl, const double *rm12, const double *wts_x_fit,
    int64_t naux, int64_t nfit, int64_t nn, int64_t e_tile, int64_t e_nblk, int nthreads, double *wts_x_aux) {
    (void)nthreads;
    const int sv_el = mp2_blas_single(bl, nthreads > 1 && e_nblk > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t be = 0; be < e_nblk; be++) {
        const int64_t e0 = be * e_tile;
        const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, nfit, 1.0, rm12, nfit,
            wts_x_fit + e0, nn, 0.0, wts_x_aux + e0, nn);
    }
    mp2_blas_restore(bl, sv_el);
}

static void mp2_hess_df_3c_batch_wtsx(mp2_df3c_st *st, int64_t x0, int64_t xw) {
    MP2_DF3C_UNPACK(st);
            for (int64_t xl = 0; xl < xw; xl++) {
                const int64_t x = x0 + xl;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                for (int64_t p = 0; p < nfit; p++) {
                    memset(wts_x_fit + p * nn, 0, (size_t)nn * sizeof(double));
                }
            if (do_ri) for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const double *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                const double *gx_s = gamma_x_all[s] ? (gamma_x_all[s] + x * os * nfit * vs) : NULL;
                const gdft_mark am = gdft_arena_mark();
                double *co = gdft_take((size_t)(n * os) * sizeof(double)), *cv = gdft_take((size_t)(n * vs) * sizeof(double));
                double *cxo = gdft_take((size_t)(n * os) * sizeof(double)), *cxv = gdft_take((size_t)(n * vs) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        co[mu * os + i] = Cs[mu * nmo + core + i], cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cv[mu * vs + a] = Cs[mu * nmo + Os + a], cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                }
                double *gn_x_t = gn_x_t_buf;
                if (gn_x_t) {
                    const int64_t gn_rows = os * nfit;
                    const int64_t gn_tile = 256;
                    const int64_t gn_nblk = (gn_rows + gn_tile - 1) / gn_tile;
                    const int saved_3c = bl->get_threads ? bl->get_threads() : 0;
                    if (bl->set_threads)
                        bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && gn_nblk > 1)
                    for (int64_t br = 0; br < gn_nblk; br++) {
                        const int64_t r0 = br * gn_tile;
                        const int64_t nr = gn_rows - r0 < gn_tile ? gn_rows - r0 : gn_tile;
                        if (gx_s) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0, gx_s + r0 * vs, vs, cv, vs,
                                0.0, gn_x_t + r0 * n, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0, gamma[s] + r0 * vs, vs, cxv,
                                vs, 1.0, gn_x_t + r0 * n, n);
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0, gamma[s] + r0 * vs, vs, cxv,
                                vs, 0.0, gn_x_t + r0 * n, n);
                        }
                    }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                    for (int64_t p = 0; p < nfit; p++) {
                        const gdft_mark pam = gdft_arena_mark();
                        double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                        double *ao = gdft_take((size_t)nn * sizeof(double));
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gn + i * n, gn_x_t + (i * nfit + p) * n, (size_t)n * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn, n, 0.0, ao, n);
                        if (gn0_all[s]) {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, cxo, os, gn0_all[s] + p * os * n, n, 1.0, ao, n);
                        } else {
                            double *gv0 = gdft_take((size_t)(os * vs) * sizeof(double));
                            for (int64_t i = 0; i < os; i++)
                                memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv0, vs, cv, vs, 0.0, gn, n);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, cxo, os, gn, n, 1.0, ao, n);
                        }
                        double *dst = wts_x_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] += 2.0 * (ao[a * n + b] + ao[b * n + a]);
                        gdft_arena_free(pam);
                    }
                    if (bl->set_threads && saved_3c > 0)
                        bl->set_threads(saved_3c);
                    (void)gn_x_t;
                }
                gdft_arena_free(am);
            }
            const double hyb = do_jk ? (double)job->func->hyb_x : 0.0, hyb_s = hyb;
            double *m_x_d = hyb != 0.0 ? gdft_take_zeros(((size_t)(nfit * nfit)) * (sizeof(double))) : NULL;
            double *m_x_0 = hyb != 0.0 ? gdft_take_zeros(((size_t)(nfit * nfit)) * (sizeof(double))) : NULL;
            if (hyb != 0.0 && m_x_d && m_x_0) {
                for (int s = 0; s < ns; s++) {
                    const int64_t Os = O[s];
                    if (Os <= 0)
                        continue;
                    const double *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                    const double *pxs = p_tot_x_s + (x * ns + s) * nn;
                    const gdft_mark am = gdft_arena_mark();
                    double *co = gdft_take((size_t)(n * Os) * sizeof(double)), *cxo = gdft_take((size_t)(n * Os) * sizeof(double));
                    const double *xk0 = xk0_pre[s];
                    const double *yk0 = yk0_pre[s];
                    double *xkx = xkx_buf;
                    double *ykx = ykx_buf;
                    if (xk0 && yk0 && xkx && ykx) {
                        for (int64_t mu = 0; mu < n; mu++) {
                            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                            memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(double));
                        }
                        mp2_hess_df_wtsx_hyb(bl, d->store, co, cxo, p_tot[s], pxs, xk0, yk0, xk_exp[s],
                            n, Os, nfit, xl, nthreads, hyb_s, xkx, ykx, wts_x_fit, m_x_d);
                    }
                    (void)xkx, (void)ykx;
                    gdft_arena_free(am);
                }
            }
            if (hyb != 0.0 && m_x_d) {
                double *mfx = m_fit_x_buf + x * nfit * nfit;
                for (int64_t e = 0; e < nfit * nfit; e++)
                    mfx[e] -= 0.5 * hyb_s * m_x_d[e];
            }
            (void)0;
            const int64_t e_tile = 1024;
            const int64_t e_nblk = (nn + e_tile - 1) / e_tile;
            if (d->mf.low) { /* the transform of the unperturbed weights moves with the coordinate too: G^T wts_0 */
                const gdft_mark am = gdft_arena_mark();
                double *work = gdft_take((size_t)(naux * naux) * sizeof(double));
                double *gx = gdft_take((size_t)(nfit * nfit) * sizeof(double));
                const int64_t coord = ctx->u_map[x], A = coord / 3;
                double *vxf_c = gdft_take((size_t)(naux * naux) * sizeof(double));
                mp2_v2d_fill(v2_d, aux_atm, naux, coord, vxf_c);
                if (atm_p0 && A >= 0 && A < natm && atm_contig[A] && atm_p1[A] > atm_p0[A])
                    mp2_chol_gauge_atm(bl, &d->mf, vxf_c, atm_p0[A], atm_p1[A], work, gx);
                else
                    mp2_chol_gauge(bl, &d->mf, vxf_c, work, gx);
                if (wts_0_tri && wts_x_tri) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                    for (int64_t p = 0; p < nfit; p++) {
                        const double *src = wts_x_fit + p * nn;
                        double *dst = wts_x_tri + p * npair;
                        int64_t idx = 0;
                        for (int64_t mu = 0; mu < n; mu++) {
                            memcpy(dst + idx, src + mu * n + mu, (size_t)(n - mu) * sizeof(double));
                            idx += n - mu;
                        }
                    }
                    const int64_t t_tile = 256;
                    const int64_t t_nblk = (npair + t_tile - 1) / t_tile;
                    const int64_t g_nblk = nfit >= 256 ? 8 : 1;
                    const int sv_g = mp2_blas_single(bl, nthreads > 1 && t_nblk > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && t_nblk > 1)
                    for (int64_t be = 0; be < t_nblk; be++) {
                        const int64_t e0 = be * t_tile;
                        const int64_t ne = npair - e0 < t_tile ? npair - e0 : t_tile;
                        for (int64_t ib = 0; ib < g_nblk; ib++) {
                            const int64_t p0 = (nfit * ib) / g_nblk;
                            const int64_t p1 = (nfit * (ib + 1)) / g_nblk;
                            if (p1 <= p0)
                                continue;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, p1 - p0, ne, nfit - p0, 1.0,
                                gx + p0 * nfit + p0, nfit, wts_0_tri + p0 * npair + e0, npair, 1.0,
                                wts_x_tri + p0 * npair + e0, npair);
                        }
                    }
                    mp2_blas_restore(bl, sv_g);
                    gdft_metfac_rx(bl, &d->mf, npair, wts_x_tri, nthreads);
                    double *unp_dst = do_jk ? wts_x_aux : (wts_x_all + xl * naux * nn);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                    for (int64_t p = 0; p < naux; p++) {
                        const double *src = wts_x_tri + p * npair;
                        double *dst = unp_dst + p * nn;
                        int64_t idx = 0;
                        for (int64_t mu = 0; mu < n; mu++) {
                            dst[mu * n + mu] = src[idx++];
                            for (int64_t nu = mu + 1; nu < n; nu++) {
                                const double val = src[idx++];
                                dst[mu * n + nu] = val;
                                dst[nu * n + mu] = val;
                            }
                        }
                    }
                } else {
                    const int sv_g = mp2_blas_single(bl, nthreads > 1 && e_nblk > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                    for (int64_t be = 0; be < e_nblk; be++) {
                        const int64_t e0 = be * e_tile;
                        const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, ne, nfit, 1.0, gx, nfit, wts_0_fit + e0, nn, 1.0,
                            wts_x_fit + e0, nn);
                    }
                    mp2_blas_restore(bl, sv_g);
                    if (wts_x_aux != wts_x_fit)
                        memcpy(wts_x_aux, wts_x_fit, (size_t)(naux * nn) * sizeof(double));
                    gdft_metfac_rx(bl, &d->mf, nn, wts_x_aux, nthreads);
                }
                gdft_arena_free(am);
            } else {
                mp2_hess_df_wtsx_rm12(bl, d->mf.rm12, wts_x_fit, naux, nfit, nn, e_tile, e_nblk, nthreads, wts_x_aux);
            }
            if (!d->mf.low && vm_d && v_inv_3c) {
                const int64_t coord = ctx->u_map[x];
                const int64_t A = coord / 3;
                double *vxf = gdft_take((size_t)(naux * naux) * sizeof(double));
                mp2_v2d_fill(v2_d, aux_atm, naux, coord, vxf);
                const gdft_mark am = gdft_arena_mark();
                if (A >= 0 && A < natm && atm_contig[A] && atm_p1[A] > atm_p0[A]) {
                    const int64_t p0 = atm_p0[A], p1 = atm_p1[A], na = p1 - p0;
                    /* V^(x) = E_A R_A + C_A E_A^T where R_A = vxf[p0:p1, :], C_A = vxf[:, p0:p1] with rows [p0:p1) zeroed */
                    double *t1 = gdft_take((size_t)(na * nn) * sizeof(double));
                    double *ca = gdft_take((size_t)(naux * na) * sizeof(double));
                    double *u2 = gdft_take((size_t)(naux * na) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nn, naux, 1.0, vxf + p0 * naux, naux,
                        wts_0_aux, nn, 0.0, t1, nn);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, na, -0.5, v_inv_3c + p0, naux,
                        t1, nn, 1.0, wts_x_aux, nn);
                    for (int64_t p = 0; p < naux; p++) {
                        double *restrict dst = ca + p * na;
                        if (p >= p0 && p < p1) {
                            memset(dst, 0, (size_t)na * sizeof(double));
                        } else {
                            memcpy(dst, vxf + p * naux + p0, (size_t)na * sizeof(double));
                        }
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, na, naux, 1.0, v_inv_3c, naux, ca, na, 0.0, u2, na);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, na, -0.5, u2, na,
                        wts_0_aux + p0 * nn, nn, 1.0, wts_x_aux, nn);
                } else {
                    double *vi_vx = gdft_take((size_t)(naux * naux) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0, v_inv_3c, naux, vxf, naux, 0.0, vi_vx, naux);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, naux, -0.5, vi_vx, naux, wts_0_aux, nn, 1.0, wts_x_aux, nn);
                }
                gdft_arena_free(am);
            }
            if (do_jk) {
                const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                const double *px = p_tot_x_sum + x * nn, *dx = d_scf_x_all + x * nn;
#pragma omp parallel for num_threads(nthreads) schedule(static)
                for (int64_t p = 0; p < naux; p++) {
                    const double cmx = (double)cmp2x[p], csx = (double)cscfx[p];
                    const double cm = (double)c_mp2[p], cs = (double)c_scf[p];
                    double *restrict dst = wts_x_all + (xl * naux + p) * nn;
                    for (int64_t e = 0; e < nn; e++)
                        dst[e] = wts_x_aux[p * nn + e] + cmx * w->D_f[e] + cm * dx[e] + csx * p_tot_sum[e]
                            + cs * px[e];
                }
            } else if (!(d->mf.low && wts_0_tri && wts_x_tri)) {
                if (wts_x_all != wts_x_aux || xl != 0) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                    for (int64_t p = 0; p < naux; p++) {
                        memcpy(wts_x_all + (xl * naux + p) * nn, wts_x_aux + p * nn, (size_t)nn * sizeof(double));
                    }
                }
            }
            }
            if (x0 == 0 && xw == nxu)
                GDFT_MP2_PROBE_AT("dwts", 0, 'f', wts_x_all, nxu * naux * nn);
}

static void mp2_hess_df_3c_contract(mp2_df3c_st *st, int64_t x0, int64_t xw) {
    MP2_DF3C_UNPACK(st);
            /* Block over fitting shells to contract wts_x_all[0..xw) directly with (mu nu | P)^(y)
             * via translational invariance (O(1) per (mu, nu, p) — eliminates d3_ao and natm factor!). */
            for (int64_t b = 0; b < (first_t_cache ? 1 : ncut); b++) {
                const int64_t k0 = first_t_cache ? m->nbas : cut[b], k1 = first_t_cache ? d->nsh : cut[b + 1];
                const int64_t b0 = first_t_cache ? 0 : (d->offs[k0] - n);
                const int64_t nb = first_t_cache ? naux : (d->offs[k1] - d->offs[k0]);
                const int64_t *own = aux_atm + b0;
                const gdft_mark hm = gdft_arena_mark();
                const int nth_h = (nthreads > 1 && nb > 1) ? nthreads : 1;
                const size_t h_str = ((size_t)(xw * nx) + 7u) & ~(size_t)7u;
                double *h_loc = gdft_take_zeros((size_t)nth_h * h_str * sizeof(double));
                double *first_t = first_t_cache ? NULL : gdft_take((size_t)(3 * nb * nn) * sizeof(double));
                if (!first_t_cache && h_loc && first_t) {
                    const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    memset(first, 0, (size_t)(3 * nn * nb) * sizeof(double));
                    gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep, qaux_keep + (k0 - m->nbas),
                        tol3c, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
#pragma omp parallel for collapse(2) num_threads(nth_h) schedule(static) if (nth_h > 1)
                    for (int k = 0; k < 3; k++) {
                        for (int64_t p = 0; p < nb; p++) {
                            const double *restrict src = first + k * nn * nb + p;
                            double *restrict dst = first_t + (k * nb + p) * nn;
                            for (int64_t e = 0; e < nn; e++)
                                dst[e] = src[e * nb];
                        }
                    }
                }
                if (h_loc && (first_t_cache || first_t)) {
#pragma omp parallel num_threads(nth_h) if (nth_h > 1)
                    {
                        const int tid = gdft_tid();
                        double *hl = h_loc + (size_t)tid * h_str;
#pragma omp for schedule(static)
                        for (int64_t p = 0; p < nb; p++) {
                            const int64_t gp = b0 + p, A_p = own[p];
                            for (int k = 0; k < 3; k++) {
                                const double *restrict hkp = first_t_cache ? (first_t_cache + (k * naux + gp) * nn) : (first_t + (k * nb + p) * nn);
                                for (int64_t mu = 0; mu < n; mu++) {
                                    const int A_mu = (int)nuc->fn_atm[mu];
                                    const double *restrict hm_row = hkp + mu * n;
                                    for (int64_t xl = 0; xl < xw; xl++) {
                                        const double *restrict wm = wts_x_all + (xl * naux + gp) * nn + mu * n;
                                        double s_mu_f = 0.0;
                                        for (int64_t nu = 0; nu < n; nu++)
                                            s_mu_f += wm[nu] * hm_row[nu];
                                        const double s_mu = 2.0 * s_mu_f;
                                        double *restrict hx = hl + xl * nx;
                                        hx[3 * A_mu + k] -= s_mu;
                                        hx[3 * A_p + k] += s_mu;
                                    }
                                }
                            }
                        }
                    }
                    for (int t_id = 0; t_id < nth_h; t_id++) {
                        const double *hl = h_loc + (size_t)t_id * h_str;
                        for (int64_t xl = 0; xl < xw; xl++)
                            for (int64_t y = 0; y < nx; y++)
                                h_resp[(x0 + xl) * nx + y] += hl[xl * nx + y];
                    }
                }
                gdft_arena_free(hm);
            }
}

#undef MP2_DF3C_UNPACK

static int mp2_hess_df_3c_resp(const mp2_hess_ctx *restrict ctx, const gdft_dfit *d, const double *v2_d,
    const int64_t *aux_atm, double *m_fit_x_buf, int do_ri, int do_jk, const double *first_t_cache, const double *c_out,
    const double *wts_0_fit, const double *wts_0_aux, double *wts_x_fit, double *wts_x_aux) {
    const gdft_mark fn_mark = gdft_arena_mark();
    int status = 0;
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    double *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const double *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const double *h_d = ctx->h_d;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const double *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    double *m_fit_x_all = ctx->m_fit_x_all;
    const double *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const double *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const double *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    (void)gamma;
    (void)gamma_x_all;
    (void)p_oo_full;
    (void)p_vv;
    (void)y_pi;
    (void)y_pa;
    (void)p_tot;
    (void)v_tot;
    (void)m_fit;
    (void)z_sol;
    (void)p_tot_sum;
    (void)xc_map;
    (void)c_mp2;
    (void)c_scf;
    (void)h_mp2;
    (void)h_d;
    (void)v2_d;
    (void)aux_atm;
    (void)o_max;
    (void)v_max;
    (void)oa_max;
    (void)z_d;
    (void)cx_all;
    (void)p_tot_x_sum;
    (void)p_tot_x_s;
    (void)w_mp2_x;
    (void)m_fit_x_all;
    (void)d_scf_x_all;
    (void)p_unrel_x_all;
    (void)p_oo_full_x_all;
    (void)p_vv_x_all;
    (void)y_pi_x_all;
    (void)y_pa_x_all;
    /* Precompute (mu nu | P)^(y) in AO basis per fitting block and contract with wts_x */
    const int64_t ibytes = (int64_t)(nthreads > 8 ? 512 : 64) << 20;
    const int64_t limit = ibytes / (3 * nn * (int64_t)sizeof(double));
    const int64_t blk_lim = limit > 0 ? limit : 1;
    int64_t *cut = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
    cut[0] = m->nbas;
    for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
        if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > blk_lim)
            cut[++ncut] = sh;
    for (int64_t b = 0; b < ncut; b++) {
        const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
        if (nb > widest)
            widest = nb;
    }
    const double hyb_f_cap = do_jk ? (double)job->func->hyb_x : 0.0;
    int64_t O_sum = 0;
    for (int s = 0; s < ns; s++)
        O_sum += O[s];
    const size_t xk_one_bytes = (hyb_f_cap != 0.0) ? (size_t)(2 * naux * n * O_sum) * sizeof(double) : 0;
    const size_t wts_one_bytes = (size_t)(naux * nn) * sizeof(double) + xk_one_bytes;
    const size_t wts_cap_bytes = (nthreads > 8 ? (size_t)4u : (size_t)1u) << 30;
    int64_t x_blk = (wts_one_bytes > 0 && wts_one_bytes < wts_cap_bytes) ? (int64_t)(wts_cap_bytes / wts_one_bytes) : 1;
    if (x_blk < 1)
        x_blk = 1;
    if (x_blk > nxu)
        x_blk = nxu;
    double *first = gdft_take((size_t)(3 * nn * widest) * sizeof(double));
    double *keep = gdft_take((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
    double *wts_x_all = (x_blk == 1) ? wts_x_aux : gdft_take((size_t)(x_blk * naux * nn) * sizeof(double));
    int64_t *atm_ao_off = gdft_take_zeros(((size_t)(natm + 1)) * (sizeof(int64_t)));
    int64_t *atm_ao_idx = gdft_take((size_t)(n + 1) * sizeof(int64_t));
    int64_t max_na = 1;
    void *opt = NULL;
    if (!first || !keep || !wts_x_all || !atm_ao_off || !atm_ao_idx)
        status = -1;
    else {
        const int64_t n2s = (int64_t)m->nbas * m->nbas;
        for (int64_t e = 0; e < n2s; e++)
            keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            double qk = 1.0;
            if (d->mf.scl) {
                qk = 0.0;
                const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                for (int64_t p = p0; p < p1; p++) {
                    const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                    if (vp > qk)
                        qk = vp;
                }
            }
            keep[n2s + (sh - m->nbas)] = qk;
        }
        for (int64_t mu = 0; mu < n; mu++)
            atm_ao_off[nuc->fn_atm[mu] + 1]++;
        for (int A = 0; A < natm; A++) {
            if (atm_ao_off[A + 1] > max_na)
                max_na = atm_ao_off[A + 1];
            atm_ao_off[A + 1] += atm_ao_off[A];
        }
        int64_t *cur_pos = gdft_take_zeros(((size_t)natm) * (sizeof(int64_t)));
        if (cur_pos) {
            for (int64_t mu = 0; mu < n; mu++) {
                const int A = (int)nuc->fn_atm[mu];
                atm_ao_idx[atm_ao_off[A] + cur_pos[A]++] = mu;
            }
            (void)0;
        } else
            status = -1;
        const double tol3c = w->schwarz ? 1e-11 : 0.0;
        const double *qaux_keep = keep + n2s;
        ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        /* Stream B^(x) * C_o per perturbation batch [x0, x0 + xw) inside the x0 loop when hyb != 0. */
        const double hyb_f = do_jk ? (double)job->func->hyb_x : 0.0;
        mp2_df3c_st st = {
            .ctx = ctx, .d = d, .v2_d = v2_d, .first_t_cache = first_t_cache, .c_out = c_out,
            .wts_0_fit = wts_0_fit, .wts_0_aux = wts_0_aux, .aux_atm = aux_atm, .cut = cut,
            .atm_ao_off = atm_ao_off, .atm_ao_idx = atm_ao_idx, .m_fit_x_buf = m_fit_x_buf,
            .wts_x_fit = wts_x_fit, .wts_x_aux = wts_x_aux, .wts_x_all = wts_x_all,
            .first = first, .keep = keep, .h_resp = h_resp, .qaux_keep = qaux_keep,
            .opt = opt, .do_ri = do_ri, .do_jk = do_jk, .ncut = ncut, .max_na = max_na,
            .hyb_f = hyb_f, .tol3c = tol3c
        };
        mp2_hess_df_3c_precomp(&st);
        for (int64_t x0 = 0; x0 < nxu; x0 += x_blk) {
            const int64_t xw = nxu - x0 < x_blk ? nxu - x0 : x_blk;
            st.xk_exp[0] = st.xk_exp[1] = NULL;
            mp2_hess_df_3c_batch_xk(&st, x0, xw);
            mp2_hess_df_3c_batch_wtsx(&st, x0, xw);
            mp2_hess_df_3c_contract(&st, x0, xw);
            for (int s = 0; s < 2; s++)
                gdft_big_free(st.xk_exp[s]);
        }
        for (int s = 0; s < 2; s++)
            gdft_big_free(st.xk0_pre[s]), gdft_big_free(st.yk0_pre[s]), gdft_big_free(st.gn0_all[s]);
        gdft_big_free(st.gn_x_t_buf), gdft_big_free(st.xkx_buf), gdft_big_free(st.ykx_buf);
        gdft_big_free(st.wts_0_tri), gdft_big_free(st.wts_x_tri);
    }
    if (opt)
        ci->opt_del(&opt);
    gdft_arena_free(fn_mark);
    return status;
}

static int mp2_hess_df_2c_resp(const mp2_hess_ctx *restrict ctx, const gdft_dfit *d, const double *v2_d,
    const int64_t *aux_atm, const double *m_fit_x_buf, int do_ri, int do_jk, int do_finalize,
    const double *c_out, double wt, double *hess, double *dipd) {
    const gdft_mark fn_mark = gdft_arena_mark();
    GDFT_SPAN_FN("mp2h");
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    double *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    double *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    double *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    double *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const double *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const double *h_d = ctx->h_d;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const double *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    double *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    double *m_fit_x_all = ctx->m_fit_x_all;
    const double *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const double *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const double *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid;
    (void)nuc;
    (void)bl;
    (void)ci;
    (void)d;
    (void)nthreads;
    (void)ns;
    (void)natm;
    (void)n;
    (void)nmo;
    (void)nn;
    (void)nfit;
    (void)naux;
    (void)nx;
    (void)core;
    (void)dim;
    (void)O;
    (void)o;
    (void)v;
    (void)off;
    (void)gamma;
    (void)gamma_x_all;
    (void)p_oo_full;
    (void)p_vv;
    (void)y_pi;
    (void)y_pa;
    (void)p_tot;
    (void)v_tot;
    (void)m_fit;
    (void)z_sol;
    (void)p_tot_sum;
    (void)xc_map;
    (void)c_mp2;
    (void)c_scf;
    (void)h_mp2;
    (void)h_d;
    (void)v2_d;
    (void)aux_atm;
    (void)o_max;
    (void)v_max;
    (void)oa_max;
    (void)z_d;
    (void)cx_all;
    (void)p_tot_x_sum;
    (void)p_tot_x_s;
    (void)w_mp2_x;
    (void)m_fit_x_all;
    (void)d_scf_x_all;
    (void)p_unrel_x_all;
    (void)p_oo_full_x_all;
    (void)p_vv_x_all;
    (void)y_pi_x_all;
    (void)y_pa_x_all;
    int status = 0;
    /* Metric 2c response: -sum_{PQ} M_aux^x[PQ] * V^(y)[PQ] */
    double *m_aux_x = gdft_take_zeros(((size_t)(naux * naux)) * (sizeof(double)));
    double *m_aux_0 = gdft_take_zeros(((size_t)(naux * naux)) * (sizeof(double)));
    double *vx_d = gdft_take((size_t)(naux * naux) * sizeof(double));
    double *vm_d = gdft_take((size_t)(naux * naux) * sizeof(double));
    if (m_aux_x && m_aux_0 && vx_d && vm_d) {
        double *m_fit_0 = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        status |= !m_fit_0;
        if (do_ri && m_fit_0) {
            for (int64_t e = 0; e < nfit * nfit; e++)
                m_fit_0[e] = 4.0 * m_fit[e];
            mp2_metric_aux(bl, &d->mf, m_fit, 4.0, m_aux_0, nthreads);
        }
        if (do_jk && (double)job->func->hyb_x != 0.0) {
            const double hyb0 = (double)job->func->hyb_x;
            double *mx0 = gdft_take_zeros(((size_t)(nfit * nfit)) * (sizeof(double)));
            if (mx0) {
                for (int s = 0; s < ns; s++) {
                    const int64_t Os = O[s];
                    if (Os <= 0)
                        continue;
                    const double *Cs = w->C_f + s * n * nmo;
                    double *co = gdft_take((size_t)(n * Os) * sizeof(double));
                    double *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                    double *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                    if (co && xk && yk) {
                        const int sv_mx = mp2_blas_single(bl, nthreads > 1);
                        for (int64_t mu = 0; mu < n; mu++)
                            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                        const int is_pk = gdft_df_store_is_pk(d->store);
#pragma omp parallel num_threads(nthreads)
                        {
                            const gdft_mark tm = gdft_arena_mark();
                            double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
                            for (int64_t p = 0; p < nfit; p++) {
                                const double *bp = gdft_df_slice_ptr(d->store, p, n, bfull);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bp, n, co, Os, 0.0, xk + p * n * Os, Os);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xk + p * n * Os, Os, 0.0, yk + p * n * Os, Os);
                            }
                            gdft_arena_free(tm);
                        }
                        mp2_blas_restore(bl, sv_mx);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0, xk, n * Os, yk, n * Os, 1.0, mx0, nfit);
                    }
                    gdft_big_free(xk), gdft_big_free(yk);
                }
                for (int64_t e = 0; m_fit_0 && e < nfit * nfit; e++)
                    m_fit_0[e] -= 2.0 * hyb0 * mx0[e];
                mp2_metric_aux(bl, &d->mf, mx0, -2.0 * (double)hyb0, m_aux_0, nthreads);
                (void)0;
            }
        }
        double *v_inv_shared = NULL;
        if (!d->mf.low) {
            v_inv_shared = gdft_take((size_t)(naux * naux) * sizeof(double));
            double *vi_f = gdft_take((size_t)(naux * naux) * sizeof(double));
            if (v_inv_shared && vi_f) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0, d->mf.rm12, nfit,
                    d->mf.rm12, nfit, 0.0, vi_f, naux);
                for (int64_t e = 0; e < naux * naux; e++)
                    v_inv_shared[e] = (double)vi_f[e];
            }
            (void)0;
        }
        int64_t *a2_p0 = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *a2_p1 = gdft_take((size_t)natm * sizeof(int64_t));
        uint8_t *a2_ctg = gdft_take((size_t)natm * sizeof(uint8_t));
        if (a2_p0 && a2_p1 && a2_ctg) {
            for (int64_t A = 0; A < natm; A++)
                a2_p0[A] = naux, a2_p1[A] = 0, a2_ctg[A] = 1;
            for (int64_t p = 0; p < naux; p++) {
                const int64_t A = aux_atm[p];
                if (A >= 0 && A < natm) {
                    if (p < a2_p0[A]) a2_p0[A] = p;
                    if (p + 1 > a2_p1[A]) a2_p1[A] = p + 1;
                }
            }
            for (int64_t p = 0; p < naux; p++) {
                const int64_t A = aux_atm[p];
                if (A >= 0 && A < natm)
                    for (int64_t B = 0; B < natm; B++)
                        if (B != A && p >= a2_p0[B] && p < a2_p1[B])
                            a2_ctg[B] = 0;
            }
        } else {
            (void)0;
            a2_p0 = a2_p1 = NULL, a2_ctg = NULL;
        }
        const int saved_2c = bl->get_threads ? bl->get_threads() : 0;
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tam = gdft_arena_mark();
            double *mx = gdft_take((size_t)(naux * naux) * sizeof(double));
            double *vx = gdft_take((size_t)(naux * naux) * sizeof(double));
            double *vm = gdft_take((size_t)(naux * naux) * sizeof(double));
            double *mv = v_inv_shared ? gdft_take((size_t)(naux * naux) * sizeof(double)) : NULL;
#pragma omp for schedule(static)
            for (int64_t x = 0; x < nxu; x++) {
                if (!mx || !vx || !vm || (v_inv_shared && !mv))
                    continue;
                memset(mx, 0, (size_t)(naux * naux) * sizeof(double));
                mp2_metric_aux(bl, &d->mf, m_fit_x_buf + x * nfit * nfit, 4.0, mx, 1);
                const int64_t coord = ctx->u_map[x], Ax = coord / 3;
                mp2_v2d_fill(v2_d, aux_atm, naux, coord, vx);
                const double *vxf = vx;
                if (d->mf.low) {
                    /* R^x carries the Cholesky gauge G: -> R^T (G^T M0 + M0 G) R of the unperturbed fitted weight M0 */
                    const gdft_mark gm = gdft_arena_mark();
                    double *gx = gdft_take((size_t)(nfit * nfit) * sizeof(double));
                    double *dm = gdft_take((size_t)(nfit * nfit) * sizeof(double));
                    if (a2_p0 && Ax >= 0 && Ax < natm && a2_ctg[Ax] && a2_p1[Ax] > a2_p0[Ax])
                        mp2_chol_gauge_atm(bl, &d->mf, vxf, a2_p0[Ax], a2_p1[Ax], vm, gx);
                    else
                        mp2_chol_gauge(bl, &d->mf, vxf, vm, gx);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nfit, nfit, 1.0, gx, nfit, m_fit_0, nfit, 0.0, dm, nfit);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, nfit, 1.0, m_fit_0, nfit, gx, nfit, 1.0, dm, nfit);
                    mp2_metric_aux(bl, &d->mf, dm, 1.0, mx, 1);
                    gdft_arena_free(gm);
                } else {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0, m_aux_0, naux, vx, naux, 0.0,
                        vm, naux);
                    if (d->mf.low)
                        gdft_metfac_solve(bl, &d->mf, vm, naux);
                    else if (v_inv_shared && mv) {
                        memcpy(mv, vm, (size_t)(naux * naux) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0, mv, naux, v_inv_shared, naux,
                            0.0, vm, naux);
                    }
                    for (int64_t p = 0; p < naux; p++)
                        for (int64_t q = 0; q < naux; q++)
                            mx[p * naux + q] -= 0.5 * (vm[p * naux + q] + vm[q * naux + p]);
                }
                if (do_jk) {
                    const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                    for (int64_t p = 0; p < naux; p++)
                        for (int64_t q = 0; q < naux; q++)
                            mx[p * naux + q] += cmp2x[p] * c_scf[q] + c_scf[p] * cmp2x[q]
                                + c_mp2[p] * cscfx[q] + cscfx[p] * c_mp2[q];
                }
                GDFT_MP2_PROBE_AT("dm", x, 'd', mx, naux * naux);
                for (int64_t y = 0; y < nx; y++) {
                    const int64_t By = y / 3, ky = y % 3;
                    double acc = 0.0;
                    if (a2_p0 && By >= 0 && By < natm && a2_ctg[By] && a2_p1[By] > a2_p0[By]) {
                        const int64_t p0 = a2_p0[By], p1 = a2_p1[By];
                        const double *restrict dk = v2_d + ky * naux * naux;
                        for (int64_t p = p0; p < p1; p++) {
                            const double *restrict mp = mx + p * naux;
                            const double *restrict dp = dk + p * naux;
                            double s_out = 0.0, s_in = 0.0;
                            for (int64_t q = 0; q < p0; q++)
                                s_out -= mp[q] * dp[q];
                            for (int64_t q = p0; q < p1; q++)
                                s_in -= 2.0 * mp[q] * dp[q];
                            for (int64_t q = p1; q < naux; q++)
                                s_out -= mp[q] * dp[q];
                            acc += 2.0 * s_out + s_in;
                        }
                    } else {
                        acc = mp2_v2d_dot(v2_d, aux_atm, naux, y, mx);
                    }
                    h_resp[x * nx + y] -= 0.5 * acc;
                }
            }
            gdft_arena_free(tam);
        }
        if (bl->set_threads && saved_2c > 0)
            bl->set_threads(saved_2c);
        (void)0;
    } else
        status = -1;
    (void)0;
    if (!do_finalize) {
        gdft_arena_free(fn_mark);
        return status ? -1 : 0;
    }
    if (ctx->h_u) {
        const double *rmat = ctx->r_mat;
        for (int A = 0; A < natm; A++) {
            const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
            const double *R = rmat + g * 9;
            for (int B = 0; B < natm; B++) {
                int Bp = 0;
                for (int t = 0; t < natm; t++)
                    if (ctx->perm[g * natm + t] == B) {
                        Bp = t;
                        break;
                    }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double sum = 0.0;
                        for (int c = 0; c < 3; c++)
                            for (int d2 = 0; d2 < 3; d2++)
                                sum += (double)R[a * 3 + c] * ctx->h_u[(3 * u + c) * nx + 3 * Bp + d2] * (double)R[b * 3 + d2];
                        h_mp2[(3 * A + a) * nx + 3 * B + b] += sum;
                    }
            }
        }
    }
    mp2_hess_finalize(natm, nx, wt, h_mp2, hess);
    if (dipd) {
        double *dip = gdft_vec_ints(ci->r, m, m->env, 3, nthreads);
        double *irp = gdft_vec_ints(ci->irp, m, m->env, 9, nthreads);
        if (dip && irp) {
            double *dp = gdft_take((size_t)(3 * nxu) * sizeof(double));
            if (dp) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, nn, 1.0, p_tot_x_sum, nn, dip, nn, 0.0, dp, 3);
                for (int A = 0; A < natm; A++) {
                    const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
                    const double *R = ctx->r_mat + g * 9;
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double sum = 0.0;
                            for (int c = 0; c < 3; c++)
                                for (int d2 = 0; d2 < 3; d2++)
                                    sum += (double)R[a * 3 + c] * (double)dp[(3 * u + c) * 3 + d2] * (double)R[b * 3 + d2];
                            dipd[3 * (3 * A + a) + b] -= wt * sum;
                        }
                }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        for (int64_t mu = 0; mu < n; mu++) {
                            double s = 0.0;
                            for (int64_t nu = 0; nu < n; nu++)
                                s += p_tot_sum[mu * n + nu] * irp[(3 * b + a) * nn + nu * n + mu];
                            dipd[3 * (3 * nuc->fn_atm[mu] + a) + b] += wt * 2.0 * (double)s;
                        }
                    }
                (void)0;
            }
        }
        free(dip), free(irp);
    }
    gdft_arena_free(fn_mark);
    return status ? -1 : 0;
}

/* Contract a streamed perturbation batch gx_b[s] (xw, os, nfit, vs) into h_resp[x0..x0+xw, :]. */
int mp2_hess_contract_gammax_batch(mp2_hess_ctx *restrict ctx, int64_t x0, int64_t xw, double *const *restrict gx_b) {
    GDFT_SPAN_FN("mp2h");
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->df_ri;
    const int nthreads = ctx->nthreads, ns = ctx->ns;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = d->nfit, naux = d->mf.naux;
    const int64_t nx = ctx->nx, core = ctx->core;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v;
    const int64_t *aux_atm = ctx->aux_atm;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    if (xw <= 0 || !h_resp)
        return 0;

    const gdft_mark fn_mark = gdft_arena_mark();
    const int64_t ibytes = (int64_t)(nthreads > 8 ? 512 : 64) << 20;
    const int64_t limit = ibytes / (3 * nn * (int64_t)sizeof(double));
    const int64_t blk_lim = limit > 0 ? limit : 1;
    int64_t *cut = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
    if (!cut)
        return gdft_arena_free(fn_mark), -1;
    cut[0] = m->nbas;
    for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
        if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > blk_lim)
            cut[++ncut] = sh;
    for (int64_t b = 0; b < ncut; b++) {
        const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
        if (nb > widest)
            widest = nb;
    }
    const size_t wts_one_b = (size_t)(naux * nn) * sizeof(double);
    const size_t gx_cap_b = (nthreads > 8 ? (size_t)4u : (size_t)1u) << 30;
    int64_t xb_blk = (wts_one_b > 0 && wts_one_b < gx_cap_b) ? (int64_t)(gx_cap_b / wts_one_b) : 1;
    if (xb_blk < 1) xb_blk = 1;
    if (xb_blk > xw) xb_blk = xw;
    double *first = gdft_take((size_t)(3 * nn * widest) * sizeof(double));
    double *keep = gdft_take((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
    double *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
    double *wts_aux_b = gdft_big_alloc((size_t)(xb_blk * naux * nn) * sizeof(double));
    const int64_t npair = n * (n + 1) / 2;
    double *wts_tri = d->mf.low ? gdft_big_alloc((size_t)(naux * npair) * sizeof(double)) : NULL;
    if (!first || !keep || !wts_fit || !wts_aux_b || (d->mf.low && !wts_tri)) {
        gdft_big_free(wts_tri);
        gdft_big_free(wts_aux_b);
        gdft_big_free(wts_fit);
        gdft_arena_free(fn_mark);
        return -1;
    }
    const int64_t n2s = (int64_t)m->nbas * m->nbas;
    for (int64_t e = 0; e < n2s; e++)
        keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
    for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
        double qk = 1.0;
        if (d->mf.scl) {
            qk = 0.0;
            const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
            for (int64_t p = p0; p < p1; p++) {
                const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                if (vp > qk)
                    qk = vp;
            }
        }
        keep[n2s + sh - m->nbas] = qk;
    }
    const double tol3c = w->schwarz ? 1e-11 : 0.0;
    const double *qaux_keep = keep + n2s;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);

    for (int64_t xb0 = 0; xb0 < xw; xb0 += xb_blk) {
        const int64_t xbw = xw - xb0 < xb_blk ? xw - xb0 : xb_blk;
        for (int64_t xbi = 0; xbi < xbw; xbi++) {
            const int64_t xl = xb0 + xbi;
            double *wts_aux = wts_aux_b + xbi * naux * nn;
            memset(wts_fit, 0, (size_t)(nfit * nn) * sizeof(double));
        for (int s = 0; s < ns; s++) {
            if (o[s] <= 0 || v[s] <= 0 || !gx_b[s])
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const double *Cs = w->C_f + s * n * nmo;
            const double *gx_s = gx_b[s] + xl * os * nfit * vs;
            const gdft_mark am = gdft_arena_mark();
            double *co = gdft_take((size_t)(n * os) * sizeof(double));
            double *cv = gdft_take((size_t)(n * vs) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            double *gn_x_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(double));
            if (gn_x_t) {
                const int64_t gn_rows = os * nfit, gn_tile = 256;
                const int64_t gn_nblk = (gn_rows + gn_tile - 1) / gn_tile;
                const int sv = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && gn_nblk > 1)
                for (int64_t br = 0; br < gn_nblk; br++) {
                    const int64_t r0 = br * gn_tile;
                    const int64_t nr = gn_rows - r0 < gn_tile ? gn_rows - r0 : gn_tile;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0, gx_s + r0 * vs, vs, cv, vs,
                        0.0, gn_x_t + r0 * n, n);
                }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                for (int64_t p = 0; p < nfit; p++) {
                    const gdft_mark pam = gdft_arena_mark();
                    double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                    double *ao = gdft_take((size_t)nn * sizeof(double));
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gn + i * n, gn_x_t + (i * nfit + p) * n, (size_t)n * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn, n, 0.0, ao, n);
                    double *dst = wts_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0 * (ao[a * n + b] + ao[b * n + a]);
                    gdft_arena_free(pam);
                }
                mp2_blas_restore(bl, sv);
                gdft_big_free(gn_x_t);
            }
            gdft_arena_free(am);
        }
        if (d->mf.low && wts_tri) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
            for (int64_t p = 0; p < nfit; p++) {
                const double *src = wts_fit + p * nn;
                double *dst = wts_tri + p * npair;
                int64_t idx = 0;
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(dst + idx, src + mu * n + mu, (size_t)(n - mu) * sizeof(double));
                    idx += n - mu;
                }
            }
            gdft_metfac_rx(bl, &d->mf, npair, wts_tri, nthreads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
            for (int64_t p = 0; p < naux; p++) {
                const double *src = wts_tri + p * npair;
                double *dst = wts_aux + p * nn;
                int64_t idx = 0;
                for (int64_t mu = 0; mu < n; mu++) {
                    dst[mu * n + mu] = src[idx++];
                    for (int64_t nu = mu + 1; nu < n; nu++) {
                        const double v0 = src[idx++];
                        dst[mu * n + nu] = v0;
                        dst[nu * n + mu] = v0;
                    }
                }
            }
        } else {
            const int64_t e_blk = 2048;
            const int64_t n_eb = (nn + e_blk - 1) / e_blk;
            const int sv = mp2_blas_single(bl, nthreads > 1 && n_eb > 1);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_eb > 1)
            for (int64_t eb = 0; eb < n_eb; eb++) {
                const int64_t e0 = eb * e_blk, ne = nn - e0 < e_blk ? nn - e0 : e_blk;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, nfit, 1.0, d->mf.rm12, nfit,
                    wts_fit + e0, nn, 0.0, wts_aux + e0, nn);
            }
            mp2_blas_restore(bl, sv);
        }
        }
        /* Single 3c-deriv sweep per xb_blk batch (inverted outer-b loop) */
        const double *ft_ri_gx = ctx->first_t_ri;
        for (int64_t b = 0; b < (ft_ri_gx ? 1 : ncut); b++) {
            const int64_t k0 = ft_ri_gx ? m->nbas : cut[b], k1 = ft_ri_gx ? d->nsh : cut[b + 1];
            const int64_t b0 = ft_ri_gx ? 0 : (d->offs[k0] - n);
            const int64_t nb = ft_ri_gx ? naux : (d->offs[k1] - d->offs[k0]);
            const int64_t *own = aux_atm + b0;
            const gdft_mark hm = gdft_arena_mark();
            const int nth_h = (nthreads > 1 && nb > 1) ? nthreads : 1;
            const size_t h_str = ((size_t)(xbw * nx) + 7u) & ~(size_t)7u;
            double *h_loc = gdft_take_zeros((size_t)nth_h * h_str * sizeof(double));
            double *first_t = ft_ri_gx ? NULL : gdft_take((size_t)(3 * nb * nn) * sizeof(double));
            if (h_loc && (ft_ri_gx || first_t)) {
                if (!ft_ri_gx) {
                    const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    memset(first, 0, (size_t)(3 * nn * nb) * sizeof(double));
                    gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep,
                        qaux_keep + (k0 - m->nbas), tol3c, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
#pragma omp parallel for collapse(2) num_threads(nth_h) schedule(static) if (nth_h > 1)
                    for (int k = 0; k < 3; k++)
                        for (int64_t p = 0; p < nb; p++) {
                            const double *restrict src = first + k * nn * nb + p;
                            double *restrict dst = first_t + (k * nb + p) * nn;
                            for (int64_t e = 0; e < nn; e++)
                                dst[e] = src[e * nb];
                        }
                }
#pragma omp parallel num_threads(nth_h) if (nth_h > 1)
                {
                    const int tid = gdft_tid();
                    double *hl = h_loc + (size_t)tid * h_str;
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t gp = b0 + p, A_p = own[p];
                        for (int k = 0; k < 3; k++) {
                            const double *restrict hkp = ft_ri_gx ? (ft_ri_gx + (k * naux + gp) * nn) : (first_t + (k * nb + p) * nn);
                            for (int64_t mu = 0; mu < n; mu++) {
                                const int A_mu = (int)nuc->fn_atm[mu];
                                const double *restrict hm_row = hkp + mu * n;
                                for (int64_t xbi = 0; xbi < xbw; xbi++) {
                                    const double *restrict wm = wts_aux_b + (xbi * naux + gp) * nn + mu * n;
                                    double s_mu_f = 0.0;
                                    for (int64_t nu = 0; nu < n; nu++)
                                        s_mu_f += wm[nu] * hm_row[nu];
                                    const double s_mu = 2.0 * s_mu_f;
                                    double *restrict hx = hl + xbi * nx;
                                    hx[3 * A_mu + k] -= s_mu;
                                    hx[3 * A_p + k] += s_mu;
                                }
                            }
                        }
                    }
                }
                for (int t_id = 0; t_id < nth_h; t_id++) {
                    const double *hl = h_loc + (size_t)t_id * h_str;
                    for (int64_t xbi = 0; xbi < xbw; xbi++)
                        for (int64_t y = 0; y < nx; y++)
                            h_resp[(x0 + xb0 + xbi) * nx + y] += hl[xbi * nx + y];
                }
            }
            gdft_arena_free(hm);
        }
    }
    if (opt)
        ci->opt_del(&opt);
    gdft_big_free(wts_tri);
    gdft_big_free(wts_aux_b);
    gdft_big_free(wts_fit);
    gdft_arena_free(fn_mark);
    return 0;
}

int mp2_hess_contract(mp2_hess_ctx *restrict ctx, double wt, double *hess, double *dipd) {
    const gdft_mark fn_mark = gdft_arena_mark();
    if (!ctx->df_jk || !ctx->df_ri)
        mp2_select_aux_roles(ctx->w, &ctx->df_jk, &ctx->df_ri);
    GDFT_SPAN_FN("mp2h");
    const int64_t nn = ctx->nn, nxu = ctx->nx_u;
    const int dual_aux = (ctx->df_ri != ctx->df_jk);
    int status = mp2_hess_ptotx_wmp2x(ctx);
    if (!status)
        GDFT_MP2_PROBE("weights", ctx);
    for (int pass = 0; pass < (dual_aux ? 2 : 1) && !status; pass++) {
        const int do_ri = (!dual_aux || pass == 0), do_jk = (!dual_aux || pass == 1);
        const int do_fin = (!dual_aux || pass == 1);
        const gdft_dfit *dp = do_ri ? ctx->df_ri : ctx->df_jk;
        const double *v2_p = do_ri ? ctx->v2_d : ctx->v2_d_jk;
        const int64_t *aa_p = do_ri ? ctx->aux_atm : ctx->aux_atm_jk;
        const int64_t nfit = dp->nfit, naux = dp->mf.naux;
        const gdft_mark pmark = gdft_arena_mark();
        double *m_fit_x_buf = do_ri ? ctx->m_fit_x_all : gdft_take_zeros((size_t)(nxu * nfit * nfit) * sizeof(double));
        double *c_out = do_jk ? gdft_take((size_t)(2 * nxu * naux) * sizeof(double)) : NULL;
        double *wts_0_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
        double *wts_0_aux = dp->mf.low ? NULL : gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
        double *wts_x_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
        double *wts_x_aux = naux == nfit ? wts_x_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
        if (!m_fit_x_buf || (do_jk && !c_out) || !wts_0_fit || (!dp->mf.low && !wts_0_aux) || !wts_x_fit || !wts_x_aux)
            status = -1;
        else {
            double *first_t_cache = (dp == ctx->df_ri && ctx->first_t_ri) ? ctx->first_t_ri
                : ((dp == ctx->df_jk && ctx->first_t_jk) ? ctx->first_t_jk : NULL);
            const int owns_ft = (first_t_cache == NULL);
            const size_t fcache_bytes = (size_t)(3 * naux * nn) * sizeof(double);
            const size_t fcache_lim = (ctx->nthreads > 8 ? (size_t)18u : (size_t)1u) << 30;
            if (!first_t_cache && !dp->pack && fcache_bytes <= fcache_lim) {
                first_t_cache = gdft_big_alloc(fcache_bytes);
                if (first_t_cache) {
                    const gdft_mark cm = gdft_arena_mark();
                    const gdft_mol *m = ctx->m;
                    const gdft_dfit *d = dp;
                    const gdft_cint *ci = ctx->ci;
                    const int nth = ctx->nthreads;
                    const int64_t n2s = (int64_t)m->nbas * m->nbas;
                    const int64_t c_ibytes = (int64_t)(nth > 8 ? 512 : 64) << 20;
                    const int64_t c_lim = c_ibytes / (3 * nn * (int64_t)sizeof(double));
                    const int64_t c_blk = c_lim > 0 ? c_lim : 1;
                    int64_t *c_cut = gdft_take((size_t)(d->nsh + 1) * sizeof(int64_t));
                    int64_t c_ncut = 0, c_widest = 0;
                    if (c_cut) {
                        c_cut[0] = m->nbas;
                        for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                            if (sh == d->nsh || d->offs[sh + 1] - d->offs[c_cut[c_ncut]] > c_blk)
                                c_cut[++c_ncut] = sh;
                        for (int64_t b = 0; b < c_ncut; b++) {
                            const int64_t nb = d->offs[c_cut[b + 1]] - d->offs[c_cut[b]];
                            if (nb > c_widest) c_widest = nb;
                        }
                    }
                    double *first_raw = c_cut ? gdft_take((size_t)(3 * nn * c_widest) * sizeof(double)) : NULL;
                    double *keep_c = gdft_take((size_t)(n2s + d->nsh) * sizeof(double));
                    if (first_raw && keep_c) {
                        for (int64_t e = 0; e < n2s; e++)
                            keep_c[e] = ctx->w->schwarz ? (double)ctx->w->schwarz[e] : 1.0;
                        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
                            double qm = 1.0;
                            if (d->mf.scl) {
                                qm = 0.0;
                                const int64_t p0 = d->offs[sh] - ctx->n, p1 = d->offs[sh + 1] - ctx->n;
                                for (int64_t p = p0; p < p1; p++) {
                                    const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                                    if (vp > qm)
                                        qm = vp;
                                }
                            }
                            keep_c[n2s + (sh - m->nbas)] = qm;
                        }
                        const double tol3c = ctx->job->dfit_tol > 0.0 ? ctx->job->dfit_tol : 1e-11;
                        void *opt_f = NULL;
                        ci->opt_iperi3c(&opt_f, m->atm, m->natm, d->bas, d->nsh, d->env);
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        for (int64_t b = 0; b < c_ncut; b++) {
                            const int64_t k0 = c_cut[b], k1 = c_cut[b + 1];
                            const int64_t b0 = d->offs[k0] - ctx->n, nb = d->offs[k1] - d->offs[k0];
                            const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                            memset(first_raw, 0, (size_t)(3 * nn * nb) * sizeof(double));
                            gdft_3c_deriv(ci->iperi3c, (int64_t)opt_f, w1, first_raw, d->offs, ao, aux, 3, ctx->n, nb, 0,
                                keep_c, keep_c + n2s + (k0 - m->nbas), tol3c, m->atm, m->natm, d->bas, d->nsh, d->env, nth, 0);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1)
                            for (int k = 0; k < 3; k++)
                                for (int64_t p = 0; p < nb; p++) {
                                    const double *restrict src = first_raw + k * nn * nb + p;
                                    double *restrict dst = first_t_cache + (k * naux + b0 + p) * nn;
                                    for (int64_t e = 0; e < nn; e++)
                                        dst[e] = src[e * nb];
                                }
                        }
                        ci->opt_del(&opt_f);
                    } else {
                        gdft_big_free(first_t_cache);
                        first_t_cache = NULL;
                    }
                    gdft_arena_free(cm);
                }
            }
            if (do_jk)
                status = mp2_hess_df_resp_c(ctx, dp, v2_p, aa_p, first_t_cache, c_out);
            gdft_trc_flush();
            if (!status) {
                mp2_hess_wts0_fit(ctx, dp, v2_p, aa_p, do_ri, do_jk, wts_0_fit, wts_0_aux);
                status = mp2_hess_df_3c_resp(ctx, dp, v2_p, aa_p, m_fit_x_buf, do_ri, do_jk, first_t_cache, c_out, wts_0_fit, wts_0_aux, wts_x_fit, wts_x_aux);
            }
            if (owns_ft) {
                gdft_big_free(first_t_cache);
            } else {
                if (ctx->first_t_jk == first_t_cache)
                    ctx->first_t_jk = NULL;
                if (ctx->first_t_ri == first_t_cache)
                    ctx->first_t_ri = NULL;
                gdft_big_free(first_t_cache);
            }
            if (!status) {
                gdft_trc_flush();
                status = mp2_hess_df_2c_resp(ctx, dp, v2_p, aa_p, m_fit_x_buf, do_ri, do_jk, do_fin, c_out, wt, hess, dipd);
                gdft_trc_flush();
            }
        }
        gdft_big_free(wts_0_fit);
        if (wts_0_aux != wts_0_fit)
            gdft_big_free(wts_0_aux);
        gdft_big_free(wts_x_fit);
        if (wts_x_aux != wts_x_fit)
            gdft_big_free(wts_x_aux);
        gdft_arena_free(pmark);
    }
    gdft_arena_free(fn_mark);
    return status ? -1 : 0;
}

/* Analytic Laplace-Transformed DF-MP2 (and SCS/SOS-MP2) nuclear Hessian via CPHF + streaming analytic MP2 Hessian. */
